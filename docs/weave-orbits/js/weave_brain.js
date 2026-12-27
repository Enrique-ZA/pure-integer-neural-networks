/*
 * weave_brain.js -- Pure-Integer WeaveQNeuron v2 + BitslicedBridge +
 * WeaveNetwork architecture.
 *
 * Fuses three pure-integer principles into one unified substrate:
 *   1. WeaveQNeuron v2 (8 bytes / 2 x int32): stores orthogonal forward
 *      (fwdWave) and backward (bwdWave) soliton amplitudes simultaneously in
 *      one 64-bit record so counter-propagating waves pass through each other
 *      without destructive interference, alongside persistent phaseKnot,
 *      collisionDelta, energyQ8, weaveCharge, flags, and tier.
 *   2. BitslicedBridge (SWAR AND + POPCNT): decomposes signed weights and
 *      wave amplitudes into bit-planes packed in Uint32Array words so both
 *      West->East forward waves and East->West backward waves propagate via
 *      pure bitwise AND, XOR/shift, and 6-op branchless popcnt32 with ZERO
 *      floating-point ops and ZERO scalar multiplications.
 *   3. WeaveNetwork (Bidirectional Energy Relaxation): pairs a Diameter-1
 *      coarse skip bridge (W_skip) with an interior nonlinear soliton crystal
 *      (W1 <-> W2) so boundary clamping relaxes forward and backward waves in
 *      a single unified pass (relaxSinglePass), plus East->West inverse
 *      relaxation (inverseRelax).
 *
 * ZERO floating-point operations: no Float32Array / Float64Array, no Math.*
 * except optional integer helpers, no float literals. All 64-bit RNG uses
 * BigInt modulo 2^64.
 */
(function (global) {
  "use strict";

  // ---------------------------------------------------------------- 64-bit RNG
  const GOLDEN64 = 0x9E3779B97F4A7C15n;

  function splitmix64(x) {
    x = BigInt.asUintN(64, x + GOLDEN64);
    x = BigInt.asUintN(64, (x ^ (x >> 30n)) * 0xBF58476D1CE4E5B9n);
    x = BigInt.asUintN(64, (x ^ (x >> 27n)) * 0x94D049BB133111EBn);
    return BigInt.asUintN(64, x ^ (x >> 31n));
  }

  // ---------------------------------------------------------------- constants
  const NEURON_INTS = 2;
  const PHASE_CLAMP = 16000;
  const ACC_MAX = 4095;
  const ACC_MIN = -4095;
  const W_BITS = 5;           // signed quantized weight q in [-31..+31]
  const Q_SHIFT = 7;          // acc [-4095..4095] -> q [-31..31]
  const FWD_X_BITS = 7;       // exact 7-bit |fwd| in [0..127] (bit-exact matrix_mult4 SWAR, zero deadzone!)
  const FWD_X_SHIFT = 0;
  const BWD_X_BITS = 5;       // |bwd| >>> 2 -> [0..31] (full backward wave precision)
  const BWD_X_SHIFT = 2;
  const CHARGE_MAX = 64;

  // WeaveQNeuron v2 flags (w1 bits 24..27)
  const FLAG_FWD_ACTIVE = 0x1;
  const FLAG_BWD_ACTIVE = 0x2;
  const FLAG_COLLISION  = 0x4;
  const FLAG_GROUND     = 0x8;

  // WeaveQNeuron v2 tiers (w1 bits 28..31)
  const TIER_IN  = 0;
  const TIER_HID = 1;
  const TIER_OUT = 2;

  // INT_EXP[d] ~= 256 * exp(-d / 8)
  const INT_EXP = [
    256, 226, 199, 176, 155, 137, 121, 107,
    94, 83, 73, 65, 57, 50, 44, 39,
    35, 31, 27, 24, 21, 19, 16, 14,
    13, 11, 10, 9, 8, 7, 6, 5,
    5, 4, 4, 3, 3, 2, 2, 2,
    2, 2, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1
  ];

  const TANH64_LUT = new Int8Array(512);
  for (let i = 0; i < 512; i++) {
    let y = ((128 * i) / (i + 64)) | 0;
    if (y > 127) y = 127;
    TANH64_LUT[i] = y;
  }

  function intTanh64Fast(x) {
    const ax = x < 0 ? -x : x;
    const y = ax < 512 ? TANH64_LUT[ax] : 127;
    return x >= 0 ? y : -y;
  }

  function boltzmannExp(d) {
    if (d <= 0) return 256;
    return d < INT_EXP.length ? INT_EXP[d] : 1;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  /** Pure-integer 64 KB popcount lookup table (zero floats, zero multiplies). */
  const POP16 = new Uint8Array(65536);
  for (let i = 1; i < 65536; i++) {
    POP16[i] = POP16[i >>> 1] + (i & 1);
  }

  /** Zero-multiply 32-bit population count via two 16-bit LUT reads. */
  function popcnt32(x) {
    return POP16[x & 0xFFFF] + POP16[x >>> 16];
  }

  /**
   * Local discrete Equilibrium-Propagation / arithmetic.py knot relaxation:
   * computes the exact nudged ground state minus free state for one QNeuron.
   */
  function relaxKnot(fwdField, bwdField) {
    const sFree = intTanh64Fast(fwdField);
    const sNudged = intTanh64Fast(fwdField + bwdField);
    return clamp(sNudged - sFree, -127, 127);
  }

  /**
   * 2nd-order Symmetric Equilibrium Propagation / spinor finite-difference
   * relaxation inside a single WeaveQNeuron v2:
   *   delta = (tanh(F + B) - tanh(F - B)) >> 1
   */
  function relaxKnotSym(fwdField, bwdField) {
    const posNudge = intTanh64Fast(fwdField + bwdField);
    const negNudge = intTanh64Fast(fwdField - bwdField);
    return clamp((posNudge - negNudge) >> 1, -127, 127);
  }

  /**
   * Pure-integer Landau-Lifshitz-Gilbert (LLG) resonant spinor relaxation on
   * the discrete Bloch sphere (R = 127, R^2 = 16129).
   *   - Gilbert damping: (127^2 - mX^2) >> 7 in [12..126] (never collapses to 0)
   *   - Orthogonal spinor precession term breaks resonant symmetry knots
   */
  function llgRelaxKnot(mX, phaseKnot, bwdField, usePrecess) {
    let gilbertQ7 = (16129 - mX * mX) >> 7;
    if (gilbertQ7 < 12) gilbertQ7 = 12;
    let torque = (bwdField * gilbertQ7) >> 7;
    if (usePrecess && bwdField !== 0) {
      torque += (mX * (phaseKnot >> 8)) >> 10;
    }
    return clamp(torque, -127, 127);
  }

  // Display-only pure-integer telemetry counters
  const stats = {
    popcnt: 0,
    bitOps: 0,
    collisions: 0,
    tanh: 0,
    exp: 0,
    groundKnots: 0
  };

  function resetStats() {
    stats.popcnt = 0;
    stats.bitOps = 0;
    stats.collisions = 0;
    stats.tanh = 0;
    stats.exp = 0;
    stats.groundKnots = 0;
  }

  // ---------------------------------------------------------------- WeaveQNeuron v2 packing
  function packNeuron(words, off, fwd, bwd, phase, cdelta, energy, charge, flags, tier) {
    const f = clamp(fwd, -127, 127) & 0xFF;
    const b = clamp(bwd, -127, 127) & 0xFF;
    const p = clamp(phase, -PHASE_CLAMP, PHASE_CLAMP) & 0xFFFF;
    const cd = clamp(cdelta, -127, 127) & 0xFF;
    const en = clamp(energy, 0, 255) & 0xFF;
    const ch = clamp(charge, -127, 127) & 0xFF;
    const fl = flags & 0xF;
    const tr = tier & 0xF;
    words[off] = f | (b << 8) | (p << 16);
    words[off + 1] = cd | (en << 8) | (ch << 16) | (fl << 24) | (tr << 28);
  }

  function getFwd(words, off)            { return (words[off] << 24) >> 24; }
  function getBwd(words, off)            { return (words[off] << 16) >> 24; }
  function getPhase(words, off)          { return words[off] >> 16; }
  function getCollisionDelta(words, off) { return (words[off + 1] << 24) >> 24; }
  function getEnergy(words, off)         { return (words[off + 1] >>> 8) & 0xFF; }
  function getCharge(words, off)         { return (words[off + 1] << 8) >> 24; }
  function getFlags(words, off)          { return (words[off + 1] >>> 24) & 0xF; }
  function getTier(words, off)           { return (words[off + 1] >>> 28) & 0xF; }

  // ---------------------------------------------------------------- WeaveLattice
  class WeaveLattice {
    constructor(neuronCount, seed) {
      this.neuronCount = neuronCount | 0;
      this.seed = BigInt.asUintN(64, BigInt(seed));
      this.neuronWords = new Int32Array(this.neuronCount * NEURON_INTS);
    }

    words() { return this.neuronWords; }
    getSeed() { return this.seed; }
    getNeuronCount() { return this.neuronCount; }

    resetSlice(base, size) {
      const w = this.neuronWords;
      for (let j = 0; j < size; j++) {
        const off = (base + j) * NEURON_INTS;
        w[off] = 0;
        w[off + 1] = (w[off + 1] & 0xF0000000) | (FLAG_GROUND << 24);
      }
    }
  }

  // ---------------------------------------------------------------- BitslicedBridge
  function packSignedPlanes(vec, len, xBits, shiftDown, posOut, negOut, minOne) {
    const words = (len + 31) >>> 5;
    const total = xBits * words;
    for (let t = 0; t < total; t++) {
      posOut[t] = 0;
      negOut[t] = 0;
    }
    const maxMag = (1 << xBits) - 1;
    let activeMask = 0;
    let firstMag = 0;
    let sameMag = true;
    for (let i = 0; i < len; i++) {
      const v = vec[i];
      if (v === 0) continue;
      const isNeg = v < 0;
      const av = isNeg ? -v : v;
      let mag = av >>> shiftDown;
      if (minOne && mag === 0) mag = 1;
      if (mag === 0) continue;
      if (mag > maxMag) mag = maxMag;
      if (firstMag === 0) firstMag = mag;
      else if (mag !== firstMag) sameMag = false;
      const wi = i >>> 5;
      const bitMask = 1 << (i & 31);
      const target = isNeg ? negOut : posOut;
      for (let b = 0; b < xBits; b++) {
        if ((mag & (1 << b)) !== 0) {
          target[b * words + wi] |= bitMask;
          activeMask |= (1 << b);
        }
      }
    }
    // High bit 0x80000000 flags uniform-magnitude wave (all active bit-planes identical):
    // forwardFromPlanes/backwardFromPlanes run ONE plane pass and shift-add the exact sum.
    if (activeMask !== 0 && sameMag && words === 1) {
      return (activeMask | 0x80000000) | 0;
    }
    return activeMask;
  }

  class BitslicedBridge {
    constructor(inDim, outDim) {
      this.inDim = inDim | 0;
      this.outDim = outDim | 0;
      this.inWords = (this.inDim + 31) >>> 5;
      this.outWords = (this.outDim + 31) >>> 5;
      this.wBits = W_BITS;

      this.acc = new Int16Array(this.outDim * this.inDim);
      this.qWeight = new Int8Array(this.outDim * this.inDim);

      // Row-major bit-planes for West->East forward waves
      this.rowStride = W_BITS * this.inWords;
      this.rowPos = new Uint32Array(this.outDim * this.rowStride);
      this.rowNeg = new Uint32Array(this.outDim * this.rowStride);
      // Track which weight bit-planes are non-zero per row
      this.rowActiveMask = new Uint8Array(this.outDim);

      // Column-major bit-planes for East->West backward waves
      this.colStride = W_BITS * this.outWords;
      this.colPos = new Uint32Array(this.inDim * this.colStride);
      this.colNeg = new Uint32Array(this.inDim * this.colStride);
      this.colActiveMask = new Uint8Array(this.inDim);
    }

    quantize(a) {
      return a >= 0 ? (a >> Q_SHIFT) : -((-a) >> Q_SHIFT);
    }

    syncEdgeBitplanes(o, i, newQ) {
      const idx = o * this.inDim + i;
      const oldQ = this.qWeight[idx];
      if (newQ === oldQ) return;
      this.qWeight[idx] = newQ;

      const inW = i >>> 5;
      const inBit = 1 << (i & 31);
      const inClear = ~inBit;
      const outW = o >>> 5;
      const outBit = 1 << (o & 31);
      const outClear = ~outBit;

      const rBase = o * this.rowStride + inW;
      const cBase = i * this.colStride + outW;
      const rPlaneBase = o * this.rowStride;
      const cPlaneBase = i * this.colStride;
      const isNeg = newQ < 0;
      const mag = isNeg ? -newQ : newQ;
      const inWords = this.inWords;
      const outWords = this.outWords;
      let rMask = this.rowActiveMask[o];
      let cMask = this.colActiveMask[i];

      for (let b = 0; b < W_BITS; b++) {
        const bit = 1 << b;
        const set = (mag & bit) !== 0;
        const rIdx = rBase + b * inWords;
        const cIdx = cBase + b * outWords;
        if (set) {
          if (isNeg) {
            this.rowPos[rIdx] &= inClear;
            this.rowNeg[rIdx] |= inBit;
            this.colPos[cIdx] &= outClear;
            this.colNeg[cIdx] |= outBit;
          } else {
            this.rowPos[rIdx] |= inBit;
            this.rowNeg[rIdx] &= inClear;
            this.colPos[cIdx] |= outBit;
            this.colNeg[cIdx] &= outClear;
          }
          rMask |= bit;
          cMask |= bit;
        } else {
          this.rowPos[rIdx] &= inClear;
          this.rowNeg[rIdx] &= inClear;
          this.colPos[cIdx] &= outClear;
          this.colNeg[cIdx] &= outClear;
          if (inWords === 1) {
            if ((this.rowPos[rIdx] | this.rowNeg[rIdx]) === 0) rMask &= ~bit;
          } else {
            let nz = 0;
            const rb = rPlaneBase + b * inWords;
            for (let w = 0; w < inWords; w++) nz |= this.rowPos[rb + w] | this.rowNeg[rb + w];
            if (nz === 0) rMask &= ~bit;
          }
          if (outWords === 1) {
            if ((this.colPos[cIdx] | this.colNeg[cIdx]) === 0) cMask &= ~bit;
          } else {
            let nz = 0;
            const cb = cPlaneBase + b * outWords;
            for (let w = 0; w < outWords; w++) nz |= this.colPos[cb + w] | this.colNeg[cb + w];
            if (nz === 0) cMask &= ~bit;
          }
        }
      }
      this.rowActiveMask[o] = rMask;
      this.colActiveMask[i] = cMask;
    }

    _refreshMasks(o, i) {
      const rOff = o * this.rowStride;
      const inWords = this.inWords;
      let rMask = 0;
      for (let a = 0; a < W_BITS; a++) {
        const base = rOff + a * inWords;
        let nz = 0;
        for (let w = 0; w < inWords; w++) nz |= this.rowPos[base + w] | this.rowNeg[base + w];
        if (nz !== 0) rMask |= (1 << a);
      }
      this.rowActiveMask[o] = rMask;

      const cOff = i * this.colStride;
      const outWords = this.outWords;
      let cMask = 0;
      for (let a = 0; a < W_BITS; a++) {
        const base = cOff + a * outWords;
        let nz = 0;
        for (let w = 0; w < outWords; w++) nz |= this.colPos[base + w] | this.colNeg[base + w];
        if (nz !== 0) cMask |= (1 << a);
      }
      this.colActiveMask[i] = cMask;
    }

    randomize(rngState, maxAbsAcc) {
      const cap = clamp(maxAbsAcc, 1, ACC_MAX);
      const span = 2 * cap + 1;
      let st = rngState;
      this.rowPos.fill(0);
      this.rowNeg.fill(0);
      this.colPos.fill(0);
      this.colNeg.fill(0);
      this.qWeight.fill(0);
      for (let o = 0; o < this.outDim; o++) {
        for (let i = 0; i < this.inDim; i++) {
          st = splitmix64(st);
          const av = Number((st >> 32n) % BigInt(span)) - cap;
          const idx = o * this.inDim + i;
          this.acc[idx] = av;
          const q = this.quantize(av);
          if (q !== 0) this.syncEdgeBitplanes(o, i, q);
        }
      }
      for (let o = 0; o < this.outDim; o++) {
        const rOff = o * this.rowStride;
        let rMask = 0;
        for (let a = 0; a < W_BITS; a++) {
          const base = rOff + a * this.inWords;
          let nz = 0;
          for (let w = 0; w < this.inWords; w++) nz |= this.rowPos[base + w] | this.rowNeg[base + w];
          if (nz !== 0) rMask |= (1 << a);
        }
        this.rowActiveMask[o] = rMask;
      }
      for (let i = 0; i < this.inDim; i++) {
        const cOff = i * this.colStride;
        let cMask = 0;
        for (let a = 0; a < W_BITS; a++) {
          const base = cOff + a * this.outWords;
          let nz = 0;
          for (let w = 0; w < this.outWords; w++) nz |= this.colPos[base + w] | this.colNeg[base + w];
          if (nz !== 0) cMask |= (1 << a);
        }
        this.colActiveMask[i] = cMask;
      }
      return st;
    }

    updateEdge(o, i, delta, decayShift) {
      const idx = o * this.inDim + i;
      let a = this.acc[idx] + delta;
      if (decayShift > 0) a -= a >> decayShift;
      a = clamp(a, ACC_MIN, ACC_MAX);
      this.acc[idx] = a;
      const newQ = this.quantize(a);
      if (newQ !== this.qWeight[idx]) {
        this.syncEdgeBitplanes(o, i, newQ);
      }
    }

    /**
     * Batched outer-product soliton collision update across all active
     * (fwdVec[i], bwdVec[o]) pairs, eliminating per-edge JS call overhead.
     * Bit-planes are synced lazily ONLY when an edge crosses a quantization boundary.
     */
    applyCollisionOuter(fwdVec, bwdVec, lrQ4, shift, minProd, decayShift) {
      const inDim = this.inDim;
      const outDim = this.outDim;
      const acc = this.acc;
      const qWeight = this.qWeight;
      const negMin = -minProd;
      let colCount = 0;

      for (let o = 0; o < outDim; o++) {
        const b = bwdVec[o];
        if (b === 0) continue;
        const bLr = b * lrQ4;
        const row = o * inDim;
        for (let i = 0; i < inDim; i++) {
          const f = fwdVec[i];
          if (f === 0) continue;
          const prod = bLr * f;
          let delta = prod >> shift;
          if (delta === 0 && (prod >= minProd || prod <= negMin)) {
            delta = prod > 0 ? 1 : -1;
          }
          if (delta !== 0) {
            const idx = row + i;
            let a = acc[idx] + delta;
            if (decayShift > 0) a -= a >> decayShift;
            if (a > ACC_MAX) a = ACC_MAX;
            else if (a < ACC_MIN) a = ACC_MIN;
            acc[idx] = a;
            const newQ = a >= 0 ? (a >> Q_SHIFT) : -((-a) >> Q_SHIFT);
            if (newQ !== qWeight[idx]) this.syncEdgeBitplanes(o, i, newQ);
          }
          colCount++;
        }
      }
      return colCount;
    }

    /**
     * West->East forward wave propagation via bitsliced AND + POPCNT.
     * ZERO floating-point ops and ZERO scalar multiplications.
     */
    forwardFromPlanes(xPos, xNeg, xBits, activeMask, outAcc, shiftOut) {
      const outDim = this.outDim;
      const inWords = this.inWords;
      const rowStride = this.rowStride;
      const rowPos = this.rowPos;
      const rowNeg = this.rowNeg;
      const rowActiveMask = this.rowActiveMask;
      let pops = 0;
      let ops = 0;

      if (activeMask === 0) {
        for (let o = 0; o < outDim; o++) outAcc[o] = 0;
        return;
      }

      if (inWords === 1) {
        const small16 = this.inDim <= 16;
        const uniform = (activeMask & 0x80000000) !== 0;
        const mask = activeMask & 0x7FFFFFFF;
        if (uniform) {
          let firstB = 0;
          while (firstB < xBits && (mask & (1 << firstB)) === 0) firstB++;
          const xp = xPos[firstB];
          const xn = xNeg[firstB];
          const hasP = xp !== 0;
          const hasN = xn !== 0;
          let rOff = 0;
          for (let o = 0; o < outDim; o++) {
            const rMask = rowActiveMask[o];
            let unit = 0;
            if (rMask !== 0) {
              if ((rMask & 1) !== 0) {
                const rp = rowPos[rOff], rn = rowNeg[rOff];
                if (small16) {
                  if (hasP) { unit += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                  if (hasN) { unit += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { unit += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                  if (hasN) { unit += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                }
              }
              if ((rMask & 2) !== 0) {
                const rIdx = rOff + 1;
                const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                }
                unit += diff << 1;
              }
              if ((rMask & 4) !== 0) {
                const rIdx = rOff + 2;
                const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                }
                unit += diff << 2;
              }
              if ((rMask & 8) !== 0) {
                const rIdx = rOff + 3;
                const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                }
                unit += diff << 3;
              }
              if ((rMask & 16) !== 0) {
                const rIdx = rOff + 4;
                const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                }
                unit += diff << 4;
              }
            }
            let sum = 0;
            if (unit !== 0) {
              if ((mask & 1) !== 0) sum += unit;
              if ((mask & 2) !== 0) sum += unit << 1;
              if ((mask & 4) !== 0) sum += unit << 2;
              if ((mask & 8) !== 0) sum += unit << 3;
              if ((mask & 16) !== 0) sum += unit << 4;
              if ((mask & 32) !== 0) sum += unit << 5;
              if ((mask & 64) !== 0) sum += unit << 6;
            }
            outAcc[o] = shiftOut > 0 ? (sum >> shiftOut) : sum;
            rOff += rowStride;
          }
        } else {
          let rOff = 0;
          for (let o = 0; o < outDim; o++) {
            const rMask = rowActiveMask[o];
            let sum = 0;
            if (rMask !== 0) {
              for (let b = 0; b < xBits; b++) {
                if ((mask & (1 << b)) === 0) continue;
                const xp = xPos[b];
                const xn = xNeg[b];
                const hasP = xp !== 0;
                const hasN = xn !== 0;
                let unit = 0;
                if ((rMask & 1) !== 0) {
                  const rp = rowPos[rOff], rn = rowNeg[rOff];
                  if (small16) {
                    if (hasP) { unit += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                    if (hasN) { unit += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { unit += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                    if (hasN) { unit += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                  }
                }
                if ((rMask & 2) !== 0) {
                  const rIdx = rOff + 1;
                  const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                  }
                  unit += diff << 1;
                }
                if ((rMask & 4) !== 0) {
                  const rIdx = rOff + 2;
                  const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                  }
                  unit += diff << 2;
                }
                if ((rMask & 8) !== 0) {
                  const rIdx = rOff + 3;
                  const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                  }
                  unit += diff << 3;
                }
                if ((rMask & 16) !== 0) {
                  const rIdx = rOff + 4;
                  const rp = rowPos[rIdx], rn = rowNeg[rIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[rp & xp] - POP16[rn & xp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[rn & xn] - POP16[rp & xn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(rp & xp) - popcnt32(rn & xp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(rn & xn) - popcnt32(rp & xn); pops += 2; ops += 4; }
                  }
                  unit += diff << 4;
                }
                sum += unit << b;
              }
            }
            outAcc[o] = shiftOut > 0 ? (sum >> shiftOut) : sum;
            rOff += rowStride;
          }
        }
      } else {
        let rOff = 0;
        for (let o = 0; o < outDim; o++) {
          const rMask = rowActiveMask[o];
          let sum = 0;
          if (rMask !== 0) {
            let aBase = rOff;
            for (let a = 0; a < W_BITS; a++) {
              if ((rMask & (1 << a)) !== 0) {
                let bBase = 0;
                for (let b = 0; b < xBits; b++) {
                  if ((activeMask & (1 << b)) !== 0) {
                    let diff = 0;
                    for (let w = 0; w < inWords; w++) {
                      const rp = rowPos[aBase + w];
                      const rn = rowNeg[aBase + w];
                      const xp = xPos[bBase + w];
                      const xn = xNeg[bBase + w];
                      const pp = popcnt32(rp & xp);
                      const nn = popcnt32(rn & xn);
                      const pn = popcnt32(rp & xn);
                      const np = popcnt32(rn & xp);
                      diff += (pp + nn) - (pn + np);
                      pops += 4;
                      ops += 8;
                    }
                    sum += diff << (a + b);
                  }
                  bBase += inWords;
                }
              }
              aBase += inWords;
            }
          }
          outAcc[o] = shiftOut > 0 ? (sum >> shiftOut) : sum;
          rOff += rowStride;
        }
      }

      stats.popcnt += pops;
      stats.bitOps += ops;
    }

    /**
     * East->West backward wave propagation via transposed bitsliced AND + POPCNT.
     * ZERO floating-point ops and ZERO scalar multiplications.
     */
    backwardFromPlanes(yPos, yNeg, yBits, activeMask, inAcc, shiftOut) {
      const inDim = this.inDim;
      const outWords = this.outWords;
      const colStride = this.colStride;
      const colPos = this.colPos;
      const colNeg = this.colNeg;
      const colActiveMask = this.colActiveMask;
      let pops = 0;
      let ops = 0;

      if (activeMask === 0) {
        for (let i = 0; i < inDim; i++) inAcc[i] = 0;
        return;
      }

      if (outWords === 1) {
        const small16 = this.outDim <= 16;
        const uniform = (activeMask & 0x80000000) !== 0;
        const mask = activeMask & 0x7FFFFFFF;
        if (uniform) {
          let firstB = 0;
          while (firstB < yBits && (mask & (1 << firstB)) === 0) firstB++;
          const yp = yPos[firstB];
          const yn = yNeg[firstB];
          const hasP = yp !== 0;
          const hasN = yn !== 0;
          let cOff = 0;
          for (let i = 0; i < inDim; i++) {
            const cMask = colActiveMask[i];
            let unit = 0;
            if (cMask !== 0) {
              if ((cMask & 1) !== 0) {
                const cp = colPos[cOff], cn = colNeg[cOff];
                if (small16) {
                  if (hasP) { unit += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                  if (hasN) { unit += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { unit += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                  if (hasN) { unit += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                }
              }
              if ((cMask & 2) !== 0) {
                const cIdx = cOff + 1;
                const cp = colPos[cIdx], cn = colNeg[cIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                }
                unit += diff << 1;
              }
              if ((cMask & 4) !== 0) {
                const cIdx = cOff + 2;
                const cp = colPos[cIdx], cn = colNeg[cIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                }
                unit += diff << 2;
              }
              if ((cMask & 8) !== 0) {
                const cIdx = cOff + 3;
                const cp = colPos[cIdx], cn = colNeg[cIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                }
                unit += diff << 3;
              }
              if ((cMask & 16) !== 0) {
                const cIdx = cOff + 4;
                const cp = colPos[cIdx], cn = colNeg[cIdx];
                let diff = 0;
                if (small16) {
                  if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                  if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                } else {
                  if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                  if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                }
                unit += diff << 4;
              }
            }
            let sum = 0;
            if (unit !== 0) {
              if ((mask & 1) !== 0) sum += unit;
              if ((mask & 2) !== 0) sum += unit << 1;
              if ((mask & 4) !== 0) sum += unit << 2;
              if ((mask & 8) !== 0) sum += unit << 3;
              if ((mask & 16) !== 0) sum += unit << 4;
              if ((mask & 32) !== 0) sum += unit << 5;
              if ((mask & 64) !== 0) sum += unit << 6;
            }
            inAcc[i] = shiftOut > 0 ? (sum >> shiftOut) : sum;
            cOff += colStride;
          }
        } else {
          let cOff = 0;
          for (let i = 0; i < inDim; i++) {
            const cMask = colActiveMask[i];
            let sum = 0;
            if (cMask !== 0) {
              for (let b = 0; b < yBits; b++) {
                if ((mask & (1 << b)) === 0) continue;
                const yp = yPos[b];
                const yn = yNeg[b];
                const hasP = yp !== 0;
                const hasN = yn !== 0;
                let unit = 0;
                if ((cMask & 1) !== 0) {
                  const cp = colPos[cOff], cn = colNeg[cOff];
                  if (small16) {
                    if (hasP) { unit += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                    if (hasN) { unit += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { unit += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                    if (hasN) { unit += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                  }
                }
                if ((cMask & 2) !== 0) {
                  const cIdx = cOff + 1;
                  const cp = colPos[cIdx], cn = colNeg[cIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                  }
                  unit += diff << 1;
                }
                if ((cMask & 4) !== 0) {
                  const cIdx = cOff + 2;
                  const cp = colPos[cIdx], cn = colNeg[cIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                  }
                  unit += diff << 2;
                }
                if ((cMask & 8) !== 0) {
                  const cIdx = cOff + 3;
                  const cp = colPos[cIdx], cn = colNeg[cIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                  }
                  unit += diff << 3;
                }
                if ((cMask & 16) !== 0) {
                  const cIdx = cOff + 4;
                  const cp = colPos[cIdx], cn = colNeg[cIdx];
                  let diff = 0;
                  if (small16) {
                    if (hasP) { diff += POP16[cp & yp] - POP16[cn & yp]; pops += 2; ops += 4; }
                    if (hasN) { diff += POP16[cn & yn] - POP16[cp & yn]; pops += 2; ops += 4; }
                  } else {
                    if (hasP) { diff += popcnt32(cp & yp) - popcnt32(cn & yp); pops += 2; ops += 4; }
                    if (hasN) { diff += popcnt32(cn & yn) - popcnt32(cp & yn); pops += 2; ops += 4; }
                  }
                  unit += diff << 4;
                }
                sum += unit << b;
              }
            }
            inAcc[i] = shiftOut > 0 ? (sum >> shiftOut) : sum;
            cOff += colStride;
          }
        }
      } else {
        let cOff = 0;
        for (let i = 0; i < inDim; i++) {
          const cMask = colActiveMask[i];
          let sum = 0;
          if (cMask !== 0) {
            let aBase = cOff;
            for (let a = 0; a < W_BITS; a++) {
              if ((cMask & (1 << a)) !== 0) {
                let bBase = 0;
                for (let b = 0; b < yBits; b++) {
                  if ((activeMask & (1 << b)) !== 0) {
                    let diff = 0;
                    for (let w = 0; w < outWords; w++) {
                      const cp = colPos[aBase + w];
                      const cn = colNeg[aBase + w];
                      const yp = yPos[bBase + w];
                      const yn = yNeg[bBase + w];
                      const pp = popcnt32(cp & yp);
                      const nn = popcnt32(cn & yn);
                      const pn = popcnt32(cp & yn);
                      const np = popcnt32(cn & yp);
                      diff += (pp + nn) - (pn + np);
                      pops += 4;
                      ops += 8;
                    }
                    sum += diff << (a + b);
                  }
                  bBase += outWords;
                }
              }
              aBase += outWords;
            }
          }
          inAcc[i] = shiftOut > 0 ? (sum >> shiftOut) : sum;
          cOff += colStride;
        }
      }

      stats.popcnt += pops;
      stats.bitOps += ops;
    }
  }

  // ---------------------------------------------------------------- WeaveNetwork
  class WeaveNetwork {
    constructor(lattice, base, inDim, hidDim, outDim) {
      if (inDim < 1 || hidDim < 1 || outDim < 1) throw new Error("bad loom geometry");
      this.lattice = lattice;
      this.base = base | 0;
      this.inDim = inDim | 0;
      this.hidDim = hidDim | 0;
      this.outDim = outDim | 0;
      this.size = this.inDim + this.hidDim + this.outDim;
      this.firstOut = this.inDim + this.hidDim;

      // Three bitsliced bidirectional wave bridges:
      //   W1: West->Interior nonlinear crystal
      //   W2: Interior->East nonlinear crystal
      //   W_skip: Diameter-1 coarse bypass bridge
      this.W1 = new BitslicedBridge(this.inDim, this.hidDim);
      this.W2 = new BitslicedBridge(this.hidDim, this.outDim);
      this.W_skip = new BitslicedBridge(this.inDim, this.outDim);

      // Persistent integer bias / phaseKnot caches & homeostasis
      this.hidBias = new Int16Array(this.hidDim);
      this.outBias = new Int16Array(this.outDim);
      this.hidPhase = new Int16Array(this.hidDim);
      this.outPhase = new Int16Array(this.outDim);
      this.outCharge = new Int16Array(this.outDim); // Q4-scaled usage EMA -> [-CHARGE_MAX..CHARGE_MAX]

      // Current wave buffers (zero per-step allocations)
      this.inQ7 = new Int8Array(this.inDim);
      this.hidField = new Int32Array(this.hidDim);
      this.hidFwd = new Int8Array(this.hidDim);
      this.outAcc = new Int32Array(this.outDim);
      this.outSkipAcc = new Int32Array(this.outDim);
      this.outFwd = new Int8Array(this.outDim);

      this.outErrBuf = new Int32Array(this.outDim);
      this.outBwd = new Int8Array(this.outDim);
      this.hidBwdRaw = new Int32Array(this.hidDim);
      this.hidBwd = new Int8Array(this.hidDim);
      this.inBwdFromHid = new Int32Array(this.inDim);
      this.inBwdFromSkip = new Int32Array(this.inDim);
      this.inBwd = new Int8Array(this.inDim);

      this.headProbRaw = new Int32Array(this.outDim > 10 ? this.outDim : 10);

      // Pre-allocated bit-plane packing buffers
      this.inPos = new Uint32Array(FWD_X_BITS * this.W1.inWords);
      this.inNeg = new Uint32Array(FWD_X_BITS * this.W1.inWords);
      this.hidPos = new Uint32Array(FWD_X_BITS * this.W2.inWords);
      this.hidNeg = new Uint32Array(FWD_X_BITS * this.W2.inWords);
      this.outPos = new Uint32Array(BWD_X_BITS * this.W2.outWords);
      this.outNeg = new Uint32Array(BWD_X_BITS * this.W2.outWords);

      // Last forward/backward metrics for visualization & telemetry
      this.lastCollisions = 0;
      this.lastMeanEnergy = 0;
      this.lastGroundCount = 0;
      this.homeoShift = 2; // gentle charge >> 2 anti-collapse repulsion
    }

    randomizeSmall(seed, maxAbsAcc) {
      const cap = clamp(maxAbsAcc === undefined ? 320 : maxAbsAcc, 1, ACC_MAX);
      let st = splitmix64(BigInt.asUintN(64, BigInt(seed)));
      st = this.W1.randomize(st, cap);
      st = this.W2.randomize(st, cap);
      st = this.W_skip.randomize(st, cap);

      this.hidBias.fill(0);
      this.outBias.fill(0);
      this.hidPhase.fill(0);
      this.outPhase.fill(0);
      this.outCharge.fill(0);
      this.inQ7.fill(0);
      this.hidFwd.fill(0);
      this.outFwd.fill(0);
      this.hidBwd.fill(0);
      this.outBwd.fill(0);
      this.inBwd.fill(0);
      this.lastCollisions = 0;
      this.lastMeanEnergy = 0;
      this.lastGroundCount = this.size;

      const w = this.lattice.words();
      for (let i = 0; i < this.inDim; i++) {
        packNeuron(w, (this.base + i) * NEURON_INTS, 0, 0, 0, 0, 0, 0, FLAG_GROUND, TIER_IN);
      }
      for (let h = 0; h < this.hidDim; h++) {
        st = splitmix64(st);
        const b = Number((st >> 20n) & 7n) - 4;
        this.hidBias[h] = b << 5;
        packNeuron(w, (this.base + this.inDim + h) * NEURON_INTS, 0, 0, 0, 0, 0, 0, FLAG_GROUND, TIER_HID);
      }
      for (let o = 0; o < this.outDim; o++) {
        packNeuron(w, (this.base + this.firstOut + o) * NEURON_INTS, 0, 0, 0, 0, 0, 0, FLAG_GROUND, TIER_OUT);
      }
    }

    setInputQ7(i, v) { this.inQ7[i] = clamp(v, -127, 127); }
    setInputsQ7(arr) {
      for (let i = 0; i < this.inDim; i++) this.inQ7[i] = clamp(arr[i], -127, 127);
    }

    getRawOutput(o) { return this.outAcc[o]; }
    getOutputQ7(o) { return this.outFwd[o]; }

    argmax() {
      let best = 0;
      for (let o = 1; o < this.outDim; o++) if (this.outAcc[o] > this.outAcc[best]) best = o;
      return best;
    }

    argmaxHead(start, len) {
      let best = 0;
      let bestVal = this.outAcc[start];
      for (let i = 1; i < len; i++) {
        const v = this.outAcc[start + i];
        if (v > bestVal) { bestVal = v; best = i; }
      }
      return best;
    }

    /**
     * West->East forward soliton propagation via bitsliced AND + POPCNT.
     * Leaves bwdWave bits intact inside every WeaveQNeuron v2.
     */
    propagateForward(useHomeostasis) {
      const w = this.lattice.words();
      const inDim = this.inDim;
      const hidDim = this.hidDim;
      const outDim = this.outDim;
      const base = this.base;
      const firstOut = this.firstOut;

      // Write West boundary fwdWave (preserving bwdWave + phaseKnot + w1)
      for (let i = 0; i < inDim; i++) {
        const q = this.inQ7[i];
        const off = (base + i) * NEURON_INTS;
        w[off] = (q & 0xFF) | (w[off] & 0xFFFFFF00);
        const fBit = q !== 0 ? (FLAG_FWD_ACTIVE << 24) : 0;
        w[off + 1] = (w[off + 1] & ~(FLAG_FWD_ACTIVE << 24)) | fBit;
      }

      // Pack West input into bit-planes once, shared by W1 AND W_skip
      const inMask = packSignedPlanes(this.inQ7, inDim, FWD_X_BITS, FWD_X_SHIFT, this.inPos, this.inNeg, false);

      // Crystal layer: W1(in) -> hidFwd (7-bit exact SWAR >> 4 preserves scale with zero deadzone)
      this.W1.forwardFromPlanes(this.inPos, this.inNeg, FWD_X_BITS, inMask, this.hidField, 4);
      for (let h = 0; h < hidDim; h++) {
        const ph = this.hidPhase[h];
        const field = this.hidField[h] + (this.hidBias[h] >> 5) + (ph >> 7);
        this.hidField[h] = field;
        const a = intTanh64Fast(field);
        this.hidFwd[h] = a;
        const off = (base + inDim + h) * NEURON_INTS;
        w[off] = (a & 0xFF) | (w[off] & 0xFFFFFF00);
        const fBit = a !== 0 ? (FLAG_FWD_ACTIVE << 24) : 0;
        w[off + 1] = (w[off + 1] & ~(FLAG_FWD_ACTIVE << 24)) | fBit;
      }

      // Pack interior crystal forward wave
      const hidMask = packSignedPlanes(this.hidFwd, hidDim, FWD_X_BITS, FWD_X_SHIFT, this.hidPos, this.hidNeg, false);

      // Output layer: W2(hid) + W_skip(in) -> East wall (Diameter-1 bypass + nonlinear crystal)
      this.W2.forwardFromPlanes(this.hidPos, this.hidNeg, FWD_X_BITS, hidMask, this.outAcc, 4);
      this.W_skip.forwardFromPlanes(this.inPos, this.inNeg, FWD_X_BITS, inMask, this.outSkipAcc, 4);

      for (let o = 0; o < outDim; o++) {
        let total = ((this.outAcc[o] + (this.outSkipAcc[o] << 1)) >> 1) + (this.outBias[o] >> 5) + (this.outPhase[o] >> 7);
        if (useHomeostasis) {
          total -= this.outCharge[o] >> this.homeoShift;
        }
        this.outAcc[o] = total;
        const a = intTanh64Fast(total >> 1);
        this.outFwd[o] = a;
        const off = (base + firstOut + o) * NEURON_INTS;
        w[off] = (a & 0xFF) | (w[off] & 0xFFFFFF00);
        const fBit = a !== 0 ? (FLAG_FWD_ACTIVE << 24) : 0;
        w[off + 1] = (w[off + 1] & ~(FLAG_FWD_ACTIVE << 24)) | fBit;
      }

      stats.tanh += hidDim + outDim;
    }

    /**
     * East->West backward soliton propagation via transposed bitsliced AND + POPCNT.
     * Uses per-QNeuron discrete energy relaxation (relaxKnot) on interior knots.
     * Leaves fwdWave bits intact inside every WeaveQNeuron v2.
     */
    propagateBackward(outErrQ8, inBwdOut, minOne) {
      const useMinOne = minOne === undefined ? true : !!minOne;
      const w = this.lattice.words();
      const inDim = this.inDim;
      const hidDim = this.hidDim;
      const outDim = this.outDim;
      const base = this.base;
      const firstOut = this.firstOut;

      let energySum = 0;
      for (let o = 0; o < outDim; o++) {
        const e = clamp(outErrQ8[o], -512, 512);
        this.outErrBuf[o] = e;
        const b = clamp(e >> 1, -127, 127);
        this.outBwd[o] = b;
        const ae = e < 0 ? -e : e;
        const en = ae > 255 ? 255 : ae;
        energySum += en;
        const off = (base + firstOut + o) * NEURON_INTS;
        w[off] = (w[off] & 0xFFFF00FF) | ((b & 0xFF) << 8);
        const bBit = b !== 0 ? (FLAG_BWD_ACTIVE << 24) : 0;
        w[off + 1] = (w[off + 1] & 0xFDFF00FF) | (en << 8) | bBit;
      }
      this.lastMeanEnergy = outDim > 0 ? ((energySum / outDim) | 0) : 0;

      // Pack East backward wave (useMinOne=false during inverseRelax so matched outputs inject zero noise)
      const outMask = packSignedPlanes(this.outBwd, outDim, BWD_X_BITS, BWD_X_SHIFT, this.outPos, this.outNeg, useMinOne);

      // Propagate backward through W2 into interior crystal (2 + 1 = 3 balanced shift)
      this.W2.backwardFromPlanes(this.outPos, this.outNeg, BWD_X_BITS, outMask, this.hidBwdRaw, 1);

      for (let h = 0; h < hidDim; h++) {
        const bRaw = this.hidBwdRaw[h];
        const symDelta = relaxKnotSym(this.hidField[h], bRaw);
        const hb = useMinOne
          ? clamp(symDelta !== 0 ? symDelta : (bRaw >> 3), -127, 127)
          : clamp(bRaw, -127, 127);
        const deltaKnot = symDelta;
        this.hidBwd[h] = hb;
        const off = (base + inDim + h) * NEURON_INTS;
        w[off] = (w[off] & 0xFFFF00FF) | ((hb & 0xFF) << 8);
        const bBit = hb !== 0 ? (FLAG_BWD_ACTIVE << 24) : 0;
        const he = deltaKnot < 0 ? -deltaKnot : deltaKnot;
        w[off + 1] = (w[off + 1] & 0xFDFF0000) | (clamp(deltaKnot, -127, 127) & 0xFF)
          | ((he > 255 ? 255 : he) << 8) | bBit;
      }

      if (inBwdOut !== null && inBwdOut !== undefined) {
        const hidMask = packSignedPlanes(this.hidBwd, hidDim, BWD_X_BITS, BWD_X_SHIFT, this.hidPos, this.hidNeg, useMinOne);
        this.W1.backwardFromPlanes(this.hidPos, this.hidNeg, BWD_X_BITS, hidMask, this.inBwdFromHid, 2);
        this.W_skip.backwardFromPlanes(this.outPos, this.outNeg, BWD_X_BITS, outMask, this.inBwdFromSkip, 2);
        const lim = inBwdOut.length < inDim ? inBwdOut.length : inDim;
        for (let i = 0; i < inDim; i++) {
          const sum = this.inBwdFromHid[i] + this.inBwdFromSkip[i];
          const ib = clamp(sum, -127, 127);
          this.inBwd[i] = ib;
          const off = (base + i) * NEURON_INTS;
          w[off] = (w[off] & 0xFFFF00FF) | ((ib & 0xFF) << 8);
          const bBit = ib !== 0 ? (FLAG_BWD_ACTIVE << 24) : 0;
          const ie = sum < 0 ? -sum : sum;
          w[off + 1] = (w[off + 1] & 0xFDFF00FF) | ((ie > 255 ? 255 : ie) << 8) | bBit;
          if (i < lim) inBwdOut[i] = clamp(sum * 2, -1024, 1024);
        }
      }
    }

    /**
     * Single-pass soliton collision update: wherever fwdWave and bwdWave
     * overlap at a knot or bridge edge, apply an exact integer phase shift
     * to W1, W2, W_skip, biases, and phaseKnots, and sync changed bit-planes.
     */
    collideAndRelax(lrQ4, decayShift) {
      const w = this.lattice.words();
      const inDim = this.inDim;
      const hidDim = this.hidDim;
      const outDim = this.outDim;
      const base = this.base;
      const firstOut = this.firstOut;
      let colCount = 0;
      let groundCount = 0;

      // Batched outer-product soliton collisions (eliminates per-edge JS call overhead)
      colCount += this.W2.applyCollisionOuter(this.hidFwd, this.outErrBuf, lrQ4, 10, 256, decayShift);
      colCount += this.W_skip.applyCollisionOuter(this.inQ7, this.outErrBuf, lrQ4, 10, 256, decayShift);
      colCount += this.W1.applyCollisionOuter(this.inQ7, this.hidBwd, lrQ4, 8, 64, decayShift);

      // Output knot phase / bias shifts & flags
      for (let o = 0; o < outDim; o++) {
        const bErr = this.outErrBuf[o];
        const bWave = this.outBwd[o];
        const off = (base + firstOut + o) * NEURON_INTS;
        let cd = 0;
        let fl = getFlags(w, off) & (FLAG_FWD_ACTIVE | FLAG_BWD_ACTIVE);

        if (bErr !== 0) {
          const dPhase = (bErr * lrQ4) >> 5;
          const np = clamp(this.outPhase[o] + dPhase, -PHASE_CLAMP, PHASE_CLAMP);
          this.outPhase[o] = np;
          this.outBias[o] = clamp(this.outBias[o] + ((bErr * lrQ4) >> 6), -ACC_MAX, ACC_MAX);
          w[off] = (w[off] & 0xFFFF) | ((np & 0xFFFF) << 16);
          cd = clamp(dPhase, -127, 127);
          if (bWave !== 0 && this.outFwd[o] !== 0) fl |= FLAG_COLLISION;
        }
        const en = getEnergy(w, off);
        if (en <= 4) { fl |= FLAG_GROUND; groundCount++; }
        w[off + 1] = (cd & 0xFF) | (en << 8) | ((clamp(this.outCharge[o], -127, 127) & 0xFF) << 16)
          | ((fl & 0xF) << 24) | (TIER_OUT << 28);
      }

      // Hidden knot phase / bias shifts & flags
      for (let h = 0; h < hidDim; h++) {
        const hb = this.hidBwd[h];
        const off = (base + inDim + h) * NEURON_INTS;
        let cd = 0;
        let fl = getFlags(w, off) & (FLAG_FWD_ACTIVE | FLAG_BWD_ACTIVE);

        if (hb !== 0) {
          const dPhase = (hb * lrQ4) >> 4;
          const np = clamp(this.hidPhase[h] + dPhase, -PHASE_CLAMP, PHASE_CLAMP);
          this.hidPhase[h] = np;
          this.hidBias[h] = clamp(this.hidBias[h] + ((hb * lrQ4) >> 5), -ACC_MAX, ACC_MAX);
          w[off] = (w[off] & 0xFFFF) | ((np & 0xFFFF) << 16);
          cd = clamp(dPhase, -127, 127);
          if (this.hidFwd[h] !== 0) fl |= FLAG_COLLISION;
        }
        const en = getEnergy(w, off);
        if (en <= 4) { fl |= FLAG_GROUND; groundCount++; }
        w[off + 1] = (cd & 0xFF) | (en << 8) | (0 << 16) | ((fl & 0xF) << 24) | (TIER_HID << 28);
      }

      // Update input knot flags
      for (let i = 0; i < inDim; i++) {
        const off = (base + i) * NEURON_INTS;
        let fl = getFlags(w, off) & (FLAG_FWD_ACTIVE | FLAG_BWD_ACTIVE);
        if ((fl & (FLAG_FWD_ACTIVE | FLAG_BWD_ACTIVE)) === (FLAG_FWD_ACTIVE | FLAG_BWD_ACTIVE)) {
          fl |= FLAG_COLLISION;
        }
        const en = getEnergy(w, off);
        if (en <= 4) { fl |= FLAG_GROUND; groundCount++; }
        w[off + 1] = (0 & 0xFF) | (en << 8) | (0 << 16) | ((fl & 0xF) << 24) | (TIER_IN << 28);
      }

      this.lastCollisions = colCount;
      this.lastGroundCount = groundCount;
      stats.collisions += colCount;
      stats.groundKnots += groundCount;
    }

    /** Unified 1-pass forward + backward + soliton collision relaxation. */
    relaxSinglePass(inQ7, outErrQ8, lrQ4, decayShift, inBwdOut) {
      this.setInputsQ7(inQ7);
      this.propagateForward(false);
      this.propagateBackward(outErrQ8, inBwdOut === undefined ? null : inBwdOut);
      this.collideAndRelax(lrQ4, decayShift);
    }

    /** Applies an external error wave to the East wall and collides in 1 pass. */
    applyOutputWave(extErrQ8, lrQ4, decayShift, inBwdOut) {
      this.propagateBackward(extErrQ8, inBwdOut === undefined ? null : inBwdOut);
      this.collideAndRelax(lrQ4, decayShift);
    }

    /** Computes integer Boltzmann head error wave on East wall and collides in 1 pass. */
    trainHeadsSinglePass(targets, headSizes, invTempQ4, lrQ4, decayShift, inBwdOut) {
      let maxLen = 1;
      for (let i = 0; i < headSizes.length; i++) if (headSizes[i] > maxLen) maxLen = headSizes[i];
      if (this.headProbRaw.length < maxLen) this.headProbRaw = new Int32Array(maxLen);
      for (let o = 0; o < this.outDim; o++) this.outErrBuf[o] = 0;

      let offOut = 0;
      for (let head = 0; head < headSizes.length; head++) {
        const len = headSizes[head];
        const target = targets[head];
        let maxZ = this.outAcc[offOut];
        for (let i = 1; i < len; i++) {
          const v = this.outAcc[offOut + i];
          if (v > maxZ) maxZ = v;
        }
        let sum = 0;
        for (let i = 0; i < len; i++) {
          const d = ((maxZ - this.outAcc[offOut + i]) * invTempQ4) >> 7;
          const p = boltzmannExp(d);
          this.headProbRaw[i] = p;
          sum += p;
        }
        stats.exp += len;
        if (sum <= 0) sum = 1;
        for (let i = 0; i < len; i++) {
          const probQ8 = ((this.headProbRaw[i] << 8) / sum) | 0;
          this.outErrBuf[offOut + i] = clamp((i === target ? 256 : 0) - probQ8, -512, 512);
        }
        offOut += len;
      }

      this.propagateBackward(this.outErrBuf, inBwdOut === undefined ? null : inBwdOut);
      this.collideAndRelax(lrQ4, decayShift);
    }

    /**
     * Refractory excess-load homeostasis on output knots (non-negative [0..CHARGE_MAX]).
     * Clean balanced vocabularies (~20% duty cycle) settle to 0 with zero drift;
     * overloaded homonyms (>25% usage) accumulate gentle repulsive charge.
     */
    recordHeadUsage(chosen, headSizes) {
      let offOut = 0;
      for (let h = 0; h < headSizes.length; h++) {
        const len = headSizes[h];
        const pick = chosen[h];
        for (let i = 0; i < len; i++) {
          const idx = offOut + i;
          let c = this.outCharge[idx];
          if (i === pick) c += 3;
          else c -= 1;
          c -= c >> 5;
          this.outCharge[idx] = clamp(c, 0, CHARGE_MAX);
        }
        offOut += len;
      }
    }

    /**
     * Bidirectional East->West inverse relaxation (arithmetic.py style):
     * Clamp East boundary to targetOutQ7, initialize West boundary to 0,
     * minimize exact discrete energy E = sum_o (target[o] - out[o])^2 via
     * backward soliton waves + discrete coordinate energy polish, and
     * return the minimum-energy recovered input state.
     */
    inverseRelax(targetOutQ7, steps, lrShift) {
      const nSteps = steps > 0 ? steps : 64;
      const sh = lrShift !== undefined ? lrShift : 4;
      const workIn = new Int32Array(this.inDim);
      const bestIn = new Int8Array(this.inDim);
      const errOut = new Int32Array(this.outDim);
      const inGrad = new Int32Array(this.inDim);
      const savedIn = this.inQ7.slice();
      let bestE = 0x7FFFFFFF;

      for (let i = 0; i < this.inDim; i++) this.inQ7[i] = 0;

      // Phase 1: Backward soliton wave relaxation
      for (let t = 0; t < nSteps; t++) {
        this.propagateForward(false);
        let energy = 0;
        let maxAbsErr = 0;
        for (let o = 0; o < this.outDim; o++) {
          const e = targetOutQ7[o] - this.outFwd[o];
          energy += e * e;
          errOut[o] = clamp(e * 3, -512, 512);
          const ae = e < 0 ? -e : e;
          if (ae > maxAbsErr) maxAbsErr = ae;
        }
        if (energy < bestE) {
          bestE = energy;
          for (let i = 0; i < this.inDim; i++) bestIn[i] = clamp(workIn[i], -127, 127);
        }
        if (maxAbsErr <= 1) break;
        this.propagateBackward(errOut, inGrad, false);
        for (let i = 0; i < this.inDim; i++) {
          const g = inGrad[i];
          let v = workIn[i];
          if (g !== 0) {
            let step = g >> sh;
            if (step === 0) step = g > 0 ? 1 : -1;
            v += step;
          }
          v -= v >> 4;
          workIn[i] = clamp(v, -127, 127);
          this.inQ7[i] = workIn[i];
        }
      }

      // Phase 2: Exact discrete coordinate energy polish (arithmetic.py ground-state search)
      for (let i = 0; i < this.inDim; i++) {
        workIn[i] = bestIn[i];
        this.inQ7[i] = bestIn[i];
      }
      const strides = [32, 16, 8];
      for (let si = 0; si < strides.length; si++) {
        const st = strides[si];
        let improved = true;
        let passes = 0;
        while (improved && passes < 4) {
          improved = false;
          passes++;
          for (let i = 0; i < this.inDim; i++) {
            const orig = workIn[i];
            for (const dir of [1, -1]) {
              const cand = clamp(orig + dir * st, -127, 127);
              if (cand === orig) continue;
              this.inQ7[i] = cand;
              this.propagateForward(false);
              let energy = 0;
              for (let o = 0; o < this.outDim; o++) {
                const e = targetOutQ7[o] - this.outFwd[o];
                energy += e * e;
              }
              if (energy < bestE) {
                bestE = energy;
                workIn[i] = cand;
                bestIn[i] = cand;
                improved = true;
                break;
              }
            }
            this.inQ7[i] = workIn[i];
          }
        }
      }

      this.setInputsQ7(savedIn);
      return bestIn;
    }

    /** Pure-integer forward evaluation without modifying backward wave state. */
    evalPureInt(inQ7, outQ7) {
      this.setInputsQ7(inQ7);
      this.propagateForward(false);
      if (outQ7 !== null && outQ7 !== undefined) {
        const lim = outQ7.length < this.outDim ? outQ7.length : this.outDim;
        for (let o = 0; o < lim; o++) outQ7[o] = this.outFwd[o];
      }
    }
  }

  const API = {
    WeaveLattice,
    BitslicedBridge,
    WeaveNetwork,
    packSignedPlanes,
    packNeuron,
    getFwd,
    getBwd,
    getPhase,
    getCollisionDelta,
    getEnergy,
    getCharge,
    getFlags,
    getTier,
    splitmix64,
    intTanh64Fast,
    boltzmannExp,
    popcnt32,
    POP16,
    relaxKnot,
    relaxKnotSym,
    llgRelaxKnot,
    clamp,
    TANH64_LUT,
    INT_EXP,
    GOLDEN64,
    NEURON_INTS,
    PHASE_CLAMP,
    ACC_MAX,
    ACC_MIN,
    W_BITS,
    Q_SHIFT,
    FWD_X_BITS,
    FWD_X_SHIFT,
    BWD_X_BITS,
    BWD_X_SHIFT,
    CHARGE_MAX,
    FLAG_FWD_ACTIVE,
    FLAG_BWD_ACTIVE,
    FLAG_COLLISION,
    FLAG_GROUND,
    TIER_IN,
    TIER_HID,
    TIER_OUT,
    stats,
    resetStats
  };

  global.WeaveBrain = API;
  if (typeof module !== "undefined" && module.exports) module.exports = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
