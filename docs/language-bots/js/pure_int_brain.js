/*
 * pure_int_brain.js -- 100% pure-integer QuantumLattice + FiberBrain.
 *
 * Ported 1:1 from Source/QuantumLattice.java and Source/FiberBrain.java.
 * This file contains ZERO floating-point operations: no Float32Array /
 * Float64Array, no Math.* besides Math.imul, no floating-point literals.
 * Integer division is expressed as (a / b) | 0, which is exactly Java's
 * truncating int division. All 64-bit arithmetic is BigInt modulo 2^64,
 * matching Java long semantics.
 */
(function (global) {
  "use strict";

  // ---------------------------------------------------------------- 64-bit
  const GOLDEN64 = 0x9E3779B97F4A7C15n;

  /** Exact SplitMix64 from QuantumLattice.java (unsigned 64-bit). */
  function splitmix64(x) {
    x = BigInt.asUintN(64, x + GOLDEN64);
    x = BigInt.asUintN(64, (x ^ (x >> 30n)) * 0xBF58476D1CE4E5B9n);
    x = BigInt.asUintN(64, (x ^ (x >> 27n)) * 0x94D049BB133111EBn);
    return BigInt.asUintN(64, x ^ (x >> 31n));
  }

  // ---------------------------------------------------------------- constants
  const PHASE_CLAMP = 16000;
  const FLAG_HALF_STEP = 0x01;
  const FLAG_TUNNELED = 0x02;
  const FLAG_INITIALIZED = 0x04;
  const NEURON_INTS = 2;
  const MIN_WEIGHT = -127;
  const MAX_WEIGHT = 127;

  // INT_EXP[d] ~= 256 * exp(-d / 8), copied verbatim from QuantumLattice.java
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

  // Live integer operation counters (display only, incremented once per call).
  const stats = { tanh: 0, exp: 0, q15: 0 };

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

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  /** Zeroes the display-only integer operation counters. */
  function resetStats() { stats.tanh = 0; stats.exp = 0; stats.q15 = 0; }

  /** Packs the four evolvable neuron genes (QuantumLattice.setNeuronGenes). */
  function setNeuronGenes(words, off, phaseAmp, bias, fw0, fw1) {
    const clampedPhase = clamp(phaseAmp, -PHASE_CLAMP, PHASE_CLAMP);
    const clampedBias = clamp(bias, -8, 7);
    const clampedFw0 = clamp(fw0, -4, 3);
    const clampedFw1 = clamp(fw1, -4, 3);
    words[off] = clampedPhase << 16;
    let w1 = words[off + 1] & 0xF0000000;
    w1 |= 512;
    w1 |= FLAG_INITIALIZED << 15;
    w1 |= (clampedBias & 0xF) << 18;
    w1 |= (clampedFw0 & 0x7) << 22;
    w1 |= (clampedFw1 & 0x7) << 25;
    words[off + 1] = w1;
  }

  // ---------------------------------------------------------------- QuantumLattice
  class QuantumLattice {
    constructor(neuronCount, seed) {
      this.neuronCount = neuronCount | 0;
      this.seed = BigInt.asUintN(64, BigInt(seed));
      this.neuronWords = new Int32Array(this.neuronCount * NEURON_INTS);
    }
    words() { return this.neuronWords; }
    getSeed() { return this.seed; }
    getNeuronCount() { return this.neuronCount; }
    getCramTemp() { return 64; }
    resetSliceState(base, size) {
      const w = this.neuronWords;
      for (let j = 0; j < size; j++) {
        const off = (base + j) * NEURON_INTS;
        w[off] &= 0xFFFF0000;
        w[off + 1] = (w[off + 1] & 0xFFFC0000) | 512 | (FLAG_INITIALIZED << 15);
      }
    }
  }

  // ---------------------------------------------------------------- FiberBrain
  class FiberBrain {
    constructor(lattice, base, size, inputCount, outputCount, fibers) {
      if (inputCount < 1 || outputCount < 1 || fibers < 2) throw new Error("bad brain geometry");
      if (size < inputCount + outputCount) throw new Error("size must be >= inputCount + outputCount");
      this.lattice = lattice;
      this.base = base;
      this.size = size;
      this.inputCount = inputCount;
      this.outputCount = outputCount;
      this.fibers = fibers;

      this.source = new Int32Array(size * fibers);
      this.weight = new Int8Array(size * fibers);
      this.weightAcc = new Int32Array(size * fibers);
      this.inQ7 = new Int8Array(inputCount);
      this.anchorX = new Int32Array(size);
      this.anchorY = new Int32Array(size);
      this.hiddenBiasCache = new Int32Array(size);
      this.curAmpX = new Int32Array(size);
      this.curAmpY = new Int32Array(size);
      this.outAcc = new Int32Array(outputCount);
      this.hidErr = new Int32Array(size);
      this.outErrBuf = new Int32Array(outputCount);
      this.headProbRaw = new Int32Array(outputCount > 10 ? outputCount : 10);
      this.mixSteps = 3;

      const seed = lattice.getSeed();
      this.rngState = splitmix64(BigInt.asUintN(64, seed ^ BigInt.asUintN(64, BigInt(base + 1) * GOLDEN64)));

      const firstOutput = size - outputCount;
      const hiddenCount = firstOutput - inputCount;
      const wSpan = MAX_WEIGHT - MIN_WEIGHT + 1;

      for (let j = 0; j < size; j++) {
        const limit = j >= firstOutput ? firstOutput : j;
        for (let k = 0; k < fibers; k++) {
          const hSource = splitmix64(BigInt.asUintN(64, seed
            ^ BigInt.asUintN(64, BigInt(j) * GOLDEN64) ^ (BigInt(k + 1) << 56n)));
          const hWeight = splitmix64(BigInt.asUintN(64, seed
            ^ BigInt.asUintN(64, BigInt(base + j) * GOLDEN64) ^ (BigInt(k + 1) << 56n)));
          let src;
          if (j < inputCount) {
            src = j;
          } else if (j < firstOutput) {
            const hIdx = j - inputCount;
            if (k < inputCount) {
              src = (hIdx + k) % inputCount;
            } else if (j > inputCount) {
              const availHidden = j - inputCount;
              const pick = Number((hSource >> 8n) % BigInt(availHidden));
              src = inputCount + ((pick + (k - inputCount)) % availHidden);
            } else {
              src = Number((hSource >> 8n) % BigInt(limit));
            }
          } else {
            const oIdx = j - firstOutput;
            if (k < 2) {
              src = (oIdx * 2 + k) % inputCount;
            } else if (hiddenCount > 0) {
              const span = fibers - 2;
              const stepDiv = hiddenCount / (span > 1 ? span : 1) | 0;
              const step = stepDiv > 1 ? stepDiv : 1;
              const hpo = hiddenCount / (outputCount > 1 ? outputCount : 1) | 0;
              const offset = (oIdx * (hpo > 1 ? hpo : 1)
                + (k - 2) * step + Number((hSource >> 8n) % BigInt(step > 1 ? step : 1))) % hiddenCount;
              src = inputCount + offset;
            } else {
              src = Number((hSource >> 8n) % BigInt(limit));
            }
          }
          this.source[j * fibers + k] = src;
          let wVal = Number((hWeight >> 40n) % BigInt(wSpan));
          if (wVal < 0) wVal += wSpan;
          this.weight[j * fibers + k] = MIN_WEIGHT + wVal;
        }
      }
    }

    setMixSteps(n) { this.mixSteps = n > 1 ? n : 1; }

    /** Q7 input in [-127..127]; replaces Java's float setInputs bridge. */
    setInputQ7(i, v) { this.inQ7[i] = clamp(v, -127, 127); }
    setInputsQ7(arr) { for (let i = 0; i < this.inputCount; i++) this.inQ7[i] = clamp(arr[i], -127, 127); }

    resetState() { this.lattice.resetSliceState(this.base, this.size); }

    /** Randomizes weights with small zero-centered fan-in scaling (FiberBrain.randomizeSmall). */
    randomizeSmall(seed, maxAbsWeight) {
      const w = this.lattice.words();
      let st = splitmix64(BigInt.asUintN(64, BigInt(seed)));
      const cap = clamp(maxAbsWeight, 1, MAX_WEIGHT);
      const span = 2 * cap + 1;
      for (let j = 0; j < this.size; j++) {
        st = splitmix64(st);
        const bias = Number((st >> 20n) & 3n) - 2;
        setNeuronGenes(w, (this.base + j) * NEURON_INTS, 0, bias, 0, 0);
        const row = j * this.fibers;
        for (let f = 0; f < this.fibers; f++) {
          st = splitmix64(st);
          let wv = Number((st >> 32n) % BigInt(span));
          if (wv < 0) wv += span;
          this.weight[row + f] = wv - cap;
        }
      }
      this.syncWeightAcc();
    }

    syncWeightAcc() {
      for (let i = 0; i < this.weight.length; i++) this.weightAcc[i] = this.weight[i] << 8;
    }

    /**
     * Pure-integer forward pass (FiberBrain.think with temp 64 / fast tanh).
     * Inputs must already be Q7 in curAmpX (set via setInputsQ7).
     */
    think(reward) {
      const w = this.lattice.words();
      const firstOut = this.size - this.outputCount;
      const curAmpX = this.curAmpX, curAmpY = this.curAmpY;
      const weight = this.weight, source = this.source, fibers = this.fibers;
      const inputCount = this.inputCount, outputCount = this.outputCount, size = this.size;

      // 1. Input layer: exact clean Q7 sensory encoding
      for (let j = 0; j < inputCount; j++) {
        const off = (this.base + j) * NEURON_INTS;
        const qX = this.inQ7[j];
        const qY = clamp(2 * qX - 127, -127, 127);
        curAmpX[j] = qX;
        curAmpY[j] = qY;
        const w0 = w[off];
        w[off] = (qX & 0xFF) | ((qY & 0xFF) << 8) | (w0 & 0xFFFF0000);
        w[off + 1] = (w[off + 1] & 0xFFFC0000) | 1023 | (FLAG_INITIALIZED << 15);
      }

      // 2. Hidden layer pass 0
      for (let j = inputCount; j < firstOut; j++) {
        const w1 = w[(this.base + j) * NEURON_INTS + 1];
        const bias = (w1 << 10) >> 28;
        const fw0 = (w1 << 7) >> 29;
        const fw1 = (w1 << 4) >> 29;
        const row = j * fibers;
        let dotX = 0, s0Amp = 0, s1Amp = 0;
        for (let k = 0; k < fibers; k++) {
          const srcAmp = curAmpX[source[row + k]];
          dotX += weight[row + k] * srcAmp;
          if (k === 0) s0Amp = srcAmp;
          else if (k === 1) s1Amp = srcAmp;
        }
        const hiddenBias = (bias << 3) + (fw0 << 1);
        this.hiddenBiasCache[j] = hiddenBias;
        const fieldX = (dotX >> 6) + hiddenBias;
        const pairY = (((s0Amp * s1Amp) >> 7) * (fw1 * 2 + 1)) >> 2;
        const fieldY = pairY + (bias << 2);
        this.anchorX[j] = fieldX;
        this.anchorY[j] = fieldY;
        curAmpX[j] = intTanh64Fast(fieldX);
        curAmpY[j] = intTanh64Fast(fieldY);
      }

      // 3. CRAM anchored relaxation passes
      for (let s = 1; s < this.mixSteps; s++) {
        for (let j = inputCount; j < firstOut; j++) {
          const row = j * fibers;
          let dotX = 0;
          for (let k = 0; k < fibers; k++) dotX += weight[row + k] * curAmpX[source[row + k]];
          const fieldX = ((this.anchorX[j] * 3) + (dotX >> 6) + this.hiddenBiasCache[j]) >> 2;
          curAmpX[j] = intTanh64Fast(fieldX);
        }
      }

      // 4. Commit hidden amplitudes + collective CRAM basin readout
      const outAcc = this.outAcc;
      for (let o = 0; o < outputCount; o++) outAcc[o] = 0;
      for (let h = inputCount; h < firstOut; h++) {
        const off = (this.base + h) * NEURON_INTS;
        const w0 = w[off];
        const w1 = w[off + 1];
        const ampX = curAmpX[h], ampY = curAmpY[h];
        const phaseAmp = (w0 >> 16);
        const mag = (ampX < 0 ? -ampX : ampX) + (ampY < 0 ? -ampY : ampY);
        const halfStep = mag <= 12 ? 1 : 0;
        const conf = halfStep !== 0 ? mag * 42 : (512 + ((mag - 12) << 2) > 1023 ? 1023 : 512 + ((mag - 12) << 2));
        w[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (phaseAmp << 16);
        w[off + 1] = (w1 & 0xFFFC0000) | (conf & 0x3FF) | ((FLAG_INITIALIZED | halfStep) << 15);
        const oA = (h - inputCount) % outputCount;
        outAcc[oA] += (phaseAmp * ampX) >> 13;
        if (outputCount > 1) {
          const fw1 = (w1 << 4) >> 29;
          const oB = (oA + 1) % outputCount;
          outAcc[oB] += (((fw1 * 2 + 1) * ampY) >> 3);
        }
      }

      // 5. Output layer
      for (let o = 0; o < outputCount; o++) {
        const j = firstOut + o;
        const off = (this.base + j) * NEURON_INTS;
        const w0 = w[off];
        const w1 = w[off + 1];
        const phaseAmp = w0 >> 16;
        const bias = (w1 << 10) >> 28;
        const row = j * fibers;
        let dotX = 0;
        for (let k = 0; k < fibers; k++) dotX += weight[row + k] * curAmpX[source[row + k]];
        const outBias = (phaseAmp >> 7) + (bias << 2);
        const totalField = (dotX >> 6) + outAcc[o] + outBias;
        outAcc[o] = totalField;
        const outAmpX = intTanh64Fast(totalField >> 1);
        const mag = outAmpX < 0 ? -outAmpX : outAmpX;
        const halfStep = mag <= 12 ? 1 : 0;
        const conf = halfStep !== 0 ? mag * 42 : (512 + ((mag - 12) << 2) > 1023 ? 1023 : 512 + ((mag - 12) << 2));
        w[off] = (outAmpX & 0xFF) | (phaseAmp << 16);
        w[off + 1] = (w1 & 0xFFFC0000) | (conf & 0x3FF) | ((FLAG_INITIALIZED | halfStep) << 15);
      }

      stats.tanh += (firstOut - inputCount) + outputCount;

      // 6. Optional online Hebbian plasticity on the winning output basin
      if (reward !== 0) {
        const winner = this.argmax();
        const outJ = firstOut + winner;
        const row = outJ * fibers;
        for (let k = 0; k < fibers; k++) {
          const srcAmp = curAmpX[source[row + k]];
          if (srcAmp !== 0) {
            let delta = (reward * srcAmp) >> 5;
            if (delta === 0) delta = (reward * srcAmp > 0) ? 1 : -1;
            this.weight[row + k] = clamp(this.weight[row + k] + delta, MIN_WEIGHT, MAX_WEIGHT);
          }
        }
        for (let h = inputCount; h < firstOut; h++) {
          if ((h - inputCount) % outputCount !== winner) continue;
          const off = (this.base + h) * NEURON_INTS;
          const w0 = w[off];
          const ampX = curAmpX[h];
          const phaseAmp = w0 >> 16;
          if (ampX !== 0) {
            const newPhase = clamp(phaseAmp + ((reward * ampX) >> 2), -PHASE_CLAMP, PHASE_CLAMP);
            w[off] = (w0 & 0xFFFF) | (newPhase << 16);
          }
        }
      }
    }

    argmax() {
      let best = 0;
      for (let o = 1; o < this.outputCount; o++) if (this.outAcc[o] > this.outAcc[best]) best = o;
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

    getRawOutput(o) { return this.outAcc[o]; }

    trainHeads(targets, headSizes, invTempQ4, lrQ4, decayShift, inErrOut) {
      this.applyHeadCredit(targets, headSizes, 16, invTempQ4, lrQ4, decayShift,
        inErrOut === undefined ? null : inErrOut);
    }

    applyOutputCredit(extErrQ8, lrQ4, decayShift, inErrOut) {
      for (let o = 0; o < this.outputCount; o++) this.outErrBuf[o] = clamp(extErrQ8[o], -512, 512);
      this.backpropOutErr(lrQ4, decayShift, inErrOut);
    }

    applyHeadCredit(chosen, headSizes, rewardQ4, invTempQ4, lrQ4, decayShift, inErrOut) {
      let maxLen = 1;
      for (let i = 0; i < headSizes.length; i++) if (headSizes[i] > maxLen) maxLen = headSizes[i];
      this.ensureBuffers(maxLen);
      for (let o = 0; o < this.outputCount; o++) this.outErrBuf[o] = 0;
      let offOut = 0;
      for (let head = 0; head < headSizes.length; head++) {
        const len = headSizes[head];
        const target = chosen[head];
        let maxZ = this.outAcc[offOut];
        for (let i = 1; i < len; i++) { const v = this.outAcc[offOut + i]; if (v > maxZ) maxZ = v; }
        let sum = 0;
        for (let i = 0; i < len; i++) {
          const d = ((maxZ - this.outAcc[offOut + i]) * invTempQ4) >> 7;
          const p = boltzmannExp(d);
          this.headProbRaw[i] = p;
          sum += p;
        }
        stats.exp += len;
        for (let i = 0; i < len; i++) {
          const probQ8 = (this.headProbRaw[i] << 8) / sum | 0;
          const rawErr = (i === target ? 256 : 0) - probQ8;
          this.outErrBuf[offOut + i] = clamp((rawErr * rewardQ4) >> 4, -512, 512);
        }
        offOut += len;
      }
      this.backpropOutErr(lrQ4, decayShift, inErrOut);
    }

    ensureBuffers(maxHeadLen) {
      if (this.headProbRaw.length < maxHeadLen) this.headProbRaw = new Int32Array(maxHeadLen);
      if (this.hidErr.length < this.size) this.hidErr = new Int32Array(this.size);
    }

    backpropOutErr(lrQ4, decayShift, inErrOut) {
      const w = this.lattice.words();
      const firstOut = this.size - this.outputCount;
      const wMinAcc = MIN_WEIGHT << 8;
      const wMaxAcc = MAX_WEIGHT << 8;
      const weight = this.weight, weightAcc = this.weightAcc, source = this.source;
      const curAmpX = this.curAmpX, hidErr = this.hidErr, fibers = this.fibers;

      for (let h = 0; h < firstOut; h++) hidErr[h] = 0;

      // Output layer credit & fiber weight updates
      for (let o = 0; o < this.outputCount; o++) {
        const errQ8 = this.outErrBuf[o];
        if (errQ8 === 0) continue;
        const outJ = firstOut + o;
        const outWordOff = (this.base + outJ) * NEURON_INTS;
        const w0 = w[outWordOff];
        const phaseAmp = w0 >> 16;
        const newPhase = clamp(phaseAmp + ((errQ8 * lrQ4) >> 5), -PHASE_CLAMP, PHASE_CLAMP);
        w[outWordOff] = (w0 & 0xFFFF) | (newPhase << 16);
        const row = outJ * fibers;
        stats.q15 += fibers;
        for (let k = 0; k < fibers; k++) {
          const idx = row + k;
          const src = source[idx];
          const srcAmp = curAmpX[src];
          const oldW = weight[idx];
          hidErr[src] += (errQ8 * oldW) >> 5;
          const delta = (errQ8 * srcAmp * lrQ4) >> 10;
          let acc = weightAcc[idx] + delta;
          if (decayShift > 0) acc -= acc >> decayShift;
          acc = clamp(acc, wMinAcc, wMaxAcc);
          weightAcc[idx] = acc;
          weight[idx] = acc >> 8;
        }
      }

      // Hidden layer in reverse topological order
      for (let h = firstOut - 1; h >= this.inputCount; h--) {
        const oA = (h - this.inputCount) % this.outputCount;
        const errQ8 = this.outErrBuf[oA];
        if (errQ8 !== 0) {
          const hWordOff = (this.base + h) * NEURON_INTS;
          const hw0 = w[hWordOff];
          const hPhase = hw0 >> 16;
          hidErr[h] += (errQ8 * (hPhase >> 7)) >> 7;
          const newHPhase = clamp(hPhase + ((errQ8 * curAmpX[h] * lrQ4) >> 10), -PHASE_CLAMP, PHASE_CLAMP);
          w[hWordOff] = (hw0 & 0xFFFF) | (newHPhase << 16);
        }
        const absAmp = curAmpX[h] < 0 ? -curAmpX[h] : curAmpX[h];
        const rem = 128 - absAmp;
        const derivQ7 = ((rem * rem) >> 6) > 2 ? (rem * rem) >> 6 : 2;
        const gH = clamp((hidErr[h] * derivQ7) >> 7, -1024, 1024);
        if (gH === 0) continue;
        const row = h * fibers;
        stats.q15 += fibers;
        for (let k = 0; k < fibers; k++) {
          const idx = row + k;
          const src = source[idx];
          const srcAmp = curAmpX[src];
          const oldW = weight[idx];
          if (src >= this.inputCount || inErrOut !== null) hidErr[src] += (gH * oldW) >> 5;
          const delta = (gH * srcAmp * lrQ4) >> 10;
          let acc = weightAcc[idx] + delta;
          if (decayShift > 0) acc -= acc >> decayShift;
          acc = clamp(acc, wMinAcc, wMaxAcc);
          weightAcc[idx] = acc;
          weight[idx] = acc >> 8;
        }
      }

      if (inErrOut !== null) {
        const lim = inErrOut.length < this.inputCount ? inErrOut.length : this.inputCount;
        for (let i = 0; i < lim; i++) inErrOut[i] = clamp(hidErr[i], -1024, 1024);
      }
    }

    /** Zero-float forward evaluation (FiberBrain.evalPureInt). */
    evalPureInt(inQ7, outQ7) {
      const w = this.lattice.words();
      const firstOut = this.size - this.outputCount;
      const curAmpX = this.curAmpX, weight = this.weight, source = this.source, fibers = this.fibers;
      for (let j = 0; j < this.inputCount; j++) curAmpX[j] = clamp(inQ7[j], -127, 127);
      for (let j = this.inputCount; j < firstOut; j++) {
        const w1 = w[(this.base + j) * NEURON_INTS + 1];
        const bias = (w1 << 10) >> 28;
        const fw0 = (w1 << 7) >> 29;
        const row = j * fibers;
        let dotX = 0;
        for (let k = 0; k < fibers; k++) dotX += weight[row + k] * curAmpX[source[row + k]];
        const hiddenBias = (bias << 3) + (fw0 << 1);
        this.hiddenBiasCache[j] = hiddenBias;
        const fieldX = (dotX >> 6) + hiddenBias;
        this.anchorX[j] = fieldX;
        curAmpX[j] = intTanh64Fast(fieldX);
      }
      for (let s = 1; s < this.mixSteps; s++) {
        for (let j = this.inputCount; j < firstOut; j++) {
          const row = j * fibers;
          let dotX = 0;
          for (let k = 0; k < fibers; k++) dotX += weight[row + k] * curAmpX[source[row + k]];
          const fieldX = ((this.anchorX[j] * 3) + (dotX >> 6) + this.hiddenBiasCache[j]) >> 2;
          curAmpX[j] = intTanh64Fast(fieldX);
        }
      }
      for (let o = 0; o < this.outputCount; o++) this.outAcc[o] = 0;
      for (let h = this.inputCount; h < firstOut; h++) {
        const phaseAmp = w[(this.base + h) * NEURON_INTS] >> 16;
        const oA = (h - this.inputCount) % this.outputCount;
        this.outAcc[oA] += (phaseAmp * curAmpX[h]) >> 13;
      }
      for (let o = 0; o < this.outputCount; o++) {
        const j = firstOut + o;
        const off = (this.base + j) * NEURON_INTS;
        const phaseAmp = w[off] >> 16;
        const bias = (w[off + 1] << 10) >> 28;
        const row = j * fibers;
        let dotX = 0;
        for (let k = 0; k < fibers; k++) dotX += weight[row + k] * curAmpX[source[row + k]];
        const totalField = (dotX >> 6) + this.outAcc[o] + (phaseAmp >> 7) + (bias << 2);
        this.outAcc[o] = totalField;
        if (outQ7 !== null && o < outQ7.length) outQ7[o] = intTanh64Fast(totalField >> 1);
      }
      stats.tanh += (firstOut - this.inputCount) + this.outputCount;
    }
  }

  const API = {
    QuantumLattice, FiberBrain, splitmix64, intTanh64Fast, boltzmannExp, clamp,
    setNeuronGenes, TANH64_LUT, INT_EXP, GOLDEN64, PHASE_CLAMP, stats, resetStats,
    MIN_WEIGHT, MAX_WEIGHT, FLAG_INITIALIZED, FLAG_TUNNELED, FLAG_HALF_STEP, NEURON_INTS
  };
  global.PureIntBrain = API;
  if (typeof module !== "undefined" && module.exports) module.exports = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
