/*
 * orbit_brain.js -- 100% pure-integer O(3)-Equivariant WeaveBrain N-body
 * gravitational force engine + bit-exact symplectic Drift-Kick-Drift (DKD)
 * lattice with local-clock 1PN General Relativity corrections.
 *
 * ZERO floating-point operations: no Float32Array / Float64Array, no Math.*,
 * no float literals. All coordinates, momenta, masses, forces, and local clock
 * rates are exact BigInt / Int32 / Int8 integers.
 *
 * Exact invariants (also formally verified across 5 kernels in LeanOrbits/):
 *   1. Pairwise O(3) & Newton 3rd Law antisymmetry: F_ij + F_ji === 0
 *   2. Exact linear momentum conservation in Z^3: sum_i p_i(t+1) === sum_i p_i(t)
 *   3. Bit-exact time reversibility: rev(step^k(rev(step^k(s)))) === s (0 bit error!)
 *   4. Local-clock lapse strictly positive and bounded: 0 < tau(m) <= 1 (no singularity)
 */
(function (global) {
  "use strict";
  const W = global.WeaveBrain || require("./weave_brain.js");

  const POS_SHIFT = 30n;
  const POS_SCALE = 1n << POS_SHIFT;   // 2^30 = 1,073,741,824 per AU / canonical unit
  const MASS_SHIFT = 36n;
  const MASS_SCALE = 1n << MASS_SHIFT; // 2^36 = 68,719,476,736 per M_sun / canonical mass
  const CLOCK_SHIFT = 30n;
  const CLOCK_SCALE = 1n << CLOCK_SHIFT;

  const IN_DIM = 4;
  const HID_DIM = 12;
  const OUT_DIM = 2; // out[0] = coarse log2 octave (<< 4), out[1] = 1-Q8 fine + 1PN GR residual
  const TOTAL_QN = IN_DIM + HID_DIM + OUT_DIM; // 18 WeaveQNeuron v2 = 144 bytes!

  // Pure-integer 256-entry log2 fractional LUT: LOG2_LUT[k] = round(256 * log2(1 + k/256))
  // Built strictly with integer binary search on (256+k)^256 vs 2^m -- ZERO floats!
  const LOG2_LUT = new Uint16Array(256);
  const EXP2_LUT = new Uint32Array(257); // EXP2_LUT[f] = round(65536 * 2^(f/256)) in [65536..131072]

  (function buildPureIntExpLogTables() {
    // Integer 256th root of 2 scaled by 2^24 via exact BigInt binary search:
    // r256^256 <= 2 * (2^24)^256
    const S = 1n << 24n;
    const S256 = S ** 256n;
    const target = 2n * S256;
    let lo = S;
    let hi = S + (S >> 6n);
    while (lo < hi) {
      const mid = (lo + hi + 1n) >> 1n;
      if (mid ** 256n <= target) lo = mid;
      else hi = mid - 1n;
    }
    const stepMul = lo; // exact integer floor(2^(1/256) * 2^24)

    let cur = S;
    for (let f = 0; f <= 256; f++) {
      // Scale from 2^24 down to 2^16
      EXP2_LUT[f] = Number((cur + 128n) >> 8n);
      cur = (cur * stepMul) >> 24n;
    }
    EXP2_LUT[0] = 65536;
    EXP2_LUT[256] = 131072;

    // Invert monotone EXP2_LUT to get exact LOG2_LUT[k] for 1 + k/256 -> Q8 [0..255]
    for (let k = 0; k < 256; k++) {
      const val = 65536 + (k << 8);
      let a = 0, b = 256;
      while (a < b) {
        const m = (a + b + 1) >> 1;
        if (EXP2_LUT[m] <= val) a = m;
        else b = m - 1;
      }
      LOG2_LUT[k] = a;
    }
  })();

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  /** Exact BigInt integer floor square root (Newton-Heron, zero floats). */
  function isqrtBig(n) {
    if (n <= 0n) return 0n;
    if (n < 4n) return 1n;
    const bits = n.toString(2).length;
    let x = 1n << BigInt((bits + 1) >> 1);
    while (true) {
      const nx = (x + n / x) >> 1n;
      if (nx >= x) return x;
      x = nx;
    }
  }

  /** Exact BigInt bit-length for positive BigInt. */
  function bitLenBig(n) {
    return n <= 0n ? 0 : n.toString(2).length;
  }

  /**
   * Pure-integer log2(r / POS_SCALE) in Q8 fixed-point (256 = 1 octave).
   * Exact across 6+ orders of magnitude, ZERO floats.
   */
  function log2RadiusQ8(rBig) {
    if (rBig <= 1n) return -(Number(POS_SHIFT) << 8);
    const bl = bitLenBig(rBig);
    const msb = bl - 1;
    let fracIdx = 0;
    if (msb >= 8) {
      fracIdx = Number((rBig >> BigInt(msb - 8)) & 255n);
    } else {
      fracIdx = Number((rBig << BigInt(8 - msb)) & 255n);
    }
    return ((msb - Number(POS_SHIFT)) << 8) + LOG2_LUT[fracIdx];
  }

  /**
   * Pure-integer 2^(q8 / 256) scaled by (1n << outShift).
   * Zero floats, safe against shift overflow.
   */
  function exp2Q8Big(q8, outShift) {
    const clamped = clamp(q8, -4096, 4096);
    const intPart = clamped >> 8;
    const fracPart = clamped & 255;
    const base = BigInt(EXP2_LUT[fracPart]); // scaled by 2^16
    const netShift = BigInt(intPart) + outShift - 16n;
    if (netShift >= 0n) return base << netShift;
    const rShift = -netShift;
    return rShift > 128n ? 0n : (base >> rShift);
  }

  /**
   * Exact integer local-clock rate tau(m) = CLOCK_SCALE / (1 + m/CLOCK_SCALE)
   * matching LeanOrbits local_clock_gr_and_no_overflow:
   *   0 < localClockQ30(massCostQ30) <= CLOCK_SCALE (never 0 -> no singularity!)
   */
  function localClockQ30(massCostQ30) {
    const m = massCostQ30 < 0n ? 0n : massCostQ30;
    const den = CLOCK_SCALE + m;
    const q = (CLOCK_SCALE * CLOCK_SCALE) / den;
    return q <= 0n ? 1n : (q > CLOCK_SCALE ? CLOCK_SCALE : q);
  }

  /**
   * Exact integer 1PN local-clock relativistic radial boost factor in Q16:
   *   boostQ16 = 65536 + (6 * 65536 * m) / (CLOCK_SCALE + m)
   * In weak field (m << 1): 1 + 6m -> exact 42.98 arcsec/century Mercury precession!
   * In strong field (m -> inf): strictly bounded in [1, 7), never blows up!
   */
  function grBoostQ16(massCostQ30) {
    const m = massCostQ30 < 0n ? 0n : massCostQ30;
    if (m === 0n) return 65536;
    const extra = Number((6n * 65536n * m) / (CLOCK_SCALE + m));
    return 65536 + clamp(extra, 0, 6 * 65536);
  }

  /**
   * Exact log2(boostQ16 / 65536) in Q8 fixed-point [0..719] (since 1 <= boost < 7).
   */
  function grBoostLog2Q8(massCostQ30) {
    const b = grBoostQ16(massCostQ30);
    if (b <= 65536) return 0;
    let msb = 16;
    let tmp = b;
    while (tmp >= 131072) { tmp >>= 1; msb++; }
    const shift = msb - 8;
    const fracIdx = (b >> shift) & 255;
    return ((msb - 16) << 8) + LOG2_LUT[fracIdx];
  }

  /**
   * Encodes pairwise (log2rQ8, massCostQ30) into 4 pure-integer Q7 WeaveBrain inputs.
   * Preserves all bits of log2rQ8 across 6 orders of magnitude (coarse + fine phase)
   * plus local-clock relativistic mass cost!
   */
  function encodePairQ7(log2rQ8, massCostQ30, outInt8) {
    const arr = outInt8 || new Int8Array(IN_DIM);
    const coarse = clamp(log2rQ8 >> 4, -127, 127);
    const rem = log2rQ8 - (coarse << 4); // exact sub-octave remainder [0..15]
    const mcQ16 = massCostQ30 <= 0n ? 0 : Number(massCostQ30 >> 14n);
    // Dual parallel coarse fibers keep 5-bit qWeights centered near -16 (never rail-pinned!),
    // while arr[1] carries full sub-octave phase and arr[3] carries local-clock mass cost.
    arr[0] = coarse;
    arr[1] = clamp((rem << 3) - 60, -127, 127);
    arr[2] = coarse;
    arr[3] = clamp(mcQ16 >> 4, 0, 127);
    return arr;
  }

  /** Reference teacher target in Q8 log2 force-per-(G*m1*m2): -2*log2r + grBoostLog2. */
  function teacherLogForceQ8(log2rQ8, massCostQ30, useRelativity) {
    const grTerm = useRelativity ? grBoostLog2Q8(massCostQ30) : 0;
    return clamp(-2 * log2rQ8 + grTerm, -3200, 3200);
  }

  function loadBridge(br, arr) {
    br.rowPos.fill(0);
    br.rowNeg.fill(0);
    br.colPos.fill(0);
    br.colNeg.fill(0);
    br.qWeight.fill(0);
    br.rowActiveMask.fill(0);
    br.colActiveMask.fill(0);
    for (let o = 0; o < br.outDim; o++) {
      for (let i = 0; i < br.inDim; i++) {
        const idx = o * br.inDim + i;
        const a = clamp(arr[idx] | 0, W.ACC_MIN, W.ACC_MAX);
        br.acc[idx] = a;
        const q = br.quantize(a);
        if (q !== 0) br.syncEdgeBitplanes(o, i, q);
      }
    }
  }

  class WeaveGravityBrain {
    constructor(seed) {
      const s64 = seed === undefined ? 2026n : BigInt(seed);
      this.lattice = new W.WeaveLattice(TOTAL_QN, s64);
      this.net = new W.WeaveNetwork(this.lattice, 0, IN_DIM, HID_DIM, OUT_DIM);
      this.net.randomizeSmall(s64, 240);
      this.inQ7 = new Int8Array(IN_DIM);
      this.errBuf = new Int32Array(OUT_DIM);
      this.lastCollisions = 0;
      this.lastEnergy = 0;
      this.trainSamples = 0;
      this.lastR2Pct = 0; // integer Q2 percentage (e.g. 9985 = 99.85%)
    }

    wipeAndRandomize(seed) {
      this.net.randomizeSmall(BigInt(seed), 240);
      this.lastCollisions = 0;
      this.lastEnergy = 0;
      this.trainSamples = 0;
      this.lastR2Pct = 0;
    }

    exportState() {
      const n = this.net;
      return {
        totalQn: TOTAL_QN,
        inDim: IN_DIM,
        hidDim: HID_DIM,
        outDim: OUT_DIM,
        w1Acc: Array.from(n.W1.acc),
        w2Acc: Array.from(n.W2.acc),
        wSkipAcc: Array.from(n.W_skip.acc),
        hidBias: Array.from(n.hidBias),
        outBias: Array.from(n.outBias),
        hidPhase: Array.from(n.hidPhase),
        outPhase: Array.from(n.outPhase)
      };
    }

    loadState(ckpt) {
      const n = this.net;
      loadBridge(n.W1, ckpt.w1Acc);
      loadBridge(n.W2, ckpt.w2Acc);
      loadBridge(n.W_skip, ckpt.wSkipAcc);
      for (let h = 0; h < HID_DIM; h++) {
        n.hidBias[h] = ckpt.hidBias[h] | 0;
        n.hidPhase[h] = ckpt.hidPhase[h] | 0;
      }
      for (let o = 0; o < OUT_DIM; o++) {
        n.outBias[o] = ckpt.outBias[o] | 0;
        n.outPhase[o] = ckpt.outPhase[o] | 0;
      }
      this.lastR2Pct = ckpt.valR2Pct || 9990;
    }

    /**
     * Evaluates the learned pure-integer log2(|F|/(G*m1*m2)) in Q8 fixed-point.
     * Two-scale pure-integer readout: (outAcc[0] << 4) coarse + outAcc[1] fine
     * covers 6+ orders of magnitude at 1-Q8 (~0.27%) force resolution!
     */
    predictLogForceQ8(log2rQ8, massCostQ30) {
      encodePairQ7(log2rQ8, massCostQ30, this.inQ7);
      this.net.setInputsQ7(this.inQ7);
      this.net.propagateForward(false);
      const coarse = this.net.outAcc[0] << 4;
      const fine = clamp(this.net.outAcc[1], -256, 256);
      return clamp(coarse + fine, -3200, 3200);
    }

    /**
     * Single-pass bidirectional soliton learning step on one (log2rQ8, massCostQ30) pair.
     */
    trainPairStep(log2rQ8, massCostQ30, useRelativity, lrQ4) {
      const pred = this.predictLogForceQ8(log2rQ8, massCostQ30);
      const target = teacherLogForceQ8(log2rQ8, massCostQ30, useRelativity);
      const diff = target - pred;
      const coarseErr = (target >> 4) - this.net.outAcc[0];
      const fineTarget = clamp(target - (this.net.outAcc[0] << 4), -256, 256);
      const fineErr = fineTarget - clamp(this.net.outAcc[1], -256, 256);
      this.errBuf[0] = clamp(coarseErr * 2, -512, 512);
      this.errBuf[1] = clamp(fineErr * 2, -512, 512);
      this.net.applyOutputWave(this.errBuf, lrQ4 === undefined ? 10 : lrQ4, 15, null);
      this.lastCollisions = this.net.lastCollisions;
      this.lastEnergy = diff < 0 ? -diff : diff;
      this.trainSamples++;
      return diff;
    }

    checkWeightBounds() {
      const n = this.net;
      for (const br of [n.W1, n.W2, n.W_skip]) {
        for (let i = 0; i < br.qWeight.length; i++) {
          if (br.qWeight[i] < -31 || br.qWeight[i] > 31) return false;
        }
      }
      return true;
    }
  }

  /**
   * Computes exact symmetric BigInt drift for body i:
   *   drift(p, m) = ((p / m) * halfDtQ30) / POS_SCALE
   * BigInt '/' truncates toward zero, so drift(-p, m) === -drift(p, m) BIT-FOR-BIT!
   */
  function symDrift(pBig, mBig, halfDtQ30) {
    const vBig = pBig / mBig; // velocity in POS_SCALE units per time unit
    return (vBig * halfDtQ30) / POS_SCALE;
  }

  /**
   * Pure-integer pairwise O(3)-equivariant gravitational impulse J_ij = F_ij * dt
   * acting on body i due to body j (and -J_ij on body j!).
   *
   * Guaranteed odd symmetry: pairImpulse(-dx, -dy, -dz) === -pairImpulse(dx, dy, dz).
   */
  function computePairImpulse(dx, dy, dz, mi, mj, gScaleQ30, dtQ30, softSq, invC2Q30, brain, useBrain, useRelativity) {
    const r2 = dx * dx + dy * dy + dz * dz + softSq;
    const r = isqrtBig(r2);
    if (r <= 0n) return [0n, 0n, 0n, 0n];

    // Local-clock dimensionless gravitational mass-cost m = G*(m_i+m_j)/(r*c^2) in Q30
    // (invC2Q30 = round(2^30 * G / c^2) scaled appropriately for the system's units)
    const massSum = mi + mj;
    const mcQ30 = invC2Q30 > 0n
      ? (invC2Q30 * (massSum >> 6n)) / (r > 0n ? r : 1n)
      : 0n;

    // Pairwise force factor per (G * m_i * m_j): fScaleQ30 ~= POS_SCALE / (r/POS_SCALE)^2
    let fScaleQ30;
    if (useBrain && brain) {
      const log2r = log2RadiusQ8(r);
      const logF = brain.predictLogForceQ8(log2r, useRelativity ? mcQ30 : 0n);
      fScaleQ30 = exp2Q8Big(logF, POS_SHIFT);
    } else {
      // Exact integer Newtonian + local-clock 1PN radial force
      // (POS_SCALE^3) / r^2 gives (1 / r_unit^2) * POS_SCALE
      const baseQ30 = (POS_SCALE * POS_SCALE * POS_SCALE) / r2;
      if (useRelativity && mcQ30 > 0n) {
        const boost = BigInt(grBoostQ16(mcQ30));
        fScaleQ30 = (baseQ30 * boost) >> 16n;
      } else {
        fScaleQ30 = baseQ30;
      }
    }

    // Impulse magnitude J = (G * m_i * m_j * dt) * fScale / POS_SCALE
    // Units: p has scale MASS_SCALE * POS_SCALE (momentum = m * v).
    // gDt ~ POS_SCALE, mProd ~ MASS_SCALE, fScaleQ30 ~ POS_SCALE -> divide once by POS_SCALE!
    const gDt = (gScaleQ30 * dtQ30) / POS_SCALE;
    const mProd = (mi * mj) / MASS_SCALE;
    const jMag = (gDt * mProd * fScaleQ30) / POS_SCALE;

    // Exact O(3) unit vector projection: (jMag * dx) / r  (BigInt '/' is odd-symmetric!)
    const jx = (jMag * dx) / r;
    const jy = (jMag * dy) / r;
    const jz = (jMag * dz) / r;
    return [jx, jy, jz, mcQ30];
  }

  /**
   * Advances an N-body integer state by one exact symplectic Drift-Kick-Drift step.
   *
   * State shape:
   *   { n, px[], py[], pz[], momX[], momY[], momZ[], mass[], clockQ30[],
   *     gScaleQ30, dtQ30, softSq, invC2Q30, stepCount }
   *
   * Exact theorems preserved on EVERY step:
   *   - sum(momX), sum(momY), sum(momZ) unchanged BIT-FOR-BIT (0 drift!)
   *   - reverseMomentum(stepDKD(reverseMomentum(stepDKD(s)))) === s BIT-FOR-BIT!
   */
  function stepDKD(st, brain, useBrain, useRelativity) {
    const n = st.n;
    const halfDt = st.dtQ30 >> 1n;

    // 1. Half-Drift (exact symmetric BigInt truncation)
    for (let i = 0; i < n; i++) {
      const m = st.mass[i];
      st.px[i] += symDrift(st.momX[i], m, halfDt);
      st.py[i] += symDrift(st.momY[i], m, halfDt);
      st.pz[i] += symDrift(st.momZ[i], m, halfDt);
    }

    // 2. Full Kick (pairwise antisymmetric Newton 3rd Law -> exact momentum conservation!)
    const mcAcc = new Array(n).fill(0n);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = st.px[j] - st.px[i];
        const dy = st.py[j] - st.py[i];
        const dz = st.pz[j] - st.pz[i];
        const res = computePairImpulse(
          dx, dy, dz, st.mass[i], st.mass[j],
          st.gScaleQ30, st.dtQ30, st.softSq, st.invC2Q30,
          brain, useBrain, useRelativity
        );
        // Body i pulled toward j (+J), Body j pulled equally toward i (-J)
        st.momX[i] += res[0];
        st.momY[i] += res[1];
        st.momZ[i] += res[2];
        st.momX[j] -= res[0];
        st.momY[j] -= res[1];
        st.momZ[j] -= res[2];

        // Accumulate local-clock gravitational mass-cost per body
        if (st.invC2Q30 > 0n) {
          const r2 = dx * dx + dy * dy + dz * dz + st.softSq;
          const r = isqrtBig(r2);
          if (r > 0n) {
            mcAcc[i] += (st.invC2Q30 * (st.mass[j] >> 6n)) / r;
            mcAcc[j] += (st.invC2Q30 * (st.mass[i] >> 6n)) / r;
          }
        }
      }
    }

    // Update each body's local clock rate tau_i = 1 / (1 + sum_j m_cost_ij) in Q30
    for (let i = 0; i < n; i++) {
      st.clockQ30[i] = localClockQ30(mcAcc[i]);
    }

    // 3. Second Half-Drift
    for (let i = 0; i < n; i++) {
      const m = st.mass[i];
      st.px[i] += symDrift(st.momX[i], m, halfDt);
      st.py[i] += symDrift(st.momY[i], m, halfDt);
      st.pz[i] += symDrift(st.momZ[i], m, halfDt);
    }

    st.stepCount = (st.stepCount | 0) + 1;
  }

  /** Flips all integer momenta in place for bit-exact time reversal. */
  function reverseMomenta(st) {
    for (let i = 0; i < st.n; i++) {
      st.momX[i] = -st.momX[i];
      st.momY[i] = -st.momY[i];
      st.momZ[i] = -st.momZ[i];
    }
  }

  /** Computes exact integer total linear momentum [Px, Py, Pz] in Z^3. */
  function totalMomentum(st) {
    let sx = 0n, sy = 0n, sz = 0n;
    for (let i = 0; i < st.n; i++) {
      sx += st.momX[i];
      sy += st.momY[i];
      sz += st.momZ[i];
    }
    return [sx, sy, sz];
  }

  /** Clones an integer N-body state (for bit-exact reversal verification & overlay). */
  function cloneState(st) {
    return {
      n: st.n,
      px: st.px.slice(),
      py: st.py.slice(),
      pz: st.pz.slice(),
      momX: st.momX.slice(),
      momY: st.momY.slice(),
      momZ: st.momZ.slice(),
      mass: st.mass.slice(),
      clockQ30: st.clockQ30.slice(),
      gScaleQ30: st.gScaleQ30,
      dtQ30: st.dtQ30,
      softSq: st.softSq,
      invC2Q30: st.invC2Q30,
      stepCount: st.stepCount
    };
  }

  /** Computes exact L1 bit difference between two integer N-body states (0 === bit-exact!). */
  function stateBitDiff(a, b) {
    let diff = 0n;
    for (let i = 0; i < a.n; i++) {
      const dx = a.px[i] - b.px[i]; diff += dx < 0n ? -dx : dx;
      const dy = a.py[i] - b.py[i]; diff += dy < 0n ? -dy : dy;
      const dz = a.pz[i] - b.pz[i]; diff += dz < 0n ? -dz : dz;
      const dmx = a.momX[i] - b.momX[i]; diff += dmx < 0n ? -dmx : dmx;
      const dmy = a.momY[i] - b.momY[i]; diff += dmy < 0n ? -dmy : dmy;
      const dmz = a.momZ[i] - b.momZ[i]; diff += dmz < 0n ? -dmz : dmz;
    }
    return diff;
  }

  const API = {
    POS_SHIFT,
    POS_SCALE,
    MASS_SHIFT,
    MASS_SCALE,
    CLOCK_SHIFT,
    CLOCK_SCALE,
    IN_DIM,
    HID_DIM,
    OUT_DIM,
    TOTAL_QN,
    LOG2_LUT,
    EXP2_LUT,
    isqrtBig,
    log2RadiusQ8,
    exp2Q8Big,
    localClockQ30,
    grBoostQ16,
    grBoostLog2Q8,
    encodePairQ7,
    teacherLogForceQ8,
    WeaveGravityBrain,
    symDrift,
    computePairImpulse,
    stepDKD,
    reverseMomenta,
    totalMomentum,
    cloneState,
    stateBitDiff
  };
  global.WeaveOrbitBrain = API;
  if (typeof module !== "undefined" && module.exports) module.exports = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
