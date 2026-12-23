/*
 * world_sim.js -- LanguageSim: iterated language learning over 125 objects.
 *
 * Ported 1:1 from LanguageBots V1 (LanguageBots.pde / FiberLanguageAgent.pde /
 * World.pde). The neural pipeline is 100% integer: object one-hot is Q7 127/0,
 * the Gumbel-softmax channel is passed as integers, and Orange's inputs are
 * Q7 directly (no float[] bridge).
 *
 * Metrics (accuracies, R^2-like TopSim) are evaluation numbers for the HUD,
 * never inputs to either brain.
 */
(function (global) {
  "use strict";
  const P = global.PureIntBrain || require("./pure_int_brain.js");

  // ---------------------------------------------------------------- world
  const TOTAL_OBJECTS = 125, EXAM_COUNT = 20, TRAIN_COUNT = 105;
  const VOCAB = 10, SLOTS = 3, MAX_GENERATIONS = 30, BASELINE_ROUNDS = 30000;
  const WORLD_SEEDS = [2001n, 2098n, 2195n, 2292n, 2389n];

  const COLOR_NAMES = ["Red", "Green", "Yellow", "Purple", "White"];
  const SHAPE_NAMES = ["Ball", "Cube", "Cone", "Ring", "Star"];
  const PATTERN_NAMES = ["Plain", "Dots", "Stripes", "Checks", "Zigzag"];
  const ATTR_NAMES = ["Colour", "Shape", "Pattern"];
  const SYMBOL_TAGS = ["KA", "TO", "MI", "ZU", "RE", "PA", "LO", "VI", "NA", "SO"];

  const OBJECT_COLORS = [0xE43830, 0x3ABA4E, 0xF5C826, 0x985CE8, 0xF0EEE4];
  const PATTERN_ACCENTS = [0xF6F6F0, 0xF6F6F0, 0x181C2A, 0xF6F6F0, 0x181C2A];
  const SYMBOL_COLORS = [0xFF6B6B, 0x4ECDC4, 0xFFD93D, 0xA882FF, 0x6BCB77,
    0xFF9F43, 0x54A0FF, 0xFF79C6, 0xC8E678, 0xEBEBF5];

  const objColor = (id) => (id / 25) | 0;
  const objShape = (id) => ((id / 5) | 0) % 5;
  const objPattern = (id) => id % 5;
  const objectName = (id) => COLOR_NAMES[objColor(id)] + " " + PATTERN_NAMES[objPattern(id)] + " " + SHAPE_NAMES[objShape(id)];
  const symbolCode = (msg) => SYMBOL_TAGS[msg[0]] + "-" + SYMBOL_TAGS[msg[1]] + "-" + SYMBOL_TAGS[msg[2]];

  // ---------------------------------------------------------------- Gumbel LUT (Q6)
  // Precomputed: round(-64 * ln(-ln((i+0.5)/64))). Integer constant, no runtime Math.log.
  const GUMBEL_Q6 = [
    -101, -85, -75, -68, -62, -57, -53, -49, -45, -41, -38, -35, -31, -28, -25, -22,
    -19, -17, -14, -11, -8, -6, -3, 0, 3, 5, 8, 11, 14, 16, 19, 22,
    25, 28, 31, 34, 37, 40, 43, 47, 50, 54, 57, 61, 65, 69, 73, 77,
    82, 87, 92, 98, 104, 110, 117, 125, 133, 143, 154, 168, 184, 206, 239, 310
  ];

  // ---------------------------------------------------------------- exact java.util.Random
  const MASK48 = (1n << 48n) - 1n;
  class JavaRandom {
    constructor(seed) {
      this.seed = (BigInt.asUintN(64, BigInt(seed)) ^ 0x5DEECE66Dn) & MASK48;
    }
    next(bits) {
      this.seed = (this.seed * 0x5DEECE66Dn + 0xBn) & MASK48;
      return Number(this.seed >> BigInt(48 - bits));
    }
    nextInt(bound) {
      if (bound <= 0) throw new Error("bound must be positive");
      if ((bound & -bound) === bound) return Number((BigInt(bound) * BigInt(this.next(31))) >> 31n);
      let bits, val;
      do { bits = this.next(31); val = bits % bound; } while (((bits - val + (bound - 1)) | 0) < 0);
      return val;
    }
  }

  // ---------------------------------------------------------------- brain geometry
  const BLUE_IN = 15, BLUE_HID = 24, BLUE_OUT = 30;
  const BLUE_SIZE = BLUE_IN + BLUE_HID + BLUE_OUT; // 69
  const BLUE_FIBERS = 26;
  const ORANGE_IN = 30, ORANGE_HID = 30, ORANGE_OUT = 15;
  const ORANGE_SIZE = ORANGE_IN + ORANGE_HID + ORANGE_OUT; // 75
  const ORANGE_FIBERS = 32;
  const BLUE_HEADS = [10, 10, 10];
  const ORANGE_HEADS = [5, 5, 5];

  class LanguageSim {
    constructor(seed, iterated) {
      this.seed = BigInt.asUintN(64, BigInt(seed));
      this.iterated = !!iterated;
      this.rng = P.splitmix64(this.seed);
      this.displayRng = P.splitmix64(BigInt.asUintN(64, this.seed ^ 0xD15B0A7n));

      this.isExam = new Uint8Array(TOTAL_OBJECTS);
      this.trainObjs = new Int32Array(TRAIN_COUNT);
      this.examObjs = new Int32Array(EXAM_COUNT);
      this.buildBalancedExamSplit(this.seed);

      this.qlattice = new P.QuantumLattice(BLUE_SIZE + ORANGE_SIZE, this.seed);
      this.blue = new P.FiberBrain(this.qlattice, 0, BLUE_SIZE, BLUE_IN, BLUE_OUT, BLUE_FIBERS);
      this.orange = new P.FiberBrain(this.qlattice, BLUE_SIZE, ORANGE_SIZE, ORANGE_IN, ORANGE_OUT, ORANGE_FIBERS);
      this.blue.setMixSteps(1);
      this.orange.setMixSteps(1);

      // integer scratch (zero per-round allocations)
      this.bIn = new Int8Array(BLUE_IN);
      this.oIn = new Int8Array(ORANGE_IN);
      this.pQ8 = new Int32Array(ORANGE_IN);
      this.oErr = new Int32Array(ORANGE_IN);
      this.bErr = new Int32Array(ORANGE_IN);
      this.msgTmp = new Int32Array(SLOTS);
      this.truthTmp = new Int32Array(3);
      this.pertTmp = new Int32Array(VOCAB);
      this.prTmp = new Int32Array(VOCAB);

      this.generation = 1;
      this.roundInGen = 0;
      this.totalRounds = 0;
      this.roundsThisGen = 3500;
      this.warmupOrange = 0;
      this.calibOrange = 500;
      this.inTransmission = false;
      this.teachStep = 0;
      this.teachStepsTotal = 3000;
      this.parentCorpus = [];
      for (let i = 0; i < TRAIN_COUNT; i++) this.parentCorpus.push(new Int32Array(SLOTS));
      this.bottleneckPerm = new Int32Array(TRAIN_COUNT);
      this.finished = false;

      this.lastTrainAcc = 0; this.lastExamAcc = 0; this.lastPhrasebookAcc = 0; this.lastTopSim = 0;
      this.histTrain = []; this.histExam = []; this.histPhrasebook = []; this.histTopSim = [];

      this.slotAttr = new Int32Array(SLOTS);
      this.slotPurity = new Int32Array(SLOTS);
      this.slotWordSym = [];
      this.slotWordCount = [];
      for (let s = 0; s < SLOTS; s++) { this.slotWordSym.push(new Int32Array(5)); this.slotWordCount.push(new Int32Array(5)); }
      this.doubleDutySym = new Uint8Array(VOCAB);
      this.allMsgs = [];
      for (let i = 0; i < TOTAL_OBJECTS; i++) this.allMsgs.push(new Int32Array(SLOTS));
      this.objCorrect = new Uint8Array(TOTAL_OBJECTS);

      // live stage events read by the 3D scene
      this.stageObjId = 0;
      this.stageMsg = new Int32Array(SLOTS);
      this.stageGuessId = 0;
      this.stageCorrect = false;
      this.stageIsExam = false;
      this.creditSerial = 0;
      this.roundSerial = 0;
      this.turnoverSerial = 0;
      this.bottleneckSize = 0;

      this.resetPair();
      if (this.iterated) {
        this.roundsThisGen = 3500; this.warmupOrange = 0; this.calibOrange = 500;
      } else {
        this.roundsThisGen = BASELINE_ROUNDS; this.warmupOrange = 0; this.calibOrange = 2000;
      }
      this.evaluateNow();
      this.pickStageObject(false);
    }

    // ------------------------------------------------------------ split
    buildBalancedExamSplit(seedVal) {
      const r = new JavaRandom(BigInt.asUintN(64, BigInt(seedVal) ^ 0xCAFEBABEn));
      const cPerm = [0, 1, 2, 3, 4], sPerm = [0, 1, 2, 3, 4], pPerm = [0, 1, 2, 3, 4];
      this.shuffleInt(cPerm, r); this.shuffleInt(sPerm, r); this.shuffleInt(pPerm, r);
      let ec = 0;
      for (let k = 0; k < 4; k++) {
        for (let i = 0; i < 5; i++) {
          const id = cPerm[i] * 25 + sPerm[(i + k) % 5] * 5 + pPerm[(i + 2 * k) % 5];
          this.isExam[id] = 1;
          this.examObjs[ec++] = id;
        }
      }
      let tc = 0;
      for (let id = 0; id < TOTAL_OBJECTS; id++) if (!this.isExam[id]) this.trainObjs[tc++] = id;
    }
    shuffleInt(a, r) {
      for (let i = a.length - 1; i > 0; i--) {
        const j = r.nextInt(i + 1);
        const t = a[i]; a[i] = a[j]; a[j] = t;
      }
    }

    nextRng() { this.rng = P.splitmix64(this.rng); return this.rng; }
    rngBelow(n) { return Number((this.nextRng() >> 33n) % BigInt(n)); }
    displayBelow(n) { this.displayRng = P.splitmix64(this.displayRng); return Number((this.displayRng >> 33n) % BigInt(n)); }

    resetPair() {
      this.blue.randomizeSmall(this.nextRng(), 16);
      this.orange.randomizeSmall(this.nextRng(), 16);
    }

    // ------------------------------------------------------------ encoding
    encodeObjectQ7(id, buf) {
      buf.fill(0);
      buf[objColor(id)] = 127;
      buf[5 + objShape(id)] = 127;
      buf[10 + objPattern(id)] = 127;
    }
    encodeMessageQ7(msg, buf) {
      buf.fill(0);
      buf[msg[0]] = 127;
      buf[10 + msg[1]] = 127;
      buf[20 + msg[2]] = 127;
    }

    // ------------------------------------------------------------ greedy inference
    speakGreedy(objId, outMsg) {
      this.encodeObjectQ7(objId, this.bIn);
      this.blue.setInputsQ7(this.bIn);
      this.blue.think(0);
      for (let s = 0; s < SLOTS; s++) outMsg[s] = this.blue.argmaxHead(s * VOCAB, VOCAB);
    }
    listenGreedy(inMsg) {
      this.encodeMessageQ7(inMsg, this.oIn);
      this.orange.setInputsQ7(this.oIn);
      this.orange.think(0);
      const c = this.orange.argmaxHead(0, 5);
      const sh = this.orange.argmaxHead(5, 5);
      const pt = this.orange.argmaxHead(10, 5);
      return c * 25 + sh * 5 + pt;
    }

    /** UI helper: show a random train or exam object on the stage. */
    pickStageObject(fromExam) {
      if (fromExam) {
        const cur = this.stageSerial || 0;
        this.stageObjId = this.examObjs[cur % EXAM_COUNT];
        this.stageSerial = cur + 1;
        this.stageIsExam = true;
      } else {
        this.stageObjId = this.trainObjs[this.displayBelow(TRAIN_COUNT)];
        this.stageIsExam = false;
      }
      this.speakGreedy(this.stageObjId, this.stageMsg);
      this.stageGuessId = this.listenGreedy(this.stageMsg);
      this.stageCorrect = this.stageGuessId === this.stageObjId;
    }

    // ------------------------------------------------------------ simulation
    stepChunk(steps) {
      for (let s = 0; s < steps && !this.finished; s++) {
        if (this.inTransmission) this.stepTransmission();
        else this.stepCommunicationRound();
      }
    }

    beginGenerationTurnover() {
      for (let i = 0; i < TRAIN_COUNT; i++) this.speakGreedy(this.trainObjs[i], this.parentCorpus[i]);
      for (let i = 0; i < TRAIN_COUNT; i++) this.bottleneckPerm[i] = i;
      for (let i = TRAIN_COUNT - 1; i > 0; i--) {
        const j = this.rngBelow(i + 1);
        const t = this.bottleneckPerm[i]; this.bottleneckPerm[i] = this.bottleneckPerm[j]; this.bottleneckPerm[j] = t;
      }
      this.resetPair();
      this.inTransmission = true;
      this.teachStep = 0;
      this.teachStepsTotal = 3000;
      this.bottleneckSize = TRAIN_COUNT / 2 | 0;
      this.turnoverSerial++;
    }

    stepTransmission() {
      const bottleSize = TRAIN_COUNT / 2 | 0;
      const idx = this.bottleneckPerm[this.rngBelow(bottleSize)];
      this.encodeObjectQ7(this.trainObjs[idx], this.bIn);
      this.blue.setInputsQ7(this.bIn);
      this.blue.think(0);
      this.blue.trainHeads(this.parentCorpus[idx], BLUE_HEADS, 14, 14, 14);
      this.teachStep++;
      if (this.teachStep >= this.teachStepsTotal) {
        this.inTransmission = false;
        this.roundInGen = 0;
        this.roundsThisGen = 2400;
        this.warmupOrange = 900;
        this.calibOrange = 500;
      }
    }

    stepCommunicationRound() {
      const objId = this.trainObjs[this.rngBelow(TRAIN_COUNT)];
      this.encodeObjectQ7(objId, this.bIn);
      this.blue.setInputsQ7(this.bIn);
      this.blue.think(0);

      const inWarmup = this.roundInGen < this.warmupOrange;
      const inCalib = this.roundInGen >= this.roundsThisGen - this.calibOrange;
      const useHard = inWarmup || inCalib;

      const invTStart = this.iterated ? (this.generation === 1 ? 10 : 12) : 14;
      const invTEnd = this.iterated ? 18 : 28;
      const gScale = this.iterated ? (this.generation === 1 ? 16 : 12) : 12;
      const lrBlue = this.iterated ? (this.generation === 1 ? 10 : 6) : 10;
      const lrOrange = this.iterated ? (this.generation === 1 ? 14 : 16) : 14;

      const invT = invTStart + ((this.roundInGen * (invTEnd - invTStart)) / (this.roundsThisGen > 1 ? this.roundsThisGen : 1) | 0);
      const curG = useHard ? 0 : gScale;

      for (let s = 0; s < SLOTS; s++) {
        const off = s * VOCAB;
        let mx = -2147483648;
        let argm = 0;
        for (let i = 0; i < VOCAB; i++) {
          const g = curG > 0 ? ((GUMBEL_Q6[Number((this.nextRng() >> 58n) & 63n)] * curG) >> 6) : 0;
          this.pertTmp[i] = this.blue.getRawOutput(off + i) + g;
          if (this.pertTmp[i] > mx) { mx = this.pertTmp[i]; argm = i; }
        }
        this.msgTmp[s] = argm;
        let sum = 0;
        for (let i = 0; i < VOCAB; i++) {
          const d = ((mx - this.pertTmp[i]) * invT) >> 7;
          this.prTmp[i] = P.boltzmannExp(d);
          sum += this.prTmp[i];
        }
        for (let i = 0; i < VOCAB; i++) {
          this.pQ8[off + i] = (this.prTmp[i] << 8) / (sum > 0 ? sum : 1) | 0;
          // Pure-integer channel: hard one-hot as 127/0, soft as pQ8 >> 1 (0..127).
          this.oIn[off + i] = useHard ? (i === argm ? 127 : 0) : (this.pQ8[off + i] >> 1 > 127 ? 127 : this.pQ8[off + i] >> 1);
        }
      }

      this.orange.setInputsQ7(this.oIn);
      this.orange.think(0);
      this.truthTmp[0] = objColor(objId);
      this.truthTmp[1] = objShape(objId);
      this.truthTmp[2] = objPattern(objId);

      const guess = this.orange.argmaxHead(0, 5) * 25 + this.orange.argmaxHead(5, 5) * 5 + this.orange.argmaxHead(10, 5);

      const updateBlue = !useHard && lrBlue > 0;
      this.orange.trainHeads(this.truthTmp, ORANGE_HEADS, 12, lrOrange, 14, updateBlue ? this.oErr : null);

      if (updateBlue) {
        for (let s = 0; s < SLOTS; s++) {
          const off = s * VOCAB;
          let dot = 0;
          for (let i = 0; i < VOCAB; i++) dot += (this.pQ8[off + i] * this.oErr[off + i]) >> 8;
          for (let i = 0; i < VOCAB; i++) {
            this.bErr[off + i] = P.clamp((this.pQ8[off + i] * (this.oErr[off + i] - dot) * 4) >> 8, -256, 256);
          }
        }
        this.blue.applyOutputCredit(this.bErr, lrBlue, 14, null);
        this.creditSerial++;
      }

      this.roundInGen++;
      this.totalRounds++;
      this.roundSerial++;

      // stage display uses this exact round
      this.stageObjId = objId;
      this.stageIsExam = false;
      for (let s = 0; s < SLOTS; s++) this.stageMsg[s] = this.msgTmp[s];
      this.stageGuessId = guess;
      this.stageCorrect = guess === objId;

      if (!this.iterated && this.roundInGen % 1000 === 0 && this.roundInGen < this.roundsThisGen) {
        this.evaluateNow(); this.recordHistory();
      }

      if (this.roundInGen >= this.roundsThisGen) {
        this.evaluateNow();
        this.recordHistory();
        if (!this.iterated || this.generation >= MAX_GENERATIONS) {
          this.finished = true;
        } else {
          this.generation++;
          this.beginGenerationTurnover();
        }
      }
    }

    recordHistory() {
      this.histTrain.push(this.lastTrainAcc);
      this.histExam.push(this.lastExamAcc);
      this.histPhrasebook.push(this.lastPhrasebookAcc);
      this.histTopSim.push(this.lastTopSim * 100);
    }

    evaluateNow() {
      let trainOk = 0, examOk = 0;
      for (let id = 0; id < TOTAL_OBJECTS; id++) {
        this.speakGreedy(id, this.allMsgs[id]);
        const ok = this.listenGreedy(this.allMsgs[id]) === id;
        this.objCorrect[id] = ok ? 1 : 0;
        if (this.isExam[id]) { if (ok) examOk++; } else if (ok) trainOk++;
      }
      this.lastTrainAcc = 100 * trainOk / TRAIN_COUNT;
      this.lastExamAcc = 100 * examOk / EXAM_COUNT;
      this.lastTopSim = this.computeTopSim();
      this.lastPhrasebookAcc = this.computePhrasebookAndDictionary();
    }

    computeTopSim() {
      let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, n = 0;
      for (let i = 0; i < TOTAL_OBJECTS; i++) {
        for (let j = i + 1; j < TOTAL_OBJECTS; j++) {
          const dm = (objColor(i) !== objColor(j) ? 1 : 0) + (objShape(i) !== objShape(j) ? 1 : 0) + (objPattern(i) !== objPattern(j) ? 1 : 0);
          const ds = (this.allMsgs[i][0] !== this.allMsgs[j][0] ? 1 : 0) + (this.allMsgs[i][1] !== this.allMsgs[j][1] ? 1 : 0) + (this.allMsgs[i][2] !== this.allMsgs[j][2] ? 1 : 0);
          sx += dm; sy += ds; sxx += dm * dm; syy += ds * ds; sxy += dm * ds; n++;
        }
      }
      const cov = sxy / n - (sx / n) * (sy / n);
      const vx = sxx / n - (sx / n) * (sx / n);
      const vy = syy / n - (sy / n) * (sy / n);
      return (vx > 0 && vy > 0) ? cov / Math.sqrt(vx * vy) : 0;
    }

    computePhrasebookAndDictionary() {
      const trainCnt = [], allCnt = [];
      for (let a = 0; a < 3; a++) {
        trainCnt.push([]); allCnt.push([]);
        for (let v = 0; v < 5; v++) {
          trainCnt[a].push([]); allCnt[a].push([]);
          for (let s = 0; s < SLOTS; s++) {
            trainCnt[a][v].push(new Int32Array(VOCAB));
            allCnt[a][v].push(new Int32Array(VOCAB));
          }
        }
      }
      for (let id = 0; id < TOTAL_OBJECTS; id++) {
        const attrs = [objColor(id), objShape(id), objPattern(id)];
        for (let a = 0; a < 3; a++) {
          for (let s = 0; s < SLOTS; s++) {
            allCnt[a][attrs[a]][s][this.allMsgs[id][s]]++;
            if (!this.isExam[id]) trainCnt[a][attrs[a]][s][this.allMsgs[id][s]]++;
          }
        }
      }

      const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
      let bestPerm = perms[0];
      let bestScore = -1;
      for (const perm of perms) {
        let sc = 0;
        for (let a = 0; a < 3; a++) {
          const s = perm[a];
          for (let val = 0; val < 5; val++) {
            let mx = 0;
            for (let v = 0; v < VOCAB; v++) if (trainCnt[a][val][s][v] > mx) mx = trainCnt[a][val][s][v];
            sc += mx;
          }
        }
        if (sc > bestScore) { bestScore = sc; bestPerm = perm; }
      }

      const dict = [];
      for (let a = 0; a < 3; a++) dict.push(new Int32Array(5));
      for (let a = 0; a < 3; a++) {
        const s = bestPerm[a];
        this.slotAttr[s] = a;
        let purityAll = 0;
        for (let val = 0; val < 5; val++) {
          let bestV = 0, mxTrain = -1;
          for (let v = 0; v < VOCAB; v++) {
            if (trainCnt[a][val][s][v] > mxTrain) { mxTrain = trainCnt[a][val][s][v]; bestV = v; }
          }
          dict[a][val] = bestV;
          this.slotWordSym[s][val] = bestV;
          this.slotWordCount[s][val] = allCnt[a][val][s][bestV];
          purityAll += allCnt[a][val][s][bestV];
        }
        this.slotPurity[s] = purityAll;
      }

      const slotUses = new Int32Array(VOCAB);
      for (let s = 0; s < SLOTS; s++) {
        const seen = new Uint8Array(VOCAB);
        for (let val = 0; val < 5; val++) seen[this.slotWordSym[s][val]] = 1;
        for (let v = 0; v < VOCAB; v++) if (seen[v]) slotUses[v]++;
      }
      for (let v = 0; v < VOCAB; v++) this.doubleDutySym[v] = slotUses[v] >= 2 ? 1 : 0;

      const pbMsg = new Int32Array(SLOTS);
      let ok = 0;
      for (let e = 0; e < EXAM_COUNT; e++) {
        const id = this.examObjs[e];
        const attrs = [objColor(id), objShape(id), objPattern(id)];
        for (let a = 0; a < 3; a++) pbMsg[bestPerm[a]] = dict[a][attrs[a]];
        if (this.listenGreedy(pbMsg) === id) ok++;
      }
      this.bestPerm = bestPerm;
      this.dict = dict;
      return 100 * ok / EXAM_COUNT;
    }
  }

  const API = {
    LanguageSim, JavaRandom, GUMBEL_Q6,
    TOTAL_OBJECTS, EXAM_COUNT, TRAIN_COUNT, VOCAB, SLOTS, MAX_GENERATIONS, BASELINE_ROUNDS, WORLD_SEEDS,
    COLOR_NAMES, SHAPE_NAMES, PATTERN_NAMES, ATTR_NAMES, SYMBOL_TAGS,
    OBJECT_COLORS, PATTERN_ACCENTS, SYMBOL_COLORS,
    objColor, objShape, objPattern, objectName, symbolCode,
    BLUE_IN, BLUE_HID, BLUE_OUT, BLUE_SIZE, BLUE_FIBERS, BLUE_HEADS,
    ORANGE_IN, ORANGE_HID, ORANGE_OUT, ORANGE_SIZE, ORANGE_FIBERS, ORANGE_HEADS
  };
  global.LanguageBots = API;
  if (typeof module !== "undefined" && module.exports) module.exports = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
