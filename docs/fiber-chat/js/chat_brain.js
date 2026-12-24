/*
 * chat_brain.js -- Pure-integer port of the Dual-Cortex 12M-QNeuron
 * chat decoder from train/train_chat_ca.c (chat_reply).
 *
 * Zero floats: no Float32Array/Float64Array, no Math.* except Math.imul,
 * no floating-point literals. All 64-bit arithmetic uses BigInt.asUintN(64)
 * and integer division is truncating.
 *
 * The brain is loaded from <=20,000,000 B raw gzip shards via fetch() +
 * DecompressionStream('gzip'), optionally cached in IndexedDB. In Node,
 * loadBrainNode() reads the same shards from disk for bit-exact parity checks.
 */
(function (global) {
  "use strict";

  const M64 = 0xFFFFFFFFFFFFFFFFn;
  const GOLDEN64 = 0x9E3779B97F4A7C15n;
  const B64_ETHER = 0x2F2D90A69A5BD6D3n;
  const G_SEED = 20261224n;
  const SLICE_BYTES = 20000000;
  const RAWB_BYTES = 480190592;

  const OFF_NEURONS = 0;
  const OFF_BYTE_W = 98000000;
  const OFF_VOCAB = 194000000;
  const OFF_P5 = 195572864;
  const OFF_P9 = 262681728;
  const OFF_P6 = 329790592;

  const NUM_SCALES = 8;
  const NUM_CLASSES = 98;
  const CLS_NEWLINE = 95;
  const CLS_TAB = 96;
  const CLS_EOS = 97;
  const BYTE_ROWS = 1000000;

  const VOCAB_SIZE = 65536;
  const WORD_MAX_LEN = 15;
  const WID_BOS = 0;
  const WID_EOS = 1;
  const WID_FIRST = 2;
  const ADJ_K = 128;
  const P6_SETS = 4700000;
  const P6_WAYS = 4;
  const W_LIMIT = 127;
  const PHASE_CLAMP = 16000;
  const TOTAL_TOK_EST = 49115735;

  const BW_BASE = [0, 2048, 18432, 83968, 215040, 477184, 739328, 870400];
  const BW_SIZE = [2048, 16384, 65536, 131072, 262144, 262144, 131072, 129600];
  const QN_BASE = [0, 512000, 1512000, 3012000, 5012000, 7012000, 9012000, 10500000];
  const QN_SIZE = [512000, 1000000, 1500000, 2000000, 2000000, 2000000, 1488000, 1500000];
  const SCALE_GAIN = [1, 2, 5, 10, 16, 22, 18, 14];
  const SCALE_SALT = [
    0x1111222233334444n, 0x2222333344445555n,
    0x3333444455556666n, 0x4444555566667777n,
    0x5555666677778888n, 0x6666777788889999n,
    0x777788889999AAAAn, 0x88889999AAAABBBBn
  ];

  const stats = {
    qnIdx: new Int32Array(NUM_SCALES),
    bwIdx: new Int32Array(NUM_SCALES),
    qnOffsets: new Int32Array(NUM_SCALES),
    qnAmpX: new Int8Array(NUM_SCALES),
    qnAmpY: new Int8Array(NUM_SCALES),
    qnAct: new Int32Array(NUM_SCALES),
    rule110Ops: 0,
    braidProbes: 0,
    intLog2Ops: 0,
    byteWBytes: 0,
    pool5Bytes: 0,
    pool6Bytes: 0,
    pool9Bytes: 0,
    qnBytes: 0,
    vocabBytes: 0,
    totalBytes: 0,
    lastQnOffset: 0,
    lastByteWOffset: 0,
    lastPool5Offset: 0,
    lastPool6Offset: 0,
    lastPool9Offset: 0,
    lastVocabOffset: 0,
    replies: 0
  };

  function resetStats() {
    stats.qnIdx.fill(-1);
    stats.bwIdx.fill(-1);
    stats.qnOffsets.fill(0);
    stats.qnAmpX.fill(0);
    stats.qnAmpY.fill(0);
    stats.qnAct.fill(0);
    stats.rule110Ops = 0;
    stats.braidProbes = 0;
    stats.intLog2Ops = 0;
    stats.byteWBytes = 0;
    stats.pool5Bytes = 0;
    stats.pool6Bytes = 0;
    stats.pool9Bytes = 0;
    stats.qnBytes = 0;
    stats.vocabBytes = 0;
    stats.totalBytes = 0;
    stats.lastQnOffset = 0;
    stats.lastByteWOffset = 0;
    stats.lastPool5Offset = 0;
    stats.lastPool6Offset = 0;
    stats.lastPool9Offset = 0;
    stats.lastVocabOffset = 0;
    stats.replies = 0;
  }
  resetStats();

  // ---------------------------------------------------------------- primitives
  function splitmix64(x) {
    let v = typeof x === "bigint" ? BigInt.asUintN(64, x) : BigInt.asUintN(64, BigInt(x));
    v = (v + GOLDEN64) & M64;
    v = ((v ^ (v >> 30n)) * 0xBF58476D1CE4E5B9n) & M64;
    v = ((v ^ (v >> 27n)) * 0x94D049BB133111EBn) & M64;
    return (v ^ (v >> 31n)) & M64;
  }

  function rotl64(x, r) {
    const s = BigInt(r & 63);
    const v = BigInt.asUintN(64, x);
    if (s === 0n) return v;
    return ((v << s) | (v >> (64n - s))) & M64;
  }

  function ca_step_64(s) {
    stats.rule110Ops++;
    const v = BigInt.asUintN(64, s);
    const left = (v >> 1n) | ((v & 1n) << 63n);
    const right = ((v << 1n) | (v >> 63n)) & M64;
    return ((v ^ right) | (((~left) & M64) & v)) & M64;
  }

  function ca_mix_byte(s, b) {
    const v = BigInt(b & 255);
    const x = BigInt.asUintN(64, s) ^ ((v << 28n) & M64) ^ ((v << 4n) & M64);
    return ca_step_64(ca_step_64(x));
  }

  function braid_triple_key(w0, w1, w2) {
    let a = splitmix64(BigInt(w0 & 65535) ^ 0x12345678n);
    let b = splitmix64(BigInt(w1 & 65535) ^ 0x9ABCDEF0n);
    let c = splitmix64(BigInt(w2 & 65535) ^ 0xFEDCBA98n);
    let oa = a, ob = b;
    a = (oa ^ rotl64(oa, 1) ^ rotl64(ob, 1)) & M64;
    b = oa;
    oa = b; ob = c;
    b = (oa ^ rotl64(oa, 1) ^ rotl64(ob, 1)) & M64;
    c = oa;
    oa = a; ob = b;
    a = (oa ^ rotl64(oa, 1) ^ rotl64(ob, 1)) & M64;
    b = oa;
    return splitmix64(a ^ rotl64(b, 17) ^ rotl64(c, 37));
  }

  function msb32(n) {
    let x = n;
    let r = 0;
    if (x >= 65536) { x = (x / 65536) | 0; r += 16; }
    if (x >= 256) { x = (x / 256) | 0; r += 8; }
    if (x >= 16) { x = x >> 4; r += 4; }
    if (x >= 4) { x = x >> 2; r += 2; }
    if (x >= 2) { r += 1; }
    return r;
  }

  function ilog2_q8(x) {
    stats.intLog2Ops++;
    if (typeof x !== "bigint") {
      if (x <= 1) return 0;
      if (x <= 4294967295) {
        const msb = msb32(x);
        const rem = msb >= 8 ? ((x >>> (msb - 8)) & 255) : ((x << (8 - msb)) & 255);
        return msb * 256 + rem;
      }
    }
    const v = typeof x === "bigint" ? BigInt.asUintN(64, x) : BigInt.asUintN(64, BigInt(x));
    if (v <= 1n) return 0;
    const bits = v.toString(2).length;
    const msb = bits - 1;
    const rem = msb >= 8
      ? Number((v >> BigInt(msb - 8)) & 255n)
      : Number((v << BigInt(8 - msb)) & 255n);
    return msb * 256 + rem;
  }

  function idiv64(a, b) {
    if (b === 0) return 0;
    return Number(BigInt(a) / BigInt(b));
  }

  function to_lo(b) {
    return (b >= 65 && b <= 90) ? b + 32 : b;
  }
  function is_tok_ch(b) {
    return (b >= 97 && b <= 122) || (b >= 65 && b <= 90) ||
           (b >= 48 && b <= 57) || b === 39;
  }
  function is_end_punct(b) { return b === 46 || b === 33 || b === 63; }

  function tokenize_line(s, len, maxT) {
    const toks = [];
    let n = 0;
    let i = 0;
    while (i < len && n < maxT) {
      const c = s[i];
      if (is_tok_ch(c)) {
        let j = i;
        let k = 0;
        let word = "";
        while (j < len && is_tok_ch(s[j])) {
          if (k < WORD_MAX_LEN) {
            const lo = to_lo(s[j]);
            word += String.fromCharCode(lo);
            k++;
          }
          j++;
        }
        if (k >= 1 && !(k === 1 && s[i] === 39)) {
          toks.push(word);
          n++;
        }
        i = j;
      } else if (is_end_punct(c) || c === 44) {
        toks.push(String.fromCharCode(c));
        n++;
        i++;
      } else {
        i++;
      }
    }
    return toks;
  }

  function word_hash_str(word) {
    let h = B64_ETHER;
    const len = word.length < WORD_MAX_LEN ? word.length : WORD_MAX_LEN;
    for (let i = 0; i < len; i++) {
      h = ca_mix_byte(h, to_lo(word.charCodeAt(i) & 255));
    }
    return splitmix64(h);
  }

  function byte_to_cls(b) {
    if (b === 10) return CLS_NEWLINE;
    if (b === 9) return CLS_TAB;
    if (b >= 32 && b <= 126) return b - 32;
    return 0;
  }

  function is_punct_word(wd) {
    if (!wd || wd.length !== 1) return false;
    const c = wd.charCodeAt(0);
    return c === 44 || c === 46 || c === 33 || c === 63;
  }

  function bs_reset(st) {
    st.lat_ca = B64_ETHER;
    st.prev_w = B64_ETHER ^ 0xA5A5A5A5n;
    st.curr_w = B64_ETHER;
    st.prompt_h = 0n;
    st.role = 0;
    st.in_w = 0;
  }

  function bs_adv(st, b) {
    st.lat_ca = ca_mix_byte(st.lat_ca, b);
    if (is_tok_ch(b)) {
      st.curr_w = ca_mix_byte(st.curr_w, to_lo(b));
      st.in_w = 1;
    } else {
      if (st.in_w) {
        st.prev_w = st.curr_w;
        st.curr_w = B64_ETHER;
        st.in_w = 0;
      }
      if (b === 10) st.role ^= 1;
    }
  }

  function compute_byte_idx(buf, pos, st, bwIdx, qnIdx, brain) {
    const WIN = [1, 2, 3, 4, 6, 8];
    let h = B64_ETHER;
    let k = 0;
    for (let s = 0; s < 6; s++) {
      while (k < WIN[s]) {
        const p = pos - k;
        h = ca_mix_byte(h, p >= 0 ? buf[p] : 0);
        k++;
      }
      const sh = splitmix64(h ^ SCALE_SALT[s] ^ G_SEED);
      bwIdx[s] = BW_BASE[s] + Number(sh % BigInt(BW_SIZE[s]));
      qnIdx[s] = QN_BASE[s] + Number(sh % BigInt(QN_SIZE[s]));
    }
    const h6 = splitmix64(st.prev_w ^ rotl64(st.curr_w, 13) ^ SCALE_SALT[6]);
    bwIdx[6] = BW_BASE[6] + Number(h6 % BigInt(BW_SIZE[6]));
    qnIdx[6] = QN_BASE[6] + Number(h6 % BigInt(QN_SIZE[6]));
    const b0 = pos >= 0 ? buf[pos] : 0;
    const b1 = pos >= 1 ? buf[pos - 1] : 0;
    const h7 = splitmix64(st.prompt_h ^ (BigInt(b0) << 8n) ^ (BigInt(b1) << 16n) ^
      (BigInt(st.role & 255) << 24n) ^ (st.lat_ca & 255n) ^ SCALE_SALT[7]);
    bwIdx[7] = BW_BASE[7] + Number(h7 % BigInt(BW_SIZE[7]));
    qnIdx[7] = QN_BASE[7] + Number(h7 % BigInt(QN_SIZE[7]));
    if (brain) brain.sampleActiveNeurons(qnIdx, bwIdx);
  }

  // ---------------------------------------------------------------- brain reader
  class Brain {
    constructor(shards, manifest) {
      this.shards = shards;
      this.manifest = manifest;
      this.dvs = shards.map((s) => new DataView(s.buffer, s.byteOffset, s.byteLength));
      this.words = [];
      this.freq = new Uint32Array(VOCAB_SIZE);
      this.flags = new Uint16Array(VOCAB_SIZE);
      this.idf = new Uint16Array(VOCAB_SIZE);
      this.wmap = new Map();
      this.p6Cache = new Map();
      this.wordCount = 0;
    }

    _dv(off) {
      const idx = (off / SLICE_BYTES) | 0;
      return { dv: this.dvs[idx], local: off - idx * SLICE_BYTES };
    }
    u8(off) {
      const idx = (off / SLICE_BYTES) | 0;
      stats.totalBytes++;
      return this.dvs[idx].getUint8(off - idx * SLICE_BYTES);
    }
    i8(off) {
      const idx = (off / SLICE_BYTES) | 0;
      stats.totalBytes++;
      return this.dvs[idx].getInt8(off - idx * SLICE_BYTES);
    }
    u16(off) {
      const idx = (off / SLICE_BYTES) | 0;
      stats.totalBytes += 2;
      return this.dvs[idx].getUint16(off - idx * SLICE_BYTES, true);
    }
    u32(off) {
      const idx = (off / SLICE_BYTES) | 0;
      stats.totalBytes += 4;
      return this.dvs[idx].getUint32(off - idx * SLICE_BYTES, true);
    }
    i32(off) {
      const idx = (off / SLICE_BYTES) | 0;
      stats.totalBytes += 4;
      return this.dvs[idx].getInt32(off - idx * SLICE_BYTES, true);
    }
    u64(off) {
      const idx = (off / SLICE_BYTES) | 0;
      stats.totalBytes += 8;
      return this.dvs[idx].getBigUint64(off - idx * SLICE_BYTES, true);
    }
    rawU8(off) {
      const idx = (off / SLICE_BYTES) | 0;
      return this.dvs[idx].getUint8(off - idx * SLICE_BYTES);
    }
    hexAt(off, len) {
      const out = [];
      for (let i = 0; i < len; i++) {
        const v = this.rawU8(off + i);
        out.push((v < 16 ? "0" : "") + v.toString(16).toUpperCase());
      }
      return out.join(" ");
    }

    init() {
      this.words = new Array(VOCAB_SIZE);
      this.wmap = new Map();
      let count = 0;
      for (let id = 0; id < VOCAB_SIZE; id++) {
        let off = OFF_VOCAB + id * 24;
        if (id >= WID_FIRST && this.rawU8(off) === 0) break;
        let w = "";
        for (let j = 0; j < 16; j++) {
          const c = this.rawU8(off + j);
          if (c === 0) break;
          w += String.fromCharCode(c);
          stats.totalBytes++;
        }
        stats.vocabBytes += 24;
        stats.totalBytes += 8;
        stats.lastVocabOffset = off;
        this.words[id] = w;
        this.freq[id] = this.u32(off + 16);
        this.idf[id] = this.u16(off + 20);
        this.flags[id] = this.u16(off + 22);
        if (id >= WID_FIRST) this.wmap.set(w, id);
        count = id + 1;
      }
      this.wordCount = count;
      return this;
    }

    lookup_wid(word) {
      if (!word || word.length === 0 || word.length > WORD_MAX_LEN) return -1;
      const id = this.wmap.get(word);
      return id === undefined ? -1 : id;
    }

    word(id) {
      return this.words[id] || "";
    }

    sampleActiveNeurons(qnIdx, bwIdx) {
      for (let s = 0; s < NUM_SCALES; s++) {
        const id = qnIdx[s];
        stats.qnIdx[s] = id;
        stats.bwIdx[s] = bwIdx[s];
        const off = id * 8;
        stats.qnOffsets[s] = off;
        stats.lastQnOffset = off;
        const w0 = this.i32(off);
        const w1 = this.i32(off + 4);
        stats.qnBytes += 8;
        stats.totalBytes += 0;
        // w1 is read to make the 8-byte QNeuron record the live touched unit.
        const ampX = (w0 << 24) >> 24;
        const ampY = ((w0 >> 8) << 24) >> 24;
        stats.qnAmpX[s] = ampX;
        stats.qnAmpY[s] = ampY;
        stats.qnAct[s] = (ampX < 0 ? -ampX : ampX) + (ampY < 0 ? -ampY : ampY) + ((w1 & 1023) > 0 ? 1 : 0);
      }
    }

    score_bytes(bwIdx, logits) {
      for (let c = 0; c < NUM_CLASSES; c++) logits[c] = 0;
      for (let s = 0; s < NUM_SCALES; s++) {
        const off = OFF_BYTE_W + bwIdx[s] * NUM_CLASSES;
        const g = SCALE_GAIN[s];
        stats.lastByteWOffset = off;
        for (let c = 0; c < NUM_CLASSES; c++) logits[c] += this.i8(off + c) * g;
        stats.byteWBytes += NUM_CLASSES;
      }
    }

    emit() {
      // Placeholder for symmetry with C decoder; read p6 slot big-int.
      return this.u64(OFF_P6);
    }

    p6Cached(w0, w1) {
      const k = w0 * 65536 + w1;
      let ent = this.p6Cache.get(k);
      if (ent === undefined) {
        const key = braid_triple_key(w0, w1, 0);
        let setIdx = Number(key % BigInt(P6_SETS));
        let tag = Number(key >> 32n);
        if (tag === 0) tag = 1;
        ent = [setIdx, tag];
        this.p6Cache.set(k, ent);
      }
      return ent;
    }

    p6_query(w0, w1, dst) {
      stats.braidProbes++;
      const ent = this.p6Cached(w0 & 65535, w1 & 65535);
      const setIdx = ent[0];
      const tag = ent[1];
      const base = OFF_P6 + (setIdx * P6_WAYS) * 8;
      stats.lastPool6Offset = base;
      for (let k = 0; k < P6_WAYS; k++) {
        const off = base + k * 8;
        const v = this.u64(off);
        stats.pool6Bytes += 8;
        const t = Number(v >> 32n);
        if (t === tag) {
          const d = Number((v >> 16n) & 65535n);
          if (d === dst) return Number(v & 65535n);
        }
      }
      return 0;
    }

    *chatReplySteps(prompt, maxWords, temp, seed) {
      const encoder = new TextEncoder();
      const promptBytes = encoder.encode(prompt);
      const ptoks = tokenize_line(promptBytes, promptBytes.length, 32);
      const pwid = [];
      const pkw = [];
      for (let i = 0; i < ptoks.length; i++) {
        const id = this.lookup_wid(ptoks[i]);
        pwid.push(id);
        if (id >= WID_FIRST && !this.flags[id] && !is_punct_word(this.words[id]) && pkw.length < 16) {
          pkw.push(id);
        }
      }
      const n_pkw = pkw.length;
      yield { phase: "tokenized", promptWords: ptoks.length, keywords: n_pkw };

      const topic_bonus = new Int32Array(VOCAB_SIZE);
      const start_bonus = new Int32Array(VOCAB_SIZE);
      const log_N = ilog2_q8(TOTAL_TOK_EST);

      // Step 1: TRUE Log2-PPMI topic field via Pool 5
      for (let a = 0; a < n_pkw; a++) {
        const src = pkw[a];
        const sf = this.freq[src];
        if (sf === 0) continue;
        const log_sf = ilog2_q8(sf + 1);
        const rowOff = OFF_P5 + src * ADJ_K * 8;
        stats.lastPool5Offset = rowOff;
        stats.pool5Bytes += ADJ_K * 8;
        for (let k = 0; k < ADJ_K; k++) {
          const edgeOff = rowOff + k * 8;
          const cnt = this.u32(edgeOff + 4);
          if (cnt < 2) continue;
          const dw = this.u16(edgeOff);
          const fl = this.u16(edgeOff + 2);
          if (dw < WID_FIRST || is_punct_word(this.words[dw])) continue;
          if (this.flags[dw]) continue;
          const dwd = this.words[dw];
          if (dwd.charCodeAt(0) >= 48 && dwd.charCodeAt(0) <= 57) continue;
          if (dwd.length < 3) continue;
          const df = this.freq[dw];
          if (df === 0) continue;
          let pmi = ilog2_q8(cnt) + log_N - log_sf - ilog2_q8(df + 1);
          if (pmi <= 128) continue;
          if (pmi > 3200) pmi = 3200;
          const w_sc = (dw === src) ? (pmi >> 1) : pmi;
          topic_bonus[dw] += w_sc;
          if (fl & 1) start_bonus[dw] += (w_sc >> 1);
        }
      }
      yield { phase: "topic", pool5Bytes: stats.pool5Bytes };

      // Step 1b: top-6 anchors
      const anchors = new Uint16Array(6);
      const anc_sc = new Int32Array(6);
      let n_anc = 0;
      for (let wid = WID_FIRST; wid < VOCAB_SIZE; wid++) {
        const tb = topic_bonus[wid];
        if (tb <= 0) continue;
        let is_echo = false;
        for (let pa = 0; pa < n_pkw; pa++) if (pkw[pa] === wid) { is_echo = true; break; }
        const eff = is_echo ? (tb >> 1) : tb;
        if (eff > anc_sc[5]) {
          let p = 5;
          while (p > 0 && eff > anc_sc[p - 1]) {
            anc_sc[p] = anc_sc[p - 1];
            anchors[p] = anchors[p - 1];
            p--;
          }
          anc_sc[p] = eff;
          anchors[p] = wid;
          if (n_anc < 6) n_anc++;
        }
      }
      yield { phase: "anchors", anchors: Array.from(anchors.subarray(0, n_anc)) };

      // Step 2: Beam search B = 16
      const BW = 16;
      let beams = [];
      const init = { w: new Uint16Array(32), len: 1, score: 0, ended: 0 };
      init.w[0] = WID_BOS;
      beams.push(init);
      let n_beams = 1;
      let rng = splitmix64(typeof seed === "bigint" ? seed : BigInt(seed));
      const limit_w = maxWords > 26 ? 26 : (maxWords < 6 ? 18 : maxWords);

      for (let step = 0; step < limit_w; step++) {
        const nextb = [];
        for (let b = 0; b < n_beams; b++) {
          const beam = beams[b];
          if (beam.ended) {
            if (nextb.length < BW) nextb.push(beam);
            continue;
          }
          const prev1 = beam.w[beam.len - 1];
          const prev2 = beam.len >= 2 ? beam.w[beam.len - 2] : WID_BOS;
          const rowOff = OFF_P9 + prev1 * ADJ_K * 8;
          stats.lastPool9Offset = rowOff;
          stats.pool9Bytes += ADJ_K * 8;
          const prev_is_punct = prev1 >= WID_FIRST && is_punct_word(this.words[prev1]);

          let has_anchor = false;
          for (let r = 1; r < beam.len; r++) {
            if (topic_bonus[beam.w[r]] > 0) { has_anchor = true; break; }
          }

          const probe_list = [];
          const probe_cnt = [];
          for (let k = 0; k < ADJ_K; k++) {
            const edgeOff = rowOff + k * 8;
            const cnt = this.u32(edgeOff + 4);
            if (cnt === 0) continue;
            const dst = this.u16(edgeOff);
            probe_list.push(dst);
            probe_cnt.push(cnt);
          }
          if (!has_anchor && step >= 1 && step <= 8 && !prev_is_punct) {
            for (let ai = 0; ai < n_anc; ai++) {
              const aw = anchors[ai];
              const tri_a = this.p6_query(prev2, prev1, aw);
              if (tri_a > 0) {
                let dup = false;
                for (let q = 0; q < probe_list.length; q++) if (probe_list[q] === aw) { dup = true; break; }
                if (!dup) {
                  probe_list.push(aw);
                  probe_cnt.push(tri_a + 1);
                }
              }
            }
          }

          const c_id = [];
          const c_sc = [];
          for (let k = 0; k < probe_list.length; k++) {
            const dw = probe_list[k];
            if (dw === WID_BOS) continue;
            if (dw === WID_EOS && beam.len < 6) continue;
            const dw_is_punct = dw >= WID_FIRST && is_punct_word(this.words[dw]);
            const dwd = dw >= WID_FIRST ? this.words[dw] : "";
            const dw_is_end = dw >= WID_FIRST && dwd.length === 1 &&
              (dwd.charCodeAt(0) === 46 || dwd.charCodeAt(0) === 33 || dwd.charCodeAt(0) === 63);
            if (dw_is_punct && (step === 0 || prev_is_punct)) continue;
            if (dw_is_end && beam.len < 5) continue;
            if (step === 0 && dw >= WID_FIRST && dwd.charCodeAt(0) >= 48 && dwd.charCodeAt(0) <= 57) continue;
            if (step === 0 && dw >= WID_FIRST && dwd.length === 1 && dwd.charCodeAt(0) !== 105 && dwd.charCodeAt(0) !== 97) continue;

            const log_df = dw >= WID_FIRST ? ilog2_q8(this.freq[dw] + 1) : 2048;
            let s = ilog2_q8(probe_cnt[k] + 1) * 3 - (log_df >> 1);
            const tri = this.p6_query(prev2, prev1, dw);
            if (tri > 0) {
              let ts = ilog2_q8(tri + 1) * 6;
              if (ts > 12000) ts = 12000;
              s += ts;
            }
            if (n_pkw > 0) {
              const plim = n_pkw < 2 ? n_pkw : 2;
              for (let pa = 0; pa < plim; pa++) {
                const pk = this.p6_query(pkw[pa], prev1, dw);
                if (pk > 0) s += ilog2_q8(pk + 1) * 16;
              }
            }
            let rep_bi = false;
            for (let r = 1; r < beam.len; r++) {
              if (beam.w[r - 1] === prev1 && beam.w[r] === dw) { rep_bi = true; break; }
            }
            if (rep_bi) continue;
            let seen_cnt = 0;
            for (let r = 1; r < beam.len; r++) if (beam.w[r] === dw) seen_cnt++;
            if (seen_cnt === 0) {
              if (topic_bonus[dw] > 0) {
                const mult = has_anchor ? 8 : 32;
                s += topic_bonus[dw] * mult;
              }
              if (step === 0 && start_bonus[dw] > 0) s += start_bonus[dw] * 14;
            } else {
              if (dw_is_punct) s -= 9000;
              else if (dw >= WID_FIRST && !this.flags[dw]) s -= 20000;
              else s -= 7000;
            }
            if (dw === WID_EOS || dw_is_end) {
              s += (beam.len >= 10 && beam.len <= 20) ? 5500 : -4500;
            }
            if (temp > 1) {
              rng = splitmix64(rng);
              s += Number(rng % BigInt(temp * 40 + 1)) - temp * 20;
            }
            if (c_id.length < 30) {
              c_id.push(dw);
              c_sc.push(s);
            } else {
              let mi = 0;
              for (let z = 1; z < 30; z++) if (c_sc[z] < c_sc[mi]) mi = z;
              if (s > c_sc[mi]) { c_id[mi] = dw; c_sc[mi] = s; }
            }
          }
          for (let z = 0; z < c_id.length; z++) {
            const nb = {
              w: new Uint16Array(beam.w),
              len: beam.len,
              score: beam.score,
              ended: beam.ended
            };
            const dw = c_id[z];
            const dwd = dw >= WID_FIRST ? this.words[dw] : "";
            const dw_is_end = dw >= WID_FIRST && dwd.length === 1 &&
              (dwd.charCodeAt(0) === 46 || dwd.charCodeAt(0) === 33 || dwd.charCodeAt(0) === 63);
            if (dw === WID_EOS) {
              nb.ended = 1;
            } else {
              nb.w[nb.len++] = dw;
              if (dw_is_end && nb.len >= 6) nb.ended = 1;
            }
            nb.score += c_sc[z];
            if (nextb.length < BW) {
              nextb.push(nb);
            } else {
              let mi = 0;
              for (let q = 1; q < BW; q++) if (nextb[q].score < nextb[mi].score) mi = q;
              if (nb.score > nextb[mi].score) nextb[mi] = nb;
            }
          }
        }
        yield { phase: "beam", step: step + 1, beams: nextb.length };
        if (nextb.length === 0) break;
        n_beams = nextb.length;
        beams = nextb;
      }

      // Step 3: joint re-rank with Pool-5 relevance + Layer-1 12M-QN Byte CA
      let best_tot = -1000000000000;
      let best_str = "";
      const full = new Uint8Array(768);
      const prefix = encoder.encode("User: ");
      const suffix = encoder.encode("\nBot: ");
      const bw = new Int32Array(NUM_SCALES);
      const qn = new Int32Array(NUM_SCALES);
      const lg = new Int32Array(NUM_CLASSES);

      for (let b = 0; b < n_beams; b++) {
        const beam = beams[b];
        let pos = 0;
        let top_hits = 0;
        const cand = new Uint8Array(512);
        for (let i = 1; i < beam.len && pos < 480; i++) {
          const wi = beam.w[i];
          const wd = this.words[wi];
          const is_p = is_punct_word(wd);
          if (i > 1 && !is_p) cand[pos++] = 32;
          for (let j = 0; j < wd.length && pos < 490; j++) cand[pos++] = wd.charCodeAt(j) & 255;
          if (topic_bonus[wi] > 0) top_hits += topic_bonus[wi];
        }
        if (pos < 4) {
          yield { phase: "rerank", beam: b + 1, beams: n_beams };
          continue;
        }

        let fl = 0;
        for (let i = 0; i < prefix.length; i++) full[fl++] = prefix[i];
        for (let i = 0; i < promptBytes.length && fl < 300; i++) full[fl++] = promptBytes[i];
        for (let i = 0; i < suffix.length; i++) full[fl++] = suffix[i];
        const rstart = fl;
        for (let i = 0; i < pos && fl < 750; i++) full[fl++] = cand[i];

        const st = { lat_ca: 0n, prev_w: 0n, curr_w: 0n, prompt_h: 0n, role: 0, in_w: 0 };
        bs_reset(st);
        for (let i = 0; i < rstart; i++) bs_adv(st, full[i]);
        let ca_flu = 0;
        for (let i = rstart; i + 1 < fl; i++) {
          bs_adv(st, full[i]);
          compute_byte_idx(full, i, st, bw, qn, this);
          this.score_bytes(bw, lg);
          ca_flu += lg[byte_to_cls(full[i + 1])];
        }
        const rlen = fl - rstart;
        const mean_ca = rlen > 1 ? idiv64(ca_flu, rlen - 1) : 0;
        const norm_beam = idiv64(beam.score, beam.len > 1 ? beam.len - 1 : 1);
        const tot = norm_beam + top_hits * 2 + mean_ca;
        if (tot > best_tot) {
          best_tot = tot;
          best_str = "";
          for (let i = 0; i < pos; i++) best_str += String.fromCharCode(cand[i]);
        }
        yield { phase: "rerank", beam: b + 1, beams: n_beams };
      }

      if (best_str.length > 0) {
        const c0 = best_str.charCodeAt(0);
        if (c0 >= 97 && c0 <= 122) best_str = String.fromCharCode(c0 - 32) + best_str.slice(1);
      }
      stats.replies++;
      return best_str;
    }

    chatReply(prompt, maxWords, temp, seed) {
      const gen = this.chatReplySteps(prompt, maxWords, temp, seed);
      let r = gen.next();
      while (!r.done) r = gen.next();
      return r.value;
    }

    followupActivation(text) {
      // Compute real active QNeuron/byte_w rows for a display string so the
      // 3D dome and hex inspector can pulse per emitted character.
      const bytes = new TextEncoder().encode(text);
      const bw = new Int32Array(NUM_SCALES);
      const qn = new Int32Array(NUM_SCALES);
      const st = { lat_ca: 0n, prev_w: 0n, curr_w: 0n, prompt_h: 0n, role: 0, in_w: 0 };
      const full = new Uint8Array(bytes.length + 8);
      const pfx = new TextEncoder().encode("Bot: ");
      for (let i = 0; i < pfx.length; i++) full[i] = pfx[i];
      for (let i = 0; i < bytes.length; i++) full[pfx.length + i] = bytes[i];
      bs_reset(st);
      for (let i = 0; i < pfx.length; i++) bs_adv(st, full[i]);
      for (let i = 0; i < bytes.length; i++) {
        bs_adv(st, full[pfx.length + i]);
        compute_byte_idx(full, pfx.length + i, st, bw, qn, this);
      }
      return { bwIdx: Array.from(bw), qnIdx: Array.from(qn), length: bytes.length };
    }
  }

  // ---------------------------------------------------------------- output guard
  const GUARD_MAP = [
    ["fuck", "fudge"], ["shit", "shoot"], ["bitch", "brat"], ["asshole", "idiot"],
    ["bastard", "rascal"], ["cunt", "crumb"], ["dick", "dork"], ["pussy", "kitten"],
    ["whore", "wanderer"], ["slut", "sprout"], ["damn", "darn"], ["crap", "crud"],
    ["shitty", "cruddy"], ["fucking", "fudging"], ["fucked", "fudged"], ["bullshit", "nonsense"]
  ];

  function familyGuard(text) {
    let out = text;
    for (let i = 0; i < GUARD_MAP.length; i++) {
      const bad = GUARD_MAP[i][0];
      const good = GUARD_MAP[i][1];
      const re = new RegExp("\\b" + bad + "\\b", "gi");
      out = out.replace(re, good);
    }
    return out;
  }

  // ---------------------------------------------------------------- loading
  function makeBrain(shards, manifest) {
    const brain = new Brain(shards, manifest);
    brain.init();
    return brain;
  }

  function loadBrainNode(brainDir) {
    const fs = require("fs");
    const path = require("path");
    const zlib = require("zlib");
    const manifest = JSON.parse(fs.readFileSync(path.join(brainDir, "manifest.json"), "utf8"));
    const shards = manifest.shards.map((s) => {
      const gz = fs.readFileSync(path.join(brainDir, s.file));
      const raw = zlib.gunzipSync(gz);
      if (raw.byteLength !== s.rawBytes) throw new Error("shard raw size mismatch: " + s.file);
      return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
    });
    return makeBrain(shards, manifest);
  }

  function idbOpen(dbName) {
    return new Promise((resolve) => {
      if (typeof indexedDB === "undefined") { resolve(null); return; }
      let req;
      try { req = indexedDB.open(dbName, 1); } catch (e) { resolve(null); return; }
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("shards")) db.createObjectStore("shards");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    });
  }

  function idbGet(db, key) {
    return new Promise((resolve) => {
      if (!db) { resolve(null); return; }
      try {
        const tx = db.transaction("shards", "readonly");
        const req = tx.objectStore("shards").get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => resolve(null);
      } catch (e) { resolve(null); }
    });
  }

  function idbPut(db, key, val) {
    return new Promise((resolve) => {
      if (!db) { resolve(); return; }
      try {
        const tx = db.transaction("shards", "readwrite");
        tx.objectStore("shards").put(val, key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch (e) { resolve(); }
    });
  }

  async function inflateGzip(ab) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("DecompressionStream('gzip') is not supported by this browser");
    }
    const ds = new DecompressionStream("gzip");
    const stream = new Response(ab).body.pipeThrough(ds);
    return await new Response(stream).arrayBuffer();
  }

  async function loadBrainBrowser(baseUrl, opts) {
    const options = opts || {};
    const sep = baseUrl.endsWith("/") ? "" : "/";
    const manifestResp = await fetch(baseUrl + sep + "manifest.json", { cache: "no-store" });
    if (!manifestResp.ok) throw new Error("manifest fetch failed: " + manifestResp.status);
    const manifest = await manifestResp.json();
    if (manifest.qneuronCount !== 12000000) throw new Error("unexpected qneuronCount");
    if (manifest.rawBytes !== RAWB_BYTES) throw new Error("unexpected rawBytes");

    const db = options.useCache === false ? null : await idbOpen("fiberchat3d_brain_" + manifest.totalGzBytes);
    const shards = new Array(manifest.shards.length);
    let loadedGz = 0;
    const totalShards = manifest.shards.length;
    const totalGz = manifest.totalGzBytes;
    const onProgress = options.onProgress || function () {};
    const report = (idx, cached, file) => onProgress({
      phase: "loading",
      shardIndex: idx,
      shardCount: totalShards,
      loadedShards: idx,
      loadedGzBytes: loadedGz,
      totalGzBytes: totalGz,
      file: file,
      cached: cached
    });
    report(0, false, "");
    for (let i = 0; i < totalShards; i++) {
      const s = manifest.shards[i];
      let compressed = null;
      let cached = false;
      if (db) {
        const hit = await idbGet(db, s.file);
        if (hit && hit.buf && hit.buf.byteLength === s.gzBytes) {
          compressed = hit.buf;
          cached = true;
        }
      }
      if (!compressed) {
        const resp = await fetch(baseUrl + sep + s.file);
        if (!resp.ok) throw new Error("shard fetch failed: " + s.file + " " + resp.status);
        const ab = await resp.arrayBuffer();
        if (ab.byteLength !== s.gzBytes) throw new Error("shard gz size mismatch: " + s.file);
        compressed = ab;
        if (db) await idbPut(db, s.file, { buf: compressed, gzBytes: s.gzBytes });
      }
      loadedGz += s.gzBytes;
      const rawAb = await inflateGzip(compressed);
      if (rawAb.byteLength !== s.rawBytes) throw new Error("shard raw size mismatch: " + s.file);
      shards[i] = new Uint8Array(rawAb);
      report(i + 1, cached, s.file);
    }
    const brain = makeBrain(shards, manifest);
    if (db && typeof db.close === "function") {
      // Keep cached compressed shards in IndexedDB for repeat visits.
    }
    return brain;
  }

  const api = {
    Brain: Brain,
    stats: stats,
    resetStats: resetStats,
    loadBrainBrowser: loadBrainBrowser,
    loadBrainNode: loadBrainNode,
    splitmix64: splitmix64,
    rotl64: rotl64,
    ca_step_64: ca_step_64,
    ca_mix_byte: ca_mix_byte,
    braid_triple_key: braid_triple_key,
    ilog2_q8: ilog2_q8,
    compute_byte_idx: compute_byte_idx,
    tokenize_line: tokenize_line,
    word_hash_str: word_hash_str,
    bs_reset: bs_reset,
    bs_adv: bs_adv,
    familyGuard: familyGuard,
    Constants: {
      OFF_NEURONS: OFF_NEURONS,
      OFF_BYTE_W: OFF_BYTE_W,
      OFF_VOCAB: OFF_VOCAB,
      OFF_P5: OFF_P5,
      OFF_P9: OFF_P9,
      OFF_P6: OFF_P6,
      SLICE_BYTES: SLICE_BYTES
    }
  };

  global.FiberChatBrain = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
