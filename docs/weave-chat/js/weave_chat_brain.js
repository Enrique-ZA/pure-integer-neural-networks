/*
 * weave_chat_brain.js -- 100% Pure-Integer Browser/Node Port of the
 * 15,000,000 WeaveQNeuron v2 Bidirectional WeaveBrain Conversational Engine
 * (train/train_weave_chat.c).
 *
 * ZERO floats: no Float32Array/Float64Array, no parseFloat, no Math.* except
 * Math.imul, no floating-point literals. All 64-bit math uses BigInt.asUintN(64)
 * and truncating integer division for bit-exact C <-> JS parity.
 */
(function (global) {
  "use strict";

  const M64 = 0xFFFFFFFFFFFFFFFFn;
  const GOLDEN64 = 0x9E3779B97F4A7C15n;
  const B64_ETHER = 0x2F2D90A69A5BD6D3n;
  const G_SEED = 20261226n;

  const SLICE_BYTES = 20000000;
  const QNEURON_COUNT = 15000000;
  const NEURON_BYTES = 120000000;
  const NUM_SCALES = 8;
  const NUM_CLASSES = 98;
  const CLS_NEWLINE = 95;
  const CLS_TAB = 96;
  const CLS_EOS = 97;
  const BYTE_ROWS = 750000;
  const BYTE_W_BYTES = 73500000;

  const VOCAB_SIZE = 65536;
  const WORD_MAX_LEN = 15;
  const WID_BOS = 0;
  const WID_EOS = 1;
  const WID_FIRST = 2;
  const VOCAB_ENTRY_SZ = 48;
  const VOCAB_BYTES = 3145728;

  const ADJ_K = 64;
  const P5_BYTES = 33554432;
  const P9F_BYTES = 33554432;
  const P9B_BYTES = 33554432;

  const P6F_SETS = 4500000;
  const P6_WAYS = 4;
  const P6F_BYTES = 144000000;
  const P6B_SETS = 1750000;
  const P6B_BYTES = 56000000;

  const OFF_NEURONS = 0;
  const OFF_BYTE_W = 120000000;
  const OFF_VOCAB = 193500000;
  const OFF_P5 = 196645728;
  const OFF_P9F = 230200160;
  const OFF_P9B = 263754592;
  const OFF_P6F = 297309024;
  const OFF_P6B = 441309024;
  const BRAIN_TOTAL = 497309024;

  const INTENT_GENERAL = 0;
  const INTENT_GREETING = 1;
  const INTENT_WELLBEING = 2;
  const INTENT_DO_YOU = 3;
  const INTENT_FAVORITE = 4;
  const INTENT_FEELING = 5;
  const INTENT_OPINION = 6;
  const INTENT_QUESTION = 7;

  const INTENT_NAMES = [
    "GENERAL", "GREETING", "WELLBEING", "DO_YOU",
    "FAVORITE", "FEELING", "OPINION", "QUESTION"
  ];

  const DOM_TRI = 1;
  const DOM_QUAD = 2;
  const DOM_INTENT = 3;
  const DOM_BWD_TRI = 5;

  const VF_STOPWORD = 1;
  const VF_PUNCT = 2;
  const VF_END_PUNCT = 4;
  const VF_DANGLING = 8;
  const VF_CONTENT = 16;

  const BW_BASE = [0, 2048, 18432, 67584, 165888, 362496, 559104, 657408];
  const BW_SIZE = [2048, 16384, 49152, 98304, 196608, 196608, 98304, 92592];
  const QN_BASE = [0, 640000, 1890000, 3765000, 6265000, 8765000, 11265000, 13125000];
  const QN_SIZE = [640000, 1250000, 1875000, 2500000, 2500000, 2500000, 1860000, 1875000];
  const SCALE_SALT = [
    0x1111222233334444n, 0x2222333344445555n,
    0x3333444455556666n, 0x4444555566667777n,
    0x5555666677778888n, 0x6666777788889999n,
    0x777788889999AAAAn, 0x88889999AAAABBBBn
  ];

  const stats = {
    qnIdx: new Int32Array(NUM_SCALES),
    bwIdx: new Int32Array(NUM_SCALES),
    qnFwd: new Int8Array(NUM_SCALES),
    qnBwd: new Int8Array(NUM_SCALES),
    qnCollision: new Int8Array(NUM_SCALES),
    qnAct: new Int32Array(NUM_SCALES),
    rule110Ops: 0,
    braidProbes: 0,
    swarPopcnts: 0,
    quadHits: 0,
    bwdCollisions: 0,
    intLog2Ops: 0,
    floatOps: 0,
    byteWBytes: 0,
    pool5Bytes: 0,
    pool6Bytes: 0,
    pool9Bytes: 0,
    qnBytes: 0,
    totalBytes: 0,
    lastQnOffset: 0,
    lastByteWOffset: 0,
    lastPool5Offset: 0,
    lastPool6FOffset: 0,
    lastPool6BOffset: 0,
    lastPool9FOffset: 0,
    lastPool9BOffset: 0,
    lastIntent: "GENERAL",
    lastAnchor: "-",
    lastQuadCount: 0,
    replies: 0
  };

  function resetStats() {
    stats.qnIdx.fill(-1);
    stats.bwIdx.fill(-1);
    stats.qnFwd.fill(0);
    stats.qnBwd.fill(0);
    stats.qnCollision.fill(0);
    stats.qnAct.fill(0);
    stats.rule110Ops = 0;
    stats.braidProbes = 0;
    stats.swarPopcnts = 0;
    stats.quadHits = 0;
    stats.bwdCollisions = 0;
    stats.intLog2Ops = 0;
    stats.floatOps = 0;
    stats.byteWBytes = 0;
    stats.pool5Bytes = 0;
    stats.pool6Bytes = 0;
    stats.pool9Bytes = 0;
    stats.qnBytes = 0;
    stats.totalBytes = 0;
    stats.lastQnOffset = 0;
    stats.lastByteWOffset = 0;
    stats.lastPool5Offset = 0;
    stats.lastPool6FOffset = 0;
    stats.lastPool6BOffset = 0;
    stats.lastPool9FOffset = 0;
    stats.lastPool9BOffset = 0;
    stats.lastIntent = "GENERAL";
    stats.lastAnchor = "-";
    stats.lastQuadCount = 0;
    stats.replies = 0;
  }
  resetStats();

  // ---------------------------------------------------------------- pure-integer primitives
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

  function weave_braid_key(dom, w0, w1, w2, dst) {
    let a = splitmix64(((BigInt(dom & 255) << 20n) ^ BigInt(w0 & 65535) ^ 0x12345678n) & M64);
    let b = splitmix64((BigInt(w1 & 65535) ^ 0x9ABCDEF0n) & M64);
    let c = splitmix64(((BigInt(w2 & 65535) << 16n) ^ BigInt(dst & 65535) ^ 0xFEDCBA98n) & M64);
    let oa = a, ob = b;
    a = (oa ^ rotl64(oa, 1) ^ rotl64(ob, 1)) & M64; b = oa;
    oa = b; ob = c;
    b = (oa ^ rotl64(oa, 1) ^ rotl64(ob, 1)) & M64; c = oa;
    oa = a; ob = b;
    a = (oa ^ rotl64(oa, 1) ^ rotl64(ob, 1)) & M64; b = oa;
    return splitmix64(a ^ rotl64(b, 17) ^ rotl64(c, 37));
  }

  function popcnt32(x) {
    let v = x >>> 0;
    v = v - ((v >>> 1) & 0x55555555);
    v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
    v = (v + (v >>> 4)) & 0x0F0F0F0F;
    return (Math.imul(v, 0x01010101) >>> 24) | 0;
  }

  function swar_sem_dot_parts(apLo, apHi, anLo, anHi, bpLo, bpHi, bnLo, bnHi) {
    stats.swarPopcnts++;
    const pos = popcnt32(apLo & bpLo) + popcnt32(apHi & bpHi) +
                popcnt32(anLo & bnLo) + popcnt32(anHi & bnHi);
    const neg = popcnt32(apLo & bnLo) + popcnt32(apHi & bnHi) +
                popcnt32(anLo & bpLo) + popcnt32(anHi & bpHi);
    return (pos - neg) | 0;
  }

  function swar_sem_dot(ap, an, bp, bn) {
    const apLo = Number(ap & 0xFFFFFFFFn) >>> 0;
    const apHi = Number((ap >> 32n) & 0xFFFFFFFFn) >>> 0;
    const anLo = Number(an & 0xFFFFFFFFn) >>> 0;
    const anHi = Number((an >> 32n) & 0xFFFFFFFFn) >>> 0;
    const bpLo = Number(bp & 0xFFFFFFFFn) >>> 0;
    const bpHi = Number((bp >> 32n) & 0xFFFFFFFFn) >>> 0;
    const bnLo = Number(bn & 0xFFFFFFFFn) >>> 0;
    const bnHi = Number((bn >> 32n) & 0xFFFFFFFFn) >>> 0;
    return swar_sem_dot_parts(apLo, apHi, anLo, anHi, bpLo, bpHi, bnLo, bnHi);
  }

  function swar_syn_compat(leftRight, rightLeft) {
    stats.swarPopcnts++;
    return popcnt32((leftRight & rightLeft) >>> 0);
  }

  function msb32(n) {
    let x = n >>> 0;
    let r = 0;
    if (x >= 65536) { x = x >>> 16; r += 16; }
    if (x >= 256) { x = x >>> 8; r += 8; }
    if (x >= 16) { x = x >>> 4; r += 4; }
    if (x >= 4) { x = x >>> 2; r += 2; }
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
        return (msb << 8) + rem;
      }
    }
    const v = typeof x === "bigint" ? BigInt.asUintN(64, x) : BigInt.asUintN(64, BigInt(x));
    if (v <= 1n) return 0;
    const msb = v.toString(2).length - 1;
    const rem = msb >= 8
      ? Number((v >> BigInt(msb - 8)) & 255n)
      : Number((v << BigInt(8 - msb)) & 255n);
    return (msb << 8) + rem;
  }

  function idiv(a, b) {
    if (b === 0) return 0;
    return Number(BigInt(a) / BigInt(b));
  }

  function to_lo(b) { return (b >= 65 && b <= 90) ? b + 32 : b; }
  function is_tok_ch(b) {
    return (b >= 97 && b <= 122) || (b >= 65 && b <= 90) ||
           (b >= 48 && b <= 57) || b === 39;
  }
  function is_end_punct(b) { return b === 46 || b === 33 || b === 63; }

  function has_excessive_repeat(s) {
    let run = 1;
    for (let i = 1; i < s.length; i++) {
      if (s.charCodeAt(i) === s.charCodeAt(i - 1)) {
        run++;
        if (run >= 4) return true;
      } else {
        run = 1;
      }
    }
    return false;
  }

  function tokenize_line(bytes, maxT) {
    const toks = [];
    let i = 0;
    const len = bytes.length;
    while (i < len && toks.length < maxT) {
      const c = bytes[i];
      if (is_tok_ch(c)) {
        let j = i;
        let k = 0;
        let w = "";
        while (j < len && is_tok_ch(bytes[j])) {
          if (k < WORD_MAX_LEN) {
            w += String.fromCharCode(to_lo(bytes[j]));
            k++;
          }
          j++;
        }
        if (k >= 1 && !(k === 1 && w === "'") && !has_excessive_repeat(w)) {
          toks.push(w);
        }
        i = j;
      } else if (is_end_punct(c) || c === 44) {
        toks.push(String.fromCharCode(c));
        i++;
      } else {
        i++;
      }
    }
    return toks;
  }

  function encodeAscii(str) {
    const out = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      out[i] = c < 128 ? c : 63;
    }
    return out;
  }

  function word_hash_str(word) {
    let h = B64_ETHER;
    const len = word.length < WORD_MAX_LEN ? word.length : WORD_MAX_LEN;
    for (let i = 0; i < len; i++) {
      h = ca_mix_byte(h, to_lo(word.charCodeAt(i) & 255));
    }
    return splitmix64(h);
  }

  function classify_intent(toks) {
    const nt = toks.length;
    if (nt <= 0) return INTENT_GENERAL;
    let has_how = 0, has_are = 0, has_you = 0, has_fav = 0, has_feel = 0, has_tell = 0;
    let has_greet = 0, has_do = 0, has_qmark = 0, has_why = 0;
    for (let i = 0; i < nt; i++) {
      const w = toks[i];
      if (w === "hi" || w === "hello" || w === "hey" || w === "yo") has_greet = 1;
      if (w === "how") has_how = 1;
      if (w === "are") has_are = 1;
      if (w === "you" || w === "your") has_you = 1;
      if (w === "favorite" || w === "favourite" || w === "best") has_fav = 1;
      if (w === "tired" || w === "sad" || w === "stressed" || w === "happy" ||
          w === "excited" || w === "feeling" || w === "bored" || w === "exhausted" ||
          w === "anxious") has_feel = 1;
      if (w === "tell" || w === "explain" || w === "about") has_tell = 1;
      if (w === "do" || w === "did" || w === "have" || w === "can") has_do = 1;
      if (w === "why" || w === "what" || w === "where" || w === "who") has_why = 1;
      if (w === "?") has_qmark = 1;
    }
    if (has_how && has_are && has_you) return INTENT_WELLBEING;
    if (has_greet && nt <= 4) return INTENT_GREETING;
    if (has_feel) return INTENT_FEELING;
    if (has_fav) return INTENT_FAVORITE;
    if (has_tell) return INTENT_OPINION;
    if (has_do && has_you) return INTENT_DO_YOU;
    if (has_why || has_qmark) return INTENT_QUESTION;
    if (has_greet) return INTENT_GREETING;
    return INTENT_GENERAL;
  }

  function bs_reset(st) {
    st.lat_ca = B64_ETHER;
    st.prev_w = (B64_ETHER ^ 0xA5A5A5A5n) & M64;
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

  const WIN6 = [1, 2, 3, 4, 6, 8];
  function compute_byte_idx(buf, pos, st, bw_idx, qn_idx) {
    let h = B64_ETHER;
    let k = 0;
    for (let s = 0; s < 6; s++) {
      while (k < WIN6[s]) {
        const p = pos - k;
        h = ca_mix_byte(h, p >= 0 ? buf[p] : 0);
        k++;
      }
      const sh = splitmix64(h ^ SCALE_SALT[s] ^ G_SEED);
      bw_idx[s] = BW_BASE[s] + Number(sh % BigInt(BW_SIZE[s]));
      qn_idx[s] = QN_BASE[s] + Number(sh % BigInt(QN_SIZE[s]));
    }
    const h6 = splitmix64(st.prev_w ^ rotl64(st.curr_w, 13) ^ SCALE_SALT[6]);
    bw_idx[6] = BW_BASE[6] + Number(h6 % BigInt(BW_SIZE[6]));
    qn_idx[6] = QN_BASE[6] + Number(h6 % BigInt(QN_SIZE[6]));
    const b0 = pos >= 0 ? buf[pos] : 0;
    const b1 = pos >= 1 ? buf[pos - 1] : 0;
    const h7 = splitmix64(
      st.prompt_h ^ (BigInt(b0) << 8n) ^ (BigInt(b1) << 16n) ^
      (BigInt(st.role) << 24n) ^ (st.lat_ca & 0xFFn) ^ SCALE_SALT[7]
    );
    bw_idx[7] = BW_BASE[7] + Number(h7 % BigInt(BW_SIZE[7]));
    qn_idx[7] = QN_BASE[7] + Number(h7 % BigInt(QN_SIZE[7]));
  }

  // Exact word filter sets matching train_weave_chat.c
  const DANGLING_SET = new Set([
    "the","a","an","to","of","and","or","but","in","on","at","for","with","by","from",
    "as","into","about","that","which","who","whose","where","when","while","if","because",
    "my","your","his","her","its","our","their","this","these","those","some","any","every",
    "is","are","was","were","be","am","have","has","had","do","does","did","will","would",
    "could","should","can","may","might","must","not","very","so","just","really","quite",
    "than","then","also","still","only","even","both","either","neither","between","through",
    "during","without","under","over","i","he","she","we","they","you're","i'm","it's",
    "don't","can't","won't","didn't","doesn't","isn't","aren't","i've","i'd","i'll","there's",
    "like","per","via",",","next","last","first","other","main","whole","own","such",
    "use","make","get","take","give","put","find","keep","let","tell","show","need","want"
  ]);

  const BANNED_SET = new Set([
    "shit","fuck","fucking","fucked","bitch","ass","damn","hell","crap","wtf","stfu",
    "pee","piss","poop","fart","sexy","porn","nude","kill","die","suicide","murder",
    "lmao","lmfao","omg","idk","tbh","ngl","smh","bruh","bro","ofc","rn","af","fr",
    "irl","imo","imho","pls","plz","thx","ty","np","gg","ez","u","ur","r","k","ya",
    "nah","yep","yup","nope","cuz","bc","wanna","gonna","gotta","kinda","sorta","dunno",
    "lol","rofl","xd","haha","hahaha","hehe"
  ]);

  const SLOPPY_SET = new Set([
    "dont","im","cant","wont","thats","ive","didnt","doesnt","isnt","arent","wasnt",
    "werent","youre","theyre","hes","shes","weve","youve","id","ill","lets","whats",
    "theres","aint"
  ]);

  const GENERIC_FILLER_SET = new Set([
    "lot","time","same","way","stuff","people","part","point","day","year","years",
    "kind","sort","bit","one","thing","things","man","guy","dude","mean","need",
    "actually","probably","sure","first","always","back","right","thought","idea",
    "pretty","maybe","really","very","much","make","take","give","come","look",
    "know","think","want","like","just","name","server","channel","mod","mods","discord",
    "pokemon","gifting","mode","ramp"
  ]);

  const DISCORD_BLEED_SET = new Set([
    "game","games","play","playing","played","player","players","server","servers",
    "channel","mod","mods","bugged","patch","update","quest","boss","build","skill",
    "skills","damage","weapon","weapons","level","tier","nerf","buff","meta","fps",
    "gpu","cpu","wiki","canon","mutation","mutate","mutated","gifting","pokemon",
    "minecraft","roblox","discord","guild","raid","loot","grind","respawn",
    "matchmaking","ranked","frank","vector","educated","material","materials",
    "texture","textures","node","nodes","ramp","shader","shaders","blender","mesh",
    "render","trade","trading","team","chapter","source","banned","ban","kick","kicked",
    "admin","admins","bot","bots","ping","pings","dm","dms","vc","nitro","boost","bake","deck"
  ]);

  const BAD_OPENER_SET = new Set([
    "is","are","was","were","be","been","being","and","but","or","nor","so","yet",
    "of","to","for","in","on","at","by","from","with","as","into","about","than",
    "then","because","though","although","while","which","whose","whom",
    "me","him","her","them","us","need","want","think","know","feel","like","get",
    "got","had","have","has","did","does","going","trying","looking","using","making"
  ]);

  const QUESTION_STARTER_SET = new Set([
    "what","how","why","who","where","when","do","does","did","can","could",
    "would","will","have","has","are","is","was","were","should"
  ]);

  const CONJ_SET = new Set([
    "and","but","so","because","or","which","though","while","especially"
  ]);

  function sat_quad_score(q4) {
    if (q4 === 0) return 0;
    let bonus = ilog2_q8(q4 + 1) * 3;
    if (bonus > 4200) bonus = 4200;
    return 4400 + bonus;
  }

  function sat_tri_score(t3) {
    if (t3 === 0) return 0;
    let bonus = ilog2_q8(t3 + 1) * 2;
    if (bonus > 1800) bonus = 1800;
    return 2800 + bonus;
  }

  // ---------------------------------------------------------------- Sharded Brain
  class WeaveChatBrain {
    constructor(manifest, shards) {
      this.manifest = manifest;
      this.shards = shards;
      this.shardDVs = shards.map((u8) => new DataView(u8.buffer, u8.byteOffset, u8.byteLength));
      this.sliceBytes = manifest.shardSliceBytes || SLICE_BYTES;

      this.words = new Array(VOCAB_SIZE);
      this.freq = new Uint32Array(VOCAB_SIZE);
      this.idfQ8 = new Uint16Array(VOCAB_SIZE);
      this.flags = new Uint16Array(VOCAB_SIZE);
      this.semPosLo = new Uint32Array(VOCAB_SIZE);
      this.semPosHi = new Uint32Array(VOCAB_SIZE);
      this.semNegLo = new Uint32Array(VOCAB_SIZE);
      this.semNegHi = new Uint32Array(VOCAB_SIZE);
      this.synLeft = new Uint32Array(VOCAB_SIZE);
      this.synRight = new Uint32Array(VOCAB_SIZE);
      this.wordToId = new Map();
      this.wordCount = 0;

      this._topicBonus = new Int32Array(VOCAB_SIZE);
      this._loadVocab();
      this.widDot = this.lookupWid(".");
      this.widExc = this.lookupWid("!");
    }

    _readU8(off) {
      const si = idiv(off, this.sliceBytes);
      const lo = off - si * this.sliceBytes;
      return this.shards[si][lo];
    }

    _readI8(off) {
      const v = this._readU8(off);
      return v >= 128 ? v - 256 : v;
    }

    _readU16(off) {
      const si = idiv(off, this.sliceBytes);
      const lo = off - si * this.sliceBytes;
      const sh = this.shards[si];
      if (lo + 2 <= sh.length) return this.shardDVs[si].getUint16(lo, true);
      return sh[lo] | (this._readU8(off + 1) << 8);
    }

    _readU32(off) {
      const si = idiv(off, this.sliceBytes);
      const lo = off - si * this.sliceBytes;
      const sh = this.shards[si];
      if (lo + 4 <= sh.length) return this.shardDVs[si].getUint32(lo, true);
      return (sh[lo] | (this._readU8(off + 1) << 8) |
             (this._readU8(off + 2) << 16) | (this._readU8(off + 3) << 24)) >>> 0;
    }

    _loadVocab() {
      this.words[WID_BOS] = "<BOS>";
      this.words[WID_EOS] = "<EOS>";
      let count = 2;
      for (let id = WID_FIRST; id < VOCAB_SIZE; id++) {
        const off = OFF_VOCAB + id * VOCAB_ENTRY_SZ;
        const c0 = this._readU8(off);
        if (c0 === 0) break;
        let w = "";
        for (let k = 0; k < 16; k++) {
          const ch = this._readU8(off + k);
          if (ch === 0) break;
          w += String.fromCharCode(ch);
        }
        this.words[id] = w;
        this.freq[id] = this._readU32(off + 16);
        this.idfQ8[id] = this._readU16(off + 20);
        this.flags[id] = this._readU16(off + 22);
        this.semPosLo[id] = this._readU32(off + 24);
        this.semPosHi[id] = this._readU32(off + 28);
        this.semNegLo[id] = this._readU32(off + 32);
        this.semNegHi[id] = this._readU32(off + 36);
        this.synLeft[id] = this._readU32(off + 40);
        this.synRight[id] = this._readU32(off + 44);
        this.wordToId.set(w, id);
        count++;
      }
      this.wordCount = count;
    }

    lookupWid(w) {
      if (!w || w.length === 0 || w.length > WORD_MAX_LEN) return -1;
      const v = this.wordToId.get(w);
      return v === undefined ? -1 : v;
    }

    hexAt(rawOffset, len) {
      let out = "";
      let off = rawOffset;
      if (off < 0) off = 0;
      if (off + len > BRAIN_TOTAL) off = BRAIN_TOTAL - len;
      for (let i = 0; i < len; i++) {
        const b = this._readU8(off + i);
        const h = b.toString(16).toUpperCase();
        out += (i > 0 ? " " : "") + (h.length < 2 ? "0" + h : h);
      }
      return out;
    }

    sampleQNeurons(textBytes) {
      const st = { lat_ca: 0n, prev_w: 0n, curr_w: 0n, prompt_h: 0n, role: 0, in_w: 0 };
      bs_reset(st);
      const n = textBytes.length;
      const bw = stats.bwIdx;
      const qn = stats.qnIdx;
      for (let i = 0; i < n; i++) {
        bs_adv(st, textBytes[i]);
        if (i === n - 1 || (i & 3) === 0) {
          compute_byte_idx(textBytes, i, st, bw, qn);
        }
      }
      if (n === 0) compute_byte_idx(textBytes, -1, st, bw, qn);
      for (let s = 0; s < NUM_SCALES; s++) {
        const qOff = qn[s] * 8;
        const fwd = this._readI8(qOff);
        const bwd = this._readI8(qOff + 1);
        const col = this._readI8(qOff + 4);
        const en = this._readU8(qOff + 5);
        stats.qnFwd[s] = fwd;
        stats.qnBwd[s] = bwd;
        stats.qnCollision[s] = col;
        const af = fwd < 0 ? -fwd : fwd;
        const ab = bwd < 0 ? -bwd : bwd;
        stats.qnAct[s] = af + ab + (en >> 2);
        stats.lastQnOffset = qOff;
        stats.lastByteWOffset = OFF_BYTE_W + bw[s] * NUM_CLASSES;
        stats.qnBytes += 8;
        stats.byteWBytes += 98;
        stats.totalBytes += 106;
      }
    }

    p6Query(isBwd, dom, w0, w1, w2, dst) {
      stats.braidProbes++;
      const nSets = isBwd ? P6B_SETS : P6F_SETS;
      const baseOff = isBwd ? OFF_P6B : OFF_P6F;
      const key = weave_braid_key(dom, w0, w1, w2, dst);
      const setIdx = Number(key % BigInt(nSets));
      let tag = Number((key >> 32n) & 0xFFFFFFFFn) >>> 0;
      if (tag === 0) tag = 1;
      const off = baseOff + setIdx * P6_WAYS * 8;
      if (isBwd) stats.lastPool6BOffset = off;
      else stats.lastPool6FOffset = off;
      stats.pool6Bytes += 32;
      stats.totalBytes += 32;

      const si = idiv(off, this.sliceBytes);
      const lo = off - si * this.sliceBytes;
      const sh = this.shards[si];
      if (lo + 32 <= sh.length) {
        const dv = this.shardDVs[si];
        for (let k = 0; k < P6_WAYS; k++) {
          const pos = lo + (k << 3);
          const hi32 = dv.getUint32(pos + 4, true);
          if (hi32 === tag) {
            const lo32 = dv.getUint32(pos, true);
            if (((lo32 >>> 16) & 0xFFFF) === dst) {
              if (dom === DOM_QUAD) stats.quadHits++;
              return lo32 & 0xFFFF;
            }
          }
        }
        return 0;
      }
      for (let k = 0; k < P6_WAYS; k++) {
        const eOff = off + (k << 3);
        const hi32 = this._readU32(eOff + 4);
        if (hi32 === tag) {
          const lo32 = this._readU32(eOff);
          if (((lo32 >>> 16) & 0xFFFF) === dst) {
            if (dom === DOM_QUAD) stats.quadHits++;
            return lo32 & 0xFFFF;
          }
        }
      }
      return 0;
    }

    _readAdjRow(baseOff, src, outDst, outCnt) {
      const off = baseOff + src * ADJ_K * 8;
      if (baseOff === OFF_P5) { stats.lastPool5Offset = off; stats.pool5Bytes += 512; }
      else if (baseOff === OFF_P9F) { stats.lastPool9FOffset = off; stats.pool9Bytes += 512; }
      else { stats.lastPool9BOffset = off; stats.pool9Bytes += 512; }
      stats.totalBytes += 512;

      const si = idiv(off, this.sliceBytes);
      const lo = off - si * this.sliceBytes;
      const sh = this.shards[si];
      let n = 0;
      if (lo + ADJ_K * 8 <= sh.length) {
        const dv = this.shardDVs[si];
        for (let k = 0; k < ADJ_K; k++) {
          const p = lo + (k << 3);
          const cnt = dv.getUint32(p + 4, true);
          if (cnt === 0) continue;
          outDst[n] = dv.getUint16(p, true);
          outCnt[n] = cnt;
          n++;
        }
        return n;
      }
      for (let k = 0; k < ADJ_K; k++) {
        const p = off + (k << 3);
        const cnt = this._readU32(p + 4);
        if (cnt === 0) continue;
        outDst[n] = this._readU16(p);
        outCnt[n] = cnt;
        n++;
      }
      return n;
    }

    _scoreFullCandidate(w, len, intent, pkw, nPkw, qPosLo, qPosHi, qNegLo, qNegHi, topicBonus) {
      if (len < 4) return { score: -99999999, quads: 0 };
      let gramTotal = 0;
      let semTotal = 0;
      let intentTotal = 0;
      let quads = 0, brokenSeams = 0;
      let semHits = 0, pkwHits = 0, realWords = 0, commas = 0;

      const startsQ = len >= 2 && w[1] >= WID_FIRST && QUESTION_STARTER_SET.has(this.words[w[1]]);
      const hasQ = (qPosLo | qPosHi | qNegLo | qNegHi) !== 0;

      for (let i = 1; i < len; i++) {
        const cur = w[i];
        if (cur === WID_EOS) break;
        if (cur < WID_FIRST) continue;
        const fl = this.flags[cur];
        const wd = this.words[cur];
        const isP = (fl & VF_PUNCT) !== 0;
        const isEndP = (fl & VF_END_PUNCT) !== 0;
        if (!isP) realWords++;
        if (wd === ",") commas++;
        if (wd === "?" && !startsQ) gramTotal -= 18000;

        if (BANNED_SET.has(wd)) gramTotal -= 40000;
        if (SLOPPY_SET.has(wd)) gramTotal -= 6500;
        if (i === 1 && BAD_OPENER_SET.has(wd)) gramTotal -= 35000;
        if (i === 1 && wd === "if") gramTotal -= 7500;
        if (wd === "lot") gramTotal -= 12000;

        const p1 = w[i - 1];
        const p2 = i >= 2 ? w[i - 2] : WID_BOS;
        const p3 = i >= 3 ? w[i - 3] : WID_BOS;

        const q4 = i >= 3 ? this.p6Query(false, DOM_QUAD, p3, p2, p1, cur) : 0;
        const t3 = i >= 2 ? this.p6Query(false, DOM_TRI, p2, p1, 0, cur) : 0;

        if (i >= 3) {
          if (q4 > 0) {
            gramTotal += sat_quad_score(q4) + 3800;
            quads++;
          } else if (t3 > 0) {
            gramTotal -= 8500;
            brokenSeams++;
          } else if (!isEndP) {
            gramTotal -= 28000;
            brokenSeams += 2;
          }
        } else if (i === 2) {
          if (t3 > 0) gramTotal += sat_tri_score(t3);
          else { gramTotal -= 22000; brokenSeams += 2; }
        }

        if (p1 >= WID_FIRST && (this.flags[p1] & VF_CONTENT) && (fl & VF_CONTENT) && q4 < 3) {
          gramTotal -= 7500;
        }

        if (i <= 2) {
          const ic = this.p6Query(false, DOM_INTENT, intent, p1, 0, cur);
          if (ic > 0) {
            const gc = this.p6Query(false, DOM_INTENT, INTENT_GENERAL, p1, 0, cur);
            let lift = ilog2_q8(ic + 1) * 3 - ilog2_q8(gc + 1);
            if (lift < 0) lift = 0;
            let isc = lift * (nPkw === 0 ? 7 : 3);
            if (isc > 16000) isc = 16000;
            intentTotal += isc;
          }
        }

        if (p1 >= WID_FIRST) {
          const sc = swar_syn_compat(this.synRight[p1], this.synLeft[cur]);
          gramTotal += sc * 75;
        }

        let isPkw = false;
        for (let a = 0; a < nPkw; a++) if (pkw[a] === cur) { isPkw = true; break; }
        if (isPkw) {
          let seenBefore = false;
          for (let j = 1; j < i; j++) if (w[j] === cur) { seenBefore = true; break; }
          if (!seenBefore) { semTotal += 9500; pkwHits++; semHits++; }
        } else if (fl & VF_CONTENT) {
          let seenBefore = false;
          for (let j = 1; j < i; j++) if (w[j] === cur) { seenBefore = true; break; }
          if (!seenBefore) {
            if (topicBonus[cur] >= 500) {
              let tb = topicBonus[cur] * 6;
              if (tb > 13000) tb = 13000;
              semTotal += tb;
              semHits++;
            }
            const dot = hasQ ? swar_sem_dot_parts(
              qPosLo, qPosHi, qNegLo, qNegHi,
              this.semPosLo[cur], this.semPosHi[cur], this.semNegLo[cur], this.semNegHi[cur]
            ) : 0;
            if (dot >= 6) {
              let ds = dot * 300;
              if (ds > 4500) ds = 4500;
              semTotal += ds;
            }
          }
          if (GENERIC_FILLER_SET.has(wd) && topicBonus[cur] === 0) gramTotal -= 3500;
          if (DISCORD_BLEED_SET.has(wd) && topicBonus[cur] === 0) gramTotal -= 8500;
        }

        for (let j = 1; j < i; j++) {
          if (w[j] === cur && (fl & VF_CONTENT)) gramTotal -= 22000;
          if (w[j - 1] === p1 && w[j] === cur) gramTotal -= 40000;
        }
      }

      if (realWords < 3) return { score: -99999999, quads: 0 };
      if (realWords < 4 && nPkw > 0) return { score: -99999999, quads: 0 };

      let lastIdx = len - 1;
      while (lastIdx > 1 && (w[lastIdx] === WID_EOS || (w[lastIdx] >= WID_FIRST && (this.flags[w[lastIdx]] & VF_PUNCT)))) {
        lastIdx--;
      }
      let endBonus = 0;
      if (lastIdx >= 1 && w[lastIdx] >= WID_FIRST) {
        const lw = this.words[w[lastIdx]];
        if ((this.flags[w[lastIdx]] & VF_DANGLING) || DANGLING_SET.has(lw)) endBonus -= 65000;
        const e1 = w[lastIdx];
        const e2 = lastIdx >= 2 ? w[lastIdx - 1] : WID_BOS;
        const e3 = lastIdx >= 3 ? w[lastIdx - 2] : WID_BOS;
        let eq4 = this.p6Query(false, DOM_QUAD, e3, e2, e1, WID_EOS);
        let et3 = this.p6Query(false, DOM_TRI, e2, e1, 0, WID_EOS);
        if (this.widDot >= WID_FIRST) {
          const dq = this.p6Query(false, DOM_QUAD, e3, e2, e1, this.widDot);
          const dt = this.p6Query(false, DOM_TRI, e2, e1, 0, this.widDot);
          if (dq > eq4) eq4 = dq;
          if (dt > et3) et3 = dt;
        }
        if (this.widExc >= WID_FIRST) {
          const xq = this.p6Query(false, DOM_QUAD, e3, e2, e1, this.widExc);
          const xt = this.p6Query(false, DOM_TRI, e2, e1, 0, this.widExc);
          if (xq > eq4) eq4 = xq;
          if (xt > et3) et3 = xt;
        }
        if (eq4 > 0) endBonus += sat_quad_score(eq4) + 5500;
        else if (et3 > 0) endBonus += sat_tri_score(et3) + 2500;
        else endBonus -= 18000;
      }

      let norm = idiv(gramTotal, realWords + 1);
      if (realWords >= 4) {
        const qPct = idiv(quads * 100, realWords - 2);
        norm += qPct * 85;
      }
      if (semTotal > 28000) semTotal = 28000;
      norm += idiv(semTotal * 2, 5);
      norm += nPkw === 0 ? idiv(intentTotal, 2) : idiv(intentTotal, 5);
      norm += idiv(endBonus, 3);

      if (realWords >= 4 && realWords <= 11) norm += 3800;
      else if (realWords === 3 && nPkw === 0) norm += 3600;
      else if (realWords > 11) norm -= (realWords - 11) * 1500;
      if (commas > 0 && nPkw > 0) norm -= commas * 1400;
      else if (commas > 1) norm -= (commas - 1) * 3800;
      if (brokenSeams > 0) norm -= brokenSeams * 14000;

      if (startsQ && intent !== INTENT_GREETING && intent !== INTENT_WELLBEING) norm -= 4800;
      const needsTopic = nPkw > 0 && intent !== INTENT_GREETING && intent !== INTENT_WELLBEING;
      if (needsTopic && semHits === 0) norm -= 24000;
      if (needsTopic && semHits >= 2) norm += 2200;
      if (needsTopic && pkwHits > 0) norm += 1200;

      return { score: norm, quads: quads };
    }

    _expandForward(prefix, prefLen, maxTotal, intent, pkw, nPkw, anchors, nAnc,
                   qPosLo, qPosHi, qNegLo, qNegHi, topicBonus, temp, rngBox) {
      const BW = 16;
      let beams = [{ w: prefix.slice(), len: prefLen, score: 0, ended: false, quads: 0 }];
      const finished = [];
      const limit = maxTotal > 16 ? 16 : (maxTotal < 8 ? 13 : maxTotal);
      const hasQ = (qPosLo | qPosHi | qNegLo | qNegHi) !== 0;

      const rowDst = new Uint16Array(ADJ_K);
      const rowCnt = new Uint32Array(ADJ_K);
      const candW = new Uint16Array(160);
      const candCnt = new Uint32Array(160);
      const cId = new Int32Array(24);
      const cSc = new Array(24);
      const extras = new Uint16Array(36);
      let nEx = 0;
      extras[nEx++] = WID_EOS;
      for (let a = 0; a < nPkw && nEx < 36; a++) extras[nEx++] = pkw[a];
      for (let a = 0; a < nAnc && nEx < 36; a++) extras[nEx++] = anchors[a];
      const minEosLen = nPkw === 0 ? 4 : 5;

      for (let step = prefLen; step < limit; step++) {
        const nextb = [];
        for (let b = 0; b < beams.length; b++) {
          const bm = beams[b];
          if (bm.ended) continue;
          const p1 = bm.w[bm.len - 1];
          const p2 = bm.len >= 2 ? bm.w[bm.len - 2] : WID_BOS;
          const p3 = bm.len >= 3 ? bm.w[bm.len - 3] : WID_BOS;
          const p1Punct = p1 >= WID_FIRST && (this.flags[p1] & VF_PUNCT) !== 0;
          const p1Comma = p1 >= WID_FIRST && this.words[p1] === ",";
          const startsQ = bm.len >= 2 && bm.w[1] >= WID_FIRST && QUESTION_STARTER_SET.has(this.words[bm.w[1]]);

          const nRow = this._readAdjRow(OFF_P9F, p1, rowDst, rowCnt);
          let nCand = 0;
          for (let k = 0; k < nRow; k++) {
            candW[nCand] = rowDst[k];
            candCnt[nCand] = rowCnt[k];
            nCand++;
          }
          for (let e = 0; e < nEx && nCand < 160; e++) {
            const ew = extras[e];
            let exists = false;
            for (let j = 0; j < nCand; j++) if (candW[j] === ew) { exists = true; break; }
            if (!exists) {
              if (ew === WID_EOS || this.p6Query(false, DOM_TRI, p2, p1, 0, ew) > 0 ||
                  (bm.len >= 3 && this.p6Query(false, DOM_QUAD, p3, p2, p1, ew) > 0)) {
                candW[nCand] = ew;
                candCnt[nCand] = 4;
                nCand++;
              }
            }
          }
          if (b < 4 && bm.len >= 3 && nCand < 156 &&
              ((p2 >= WID_FIRST && (this.flags[p2] & VF_CONTENT)) ||
               (p1 >= WID_FIRST && (this.flags[p1] & VF_CONTENT)) ||
               nPkw === 0)) {
            for (let vw = WID_FIRST; vw < 2400 && nCand < 160; vw++) {
              const qv = this.p6Query(false, DOM_QUAD, p3, p2, p1, vw);
              if (qv === 0) continue;
              let exists = false;
              for (let j = 0; j < nCand; j++) if (candW[j] === vw) { exists = true; break; }
              if (!exists) {
                candW[nCand] = vw;
                candCnt[nCand] = qv + 4;
                nCand++;
              }
            }
          }

          let nc = 0;
          for (let k = 0; k < nCand; k++) {
            const dw = candW[k];
            if (dw === WID_BOS) continue;
            if (dw === WID_EOS && bm.len < minEosLen) continue;
            const fl = dw >= WID_FIRST ? this.flags[dw] : 0;
            const wd = dw >= WID_FIRST ? this.words[dw] : "";
            const isP = (fl & VF_PUNCT) !== 0;
            const isE = (fl & VF_END_PUNCT) !== 0;
            const isComma = wd === ",";
            if (isP && (bm.len <= 2 || p1Punct)) continue;
            if (isE && bm.len < minEosLen) continue;
            if (wd === "?" && !startsQ) continue;
            if (isComma && bm.len >= 10) continue;
            if ((dw === WID_EOS || isE) && p1 >= WID_FIRST &&
                ((this.flags[p1] & VF_DANGLING) || DANGLING_SET.has(this.words[p1]))) continue;
            if (dw >= WID_FIRST && BANNED_SET.has(wd)) continue;
            if (bm.len === 1 && dw >= WID_FIRST && (BAD_OPENER_SET.has(wd) || wd === "if")) continue;
            if (dw >= WID_FIRST && wd === "lot") continue;

            let repBi = false;
            for (let r = 1; r < bm.len; r++) {
              if (bm.w[r - 1] === p1 && bm.w[r] === dw) { repBi = true; break; }
            }
            if (repBi) continue;

            let s = ilog2_q8(candCnt[k] + 1) * 2;
            if (dw >= WID_FIRST && SLOPPY_SET.has(wd)) s -= 5500;
            if (isComma && nPkw > 0) s -= 2200;

            const q4 = bm.len >= 3 ? this.p6Query(false, DOM_QUAD, p3, p2, p1, dw) : 0;
            const t3 = this.p6Query(false, DOM_TRI, p2, p1, 0, dw);
            if (bm.len >= 3) {
              if (q4 > 0) s += sat_quad_score(q4) + 4200;
              else if (dw === WID_EOS || isE) {
                if (t3 > 0) s += sat_tri_score(t3);
                else continue;
              } else continue;
            } else {
              if (t3 > 0) s += sat_tri_score(t3);
              else if (bm.len >= 2 && !isE && dw !== WID_EOS) continue;
            }
            if (p1Comma && dw >= WID_FIRST && CONJ_SET.has(wd) && (q4 > 0 || t3 > 0)) s += 800;

            if (p1 >= WID_FIRST && (this.flags[p1] & VF_CONTENT) && (fl & VF_CONTENT) && q4 < 3) {
              s -= 7500;
            }

            if (bm.len <= 2) {
              const ic = this.p6Query(false, DOM_INTENT, intent, p1, 0, dw);
              if (ic > 0) {
                let isc = ilog2_q8(ic + 1) * (nPkw === 0 ? 9 : 5);
                if (isc > 11000) isc = 11000;
                s += isc;
              }
            }

            let seen = 0;
            for (let r = 1; r < bm.len; r++) if (bm.w[r] === dw) seen++;
            if (seen === 0) {
              let isPkw = false;
              for (let pa = 0; pa < nPkw; pa++) if (pkw[pa] === dw) { isPkw = true; break; }
              if (isPkw) s += 5200;
              if (fl & VF_CONTENT) {
                if (topicBonus[dw] > 0) {
                  let tb = topicBonus[dw] * 4;
                  if (tb > 9500) tb = 9500;
                  s += tb;
                }
                const dot = hasQ ? swar_sem_dot_parts(
                  qPosLo, qPosHi, qNegLo, qNegHi,
                  this.semPosLo[dw], this.semPosHi[dw], this.semNegLo[dw], this.semNegHi[dw]
                ) : 0;
                if (dot >= 5) {
                  let ds = dot * 300;
                  if (ds > 4500) ds = 4500;
                  s += ds;
                }
                if (GENERIC_FILLER_SET.has(wd) && topicBonus[dw] === 0 && !isPkw) s -= 3200;
                if (DISCORD_BLEED_SET.has(wd) && topicBonus[dw] === 0 && !isPkw) s -= 8500;
              }
            } else {
              s -= (fl & VF_CONTENT) ? 24000 : 5500;
            }

            if (dw === WID_EOS || isE) {
              if (q4 > 0) s += (bm.len >= 6 && bm.len <= 15) ? 9500 : 5500;
              else if (t3 > 0) s += (bm.len >= 6 && bm.len <= 15) ? 6500 : 3500;
              else s -= 12000;
            }

            if (temp > 1) {
              rngBox.v = splitmix64(rngBox.v);
              const mod = BigInt(temp * 26 + 1);
              s += Number(rngBox.v % mod) - temp * 13;
            }

            if (nc < 24 || s > cSc[nc - 1]) {
              let pos = nc < 24 ? nc++ : 23;
              while (pos > 0 && s > cSc[pos - 1]) {
                cSc[pos] = cSc[pos - 1];
                cId[pos] = cId[pos - 1];
                pos--;
              }
              cSc[pos] = s;
              cId[pos] = dw;
            }
          }

          const keep = nc < 4 ? nc : 4;
          for (let c = 0; c < keep; c++) {
            const dw = cId[c];
            const nw = bm.w.slice();
            let nlen = bm.len;
            let ended = false;
            if (dw === WID_EOS) {
              ended = true;
            } else {
              nw.push(dw);
              nlen++;
              if (dw >= WID_FIRST && (this.flags[dw] & VF_END_PUNCT) && nlen >= 5) ended = true;
            }
            const cand = { w: nw, len: nlen, score: bm.score + cSc[c], ended: ended, quads: 0 };
            if (ended) {
              const ev = this._scoreFullCandidate(
                cand.w, cand.len, intent, pkw, nPkw,
                qPosLo, qPosHi, qNegLo, qNegHi, topicBonus
              );
              cand.score = ev.score;
              cand.quads = ev.quads;
              if (finished.length < 32) {
                finished.push(cand);
                let p = finished.length - 1;
                while (p > 0 && finished[p].score > finished[p - 1].score) {
                  const tmp = finished[p]; finished[p] = finished[p - 1]; finished[p - 1] = tmp; p--;
                }
              } else if (cand.score > finished[31].score) {
                finished[31] = cand;
                let p = 31;
                while (p > 0 && finished[p].score > finished[p - 1].score) {
                  const tmp = finished[p]; finished[p] = finished[p - 1]; finished[p - 1] = tmp; p--;
                }
              }
              continue;
            }
            if (nextb.length < BW) {
              nextb.push(cand);
              let p = nextb.length - 1;
              while (p > 0 && nextb[p].score > nextb[p - 1].score) {
                const tmp = nextb[p]; nextb[p] = nextb[p - 1]; nextb[p - 1] = tmp; p--;
              }
            } else if (cand.score > nextb[BW - 1].score) {
              nextb[BW - 1] = cand;
              let p = BW - 1;
              while (p > 0 && nextb[p].score > nextb[p - 1].score) {
                const tmp = nextb[p]; nextb[p] = nextb[p - 1]; nextb[p - 1] = tmp; p--;
              }
            }
          }
        }
        if (nextb.length === 0) break;
        beams = nextb;
      }

      let best = { w: [WID_BOS], len: 1, score: -999999999, ended: false, quads: 0 };
      for (let f = 0; f < finished.length; f++) {
        if (finished[f].score > best.score) best = finished[f];
      }
      for (let b = 0; b < beams.length; b++) {
        const ev = this._scoreFullCandidate(
          beams[b].w, beams[b].len, intent, pkw, nPkw,
          qPosLo, qPosHi, qNegLo, qNegHi, topicBonus
        );
        const sc = ev.score - 18000;
        if (sc > best.score) {
          best = { w: beams[b].w, len: beams[b].len, score: sc, ended: false, quads: ev.quads };
        }
      }
      return best;
    }

    _buildBackwardPrefixes(anc, intent, pkw, nPkw, topicBonus, maxOut) {
      let cur = [{ r: [anc], len: 1, sc: 0 }];
      const done = [];
      const rowDst = new Uint16Array(ADJ_K);
      const rowCnt = new Uint32Array(ADJ_K);
      const bcand = new Uint16Array(80);
      const bcnt = new Uint32Array(80);
      const cid = new Int32Array(16);
      const csc = new Array(16);

      for (let step = 0; step < 6; step++) {
        const nxt = [];
        for (let b = 0; b < cur.length; b++) {
          const cb = cur[b];
          const wCur = cb.r[cb.len - 1];
          const wNxt = cb.len >= 2 ? cb.r[cb.len - 2] : WID_EOS;
          const wNxt2 = cb.len >= 3 ? cb.r[cb.len - 3] : WID_EOS;
          const nRow = this._readAdjRow(OFF_P9B, wCur, rowDst, rowCnt);

          let nbCand = 0;
          for (let k = 0; k < nRow; k++) {
            bcand[nbCand] = rowDst[k];
            bcnt[nbCand] = rowCnt[k];
            nbCand++;
          }
          for (let pa = 0; pa < nPkw && nbCand < 80; pa++) {
            const kw = pkw[pa];
            let exists = false;
            for (let j = 0; j < nbCand; j++) if (bcand[j] === kw) { exists = true; break; }
            if (!exists) {
              if (cb.len < 2 || this.p6Query(true, DOM_BWD_TRI, wCur, wNxt, 0, kw) > 0) {
                bcand[nbCand] = kw;
                bcnt[nbCand] = 6;
                nbCand++;
              }
            }
          }

          let m = 0;
          for (let k = 0; k < nbCand; k++) {
            const pw = bcand[k];
            if (pw === WID_EOS) continue;
            if (pw === WID_BOS) {
              if (wCur >= WID_FIRST && (BAD_OPENER_SET.has(this.words[wCur]) || this.words[wCur] === "if")) continue;
              let s = ilog2_q8(bcnt[k] + 1) * 3 + 3000;
              if (cb.len >= 2) {
                const ft3 = this.p6Query(false, DOM_TRI, WID_BOS, wCur, 0, wNxt);
                if (ft3 === 0) continue;
                s += sat_tri_score(ft3);
              }
              if (cb.len >= 3) {
                const fq4 = this.p6Query(false, DOM_QUAD, WID_BOS, wCur, wNxt, wNxt2);
                if (fq4 === 0) continue;
                s += sat_quad_score(fq4) + 2500;
              }
              const ic = this.p6Query(false, DOM_INTENT, intent, WID_BOS, 0, wCur);
              if (ic > 0) {
                let isc = ilog2_q8(ic + 1) * 4;
                if (isc > 5500) isc = 5500;
                s += isc;
              }
              const fin = { r: cb.r.slice(), len: cb.len, sc: idiv(cb.sc + s, cb.len + 1) };
              if (done.length < 32) {
                done.push(fin);
                let p = done.length - 1;
                while (p > 0 && done[p].sc > done[p - 1].sc) {
                  const tmp = done[p]; done[p] = done[p - 1]; done[p - 1] = tmp; p--;
                }
              } else if (fin.sc > done[31].sc) {
                done[31] = fin;
                let p = 31;
                while (p > 0 && done[p].sc > done[p - 1].sc) {
                  const tmp = done[p]; done[p] = done[p - 1]; done[p - 1] = tmp; p--;
                }
              }
              continue;
            }
            if (cb.len >= 5) continue;
            if (pw >= WID_FIRST) {
              const wpw = this.words[pw];
              if ((this.flags[pw] & VF_PUNCT) || BANNED_SET.has(wpw) ||
                  DISCORD_BLEED_SET.has(wpw) || wpw === "lot") continue;
            }
            let dup = false;
            for (let j = 0; j < cb.len; j++) if (cb.r[j] === pw) { dup = true; break; }
            if (dup) continue;

            let s = ilog2_q8(bcnt[k] + 1) * 2;
            if (pw >= WID_FIRST && SLOPPY_SET.has(this.words[pw])) s -= 5500;
            for (let pa = 0; pa < nPkw; pa++) if (pkw[pa] === pw) s += 5500;
            if (pw >= WID_FIRST && topicBonus[pw] >= 500) s += 3200;

            if (cb.len >= 2) {
              const bt = this.p6Query(true, DOM_BWD_TRI, wCur, wNxt, 0, pw);
              if (bt === 0) continue;
              s += sat_tri_score(bt);
            }
            if (cb.len >= 3) {
              const fq4 = this.p6Query(false, DOM_QUAD, pw, wCur, wNxt, wNxt2);
              if (fq4 === 0) continue;
              s += sat_quad_score(fq4) + 2500;
            }
            if (m < 16 || s > csc[m - 1]) {
              let p = m < 16 ? m++ : 15;
              while (p > 0 && s > csc[p - 1]) { csc[p] = csc[p - 1]; cid[p] = cid[p - 1]; p--; }
              csc[p] = s; cid[p] = pw;
            }
          }

          const keep = m < 5 ? m : 5;
          for (let c = 0; c < keep; c++) {
            const nr = cb.r.slice();
            nr.push(cid[c]);
            const nb = { r: nr, len: cb.len + 1, sc: cb.sc + csc[c] };
            const navg = idiv(nb.sc, nb.len);
            if (nxt.length < 24) {
              nxt.push(nb);
              let p = nxt.length - 1;
              while (p > 0 && navg > idiv(nxt[p - 1].sc, nxt[p - 1].len)) {
                const tmp = nxt[p]; nxt[p] = nxt[p - 1]; nxt[p - 1] = tmp; p--;
              }
            } else if (navg > idiv(nxt[23].sc, nxt[23].len)) {
              nxt[23] = nb;
              let p = 23;
              while (p > 0 && navg > idiv(nxt[p - 1].sc, nxt[p - 1].len)) {
                const tmp = nxt[p]; nxt[p] = nxt[p - 1]; nxt[p - 1] = tmp; p--;
              }
            }
          }
        }
        if (nxt.length === 0) break;
        cur = nxt;
      }

      const out = [];
      for (let b = 0; b < done.length && out.length < maxOut; b++) {
        const L = done[b].len;
        const cand = new Array(L + 1);
        cand[0] = WID_BOS;
        for (let i = 0; i < L; i++) cand[1 + i] = done[b].r[L - 1 - i];
        let okPref = true;
        for (let i = 2; i <= L; i++) {
          if (this.p6Query(false, DOM_TRI, cand[i - 2], cand[i - 1], 0, cand[i]) === 0) {
            okPref = false;
            break;
          }
        }
        if (!okPref) continue;
        stats.bwdCollisions++;
        out.push(cand);
      }
      return out;
    }

    _formatBeam(best) {
      let outLen = best.len;
      while (outLen > 4) {
        const last = best.w[outLen - 1];
        if (last >= WID_FIRST && (this.flags[last] & VF_END_PUNCT)) break;
        if (last >= WID_FIRST && ((this.flags[last] & VF_DANGLING) || this.words[last] === ",")) outLen--;
        else break;
      }
      let out = "";
      let first = true;
      let capNext = true;
      for (let i = 1; i < outLen; i++) {
        const wid = best.w[i];
        if (wid < WID_FIRST) continue;
        const wd = this.words[wid];
        if (!wd) continue;
        const punct = (this.flags[wid] & VF_PUNCT) !== 0;
        if (!first && !punct) out += " ";
        if (capNext || wd === "i" || (wd.length >= 2 && wd.charCodeAt(0) === 105 && wd.charCodeAt(1) === 39)) {
          const c0 = wd.charCodeAt(0);
          const up = (c0 >= 97 && c0 <= 122) ? String.fromCharCode(c0 - 32) : wd.charAt(0);
          out += up + wd.slice(1);
          capNext = false;
        } else {
          out += wd;
        }
        if (this.flags[wid] & VF_END_PUNCT) capNext = true;
        first = false;
      }
      if (outLen > 1 && best.w[outLen - 1] >= WID_FIRST && !(this.flags[best.w[outLen - 1]] & VF_END_PUNCT)) {
        out += ".";
      }
      return out;
    }

    *chatReplySteps(prompt, maxWords, temp, seed, prevPrompt) {
      const pBytes = encodeAscii(prompt);
      this.sampleQNeurons(pBytes);
      const ptoks = tokenize_line(pBytes, 32);
      const intent = classify_intent(ptoks);
      stats.lastIntent = INTENT_NAMES[intent] || "GENERAL";

      const pkw = [];
      const qAcc = new Int32Array(64);
      for (let i = 0; i < ptoks.length; i++) {
        const wid = this.lookupWid(ptoks[i]);
        if (wid >= WID_FIRST && (this.flags[wid] & VF_CONTENT) && pkw.length < 16) {
          if (ptoks[i] === "tell" || ptoks[i] === "new") continue;
          pkw.push(wid);
          const spLo = this.semPosLo[wid], spHi = this.semPosHi[wid];
          const snLo = this.semNegLo[wid], snHi = this.semNegHi[wid];
          for (let b = 0; b < 32; b++) {
            const m = 1 << b;
            if (spLo & m) qAcc[b] += 2;
            else if (snLo & m) qAcc[b] -= 2;
            if (spHi & m) qAcc[b + 32] += 2;
            else if (snHi & m) qAcc[b + 32] -= 2;
          }
        }
      }
      if ((intent === INTENT_GREETING || intent === INTENT_WELLBEING) &&
          pkw.length === 1 && this.words[pkw[0]] === "today") {
        pkw.length = 0;
        qAcc.fill(0);
      }

      // Optional multi-turn decayed SWAR context (only when browser passes prior turn!)
      if (prevPrompt && pkw.length === 0 && intent !== INTENT_GREETING && intent !== INTENT_WELLBEING) {
        const prevToks = tokenize_line(encodeAscii(prevPrompt), 16);
        for (let i = 0; i < prevToks.length && pkw.length < 4; i++) {
          const wid = this.lookupWid(prevToks[i]);
          if (wid >= WID_FIRST && (this.flags[wid] & VF_CONTENT)) {
            if (prevToks[i] === "tell" || prevToks[i] === "new") continue;
            pkw.push(wid);
            const spLo = this.semPosLo[wid], spHi = this.semPosHi[wid];
            const snLo = this.semNegLo[wid], snHi = this.semNegHi[wid];
            for (let b = 0; b < 32; b++) {
              const m = 1 << b;
              if (spLo & m) qAcc[b] += 1;
              else if (snLo & m) qAcc[b] -= 1;
              if (spHi & m) qAcc[b + 32] += 1;
              else if (snHi & m) qAcc[b + 32] -= 1;
            }
          }
        }
      }

      let qPosLo = 0, qPosHi = 0, qNegLo = 0, qNegHi = 0;
      for (let b = 0; b < 32; b++) {
        if (qAcc[b] > 0) qPosLo |= (1 << b);
        else if (qAcc[b] < 0) qNegLo |= (1 << b);
        if (qAcc[b + 32] > 0) qPosHi |= (1 << b);
        else if (qAcc[b + 32] < 0) qNegHi |= (1 << b);
      }
      qPosLo = qPosLo >>> 0; qPosHi = qPosHi >>> 0;
      qNegLo = qNegLo >>> 0; qNegHi = qNegHi >>> 0;

      const topicBonus = this._topicBonus;
      topicBonus.fill(0);
      const logN = ilog2_q8(45000000);
      const rowDst = new Uint16Array(ADJ_K);
      const rowCnt = new Uint32Array(ADJ_K);

      for (let a = 0; a < pkw.length; a++) {
        const sf = this.freq[pkw[a]];
        if (sf === 0) continue;
        const logSf = ilog2_q8(sf + 1);
        const nRow = this._readAdjRow(OFF_P5, pkw[a], rowDst, rowCnt);
        for (let k = 0; k < nRow; k++) {
          const cnt = rowCnt[k];
          if (cnt < 2) continue;
          const dw = rowDst[k];
          if (dw < WID_FIRST || !(this.flags[dw] & VF_CONTENT)) continue;
          const wdw = this.words[dw];
          if (BANNED_SET.has(wdw)) continue;
          let isPkw = false;
          for (let j = 0; j < pkw.length; j++) if (pkw[j] === dw) { isPkw = true; break; }
          if (!isPkw && (GENERIC_FILLER_SET.has(wdw) || DISCORD_BLEED_SET.has(wdw))) continue;
          const df = this.freq[dw];
          if (df < 8) continue;
          let pmi = ilog2_q8(cnt) + logN - logSf - ilog2_q8(df + 1);
          if (pmi <= 256) continue;
          if (pmi > 3200) pmi = 3200;
          topicBonus[dw] += pmi;
        }
      }

      const anchors = new Uint16Array(16);
      const ancSc = new Int32Array(16);
      let nAnc = 0;
      for (let a = 0; a < pkw.length && nAnc < 6; a++) {
        const wp = this.words[pkw[a]];
        if (wp === "today" || wp === "feeling") continue;
        anchors[nAnc] = pkw[a];
        ancSc[nAnc] = 9000 - a * 200;
        nAnc++;
      }
      const hasQ = (qPosLo | qPosHi | qNegLo | qNegHi) !== 0;
      for (let wid = WID_FIRST; wid < this.wordCount; wid++) {
        if (!(this.flags[wid] & VF_CONTENT)) continue;
        const w = this.words[wid];
        if (BANNED_SET.has(w)) continue;
        let already = false;
        for (let pa = 0; pa < nAnc; pa++) if (anchors[pa] === wid) { already = true; break; }
        if (already) continue;
        if (GENERIC_FILLER_SET.has(w) || DISCORD_BLEED_SET.has(w)) continue;
        const tb = topicBonus[wid];
        const sd = hasQ ? swar_sem_dot_parts(
          qPosLo, qPosHi, qNegLo, qNegHi,
          this.semPosLo[wid], this.semPosHi[wid], this.semNegLo[wid], this.semNegHi[wid]
        ) : 0;
        if (tb <= 0 && sd < 9) continue;
        const eff = tb + (sd > 0 ? sd * 60 : 0);
        if (nAnc < 16) {
          let p = nAnc++;
          while (p > 0 && eff > ancSc[p - 1]) { ancSc[p] = ancSc[p - 1]; anchors[p] = anchors[p - 1]; p--; }
          ancSc[p] = eff; anchors[p] = wid;
        } else if (eff > ancSc[15]) {
          let p = 15;
          while (p > 0 && eff > ancSc[p - 1]) { ancSc[p] = ancSc[p - 1]; anchors[p] = anchors[p - 1]; p--; }
          ancSc[p] = eff; anchors[p] = wid;
        }
      }
      stats.lastAnchor = nAnc > 0 ? this.words[anchors[0]] : "-";
      yield { phase: "swar", intent: stats.lastIntent, anchor: stats.lastAnchor };

      const rngBox = { v: splitmix64(typeof seed === "bigint" ? seed : BigInt(seed || 20261226)) };
      let best = { w: [WID_BOS], len: 1, score: -999999999, ended: false, quads: 0 };

      // Route A: Direct Forward 4-Gram Weave from <BOS>
      const direct = this._expandForward(
        [WID_BOS], 1, maxWords, intent, pkw, pkw.length,
        anchors, nAnc, qPosLo, qPosHi, qNegLo, qNegHi, topicBonus, temp, rngBox
      );
      if (direct.score > best.score) best = direct;
      yield { phase: "routeA" };

      // Route C: Top learned DOM_INTENT 1-word openers
      const nBos = this._readAdjRow(OFF_P9F, WID_BOS, rowDst, rowCnt);
      const iopen = new Uint16Array(6);
      const iscore = new Array(6);
      let ni = 0;
      for (let k = 0; k < nBos; k++) {
        const w1 = rowDst[k];
        if (w1 < WID_FIRST) continue;
        const ww1 = this.words[w1];
        if (BAD_OPENER_SET.has(ww1) || BANNED_SET.has(ww1)) continue;
        const ic = this.p6Query(false, DOM_INTENT, intent, WID_BOS, 0, w1);
        if (ic < 4) continue;
        const sc = ilog2_q8(ic + 1) * 8 - (ilog2_q8(this.freq[w1] + 1) >> 1);
        if (ni < 6 || sc > iscore[5]) {
          let p = ni < 6 ? ni++ : 5;
          while (p > 0 && sc > iscore[p - 1]) { iscore[p] = iscore[p - 1]; iopen[p] = iopen[p - 1]; p--; }
          iscore[p] = sc; iopen[p] = w1;
        }
      }
      for (let k = 0; k < ni; k++) {
        const ib = this._expandForward(
          [WID_BOS, iopen[k]], 2, maxWords, intent, pkw, pkw.length,
          anchors, nAnc, qPosLo, qPosHi, qNegLo, qNegHi, topicBonus, temp, rngBox
        );
        if (ib.score > best.score) best = ib;
      }
      yield { phase: "routeC" };

      // Route B: TRUE BIDIRECTIONAL WAVE COLLISION through Top-10 Semantic Anchors
      const maxAnc = nAnc < 10 ? nAnc : 10;
      for (let a = 0; a < maxAnc; a++) {
        const prefs = this._buildBackwardPrefixes(anchors[a], intent, pkw, pkw.length, topicBonus, 6);
        for (let p = 0; p < prefs.length; p++) {
          const collided = this._expandForward(
            prefs[p], prefs[p].length, maxWords, intent, pkw, pkw.length,
            anchors, nAnc, qPosLo, qPosHi, qNegLo, qNegHi, topicBonus, temp, rngBox
          );
          collided.score += 1200;
          if (collided.score > best.score) {
            best = collided;
            stats.lastAnchor = this.words[anchors[a]];
          }
        }
        yield { phase: "collision", anchorIdx: a, anchor: this.words[anchors[a]] };
      }

      const reply = this._formatBeam(best);
      this.sampleQNeurons(encodeAscii(reply));
      stats.lastQuadCount = best.quads || 0;
      stats.replies++;
      return reply;
    }

    chatReply(prompt, maxWords, temp, seed, prevPrompt) {
      const gen = this.chatReplySteps(prompt, maxWords, temp, seed, prevPrompt);
      let r = gen.next();
      while (!r.done) r = gen.next();
      return r.value;
    }
  }

  // ---------------------------------------------------------------- Browser & Node loaders
  async function inflateGzipBrowser(arrayBuffer) {
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([arrayBuffer]).stream().pipeThrough(ds);
    const ab = await new Response(stream).arrayBuffer();
    return new Uint8Array(ab);
  }

  async function loadBrainBrowser(baseDir, onProgress) {
    const dir = baseDir.endsWith("/") ? baseDir : baseDir + "/";
    const mRes = await fetch(dir + "manifest.json", { cache: "no-cache" });
    if (!mRes.ok) throw new Error("Failed to fetch manifest.json: HTTP " + mRes.status);
    const manifest = await mRes.json();
    const total = manifest.shards.length;
    const shards = new Array(total);
    let done = 0;
    const concurrency = 4;
    let nextIdx = 0;

    async function worker() {
      while (nextIdx < total) {
        const idx = nextIdx++;
        const s = manifest.shards[idx];
        const res = await fetch(dir + s.file);
        if (!res.ok) throw new Error("Failed to fetch " + s.file + ": HTTP " + res.status);
        const ab = await res.arrayBuffer();
        shards[idx] = await inflateGzipBrowser(ab);
        done++;
        if (onProgress) onProgress(done, total, s.file);
      }
    }

    const workers = [];
    for (let w = 0; w < concurrency; w++) workers.push(worker());
    await Promise.all(workers);
    return new WeaveChatBrain(manifest, shards);
  }

  function loadBrainNode(brainDir) {
    const fs = require("fs");
    const path = require("path");
    const zlib = require("zlib");
    const manifest = JSON.parse(fs.readFileSync(path.join(brainDir, "manifest.json"), "utf8"));
    const shards = manifest.shards.map((s) => {
      const gz = fs.readFileSync(path.join(brainDir, s.file));
      const raw = zlib.gunzipSync(gz);
      return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
    });
    return new WeaveChatBrain(manifest, shards);
  }

  const api = {
    Constants: {
      QNEURON_COUNT, BRAIN_TOTAL, SLICE_BYTES,
      OFF_NEURONS, OFF_BYTE_W, OFF_VOCAB, OFF_P5, OFF_P9F, OFF_P9B, OFF_P6F, OFF_P6B,
      NUM_SCALES, NUM_CLASSES, VOCAB_SIZE, ADJ_K, P6F_SETS, P6B_SETS,
      INTENT_NAMES
    },
    stats,
    resetStats,
    splitmix64,
    rotl64,
    ca_step_64,
    ca_mix_byte,
    weave_braid_key,
    swar_sem_dot,
    swar_syn_compat,
    ilog2_q8,
    tokenize_line,
    classify_intent,
    bs_reset,
    bs_adv,
    compute_byte_idx,
    WeaveChatBrain,
    loadBrainBrowser,
    loadBrainNode
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.WeaveChatBrain = api;
})(typeof window !== "undefined" ? window : globalThis);
