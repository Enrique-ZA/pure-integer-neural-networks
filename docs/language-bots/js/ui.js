/*
 * ui.js -- HUD, live plots, pure-integer inspector, dictionary, controls and
 * the real-time simulation loop. Metrics are display-only; the bots' brains
 * never see a float.
 */
(function (global) {
  "use strict";
  const L = global.LanguageBots;
  const P = global.PureIntBrain;
  const $ = (id) => document.getElementById(id);

  const state = {
    worldIdx: 3, seed: L.WORLD_SEEDS[3], iterated: true,
    speed: "live", playing: true, examMode: false, manual: false,
    hudVisible: true, inspectorVisible: false, finished: false
  };
  let sim = null;
  let scene = null;
  let frame = 0;
  let lastT = performance.now();
  let examTimer = 0;
  let lastInspector = 0;
  let lastCreditSeen = -1;
  let toastTimer = 0;

  function pad2(n) { return (n < 10 ? "0" : "") + n; }

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
  }

  // ------------------------------------------------------------ sim lifecycle
  function createSim() {
    sim = new L.LanguageSim(state.seed, state.iterated);
    state.finished = false;
    examTimer = 0;
    P.resetStats();
    if (scene) { scene.stageHold = 0; scene.highlightObject(-1); scene.resync(); scene.syncExamRims(sim); }
    updateHud(true);
    updateInspector(true);
  }

  function initScene() {
    scene = new global.LanguageScene($("stage3d"), {
      isExam: (id) => !!(sim && sim.isExam[id]),
      onPick: (id) => pickObject(id)
    });
    global.addEventListener("resize", () => scene.resize());
  }

  function pickObject(id) {
    if (!sim) return;
    sim.stageObjId = id;
    sim.stageIsExam = !!sim.isExam[id];
    sim.speakGreedy(id, sim.stageMsg);
    sim.stageGuessId = sim.listenGreedy(sim.stageMsg);
    sim.stageCorrect = sim.stageGuessId === id;
    scene.stageOverrideId = id;
    scene.stageHold = 4;
    scene.highlightObject(id);
    toast((sim.stageIsExam ? "UNSEEN EXAM: " : "OBJECT: ") + L.objectName(id) + "  ->  Blue [" + L.symbolCode(sim.stageMsg) + "]  ->  Orange: "
      + L.objectName(sim.stageGuessId) + (sim.stageCorrect ? "  (CORRECT)" : "  (MISS)"));
  }

  // ------------------------------------------------------------ HUD
  function phaseText() {
    if (sim.finished) return "CONVERGED";
    if (sim.inTransmission) return "50% BOTTLENECK TRANSMISSION";
    if (sim.roundInGen < sim.warmupOrange) return "ORANGE WARMUP";
    return "TRAINING";
  }

  function updateHud(force) {
    if (!sim) return;
    $("stGen").textContent = sim.iterated ? (sim.generation + " / " + L.MAX_GENERATIONS) : ("BASELINE " + sim.totalRounds + " / " + L.BASELINE_ROUNDS);
    $("stPhase").textContent = phaseText();
    $("stTrain").textContent = sim.lastTrainAcc.toFixed(1) + "%";
    $("stExam").textContent = sim.lastExamAcc.toFixed(1) + "% (" + Math.round(sim.lastExamAcc * L.EXAM_COUNT / 100) + "/20)";
    $("stPb").textContent = sim.lastPhrasebookAcc.toFixed(1) + "%";
    $("stTop").textContent = sim.lastTopSim.toFixed(3);
    $("stSentence").innerHTML = Array.from(sim.stageMsg).map((sym) =>
      '<i style="font-style:normal;color:#' + (L.SYMBOL_COLORS[sym] >>> 0).toString(16).padStart(6, "0") + '">' + L.SYMBOL_TAGS[sym] + "</i>").join(" \u00b7 ");
    $("stTanh").textContent = P.stats.tanh.toLocaleString();
    $("stExp").textContent = P.stats.exp.toLocaleString();
    $("stQ15").textContent = P.stats.q15.toLocaleString();
    const pill = $("phasePill");
    pill.textContent = (sim.iterated ? "GEN " + pad2(sim.generation) + "/" + L.MAX_GENERATIONS : "BASELINE " + sim.totalRounds)
      + " \u00b7 " + (sim.inTransmission ? "50% BOTTLENECK TRANSMISSION"
        : sim.finished ? "CONVERGED (EXAM " + Math.round(sim.lastExamAcc) + "%)" : "TRAINING");
    pill.style.color = sim.finished ? "#ffd25a" : (sim.inTransmission ? "#c79bff" : "#50f5b9");
    drawPlot();
    void force;
  }

  function drawPlot() {
    const cv = $("plot");
    const g = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    g.clearRect(0, 0, w, h);
    g.strokeStyle = "rgba(63,140,255,.18)";
    g.beginPath();
    for (let i = 1; i < 4; i++) { const y = (h * i) / 4; g.moveTo(0, y); g.lineTo(w, y); }
    g.stroke();
    const series = [
      [sim.histTrain, "#50f5be"], [sim.histExam, "#ffd25a"],
      [sim.histPhrasebook, "#c79bff"], [sim.histTopSim, "#6cb8ff"]
    ];
    for (const [arr, col] of series) {
      if (!arr || arr.length < 2) continue;
      g.strokeStyle = col; g.lineWidth = 1.4; g.beginPath();
      const n = arr.length;
      for (let i = 0; i < n; i++) {
        const x = 3 + (w - 6) * (i / Math.max(1, n - 1));
        const y = h - 3 - (h - 6) * Math.max(0, Math.min(100, arr[i])) / 100;
        if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
      }
      g.stroke();
    }
    g.lineWidth = 1;
  }

  // ------------------------------------------------------------ inspector
  let prevBlue = null, prevOrange = null;
  function hexDumpSpans(weights, nBytes, perLine, prev) {
    let out = "";
    for (let i = 0; i < nBytes && i < weights.length; i += perLine) {
      out += i.toString(16).padStart(4, "0") + "  ";
      for (let j = 0; j < perLine && i + j < nBytes && i + j < weights.length; j++) {
        const v = weights[i + j] & 0xFF;
        const hx = v.toString(16).padStart(2, "0");
        out += (prev && prev[i + j] !== weights[i + j]) ? '<span class="chg">' + hx + "</span>" : hx;
        out += (j === perLine - 1 ? "" : " ");
      }
      out += "\n";
    }
    return out;
  }

  function updateInspector(force) {
    if (!state.inspectorVisible || !sim) return;
    const now = performance.now();
    if (!force && now - lastInspector < 150) return;
    lastInspector = now;
    const narrow = global.innerWidth <= 1160;
    const perLine = narrow ? 8 : 16;
    const nBytes = narrow ? 64 : 128;
    $("hexBlue").innerHTML = hexDumpSpans(sim.blue.weight, nBytes, perLine, prevBlue);
    $("hexOrange").innerHTML = hexDumpSpans(sim.orange.weight, nBytes, perLine, prevOrange);
    prevBlue = sim.blue.weight.slice(0, nBytes);
    prevOrange = sim.orange.weight.slice(0, nBytes);
    let dh = "";
    for (let s = 0; s < 3; s++) {
      const words = [];
      for (let v = 0; v < 5; v++) words.push(L.SYMBOL_TAGS[sim.slotWordSym[s][v]] + "(" + sim.slotWordCount[s][v] + ")");
      dh += '<span class="dk">Slot ' + s + '</span><span class="dv">' + L.ATTR_NAMES[sim.slotAttr[s]]
        + " \u00b7 purity " + sim.slotPurity[s] + "/125 \u00b7 " + words.join(" ") + "</span>";
    }
    $("dict").innerHTML = dh;
    let badges = "";
    for (let v = 0; v < 10; v++) if (sim.doubleDutySym[v]) badges += '<span class="badge">' + L.SYMBOL_TAGS[v] + " double-duty</span>";
    $("orderBadges").innerHTML = badges || '<span class="badge">unique slots</span>';
    const flash = sim.creditSerial !== lastCreditSeen;
    lastCreditSeen = sim.creditSerial;
    $("creditBadge").style.opacity = flash ? "1" : "0";
    for (const id of ["hexBlue", "hexOrange"]) $(id).classList.toggle("credit", flash);
  }

  // ------------------------------------------------------------ actions
  const actions = {
    play() {
      state.playing = !state.playing;
      $("btnPlay").textContent = state.playing ? "Pause" : "Play";
    },
    mode() {
      state.iterated = !state.iterated;
      $("btnMode").textContent = state.iterated ? "Iterated" : "Baseline";
      createSim();
      toast(state.iterated ? "ITERATED LEARNING: 30 generations, 50% cultural bottleneck" : "BASELINE: 1 pair, 30,000 rounds, no turnover");
    },
    exam() {
      state.examMode = !state.examMode;
      $("btnExam").classList.toggle("on", state.examMode);
      scene.setExamMode(state.examMode);
      if (state.examMode) { sim.pickStageObject(true); scene.stageOverrideId = sim.stageObjId; scene.stageHold = 2; toast("EXAM MODE: 20 NEVER-SEEN objects (gold rims)"); }
      else { sim.pickStageObject(false); toast("LIVE TRAINING VIEW"); }
    },
    next() {
      if (state.examMode) sim.pickStageObject(true);
      else sim.pickStageObject(false);
      scene.stageOverrideId = sim.stageObjId;
      scene.stageHold = 2;
    },
    phrasebook() {
      sim.evaluateNow();
      toast("PHRASEBOOK TEST (inferred from 105 train sentences only): "
        + Math.round(sim.lastPhrasebookAcc * L.EXAM_COUNT / 100) + "/20 (" + sim.lastPhrasebookAcc.toFixed(1) + "%)");
      updateHud(true);
    },
    inspector() {
      state.inspectorVisible = !state.inspectorVisible;
      $("inspector").style.display = state.inspectorVisible ? "block" : "none";
      $("btnInspector").classList.toggle("on", state.inspectorVisible);
      if (state.inspectorVisible) updateInspector(true);
    },
    hud() {
      state.hudVisible = !state.hudVisible;
      $("hud").style.display = state.hudVisible ? "block" : "none";
      $("btnHud").classList.toggle("on", !state.hudVisible);
    },
    reset() { createSim(); toast("World reset"); },
    camera() { scene.resetCamera(); }
  };

  function setWorld(idx) {
    state.worldIdx = idx;
    state.seed = L.WORLD_SEEDS[idx];
    document.querySelectorAll("#worldSeg button").forEach((b) => b.classList.toggle("on", Number(b.dataset.world) === idx));
    createSim();
    toast("WORLD #" + (idx + 1) + "  seed " + state.seed.toString());
  }

  function setSpeed(sp) {
    state.speed = sp;
    document.querySelectorAll("#speedSeg button").forEach((b) => b.classList.toggle("on", b.dataset.speed === sp));
  }

  function bindUI() {
    document.getElementById("controls").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.dataset.act && actions[b.dataset.act]) actions[b.dataset.act]();
      else if (b.dataset.speed) setSpeed(b.dataset.speed);
      else if (b.dataset.world !== undefined) setWorld(Number(b.dataset.world));
    });
    $("insClose").addEventListener("click", () => actions.inspector());
    global.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      const k = e.key.toLowerCase();
      if (k === " ") { e.preventDefault(); actions.play(); }
      else if (k >= "1" && k <= "5") setWorld(Number(k) - 1);
      else if (k === "e") actions.exam();
      else if (k === "n") actions.next();
      else if (k === "p") actions.phrasebook();
      else if (k === "m") actions.mode();
      else if (k === "r") actions.reset();
      else if (k === "i") actions.inspector();
      else if (k === "h") actions.hud();
      else if (k === "c") actions.camera();
      else if (k === "t") setSpeed(state.speed === "live" ? "4x" : state.speed === "4x" ? "turbo" : "live");
    });
  }

  // ------------------------------------------------------------ main loop
  function tick(t) {
    requestAnimationFrame(tick);
    if (state.manual) return;
    const dt = Math.min(0.05, Math.max(0, (t - lastT) / 1000));
    lastT = t;

    if (state.playing && !state.finished) {
      if (state.speed === "live") sim.stepChunk(20);
      else if (state.speed === "4x") sim.stepChunk(120);
      else {
        const t0 = performance.now();
        let steps = 0;
        while (performance.now() - t0 < 10 && !sim.finished && steps < 60000) { sim.stepChunk(500); steps += 500; }
      }
    }
    if (sim.finished && !state.finished) {
      state.finished = true;
      toast("CONVERGED \u2014 gen " + sim.generation + "  exam " + sim.lastExamAcc.toFixed(1) + "%  phrasebook "
        + sim.lastPhrasebookAcc.toFixed(1) + "%  TopSim " + sim.lastTopSim.toFixed(3));
      updateHud(true);
    }
    if (state.examMode) {
      examTimer += dt;
      if (examTimer > 1.4) {
        examTimer = 0;
        sim.pickStageObject(true);
        scene.stageOverrideId = sim.stageObjId;
        scene.stageHold = 1.4;
      }
    }
    scene.update(sim, dt);
    frame++;
    if (frame % 6 === 0) updateHud(false);
    if (state.inspectorVisible) updateInspector(false);
  }

  // Deterministic frame driver for offline capture (debug only): one explicit dt.
  let manualFrameNo = 0;
  function manualFrame(dt, simSteps) {
    if (simSteps > 0 && !state.finished) {
      sim.stepChunk(simSteps);
      if (sim.finished) { state.finished = true; updateHud(true); }
    }
    scene.update(sim, dt);
    manualFrameNo++;
    if (manualFrameNo % 6 === 0) updateHud(false);
    if (state.inspectorVisible && manualFrameNo % 6 === 0) updateInspector(true);
  }

  // ------------------------------------------------------------ boot
  createSim();
  initScene();
  bindUI();
  if (global.innerWidth >= 1200) actions.inspector();
  requestAnimationFrame(tick);

  if (global.location && global.location.hash === "#debug") {
    global.__lb = {
      get sim() { return sim; }, state, actions, setWorld, setSpeed, createSim,
      get scene() { return scene; },
      manualFrame,
      runToEnd(max) {
        let n = 0;
        while (!sim.finished && n < (max || 2000000)) { sim.stepChunk(2000); n += 2000; }
      }
    };
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
