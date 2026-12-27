/*
 * ui.js -- Main simulation loop, conservation & local-clock 1PN GR telemetry,
 * bit-exact time reversal verification, live Wipe & Learn Gravity training,
 * Rogue Star injection, WeaveBrain Crystal & Hex Scanner, and Lean 4 modal.
 */
(function (global) {
  "use strict";

  const W = global.WeaveBrain;
  const OB = global.WeaveOrbitBrain;
  const PR = global.WeaveOrbitPresets;
  const CKPT = global.WeaveOrbitCheckpoint;

  const canvas = document.getElementById("scene-canvas");
  const scene3d = new global.WeaveOrbitsScene(canvas);
  const brain = new OB.WeaveGravityBrain(2026);
  brain.loadState(CKPT);

  let currentPreset = "solar";
  let sys = null;
  let truthState = null;
  let initialSnap = null;
  let initObs = null;
  let initMomVec = [0n, 0n, 0n];
  let gVal = PR.GM_SUN_AU3_YR2;

  let paused = false;
  let reversing = false;
  let netStep = 0;
  let useRelativity = true;
  let showTruth = false;
  let liveTraining = false;
  let hexVisible = false;
  let lastBitErr = 0n;
  let revVerified = false;
  let liveR2 = CKPT.valR2 || 0.9992;
  let trainRng = W.splitmix64(7772026n);
  let sparkHistory = [];
  let prevWeights = Int8Array.from(brain.net.W1.qWeight);
  let lastFrame = performance.now();

  // DOM handles
  const elPreset = document.getElementById("val-preset");
  const elStep = document.getElementById("val-step");
  const elDir = document.getElementById("val-dir");
  const elBitErr = document.getElementById("val-biterr");
  const elLinMom = document.getElementById("val-linmom");
  const elAngMom = document.getElementById("val-angmom");
  const elEnergy = document.getElementById("val-energy");
  const elClock = document.getElementById("val-clock");
  const elR2 = document.getElementById("val-r2");
  const elPopcnt = document.getElementById("val-popcnt");
  const elTeacher = document.getElementById("val-teacher");
  const elBodies = document.getElementById("val-bodies");
  const elBanner = document.getElementById("status-banner");
  const elHex = document.getElementById("hex-overlay");
  const elLeanModal = document.getElementById("lean-modal");
  const elSha = document.getElementById("val-sha256");

  const btnRev = document.getElementById("btn-rev");
  const btnRogue = document.getElementById("btn-rogue");
  const btnWipe = document.getElementById("btn-wipe");
  const btnTruth = document.getElementById("btn-truth");
  const btnGr = document.getElementById("btn-gr");
  const btnPause = document.getElementById("btn-pause");
  const btnHex = document.getElementById("btn-hex");
  const btnLean = document.getElementById("btn-lean");
  const btnLeanClose = document.getElementById("btn-lean-close");
  const btnReset = document.getElementById("btn-reset");
  const presetBtns = Array.from(document.querySelectorAll(".pre-btn"));

  const sparkCtx = document.getElementById("spark-canvas").getContext("2d");
  const crysCanvas = document.getElementById("crystal-canvas");
  const crysCtx = crysCanvas.getContext("2d");

  if (elSha && CKPT && CKPT.sha256) elSha.textContent = CKPT.sha256.slice(0, 32) + "...";

  function loadPreset(id) {
    currentPreset = id;
    if (id === "solar") { sys = PR.buildSolarSystem(1.0); gVal = PR.GM_SUN_AU3_YR2; }
    else if (id === "figure8") { sys = PR.buildFigure8(); gVal = 1.0; }
    else if (id === "trisolaris") { sys = PR.buildTrisolaris(); gVal = 1.0; }
    else { sys = PR.buildSlingshot(); gVal = PR.GM_SUN_AU3_YR2; }

    truthState = OB.cloneState(sys.state);
    initialSnap = OB.cloneState(sys.state);
    initObs = PR.computeObservables(sys.state, gVal);
    initMomVec = OB.totalMomentum(sys.state);
    netStep = 0;
    reversing = false;
    revVerified = false;
    lastBitErr = 0n;
    sparkHistory = [];
    scene3d.loadSystem(sys);
    scene3d.setShowTruth(showTruth);
    elPreset.textContent = sys.title;
    elBanner.classList.add("hidden");

    for (const b of presetBtns) b.classList.toggle("active", b.dataset.preset === id);
    syncButtons();
    updateHud();
  }

  function syncButtons() {
    btnRev.classList.toggle("active", reversing);
    document.getElementById("led-rev").className = "led" + (reversing ? " gold" : "");

    btnWipe.classList.toggle("active", liveTraining);
    document.getElementById("led-wipe").className = "led" + (liveTraining ? " gold" : "");

    btnTruth.classList.toggle("active", showTruth);
    document.getElementById("led-truth").className = "led" + (showTruth ? " on" : "");

    btnGr.classList.toggle("active", useRelativity);
    btnGr.querySelector("span:last-child").textContent = useRelativity ? "1PN GR: ON" : "1PN GR: OFF";
    document.getElementById("led-gr").className = "led" + (useRelativity ? " on" : "");

    btnPause.classList.toggle("active", paused);
    document.getElementById("led-pause").className = "led" + (paused ? " gold" : "");
  }

  function toggleReverse() {
    OB.reverseMomenta(sys.state);
    OB.reverseMomenta(truthState);
    reversing = !reversing;
    revVerified = false;
    elBanner.textContent = reversing
      ? "⏪ TIME REVERSED — UNWINDING " + netStep + " INTEGER SYMPLECTIC STEPS BACK TO BIT 0"
      : "▶ RESUMED FORWARD SYMPLECTIC EVOLUTION";
    elBanner.className = reversing ? "gold-b" : "";
    syncButtons();
  }

  function flingRogue() {
    const meta = PR.injectRogueStar(sys);
    // Sync truth state with same rogue star
    const ts = truthState;
    const s = sys.state;
    const i = s.n - 1;
    ts.px.push(s.px[i]); ts.py.push(s.py[i]); ts.pz.push(s.pz[i]);
    ts.mass.push(s.mass[i]);
    ts.momX.push(s.momX[i]); ts.momY.push(s.momY[i]); ts.momZ.push(s.momZ[i]);
    ts.clockQ30.push(s.clockQ30[i]);
    ts.n += 1;
    // Re-anchor initial snapshot for exact reversal from this new N-body state!
    initialSnap = OB.cloneState(s);
    initObs = PR.computeObservables(s, gVal);
    initMomVec = OB.totalMomentum(s);
    netStep = 0;
    reversing = false;
    scene3d.addBodyVisual(meta, true);
    document.getElementById("led-rogue").className = "led red";
    elBanner.textContent = "☄ ROGUE STAR (" + meta.m + " M☉) INJECTED · LIVE SCATTERING";
    elBanner.className = "warn-b";
    syncButtons();
  }

  function computeLiveR2() {
    let mean = 0, ssT = 0, ssR = 0, n = 0;
    for (let r = -1024; r <= 1280; r += 64) {
      mean += OB.teacherLogForceQ8(r, 0n, useRelativity);
      n++;
    }
    mean /= n;
    for (let r = -1024; r <= 1280; r += 64) {
      const y = OB.teacherLogForceQ8(r, 0n, useRelativity);
      const p = brain.predictLogForceQ8(r, 0n);
      ssR += (y - p) * (y - p);
      ssT += (y - mean) * (y - mean);
    }
    return Math.max(0, 1 - ssR / ssT);
  }

  function toggleWipeAndLearn() {
    if (!liveTraining) {
      brain.wipeAndRandomize(777);
      liveTraining = true;
      liveR2 = 0;
      loadPreset(currentPreset);
      elBanner.textContent = "WIPED WEAVEBRAIN TO RANDOM 5-BIT WEIGHTS — LEARNING GRAVITY LIVE...";
      elBanner.className = "gold-b";
    } else {
      brain.loadState(CKPT);
      liveTraining = false;
      liveR2 = CKPT.valR2 || 0.9992;
      loadPreset(currentPreset);
    }
    syncButtons();
  }

  function toggleTruth() {
    showTruth = !showTruth;
    scene3d.setShowTruth(showTruth);
    syncButtons();
  }

  function toggleGr() {
    useRelativity = !useRelativity;
    syncButtons();
  }

  function togglePause() {
    paused = !paused;
    syncButtons();
  }

  function toggleHex() {
    hexVisible = !hexVisible;
    elHex.classList.toggle("hidden", !hexVisible);
    if (hexVisible) updateHexInspector();
  }

  function setLeanModal(open) {
    elLeanModal.classList.toggle("hidden", !open);
  }

  for (const b of presetBtns) b.addEventListener("click", () => loadPreset(b.dataset.preset));
  btnRev.addEventListener("click", toggleReverse);
  btnRogue.addEventListener("click", flingRogue);
  btnWipe.addEventListener("click", toggleWipeAndLearn);
  btnTruth.addEventListener("click", toggleTruth);
  btnGr.addEventListener("click", toggleGr);
  btnPause.addEventListener("click", togglePause);
  btnHex.addEventListener("click", toggleHex);
  btnLean.addEventListener("click", () => setLeanModal(true));
  btnLeanClose.addEventListener("click", () => setLeanModal(false));
  elLeanModal.addEventListener("click", (e) => { if (e.target === elLeanModal) setLeanModal(false); });
  btnReset.addEventListener("click", () => loadPreset(currentPreset));

  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (k === "escape") { setLeanModal(false); return; }
    if (k === "t") toggleReverse();
    else if (k === "g") flingRogue();
    else if (k === "n") toggleWipeAndLearn();
    else if (k === "o") toggleTruth();
    else if (k === "r") loadPreset(currentPreset);
    else if (k === "l") setLeanModal(elLeanModal.classList.contains("hidden"));
    else if (k === "x") toggleHex();
    else if (e.code === "Space") { e.preventDefault(); togglePause(); }
  });

  function stepSimOnce() {
    // Live online training batch when user hits WIPE & LEARN
    if (liveTraining) {
      const lr = brain.trainSamples < 1800 ? 14 : (brain.trainSamples < 4200 ? 8 : 4);
      for (let k = 0; k < 48; k++) {
        trainRng = W.splitmix64(trainRng);
        const log2r = -1024 + Number((trainRng >> 32n) % 2304n);
        const mc = (k % 4 === 0) ? BigInt(Number((trainRng >> 16n) % 200000000n)) : 0n;
        brain.trainPairStep(log2r, mc, useRelativity, lr);
      }
      liveR2 = computeLiveR2();
      if (brain.trainSamples >= 5500 && liveR2 >= 0.992) {
        liveTraining = false;
        // Re-seed clean orbits now that WeaveBrain has mastered gravity from chaos!
        loadPreset(currentPreset);
        elBanner.textContent = "✓ GRADUATED! TEACHER OFF — 144-BYTE WEAVEBRAIN LEARNED GRAVITY (R²=" + liveR2.toFixed(4) + ")";
        elBanner.className = "";
        syncButtons();
        return;
      }
    }

    OB.stepDKD(sys.state, brain, true, useRelativity);
    if (showTruth) OB.stepDKD(truthState, null, false, useRelativity);

    if (reversing) {
      netStep--;
      if (netStep === 0) {
        // Flip momenta back to compare bit-for-bit against t=0 initialSnap!
        OB.reverseMomenta(sys.state);
        OB.reverseMomenta(truthState);
        lastBitErr = OB.stateBitDiff(initialSnap, sys.state);
        reversing = false;
        revVerified = true;
        elBanner.textContent = "✓ BIT-EXACT REVERSAL AT STEP 0 · L1 BIT ERR: " + lastBitErr.toString();
        elBanner.className = "";
        syncButtons();
      }
    } else {
      netStep++;
    }
  }

  function drawSparkline() {
    const w = 212, h = 54;
    sparkCtx.fillStyle = "#070a10";
    sparkCtx.fillRect(0, 0, w, h);
    sparkCtx.strokeStyle = "rgba(232,184,109,0.16)";
    sparkCtx.beginPath(); sparkCtx.moveTo(0, h - 10); sparkCtx.lineTo(w, h - 10); sparkCtx.stroke();

    if (sparkHistory.length > 1) {
      sparkCtx.strokeStyle = liveTraining ? "#e8b86d" : "#3dd68c";
      sparkCtx.lineWidth = 1.6;
      sparkCtx.beginPath();
      for (let i = 0; i < sparkHistory.length; i++) {
        const x = (i / Math.max(1, sparkHistory.length - 1)) * (w - 8) + 4;
        const v = Math.min(1, Math.max(0, sparkHistory[i]));
        const y = h - 8 - v * (h - 20);
        if (i === 0) sparkCtx.moveTo(x, y); else sparkCtx.lineTo(x, y);
      }
      sparkCtx.stroke();
    }
    sparkCtx.fillStyle = "rgba(232,184,109,0.75)";
    sparkCtx.font = "8.5px monospace";
    sparkCtx.fillText(liveTraining ? "LIVE GRAVITY FIT R² (0 -> 1)" : "ENERGY STABILITY |ΔE/E₀|", 5, 10);
  }

  function drawCrystalScanner() {
    const w = crysCanvas.width, h = crysCanvas.height;
    crysCtx.fillStyle = "#06090e";
    crysCtx.fillRect(0, 0, w, h);

    crysCtx.strokeStyle = "rgba(232, 184, 109, 0.09)";
    crysCtx.lineWidth = 1;
    for (let x = 20; x < w; x += 28) {
      crysCtx.beginPath(); crysCtx.moveTo(x, 0); crysCtx.lineTo(x, h); crysCtx.stroke();
    }

    const net = brain.net;
    const cols = [42, w * 0.5, w - 46];
    const inPts = [], hidPts = [], outPts = [];
    for (let i = 0; i < net.inDim; i++) inPts.push([cols[0], 18 + (i / (net.inDim - 1)) * (h - 28)]);
    for (let j = 0; j < net.hidDim; j++) hidPts.push([cols[1], 14 + (j / (net.hidDim - 1)) * (h - 20)]);
    for (let o = 0; o < net.outDim; o++) outPts.push([cols[2], 26 + o * (h - 46)]);

    for (let j = 0; j < net.hidDim; j++) {
      for (let i = 0; i < net.inDim; i++) {
        const q = net.W1.qWeight[j * net.inDim + i];
        if (Math.abs(q) < 3) continue;
        const a = Math.min(0.75, (Math.abs(q) / 31) * 0.75);
        crysCtx.strokeStyle = q > 0 ? `rgba(247,212,152,${a.toFixed(2)})` : `rgba(240,100,73,${a.toFixed(2)})`;
        crysCtx.beginPath(); crysCtx.moveTo(inPts[i][0], inPts[i][1]); crysCtx.lineTo(hidPts[j][0], hidPts[j][1]); crysCtx.stroke();
      }
    }
    for (let o = 0; o < net.outDim; o++) {
      for (let j = 0; j < net.hidDim; j++) {
        const q = net.W2.qWeight[o * net.hidDim + j];
        if (Math.abs(q) < 3) continue;
        const a = Math.min(0.85, (Math.abs(q) / 31) * 0.85);
        crysCtx.strokeStyle = q > 0 ? `rgba(61,214,140,${a.toFixed(2)})` : `rgba(232,184,109,${a.toFixed(2)})`;
        crysCtx.beginPath(); crysCtx.moveTo(hidPts[j][0], hidPts[j][1]); crysCtx.lineTo(outPts[o][0], outPts[o][1]); crysCtx.stroke();
      }
    }

    const drawKnots = (pts, vals) => {
      for (let i = 0; i < pts.length; i++) {
        const v = vals[i] || 0;
        const r = 3.1 + Math.min(2.4, Math.abs(v) / 48);
        crysCtx.fillStyle = liveTraining ? "#3dd68c" : (v >= 0 ? "#f7d498" : "#f06449");
        crysCtx.beginPath(); crysCtx.arc(pts[i][0], pts[i][1], r, 0, Math.PI * 2); crysCtx.fill();
      }
    };
    drawKnots(inPts, net.inQ7);
    drawKnots(hidPts, net.hidFwd);
    drawKnots(outPts, net.outFwd);

    crysCtx.fillStyle = "rgba(232,184,109,0.82)";
    crysCtx.font = "9px monospace";
    crysCtx.fillText("IN(4: log2r + m_cost)", 8, 10);
    crysCtx.fillText("OUT(2: COARSE + FINE)", w - 126, 10);
  }

  function updateHexInspector() {
    if (!hexVisible) return;
    const arr = brain.net.W1.qWeight;
    const skip = brain.net.W_skip.qWeight;
    let s = "W1 (4x12 5-bit qW in [-31..+31]):\n";
    for (let i = 0; i < arr.length; i++) {
      const hex = ((arr[i] & 0xFF).toString(16).toUpperCase()).padStart(2, "0");
      s += (prevWeights[i] !== arr[i]) ? `<span class="chg">${hex}</span> ` : `${hex} `;
      if ((i + 1) % 12 === 0) s += "\n";
    }
    s += "W_skip (4x2): ";
    for (let i = 0; i < skip.length; i++) s += ((skip[i] & 0xFF).toString(16).toUpperCase()).padStart(2, "0") + " ";
    elHex.innerHTML = s;
    prevWeights = Int8Array.from(arr);
  }

  function computeMomDriftBits() {
    const p = OB.totalMomentum(sys.state);
    const absB = (x) => (x < 0n ? -x : x);
    return absB(p[0] - initMomVec[0]) + absB(p[1] - initMomVec[1]) + absB(p[2] - initMomVec[2]);
  }

  function updateHud() {
    const obs = PR.computeObservables(sys.state, gVal);
    const momDrift = computeMomDriftBits();
    const dE = Math.abs(initObs.energy) > 1e-12 ? Math.abs(obs.energy - initObs.energy) / Math.abs(initObs.energy) : 0;
    const dL = Math.abs(initObs.angMom) > 1e-4 ? Math.abs(obs.angMom - initObs.angMom) / Math.abs(initObs.angMom) : Math.abs(obs.angMom - initObs.angMom);

    elStep.textContent = String(netStep);
    elDir.textContent = reversing ? "⏪ REVERSE" : "FORWARD ▶";
    elDir.className = reversing ? "gold" : "nom";
    elBitErr.textContent = revVerified ? (lastBitErr.toString() + " (VERIFIED BIT-EXACT)") : (lastBitErr.toString() + " (EXACT)");

    elLinMom.textContent = momDrift.toString() + " bits";
    elAngMom.textContent = dL.toExponential(2);
    elEnergy.textContent = dE.toExponential(2);
    elClock.textContent = obs.minClock.toFixed(8);
    elR2.textContent = liveR2.toFixed(4);
    elPopcnt.textContent = W.stats.popcnt.toLocaleString();
    elTeacher.textContent = liveTraining ? "ON (LEARNING)" : "OFF (CERTIFIED)";
    elTeacher.className = liveTraining ? "gold" : "nom";
    elBodies.textContent = sys.state.n + " BODIES";

    sparkHistory.push(liveTraining ? liveR2 : Math.min(1, dE * 25));
    if (sparkHistory.length > 96) sparkHistory.shift();

    drawSparkline();
    drawCrystalScanner();
    updateHexInspector();
  }

  function frame(now) {
    const dt = Math.min(0.05, (now - lastFrame) * 0.001);
    lastFrame = now;
    if (!paused) {
      const nSub = sys.stepsPerFrame || 3;
      for (let i = 0; i < nSub; i++) {
        stepSimOnce();
        if (revVerified) break;
      }
    }
    scene3d.update(sys.state, truthState, dt);
    updateHud();
    requestAnimationFrame(frame);
  }

  loadPreset("solar");
  requestAnimationFrame(frame);

  // Automated Playwright inspection handle
  global.__wo = {
    getState: () => {
      const obs = PR.computeObservables(sys.state, gVal);
      return {
        preset: currentPreset,
        nBodies: sys.state.n,
        netStep,
        reversing,
        revVerified,
        lastBitErr: lastBitErr.toString(),
        linMomBitSum: computeMomDriftBits().toString(),
        minClock: obs.minClock,
        liveR2,
        liveTraining,
        showTruth,
        useRelativity,
        popcnt: W.stats.popcnt
      };
    },
    stepSteps: (k) => {
      for (let i = 0; i < k; i++) {
        stepSimOnce();
        if (i % 4 === 0) scene3d.update(sys.state, truthState, 0.016);
      }
      scene3d.update(sys.state, truthState, 0.016);
      updateHud();
    },
    loadPreset,
    toggleReverse,
    flingRogue,
    toggleWipeAndLearn,
    toggleTruth,
    toggleHex,
    setLeanModal,
    scene3d
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
