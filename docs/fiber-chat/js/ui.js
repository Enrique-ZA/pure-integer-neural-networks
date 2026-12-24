/*
 * ui.js -- FiberChat3D live chat UI, shard loading progress, telemetry,
 * collapsible Hex / Shard Inspector, Stop / New Chat, and streaming animation.
 */
(function (global) {
  "use strict";
  const B = global.FiberChatBrain;
  const $ = (id) => document.getElementById(id);

  const ui = {
    brain: null,
    scene: null,
    ready: false,
    busy: false,
    stopRequested: false,
    inspectorOpen: false,
    readyStatus: "READY (12M QN)",
    chatRunId: 0,
    lastReply: "",
    transcript: []
  };
  global.__fc = { state: ui };

  let lastFrame = performance.now();
  let lastTelemetryAt = 0;
  let lastHexAt = 0;
  let lastBpsAt = lastFrame;
  let lastBytes = 0;
  let bps = 0;

  function fmtInt(n) {
    return Math.round(n || 0).toLocaleString("en-US");
  }
  function fmtMB(bytes) {
    return (bytes / 1048576).toFixed(2);
  }
  function nextFrame() {
    return new Promise((resolve) => requestAnimationFrame(() => resolve()));
  }
  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function setStatus(text, cls) {
    const pill = $("statusPill");
    pill.textContent = text;
    pill.className = cls || "";
  }

  // ------------------------------------------------------------ telemetry / inspector
  function updateTelemetry(st, now) {
    if (!st) return;
    const rule = $("telRule");
    if (rule) rule.textContent = fmtInt(st.rule110Ops);
    const braid = $("telBraid");
    if (braid) braid.textContent = fmtInt(st.braidProbes);
    const log = $("telLog");
    if (log) log.textContent = fmtInt(st.intLog2Ops);
  }

  function updateHex(st) {
    const brain = ui.brain;
    if (!brain || !st) return;
    const K = B.Constants;

    let qnLines = [];
    for (let s = 0; s < 8; s++) {
      const idx = st.qnIdx[s] >= 0 ? st.qnIdx[s] : 0;
      const off = idx * 8;
      const line = "s" + s + " #" + idx + " @" + off.toString(16).toUpperCase().padStart(8, "0") + "\n" + brain.hexAt(off, 8);
      qnLines.push(line);
    }
    $("hexQn").textContent = qnLines.join("\n");
    $("hexQnMeta").textContent = "qn_idx[8] · 8B each";

    let bwi = st.bwIdx[0] >= 0 ? st.bwIdx[0] : 0;
    let bwOff = K.OFF_BYTE_W + bwi * 98;
    let bwHex = brain.hexAt(bwOff, 64);
    if (!/[1-9A-F]/.test(bwHex)) {
      for (let s = 1; s < 8; s++) {
        const cand = st.bwIdx[s];
        if (cand >= 0) {
          const cOff = K.OFF_BYTE_W + cand * 98;
          const cHex = brain.hexAt(cOff, 64);
          if (/[1-9A-F]/.test(cHex)) {
            bwi = cand; bwOff = cOff; bwHex = cHex;
            break;
          }
        }
      }
    }
    $("hexByteW").textContent = bwHex;
    $("hexByteWMeta").textContent = "row " + bwi + " @" + bwOff.toString(16).toUpperCase();

    const p5Off = st.lastPool5Offset || K.OFF_P5;
    $("hexPool5").textContent = brain.hexAt(p5Off, 32);
    $("hexPool5Meta").textContent = "@" + p5Off.toString(16).toUpperCase();

    const p6Off = st.lastPool6Offset || K.OFF_P6;
    $("hexPool6").textContent = brain.hexAt(p6Off, 32);
    $("hexPool6Meta").textContent = "@" + p6Off.toString(16).toUpperCase();

    const p9Off = st.lastPool9Offset || K.OFF_P9;
    $("hexPool9").textContent = brain.hexAt(p9Off, 32);
    $("hexPool9Meta").textContent = "@" + p9Off.toString(16).toUpperCase();
  }

  function renderShardStats(manifest) {
    let maxGz = 0;
    for (let i = 0; i < manifest.shards.length; i++) {
      if (manifest.shards[i].gzBytes > maxGz) maxGz = manifest.shards[i].gzBytes;
    }
    const totalMb = fmtMB(manifest.totalGzBytes);
    const rawMb = fmtMB(manifest.rawBytes);
    const sliceMb = fmtMB(manifest.shardSliceBytes || 20000000);
    let html = '<div class="shard-summary">' + manifest.shardCount + " shards &middot; " +
      "raw slice " + sliceMb + " MiB &middot; max gz " + fmtMB(maxGz) + " MiB (&le; 25 MB) &middot; " +
      "total gz " + totalMb + " MB &middot; raw " + rawMb + " MiB &middot; val top1 " +
      manifest.valTop1Pct + "% / bpb " + manifest.valBpb + "</div>";
    html += '<div class="shard-list">';
    for (let i = 0; i < manifest.shards.length; i++) {
      const s = manifest.shards[i];
      html += "<span>" + s.file.replace(".bin.gz", "") + " <b>" + (s.gzBytes / 1048576).toFixed(2) + "M</b></span>";
    }
    html += "</div>";
    html += '<div class="shard-summary" style="margin-top:5px;color:#6f96b6">Apache-2.0 corpus attribution: mookiezi/Discord-Dialogues &middot; OpenAssistant/oasst2</div>';
    $("shardStats").innerHTML = html;
  }

  function loop(now) {
    const dt = (now - lastFrame) / 1000;
    lastFrame = now;
    if (ui.scene) ui.scene.update(dt);
    const st = ui.brain ? B.stats : null;
    if (st) {
      if (now - lastTelemetryAt > 90) {
        lastTelemetryAt = now;
        updateTelemetry(st, now);
      }
      if (ui.inspectorOpen && now - lastHexAt > 140) {
        lastHexAt = now;
        updateHex(st);
      }
      if (now - lastBpsAt > 500) {
        const db = st.totalBytes - lastBytes;
        const dtSec = (now - lastBpsAt) / 1000;
        if (db > 0 && dtSec > 0) {
          bps = Math.round(db / dtSec);
          $("telBps").textContent = fmtInt(bps);
        }
        lastBytes = st.totalBytes;
        lastBpsAt = now;
      }
    }
    requestAnimationFrame(loop);
  }

  // ------------------------------------------------------------ chat log
  function scrollLog() {
    const log = $("chatLog");
    log.scrollTop = log.scrollHeight;
  }

  function appendMsg(role, text, extraClass) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role + (extraClass ? " " + extraClass : "");
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = role === "user" ? "You" : "FiberChat";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(who);
    wrap.appendChild(bubble);
    $("chatLog").appendChild(wrap);
    scrollLog();
    return { wrap: wrap, bubble: bubble };
  }

  function resetChatLog() {
    const log = $("chatLog");
    log.textContent = "";
    appendMsg("assistant", "Hello! I am a pure-integer 12M-QNeuron brain. Ask me something or pick a prompt below.", "welcome");
  }

  function setBusyUi(busy) {
    ui.busy = busy;
    $("btnStop").disabled = !busy;
    $("btnSend").disabled = busy || !ui.ready;
    $("chatInput").disabled = busy || !ui.ready;
    const chips = document.querySelectorAll(".chip");
    for (let i = 0; i < chips.length; i++) chips[i].disabled = busy || !ui.ready;
    if (!busy) {
      ui.scene.setThinking(false);
      ui.scene.setSpeaking(false);
      setStatus(ui.readyStatus, "ready");
      updateTelemetry(B.stats, performance.now());
    }
  }

  function finishStopped(runId, msg, shown) {
    if (runId === ui.chatRunId) {
      if (msg) {
        msg.wrap.classList.remove("streaming");
        msg.wrap.classList.add("stopped");
        if (!shown) msg.bubble.textContent = "Stopped.";
      } else {
        appendMsg("assistant", "Stopped.", "stopped");
      }
    }
    ui.stopRequested = false;
    setBusyUi(false);
  }

  async function sendMessage(promptOverride) {
    if (!ui.ready || ui.busy || !ui.brain) return;
    const input = $("chatInput");
    const prompt = (promptOverride !== undefined ? promptOverride : input.value).trim();
    if (!prompt) return;
    if (promptOverride === undefined) input.value = "";

    const runId = ++ui.chatRunId;
    appendMsg("user", prompt);
    ui.stopRequested = false;
    setBusyUi(true);
    ui.scene.setThinking(true);
    setStatus("THINKING...", "thinking");

    const len = parseInt($("lenSlider").value, 10) || 16;
    const temp = parseInt($("tempSlider").value, 10) || 40;
    const seed = BigInt(Date.now()) ^ BigInt(Math.floor(Math.random() * 2147483647));
    let reply = null;
    let failed = null;

    try {
      const gen = ui.brain.chatReplySteps(prompt, len, temp, seed);
      while (true) {
        if (ui.stopRequested) break;
        const r = gen.next();
        if (r.done) { reply = r.value; break; }
        ui.scene.pulse(B.stats, 0.55);
        updateTelemetry(B.stats, performance.now());
        if (ui.inspectorOpen) updateHex(B.stats);
        await nextFrame();
      }
    } catch (e) {
      failed = e;
      console.error(e);
    }

    if (ui.stopRequested) { finishStopped(runId, null, ""); return; }
    if (failed) {
      appendMsg("assistant", "Error: " + failed.message);
      setBusyUi(false);
      return;
    }

    const guarded = B.familyGuard(reply || "");
    const finalText = guarded.length > 0 ? guarded : "I am not sure how to put that into words yet.";
    ui.lastReply = finalText;
    ui.transcript.push({ prompt: prompt, reply: finalText });
    window.__fc.lastReply = finalText;

    setStatus("SPEAKING...", "speaking");
    ui.scene.setThinking(false);
    ui.scene.setSpeaking(true);
    const msg = appendMsg("assistant", "", "streaming");
    let shown = "";

    for (let i = 0; i < finalText.length;) {
      if (ui.stopRequested) {
        finishStopped(runId, msg, shown);
        return;
      }
      let j = i;
      while (j < finalText.length && j - i < 4) {
        j++;
        if (finalText.charCodeAt(j - 1) === 32) break;
      }
      shown += finalText.slice(i, j);
      i = j;
      msg.bubble.textContent = shown;
      scrollLog();
      ui.brain.followupActivation(shown);
      ui.scene.pulseWord(B.stats);
      updateTelemetry(B.stats, performance.now());
      if (ui.inspectorOpen) updateHex(B.stats);
      await sleep(22);
    }

    msg.wrap.classList.remove("streaming");
    if (runId !== ui.chatRunId) {
      setBusyUi(false);
      return;
    }
    ui.stopRequested = false;
    setBusyUi(false);
    updateTelemetry(B.stats, performance.now());
    if (ui.inspectorOpen) updateHex(B.stats);
  }

  function newChat() {
    ui.stopRequested = true;
    ui.chatRunId++;
    resetChatLog();
    ui.transcript = [];
    ui.lastReply = "";
    window.__fc.lastReply = "";
    if (ui.brain) {
      B.resetStats();
      bps = 0;
      lastBytes = 0;
      $("telBps").textContent = "0";
      updateTelemetry(B.stats, performance.now());
      updateHex(B.stats);
    }
    if (!ui.busy) {
      if (ui.ready) setStatus(ui.readyStatus, "ready");
    }
  }

  // ------------------------------------------------------------ boot
  async function boot() {
    ui.scene = new global.FiberChatScene($("stage3d"));
    global.__fc.scene = ui.scene;
    global.__fc.send = sendMessage;
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => ui.scene.resize());
      ro.observe($("stagePane"));
    }
    global.addEventListener("resize", () => ui.scene.resize());
    requestAnimationFrame(loop);

    $("btnCamera").addEventListener("click", () => ui.scene.resetCamera());
    $("btnStop").addEventListener("click", () => {
      if (ui.busy) {
        ui.stopRequested = true;
        $("btnStop").disabled = true;
      }
    });
    $("btnNew").addEventListener("click", newChat);
    $("btnSend").addEventListener("click", () => sendMessage());
    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        sendMessage();
      }
    });
    const chips = document.querySelectorAll(".chip");
    for (let i = 0; i < chips.length; i++) {
      chips[i].addEventListener("click", () => {
        if (!ui.ready || ui.busy) return;
        sendMessage(chips[i].textContent);
      });
    }
    $("lenSlider").addEventListener("input", () => {
      $("lenVal").textContent = $("lenSlider").value;
    });
    $("tempSlider").addEventListener("input", () => {
      $("tempVal").textContent = $("tempSlider").value;
    });
    $("inspectorToggle").addEventListener("click", () => {
      ui.inspectorOpen = !ui.inspectorOpen;
      const body = $("inspectorBody");
      body.hidden = !ui.inspectorOpen;
      $("inspectorToggle").setAttribute("aria-expanded", ui.inspectorOpen ? "true" : "false");
      $("insCaret").textContent = ui.inspectorOpen ? "\u25BE" : "\u25B8";
      if (ui.inspectorOpen && ui.brain) {
        lastHexAt = 0;
        updateHex(B.stats);
      }
    });

    const base = new URL("brain/", global.location.href).href;
    try {
      const brain = await B.loadBrainBrowser(base, {
        onProgress: function (p) {
          const pct = (p.loadedGzBytes * 100) / p.totalGzBytes;
          $("bootFill").style.width = pct.toFixed(1) + "%";
          $("statusPill").textContent = "LOADING SHARDS " + p.loadedShards + "/" + p.shardCount + "...";
          $("statusPill").className = "loading";
          $("bootText").textContent = "LOADING SHARDS " + p.loadedShards + "/" + p.shardCount +
            " \u00b7 " + fmtMB(p.loadedGzBytes) + " / " + fmtMB(p.totalGzBytes) + " MB" +
            (p.cached && p.file ? " \u00b7 cache " + p.file : "");
        }
      });
      ui.brain = brain;
      global.__fc.brain = brain;
      B.resetStats();
      const totalMb = fmtMB(brain.manifest.totalGzBytes);
      ui.readyStatus = "READY (12M QN \u00b7 " + totalMb + " MB)";
      ui.ready = true;
      ui.readyStatus = ui.readyStatus;
      $("bootText").textContent = "READY \u00b7 " + brain.manifest.shardCount + " shards \u00b7 " + totalMb + " MB compressed";
      $("bootOverlay").classList.add("hidden");
      setStatus(ui.readyStatus, "ready");
      $("chatInput").disabled = false;
      $("btnSend").disabled = false;
      const chipEls = document.querySelectorAll(".chip");
      for (let i = 0; i < chipEls.length; i++) chipEls[i].disabled = false;
      renderShardStats(brain.manifest);
      lastBytes = B.stats.totalBytes;
      lastBpsAt = performance.now();
      updateTelemetry(B.stats, performance.now());
      updateHex(B.stats);
    } catch (e) {
      console.error(e);
      setStatus("LOAD ERROR", "thinking");
      $("bootText").textContent = "LOAD ERROR: " + (e && e.message ? e.message : String(e));
    }
  }

  boot();
})(typeof globalThis !== "undefined" ? globalThis : this);
