/*
 * ui.js -- WeaveChat3D Space-Orange Flight-Deck UI controller:
 *   - 25-shard live gzip inflation via DecompressionStream('gzip')
 *   - Bidirectional WeaveBrain wave-collision streaming + multi-turn memory
 *   - Live pure-integer telemetry (0 float ops, Rule110, B4 braids, SWAR popcnt, Log2-PPMI)
 *   - Collapsible 15M WeaveQNeuron v2 Hex & Shard Inspector
 */
(function (global) {
  "use strict";
  const B = global.WeaveChatBrain;
  const $ = (id) => document.getElementById(id);

  const ui = {
    brain: null,
    scene: null,
    ready: false,
    busy: false,
    stopRequested: false,
    inspectorOpen: false,
    readyStatus: "READY (15M QN v2)",
    chatRunId: 0,
    lastUserPrompt: "",
    lastReply: "",
    transcript: []
  };
  global.__wc = { state: ui };

  let lastFrame = performance.now();
  let lastTelemetryAt = 0;
  let lastHexAt = 0;
  let lastBpsAt = lastFrame;
  let lastBytes = 0;

  function fmtInt(n) { return Math.round(n || 0).toLocaleString("en-US"); }
  function fmtMB(bytes) { return (bytes / 1048576).toFixed(2); }
  function nextFrame() { return new Promise((resolve) => requestAnimationFrame(() => resolve())); }
  function sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

  function setStatus(text, cls) {
    const pill = $("statusPill");
    if (pill) {
      pill.textContent = text;
      pill.className = cls || "";
    }
    const led = $("brandLed");
    if (led) led.className = "brand-led" + (cls === "ready" ? " ready" : "");
  }

  function updateTelemetry(st) {
    if (!st) return;
    const setT = (id, v) => { const el = $(id); if (el) el.textContent = v; };
    setT("telRule", fmtInt(st.rule110Ops));
    setT("telBraid", fmtInt(st.braidProbes));
    setT("telSwar", fmtInt(st.swarPopcnts));
    setT("telLog", fmtInt(st.intLog2Ops));
    setT("hudIntent", st.lastIntent || "GENERAL");
    setT("hudAnchor", st.lastAnchor || "-");
    setT("hudQuads", fmtInt(st.lastQuadCount || 0));
    setT("hudCol", fmtInt(st.bwdCollisions || 0));
  }

  function updateHex(st) {
    const brain = ui.brain;
    if (!brain || !st) return;
    const K = B.Constants;

    const qnLines = [];
    for (let s = 0; s < 8; s++) {
      const idx = st.qnIdx[s] >= 0 ? st.qnIdx[s] : 0;
      const off = idx * 8;
      qnLines.push(
        "s" + s + " #" + idx + " @" + off.toString(16).toUpperCase().padStart(8, "0") +
        " [f:" + st.qnFwd[s] + " b:" + st.qnBwd[s] + " c:" + st.qnCollision[s] + "]\n" +
        brain.hexAt(off, 8)
      );
    }
    $("hexQn").textContent = qnLines.join("\n");
    $("hexQnMeta").textContent = "15M v2 · 8B each";

    const bwi = st.bwIdx[0] >= 0 ? st.bwIdx[0] : 0;
    const bwOff = K.OFF_BYTE_W + bwi * 98;
    $("hexByteW").textContent = brain.hexAt(bwOff, 48);
    $("hexByteWMeta").textContent = "row " + bwi + " @" + bwOff.toString(16).toUpperCase();

    const p5Off = st.lastPool5Offset || K.OFF_P5;
    $("hexPool5").textContent = brain.hexAt(p5Off, 32);
    $("hexPool5Meta").textContent = "@" + p5Off.toString(16).toUpperCase();

    const p6fOff = st.lastPool6FOffset || K.OFF_P6F;
    $("hexPool6F").textContent = brain.hexAt(p6fOff, 32);
    $("hexPool6FMeta").textContent = "@" + p6fOff.toString(16).toUpperCase();

    const p6bOff = st.lastPool6BOffset || K.OFF_P6B;
    $("hexPool6B").textContent = brain.hexAt(p6bOff, 32);
    $("hexPool6BMeta").textContent = "@" + p6bOff.toString(16).toUpperCase();

    const p9Off = st.lastPool9FOffset || K.OFF_P9F;
    $("hexPool9").textContent = brain.hexAt(p9Off, 32);
    $("hexPool9Meta").textContent = "@" + p9Off.toString(16).toUpperCase();
  }

  function renderShardStats(manifest) {
    let maxGz = 0;
    for (let i = 0; i < manifest.shards.length; i++) {
      if (manifest.shards[i].gzBytes > maxGz) maxGz = manifest.shards[i].gzBytes;
    }
    let html = '<div class="shard-summary">' +
      manifest.shardCount + " shards &middot; " +
      "15,000,000 WeaveQNeuron v2 &middot; max gz " + fmtMB(maxGz) + " MiB (&le; 25 MB) &middot; " +
      "total gz " + fmtMB(manifest.totalGzBytes) + " MiB &middot; raw " + fmtMB(manifest.rawBytes) + " MiB &middot; " +
      "val top1 " + manifest.valTop1Pct + "% / bpb " + manifest.valBpb +
      "</div>";
    html += '<div class="shard-list">';
    for (let i = 0; i < manifest.shards.length; i++) {
      const s = manifest.shards[i];
      html += "<span>" + s.file.replace(".bin.gz", "") + " <b>" + (s.gzBytes / 1048576).toFixed(2) + "M</b></span>";
    }
    html += "</div>";
    html += '<div class="shard-summary" style="margin-top:5px;color:#b89068">Apache-2.0 corpus: mookiezi/Discord-Dialogues &middot; OpenAssistant/oasst2 &middot; Zero RAG &middot; Zero floats</div>';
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
        updateTelemetry(st);
      }
      if (ui.inspectorOpen && now - lastHexAt > 140) {
        lastHexAt = now;
        updateHex(st);
      }
      if (now - lastBpsAt > 500) {
        const db = st.totalBytes - lastBytes;
        const dtSec = (now - lastBpsAt) / 1000;
        if (db > 0 && dtSec > 0) {
          $("telBps").textContent = fmtInt(Math.round(db / dtSec));
        }
        lastBytes = st.totalBytes;
        lastBpsAt = now;
      }
    }
    requestAnimationFrame(loop);
  }

  function scrollLog() {
    const log = $("chatLog");
    log.scrollTop = log.scrollHeight;
  }

  function appendMsg(role, text, extraClass) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role + (extraClass ? " " + extraClass : "");
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = role === "user" ? "Commander" : "WeaveChat";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(who);
    wrap.appendChild(bubble);
    $("chatLog").appendChild(wrap);
    scrollLog();
    return { wrap, bubble };
  }

  function resetChatLog() {
    $("chatLog").textContent = "";
    ui.lastUserPrompt = "";
    appendMsg(
      "assistant",
      "WeaveBrain online — 15,000,000 pure-integer WeaveQNeuron v2 with bidirectional 4-gram wave collision and 64-bit SWAR semantics (0 floats, 0 stored sentences). Ask me anything or tap a prompt below.",
      "welcome"
    );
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
      updateTelemetry(B.stats);
    }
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
    setStatus("WEAVING SOLITON WAVES...", "thinking");

    const len = parseInt($("lenSlider").value, 10) || 16;
    const temp = parseInt($("tempSlider").value, 10) || 1;
    const useMulti = $("multiTurnChk") && $("multiTurnChk").checked;
    const prevPrompt = useMulti ? ui.lastUserPrompt : "";
    const isFollowUp = prevPrompt && prompt.length < 30 && /\b(it|that|more|else|them|they)\b/i.test(prompt);
    const effTemp = (isFollowUp && temp <= 1) ? 18 : temp;
    const seed = effTemp <= 1 ? 20261226n : (BigInt(Date.now()) ^ BigInt(Math.floor(Math.random() * 2147483647)));

    let reply = null;
    try {
      const gen = ui.brain.chatReplySteps(prompt, len, effTemp, seed, prevPrompt);
      while (true) {
        if (ui.stopRequested || runId !== ui.chatRunId) break;
        const r = gen.next();
        if (r.done) { reply = r.value; break; }
        ui.scene.pulse(B.stats, 0.58);
        updateTelemetry(B.stats);
        if (ui.inspectorOpen) updateHex(B.stats);
        await nextFrame();
      }
    } catch (e) {
      console.error(e);
      if (runId === ui.chatRunId) appendMsg("assistant", "Transmission error: " + e.message);
      setBusyUi(false);
      return;
    }

    if (ui.stopRequested || runId !== ui.chatRunId) {
      if (runId === ui.chatRunId) appendMsg("assistant", "Transmission halted.");
      ui.stopRequested = false;
      setBusyUi(false);
      return;
    }

    ui.scene.setThinking(false);
    ui.scene.setSpeaking(true);
    setStatus("TRANSMITTING...", "thinking");
    const msg = appendMsg("assistant", "", "streaming");
    const words = (reply || "").split(" ");
    let shown = "";
    for (let i = 0; i < words.length; i++) {
      if (ui.stopRequested || runId !== ui.chatRunId) break;
      shown += (i > 0 ? " " : "") + words[i];
      msg.bubble.textContent = shown;
      scrollLog();
      ui.scene.pulse(B.stats, 0.45);
      await sleep(26);
    }
    msg.wrap.classList.remove("streaming");
    ui.lastUserPrompt = prompt;
    ui.lastReply = shown || reply || "";
    ui.transcript.push({ prompt: prompt, reply: ui.lastReply });
    if (ui.inspectorOpen) updateHex(B.stats);
    setBusyUi(false);
  }

  function bindUi() {
    $("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });
    $("btnStop").addEventListener("click", () => { ui.stopRequested = true; });
    $("btnNew").addEventListener("click", () => {
      ui.stopRequested = true;
      ui.chatRunId++;
      setBusyUi(false);
      resetChatLog();
    });
    $("btnCamera").addEventListener("click", () => { if (ui.scene) ui.scene.resetCamera(); });
    $("lenSlider").addEventListener("input", () => { $("lenVal").textContent = $("lenSlider").value; });
    $("tempSlider").addEventListener("input", () => { $("tempVal").textContent = $("tempSlider").value; });
    $("btnInspector").addEventListener("click", () => {
      ui.inspectorOpen = !ui.inspectorOpen;
      $("inspectorBody").classList.toggle("hidden", !ui.inspectorOpen);
      $("btnInspector").setAttribute("aria-expanded", String(ui.inspectorOpen));
      $("btnInspector").innerHTML = (ui.inspectorOpen ? "&#9662;" : "&#9656;") + " 15M WeaveQNeuron v2 Hex &amp; Shard Inspector";
      if (ui.inspectorOpen) updateHex(B.stats);
    });
    const chips = document.querySelectorAll(".chip");
    for (let i = 0; i < chips.length; i++) {
      chips[i].addEventListener("click", () => sendMessage(chips[i].getAttribute("data-prompt")));
    }
  }

  async function boot() {
    ui.scene = new global.WeaveChatScene($("stage3d"));
    global.__wc.scene = ui.scene;
    bindUi();
    resetChatLog();
    requestAnimationFrame(loop);

    try {
      const brain = await B.loadBrainBrowser("brain", (done, total, file) => {
        const pct = Math.round((done * 100) / total);
        $("bootFill").style.width = pct + "%";
        $("bootDetail").textContent = "Inflated " + done + " / " + total + " (" + file + ")";
        setStatus("LOADING SHARDS " + done + "/" + total + "...", "loading");
      });
      ui.brain = brain;
      global.__wc.brain = brain;
      ui.ready = true;
      const mb = fmtMB(brain.manifest.totalGzBytes);
      ui.readyStatus = "READY (15M QN · " + mb + " MiB)";
      $("bootOverlay").classList.add("hidden");
      renderShardStats(brain.manifest);
      brain.sampleQNeurons(new Uint8Array([87, 101, 97, 118, 101, 66, 114, 97, 105, 110]));
      updateHex(B.stats);
      setBusyUi(false);
    } catch (e) {
      console.error(e);
      $("bootDetail").textContent = "Shard load failed: " + e.message + " (serve via http://, not file://)";
      setStatus("LOAD ERROR", "thinking");
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})(typeof window !== "undefined" ? window : globalThis);
