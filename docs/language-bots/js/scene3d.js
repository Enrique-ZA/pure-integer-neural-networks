/*
 * scene3d.js -- Three.js arena: 125 procedural objects, articulated Blue/Orange
 * robots with live QNeuron brain domes, physical 3D symbol tokens, credit waves
 * and the 50% bottleneck turnover animation.
 *
 * Zero external assets: every geometry and texture is generated here.
 */
(function (global) {
  "use strict";
  const THREE = global.THREE;
  const OrbitControls = global.OrbitControls;
  const L = global.LanguageBots;

  const C = {
    bg: 0x0b1120, ground: 0x0e1626, gridA: 0x1c3554, gridB: 0x122238,
    blue: 0x3f8cff, orange: 0xff9a3d, pedestal: 0x1a2436, gold: 0xffcf5a, glass: 0x9fd8ff
  };

  function hexStr(v) { return "#" + (v >>> 0).toString(16).padStart(6, "0"); }

  function makePatternTexture(colorHex, pattern, accentHex) {
    const c = document.createElement("canvas");
    c.width = 128; c.height = 128;
    const g = c.getContext("2d");
    g.fillStyle = hexStr(colorHex); g.fillRect(0, 0, 128, 128);
    g.fillStyle = hexStr(accentHex); g.strokeStyle = hexStr(accentHex);
    if (pattern === 1) { // dots
      for (let y = 16; y < 128; y += 32) for (let x = 16; x < 128; x += 32) { g.beginPath(); g.arc(x, y, 6, 0, 6.2832); g.fill(); }
    } else if (pattern === 2) { // stripes
      g.lineWidth = 10;
      for (let x = -128; x < 256; x += 32) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x + 128, 128); g.stroke(); }
    } else if (pattern === 3) { // checks
      for (let y = 0; y < 128; y += 32) for (let x = 0; x < 128; x += 32) if (((x + y) / 32) % 2 === 0) g.fillRect(x, y, 32, 32);
    } else if (pattern === 4) { // zigzag
      g.lineWidth = 8;
      for (let y = 8; y < 128; y += 24) {
        g.beginPath();
        for (let x = 0; x <= 128; x += 16) g.lineTo(x, y + ((((x / 16) | 0) % 2 === 0) ? 0 : 10));
        g.stroke();
      }
    }
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return t;
  }

  function makeGlyphTexture(tag, colorHex) {
    const c = document.createElement("canvas");
    c.width = 128; c.height = 128;
    const g = c.getContext("2d");
    g.fillStyle = "#0a0f1a"; g.fillRect(0, 0, 128, 128);
    g.fillStyle = hexStr(colorHex);
    g.font = "bold 54px ui-monospace, Menlo, monospace";
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(tag, 64, 66);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }

  function starGeometry(outer, inner, depth) {
    const sh = new THREE.Shape();
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + i * Math.PI / 5;
      const r = i % 2 === 0 ? outer : inner;
      const x = Math.cos(a) * r, y = Math.sin(a) * r;
      if (i === 0) sh.moveTo(x, y); else sh.lineTo(x, y);
    }
    sh.closePath();
    const geo = new THREE.ExtrudeGeometry(sh, { depth, bevelEnabled: true, bevelSize: 0.01, bevelThickness: 0.01, bevelSegments: 2 });
    geo.center();
    return geo;
  }

  class LanguageScene {
    constructor(container, opts) {
      this.opts = opts || {};
      this.container = container;
      this.clock = new THREE.Clock();
      this.time = 0;
      this.creditPulse = 0;
      this.turnoverPulse = 0;
      this.lastCredit = -1;
      this.lastTurnover = -1;
      this._needResync = true;
      this.keys = Object.create(null);
      global.addEventListener("keydown", (e) => {
        if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
        this.keys[e.key.toLowerCase()] = true;
      });
      global.addEventListener("keyup", (e) => { this.keys[e.key.toLowerCase()] = false; });
      this.lastRound = -1;
      this.tokenMsg = [0, 0, 0];
      this.tokenStart = -1;
      this.examMode = false;
      this.stageHold = 0;
      this.stageOverrideId = -1;

      this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
      this.renderer.setPixelRatio(Math.min(global.devicePixelRatio || 1, 2));
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      container.appendChild(this.renderer.domElement);
      this.canvas = this.renderer.domElement;

      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(C.bg);
      this.scene.fog = new THREE.Fog(C.bg, 22, 42);

      this.camera = new THREE.PerspectiveCamera(48, 1, 0.1, 100);
      this.camera.position.set(0, 5.3, 11.8);

      this.controls = new OrbitControls(this.camera, this.canvas);
      this.controls.target.set(0, 1.7, 0.6);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.06;
      this.controls.maxPolarAngle = Math.PI * 0.49;
      this.controls.minDistance = 6;
      this.controls.maxDistance = 34;
      this.controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
      this.controls.update();

      this._lights();
      this._ground();
      this._gallery();
      this._robots();
      this._tokens();
      this._effects();
      this._raycast();
      this.resize();
    }

    // ------------------------------------------------------------ lights
    _lights() {
      this.scene.add(new THREE.HemisphereLight(0x93b8ff, 0x0b1120, 0.85));
      const key = new THREE.DirectionalLight(0xfff2dd, 2.1);
      key.position.set(7, 13, 9);
      key.castShadow = true;
      key.shadow.mapSize.set(2048, 2048);
      key.shadow.camera.left = -13; key.shadow.camera.right = 13;
      key.shadow.camera.top = 13; key.shadow.camera.bottom = -13;
      key.shadow.bias = -0.0006;
      this.scene.add(key);
      const rim = new THREE.DirectionalLight(0x4dc3ff, 1.0);
      rim.position.set(-9, 7, -8);
      this.scene.add(rim);
      const warm = new THREE.PointLight(0xffb46b, 0.7, 20);
      warm.position.set(3, 4, 5);
      this.scene.add(warm);
    }

    _ground() {
      const disc = new THREE.Mesh(new THREE.CircleGeometry(17, 64),
        new THREE.MeshStandardMaterial({ color: C.ground, roughness: 0.52, metalness: 0.38 }));
      disc.rotation.x = -Math.PI / 2;
      disc.receiveShadow = true;
      this.scene.add(disc);
      const grid = new THREE.GridHelper(34, 34, C.gridA, C.gridB);
      grid.position.y = 0.004;
      grid.material.transparent = true;
      grid.material.opacity = 0.55;
      this.scene.add(grid);
      const ring = new THREE.Mesh(new THREE.TorusGeometry(6.5, 0.03, 8, 128),
        new THREE.MeshBasicMaterial({ color: 0x2c6ea8, transparent: true, opacity: 0.7 }));
      ring.rotation.x = -Math.PI / 2; ring.position.y = 0.01;
      this.scene.add(ring);
    }

    // ------------------------------------------------------------ 125 objects
    _gallery() {
      this.objects = [];
      this.pickMeshes = [];
      const geos = {
        ball: new THREE.SphereGeometry(0.17, 24, 16),
        cube: new THREE.BoxGeometry(0.26, 0.26, 0.26),
        cone: new THREE.ConeGeometry(0.16, 0.3, 20),
        ring: new THREE.TorusGeometry(0.15, 0.055, 12, 24),
        star: starGeometry(0.18, 0.075, 0.06)
      };
      const mats = [];
      for (let c = 0; c < 5; c++) {
        mats.push([]);
        for (let p = 0; p < 5; p++) {
          const map = p === 0 ? null : makePatternTexture(L.OBJECT_COLORS[c], p, L.PATTERN_ACCENTS[c]);
          mats[c].push(new THREE.MeshStandardMaterial({
            color: p === 0 ? L.OBJECT_COLORS[c] : 0xffffff, map, roughness: 0.36, metalness: 0.18
          }));
        }
      }
      this.objectMats = mats;
      const shapeKeys = ["ball", "cube", "cone", "ring", "star"];
      const pedGeo = new THREE.CylinderGeometry(0.16, 0.19, 0.06, 20);
      const pedMat = new THREE.MeshStandardMaterial({ color: C.pedestal, roughness: 0.4, metalness: 0.5 });
      const goldMat = new THREE.MeshStandardMaterial({ color: C.gold, emissive: 0x6b4a00, emissiveIntensity: 0.8, roughness: 0.25, metalness: 0.8 });
      this.examRims = [];
      this.objectGroups = [];
      for (let c = 0; c < 5; c++) {
        for (let i = 0; i < 25; i++) {
          const shape = (i / 5) | 0, pattern = i % 5;
          const id = c * 25 + shape * 5 + pattern;
          const R = 8.4 + c * 0.95;
          const a = -1.12 + 2.24 * (i / 24);
          const x = Math.sin(a) * R, z = -Math.cos(a) * R, y = 0.42 + c * 0.2;
          const grp = new THREE.Group();
          grp.position.set(x, y, z);
          grp.lookAt(0, y, 0);
          const ped = new THREE.Mesh(pedGeo, pedMat);
          ped.position.y = -0.08; ped.receiveShadow = true; ped.castShadow = true;
          grp.add(ped);
          const mesh = new THREE.Mesh(geos[shapeKeys[shape]], mats[c][pattern]);
          mesh.position.y = 0.1;
          mesh.castShadow = true;
          mesh.userData.objId = id;
          grp.add(mesh);
          this.pickMeshes.push(mesh);
          const rim = new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.018, 8, 28), goldMat);
          rim.rotation.x = -Math.PI / 2; rim.position.y = -0.045;
          rim.visible = !!(this.opts.isExam && this.opts.isExam(id));
          grp.add(rim);
          grp.userData.examRim = rim;
          this.examRims.push(grp);
          this.scene.add(grp);
          this.objectGroups.push(grp);
        }
      }
    }

    // ------------------------------------------------------------ robots
    _makeRobot(bodyColor, isBlue) {
      const root = new THREE.Group();
      const shell = new THREE.MeshStandardMaterial({ color: bodyColor, roughness: 0.32, metalness: 0.55 });
      const dark = new THREE.MeshStandardMaterial({ color: 0x121a2a, roughness: 0.45, metalness: 0.6 });
      const glow = new THREE.MeshBasicMaterial({ color: isBlue ? 0x6cf0ff : 0xffc46c });

      const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.3, 0.5, 8, 20), shell);
      torso.position.y = 0.78; torso.castShadow = true;
      root.add(torso);
      const chest = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.22, 0.14), dark);
      chest.position.set(0, 0.86, 0.26);
      root.add(chest);
      const emitter = new THREE.Mesh(new THREE.SphereGeometry(0.07, 16, 12), glow);
      emitter.position.set(0, 0.86, 0.34);
      root.add(emitter);

      // hover base
      const base = new THREE.Mesh(new THREE.ConeGeometry(0.34, 0.3, 20, 1, true), dark);
      base.position.y = 0.28; base.rotation.x = Math.PI;
      root.add(base);
      const jet = new THREE.Mesh(new THREE.CircleGeometry(0.19, 20), new THREE.MeshBasicMaterial({ color: isBlue ? 0x2b7fff : 0xff7a2b, transparent: true, opacity: 0.7 }));
      jet.rotation.x = Math.PI / 2; jet.position.y = 0.12;
      root.add(jet);

      const head = new THREE.Group();
      head.position.y = 1.42;
      root.add(head);
      const skull = new THREE.Mesh(new THREE.SphereGeometry(0.2, 24, 18), shell);
      skull.scale.set(1, 0.92, 1); skull.castShadow = true;
      head.add(skull);
      const face = new THREE.Mesh(new THREE.SphereGeometry(0.15, 20, 14, 0, Math.PI * 2, 0, Math.PI * 0.55), dark);
      face.position.set(0, -0.02, 0.12); face.rotation.x = Math.PI * 0.32;
      head.add(face);
      const eyeL = new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 10), glow);
      const eyeR = eyeL.clone();
      eyeL.position.set(-0.06, 0.02, 0.19); eyeR.position.set(0.06, 0.02, 0.19);
      head.add(eyeL, eyeR);
      const antenna = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.012, 0.2, 6), dark);
      antenna.position.y = 0.26; head.add(antenna);
      const antTip = new THREE.Mesh(new THREE.SphereGeometry(0.035, 10, 8), glow);
      antTip.position.y = 0.37; head.add(antTip);

      // glass brain dome
      const dome = new THREE.Mesh(new THREE.SphereGeometry(0.47, 28, 20),
        new THREE.MeshStandardMaterial({ color: C.glass, transparent: true, opacity: 0.14, depthWrite: false,
          roughness: 0.1, metalness: 0.1, side: THREE.DoubleSide }));
      dome.position.y = 0.02;
      head.add(dome);
      const domeRim = new THREE.Mesh(new THREE.TorusGeometry(0.34, 0.012, 8, 48),
        new THREE.MeshBasicMaterial({ color: 0x8fd8ff, transparent: true, opacity: 0.55 }));
      domeRim.rotation.x = Math.PI / 2; domeRim.position.y = -0.3;
      head.add(domeRim);

      const arms = [];
      for (const side of [-1, 1]) {
        const shoulder = new THREE.Group();
        shoulder.position.set(side * 0.36, 1.0, 0);
        root.add(shoulder);
        const upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.075, 0.26, 6, 12), shell);
        upper.position.y = -0.16; upper.castShadow = true;
        shoulder.add(upper);
        const elbow = new THREE.Group();
        elbow.position.y = -0.34;
        shoulder.add(elbow);
        const fore = new THREE.Mesh(new THREE.CapsuleGeometry(0.065, 0.24, 6, 12), dark);
        fore.position.y = -0.15;
        elbow.add(fore);
        const hand = new THREE.Mesh(new THREE.SphereGeometry(0.085, 14, 10), shell);
        hand.position.y = -0.32;
        elbow.add(hand);
        arms.push({ shoulder, elbow, hand, side });
      }

      root.userData = { head, arms, torso, emitter, jet, isBlue };
      return root;
    }

    _robots() {
      this.blueBot = this._makeRobot(C.blue, true);
      this.orangeBot = this._makeRobot(C.orange, false);
      this.blueHome = new THREE.Vector3(-2.0, 0, 2.3);
      this.orangeHome = new THREE.Vector3(2.0, 0, 2.3);
      this.blueBot.position.copy(this.blueHome);
      this.orangeBot.position.copy(this.orangeHome);
      this.blueBot.rotation.y = Math.PI * 0.32;
      this.orangeBot.rotation.y = -Math.PI * 0.32;
      this.scene.add(this.blueBot, this.orangeBot);

      // communication pedestal
      const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 1.0, 0.14, 32),
        new THREE.MeshStandardMaterial({ color: 0x16202f, roughness: 0.35, metalness: 0.7 }));
      ped.position.set(0, 0.55, 0.3); ped.receiveShadow = true;
      this.scene.add(ped);
      const column = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.16, 0.5, 16),
        new THREE.MeshStandardMaterial({ color: 0x1b2a40, roughness: 0.3, metalness: 0.8 }));
      column.position.set(0, 0.32, 0.3); this.scene.add(column);
      this.slotRings = [];
      for (let s = 0; s < 3; s++) {
        const r = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.012, 8, 32),
          new THREE.MeshBasicMaterial({ color: 0x2f6f9f, transparent: true, opacity: 0.55 }));
        r.rotation.x = -Math.PI / 2;
        r.position.set((s - 1) * 0.9, 0.64, 0.3);
        this.scene.add(r); this.slotRings.push(r);
      }

      this._brainDome(this.blueBot, 69, true);
      this._brainDome(this.orangeBot, 75, false);

      // held object hologram
      this.heldObj = new THREE.Mesh(new THREE.SphereGeometry(0.16, 16, 12),
        new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x224466, emissiveIntensity: 0.4, transparent: true, opacity: 0.95 }));
      this.heldObj.visible = false;
      this.scene.add(this.heldObj);
      this.guessedObj = new THREE.Mesh(new THREE.SphereGeometry(0.16, 16, 12),
        new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x442211, emissiveIntensity: 0.4 }));
      this.guessedObj.visible = false;
      this.scene.add(this.guessedObj);
      this.matchRing = new THREE.Mesh(new THREE.TorusGeometry(1.05, 0.035, 10, 64),
        new THREE.MeshBasicMaterial({ color: 0x3df5a8, transparent: true, opacity: 0.8, blending: THREE.AdditiveBlending, depthWrite: false }));
      this.matchRing.rotation.x = -Math.PI / 2;
      this.matchRing.position.set(0, 0.6, 0.3);
      this.scene.add(this.matchRing);
    }

    _brainDome(bot, size, isBlue) {
      const head = bot.userData.head;
      const nodes = [];
      const grp = new THREE.Group();
      grp.position.y = 0.02;
      head.add(grp);
      const N = size;
      const pts = [];
      for (let i = 0; i < N; i++) {
        const y = 1 - (2 * i + 1) / N;
        const r = Math.sqrt(Math.max(0, 1 - y * y));
        const phi = i * 2.399963229728653;
        pts.push(new THREE.Vector3(Math.cos(phi) * r, y, Math.sin(phi) * r).multiplyScalar(0.3));
      }
      this.brainPts = this.brainPts || {};
      const posArr = new Float32Array(N * 3), colArr = new Float32Array(N * 3);
      for (let i = 0; i < N; i++) { posArr[i * 3] = pts[i].x; posArr[i * 3 + 1] = pts[i].y; posArr[i * 3 + 2] = pts[i].z; }
      const ngeo = new THREE.BufferGeometry();
      ngeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
      ngeo.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
      const nmat = new THREE.PointsMaterial({ size: 0.036, vertexColors: true, transparent: true, opacity: 0.95, depthWrite: false });
      const points = new THREE.Points(ngeo, nmat);
      grp.add(points);
      nodes.push(points);

      const segs = [];
      const per = 3;
      for (let j = 1; j < N; j++) {
        for (let k = 0; k < per; k++) segs.push([j, k]);
      }
      const spos = new Float32Array(segs.length * 6), scol = new Float32Array(segs.length * 6);
      const lgeo = new THREE.BufferGeometry();
      lgeo.setAttribute("position", new THREE.BufferAttribute(spos, 3));
      lgeo.setAttribute("color", new THREE.BufferAttribute(scol, 3));
      const lmat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.34, depthWrite: false, blending: THREE.AdditiveBlending });
      const lines = new THREE.LineSegments(lgeo, lmat);
      grp.add(lines);

      const rec = { grp, points, lines, pts, segs, size, isBlue };
      if (isBlue) this.blueBot.userData.brain = rec; else this.orangeBot.userData.brain = rec;
    }

    _updateDome(rec, brain, frame) {
      const pos = rec.points.geometry.attributes.position.array;
      const col = rec.points.geometry.attributes.color.array;
      const amp = brain.curAmpX;
      for (let i = 0; i < rec.size; i++) {
        const a = amp[i];
        const mag = a < 0 ? -a : a;
        const t = mag / 127;
        const dim = 0.22 + 0.78 * t;
        if (a >= 0) {
          if (rec.isBlue) { col[i * 3] = 0.25 * dim; col[i * 3 + 1] = (0.7 + 0.3 * t) * dim; col[i * 3 + 2] = dim; }
          else { col[i * 3] = dim; col[i * 3 + 1] = (0.55 + 0.45 * t) * dim; col[i * 3 + 2] = 0.18 * dim; }
        } else {
          col[i * 3] = dim; col[i * 3 + 1] = 0.1 * dim; col[i * 3 + 2] = 0.85 * dim;
        }
      }
      rec.points.geometry.attributes.color.needsUpdate = true;
      rec.points.geometry.attributes.position.needsUpdate = true;

      const sp = rec.lines.geometry.attributes.position.array;
      const sc = rec.lines.geometry.attributes.color.array;
      for (let s = 0; s < rec.segs.length; s++) {
        const j = rec.segs[s][0], k = rec.segs[s][1];
        const src = brain.source[j * brain.fibers + k];
        sp[s * 6] = rec.pts[src].x; sp[s * 6 + 1] = rec.pts[src].y; sp[s * 6 + 2] = rec.pts[src].z;
        sp[s * 6 + 3] = rec.pts[j].x; sp[s * 6 + 4] = rec.pts[j].y; sp[s * 6 + 5] = rec.pts[j].z;
        const a = amp[j]; const t = Math.min(1, Math.abs(a) / 127);
        if (rec.isBlue) { sc[s * 6] = 0.2 * t; sc[s * 6 + 1] = 0.6 * t; sc[s * 6 + 2] = 1.0 * t; }
        else { sc[s * 6] = 1.0 * t; sc[s * 6 + 1] = 0.5 * t; sc[s * 6 + 2] = 0.15 * t; }
        sc[s * 6 + 3] = sc[s * 6]; sc[s * 6 + 4] = sc[s * 6 + 1]; sc[s * 6 + 5] = sc[s * 6 + 2];
      }
      rec.lines.geometry.attributes.position.needsUpdate = true;
      rec.lines.geometry.attributes.color.needsUpdate = true;
    }

    // ------------------------------------------------------------ tokens
    _tokens() {
      this.tokenTextures = [];
      this.tokenMats = [];
      for (let s = 0; s < 10; s++) {
        this.tokenTextures.push(makeGlyphTexture(L.SYMBOL_TAGS[s], L.SYMBOL_COLORS[s]));
        this.tokenMats.push(new THREE.MeshStandardMaterial({
          color: L.SYMBOL_COLORS[s], emissive: L.SYMBOL_COLORS[s], emissiveIntensity: 0.35,
          map: this.tokenTextures[s], roughness: 0.3, metalness: 0.4
        }));
      }
      const geo = new THREE.BoxGeometry(0.46, 0.46, 0.12);
      this.trayMats = [];
      this.trayTokens = [];
      for (let s = 0; s < 10; s++) {
        const tm = this.tokenMats[s].clone();
        tm.transparent = true; tm.opacity = 0.35; tm.depthWrite = false;
        this.trayMats.push(tm);
        const m = new THREE.Mesh(geo, tm);
        m.position.set((s - 4.5) * 0.31, 0.22, 3.15);
        m.scale.setScalar(0.72);
        m.rotation.x = -0.35;
        this.scene.add(m);
        this.trayTokens.push(m);
      }
      this.activeTokens = [];
      for (let s = 0; s < 3; s++) {
        const m = new THREE.Mesh(geo, this.tokenMats[0]);
        m.visible = false;
        this.scene.add(m);
        this.activeTokens.push(m);
      }
      this.tokenSeq = { msg: [0, 0, 0], start: -1, nextMsg: null };
    }

    _bezier(p0, p1, p2, t) {
      const u = 1 - t;
      return new THREE.Vector3(
        u * u * p0.x + 2 * u * t * p1.x + t * t * p2.x,
        u * u * p0.y + 2 * u * t * p1.y + t * t * p2.y,
        u * u * p0.z + 2 * u * t * p1.z + t * t * p2.z
      );
    }

    _updateTokens(sim, dt) {
      const seq = this.tokenSeq;
      const changed = sim.stageMsg[0] !== seq.msg[0] || sim.stageMsg[1] !== seq.msg[1] || sim.stageMsg[2] !== seq.msg[2];
      if (changed) {
        seq.pending = [sim.stageMsg[0], sim.stageMsg[1], sim.stageMsg[2]];
        if (seq.start < 0) { seq.msg = seq.pending; seq.pending = null; seq.start = this.time; }
      }
      if (seq.start < 0) return;
      for (let s = 0; s < 10; s++) this.trayMats[s].opacity = seq.msg.indexOf(s) >= 0 ? 0.95 : 0.35;
      const t = this.time - seq.start;
      const emitter = new THREE.Vector3(-1.45, 1.45, 2.0);
      const orangeIn = new THREE.Vector3(1.45, 1.55, 2.0);
      for (let s = 0; s < 3; s++) {
        const tok = this.activeTokens[s];
        const target = this.slotRings[s].position;
        const slotP = new THREE.Vector3(target.x, 1.7, 1.0);
        const mid = new THREE.Vector3((emitter.x + orangeIn.x) * 0.5, 2.25, 1.35);
        let pos = null;
        const pop = s * 0.12;
        if (t >= pop && t < pop + 0.35) pos = this._bezier(emitter, new THREE.Vector3(emitter.x, 2.0, 1.4), slotP, (t - pop) / 0.35);
        else if (t >= pop + 0.35 && t < 0.9 + s * 0.1) pos = slotP.clone().add(new THREE.Vector3(0, Math.sin((t * 4 + s) * 1.7) * 0.02, 0));
        else if (t >= 0.9 + s * 0.1 && t < 1.35 + s * 0.1) pos = this._bezier(slotP, mid, orangeIn, (t - (0.9 + s * 0.1)) / 0.45);
        if (pos) {
          tok.visible = true;
          tok.position.copy(pos);
          tok.material = this.tokenMats[seq.msg[s]];
          tok.lookAt(this.camera.position);
          tok.scale.setScalar(1.45);
        } else tok.visible = t < 1.6 + s * 0.1 ? tok.visible : false;
      }
      if (t > 1.6) {
        if (seq.pending) { seq.msg = seq.pending; seq.pending = null; seq.start = this.time; }
        else seq.start = -1;
      }
    }

    // ------------------------------------------------------------ effects
    _effects() {
      // credit wave: Orange head -> Blue head
      const p0 = new THREE.Vector3(1.9, 1.7, 2.2);
      const p2 = new THREE.Vector3(-1.9, 1.75, 2.2);
      const p1 = new THREE.Vector3(0, 2.9, 1.4);
      const curve = new THREE.QuadraticBezierCurve3(p0, p1, p2);
      const geo = new THREE.TubeGeometry(curve, 48, 0.03, 8, false);
      this.creditMat = new THREE.MeshBasicMaterial({ color: 0xff5544, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
      this.creditWave = new THREE.Mesh(geo, this.creditMat);
      this.scene.add(this.creditWave);

      // bottleneck ring + 52 miniature pairs
      this.bottleneck = new THREE.Group();
      this.bottleneck.position.set(-1.1, 4.25, 0.3);
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1.5, 0.045, 12, 96),
        new THREE.MeshBasicMaterial({ color: 0x7bdcff, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending }));
      this.bottleneckRing = ring;
      this.bottleneck.add(ring);
      const ring2 = new THREE.Mesh(new THREE.TorusGeometry(1.15, 0.02, 8, 80),
        new THREE.MeshBasicMaterial({ color: 0xc79bff, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending }));
      this.bottleneckRing2 = ring2;
      this.bottleneck.add(ring2);
      const markGeo = new THREE.SphereGeometry(0.045, 8, 6);
      this.bottleneckMarks = [];
      for (let i = 0; i < 52; i++) {
        const m = new THREE.Mesh(markGeo, new THREE.MeshBasicMaterial({ color: L.OBJECT_COLORS[i % 5], transparent: true, opacity: 0 }));
        this.bottleneck.add(m);
        this.bottleneckMarks.push(m);
      }
      const lc = document.createElement("canvas");
      lc.width = 1280; lc.height = 160;
      const lg = lc.getContext("2d");
      lg.fillStyle = "rgba(4,10,20,0.82)"; lg.fillRect(0, 0, 1280, 160);
      lg.strokeStyle = "rgba(123,220,255,0.9)"; lg.lineWidth = 4; lg.strokeRect(2, 2, 1276, 156);
      lg.fillStyle = "#9be8ff";
      lg.font = "bold 44px ui-monospace, Menlo, monospace";
      lg.textAlign = "center"; lg.textBaseline = "middle";
      lg.fillText("50% BOTTLENECK \u00b7 52 / 105 SENTENCES", 640, 82);
      const ltex = new THREE.CanvasTexture(lc);
      ltex.colorSpace = THREE.SRGBColorSpace;
      this.bottleneckLabel = new THREE.Sprite(new THREE.SpriteMaterial({ map: ltex, transparent: true, depthWrite: false, opacity: 0 }));
      this.bottleneckLabel.scale.set(4.0, 0.5, 1);
      this.bottleneck.add(this.bottleneckLabel);
      this.scene.add(this.bottleneck);
    }

    // ------------------------------------------------------------ picking
    _raycast() {
      const ray = new THREE.Raycaster();
      const ndc = new THREE.Vector2();
      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      let downX = 0, downY = 0;
      this.canvas.addEventListener("pointerdown", (e) => { downX = e.clientX; downY = e.clientY; });
      this.canvas.addEventListener("pointerup", (e) => {
        if (Math.abs(e.clientX - downX) > 5 || Math.abs(e.clientY - downY) > 5) return;
        const r = this.canvas.getBoundingClientRect();
        ndc.x = ((e.clientX - r.left) / r.width) * 2 - 1;
        ndc.y = -((e.clientY - r.top) / r.height) * 2 + 1;
        ray.setFromCamera(ndc, this.camera);
        const hits = ray.intersectObjects(this.pickMeshes, false);
        if (hits.length && this.opts.onPick) this.opts.onPick(hits[0].object.userData.objId);
      });
    }

    syncExamRims(sim) {
      for (let id = 0; id < this.objectGroups.length; id++) {
        const rim = this.objectGroups[id].userData.examRim;
        if (rim) rim.visible = !!sim.isExam[id];
      }
    }

    /** Forget the current pulse state (called when a new simulation is created). */
    resync() { this._needResync = true; this.turnoverPulse = 0; this.creditPulse = 0; }

    setExamMode(on) {
      this.examMode = on;
      for (let i = 0; i < this.objectGroups.length; i++) {
        const isExam = this.opts.isExam && this.opts.isExam(i);
        this.objectGroups[i].visible = !on || isExam;
      }
    }

    highlightObject(id) {
      for (let i = 0; i < this.objectGroups.length; i++) {
        const s = i === id ? 1.35 : 1;
        this.objectGroups[i].scale.setScalar(s);
      }
    }

    resetCamera() { this.controls.reset(); }

    // ------------------------------------------------------------ main update
    update(sim, dt) {
      this.time += dt;
      const t = this.time;

      // effects triggers (resync on first frame / new sim so frame 1 shows no bogus pulse)
      if (this._needResync) {
        this.lastCredit = sim.creditSerial;
        this.lastTurnover = sim.turnoverSerial;
        this._needResync = false;
      }
      if (sim.creditSerial !== this.lastCredit) { this.lastCredit = sim.creditSerial; this.creditPulse = 1; }
      this.creditPulse = Math.max(0, this.creditPulse - dt * 2.6);
      if (sim.turnoverSerial !== this.lastTurnover) { this.lastTurnover = sim.turnoverSerial; this.turnoverPulse = 1.4; }
      this.turnoverPulse = Math.max(0, this.turnoverPulse - dt);
      if (sim.finished && !sim.inTransmission) { this.turnoverPulse = 0; this.lastTurnover = sim.turnoverSerial; }

      // credit wave
      this.creditMat.opacity = this.creditPulse * 0.85;
      this.creditWave.scale.setScalar(1 + (1 - this.creditPulse) * 0.05);

      // bottleneck animation: only during a real turnover or transmission
      const bp = Math.min(1, this.turnoverPulse / 1.4);
      const showRing = sim.inTransmission || this.turnoverPulse > 0;
      const pulse = 0.55 + 0.35 * Math.sin(t * 4);
      const ringOp = showRing ? (bp > 0 ? Math.sin(bp * Math.PI) * 0.9 : 0.45) * pulse : 0;
      this.bottleneckRing.material.opacity = ringOp;
      this.bottleneckRing2.material.opacity = ringOp * 0.7;
      this.bottleneckLabel.material.opacity = showRing ? 0.95 : 0;
      this.bottleneckRing.rotation.z = t * 0.8;
      this.bottleneckRing2.rotation.z = -t * 1.2;
      for (let i = 0; i < this.bottleneckMarks.length; i++) {
        const m = this.bottleneckMarks[i];
        const ph = ((t * 0.9 + i / 52) % 1);
        const a = i * 2.399 + t * 0.6;
        const r = 1.5 * (1 - ph) + 0.25;
        m.position.set(Math.cos(a) * r, (ph - 0.5) * 1.6, Math.sin(a) * r);
        m.material.opacity = showRing ? Math.sin(ph * Math.PI) * 0.85 : 0;
      }
      this.bottleneck.visible = showRing;

      // robots: dim during turnover, reach when active
      const dim = bp > 0 ? 0.45 + 0.55 * (1 - bp) : 1;
      this.blueBot.scale.setScalar(1.24 + 0.08 * dim);
      this.orangeBot.scale.setScalar(1.24 + 0.08 * dim);
      const hovering = Math.sin(t * 1.7) * 0.03;
      const reach = sim.inTransmission ? 0 : 0.35 + 0.25 * Math.sin(t * 2.2);
      const glide = Math.min(1, dt * 3);
      this.blueBot.position.x += ((sim.inTransmission ? -2.0 : -1.55) - this.blueBot.position.x) * glide;
      this.orangeBot.position.x += ((sim.inTransmission ? 2.0 : 1.55) - this.orangeBot.position.x) * glide;
      for (const bot of [this.blueBot, this.orangeBot]) {
        bot.position.y = hovering;
        const ud = bot.userData;
        ud.head.rotation.y = Math.sin(t * 0.7 + (ud.isBlue ? 0 : 1.7)) * 0.25;
        ud.head.rotation.x = Math.sin(t * 0.5) * 0.06;
        ud.arms.forEach((arm, i) => {
          arm.shoulder.rotation.x = -reach * (0.7 + 0.2 * Math.sin(t * 2 + i));
          arm.shoulder.rotation.z = arm.side * (0.25 + 0.2 * reach);
          arm.elbow.rotation.x = reach * 0.9;
        });
        ud.jet.material.opacity = 0.55 + 0.2 * Math.sin(t * 9 + (ud.isBlue ? 0 : 2));
        ud.jet.scale.setScalar(0.9 + 0.15 * Math.sin(t * 11));
      }

      // brain domes
      const frame = (t * 60) | 0;
      if ((frame & 1) === 0) {
        this._updateDome(this.blueBot.userData.brain, sim.blue, frame);
        this._updateDome(this.orangeBot.userData.brain, sim.orange, frame);
      }

      // held object
      const id = this.stageHold > 0 ? this.stageOverrideId : sim.stageObjId;
      const grp = this.objectGroups[id];
      if (grp) {
        const mesh = grp.children[1];
        this.heldObj.visible = true;
        this.heldObj.geometry = mesh.geometry;
        this.heldObj.material = mesh.material;
        this.heldObj.position.lerp(new THREE.Vector3(-1.25, 1.65 + Math.sin(t * 3) * 0.05, 2.05), 0.12);
        this.heldObj.rotation.y += dt * 1.4;
        this.heldObj.rotation.x = Math.sin(t * 1.3) * 0.3;
        this.heldObj.scale.setScalar(1.35);
      }
      const guessGrp = this.objectGroups[sim.stageGuessId];
      if (guessGrp) {
        const gmesh = guessGrp.children[1];
        this.guessedObj.visible = true;
        this.guessedObj.geometry = gmesh.geometry;
        this.guessedObj.material = gmesh.material;
        this.guessedObj.position.lerp(new THREE.Vector3(1.25, 1.65 + Math.sin(t * 3 + 1) * 0.05, 2.05), 0.12);
        this.guessedObj.rotation.y -= dt * 1.4;
        this.guessedObj.scale.setScalar(1.35);
      }
      const match = sim.stageGuessId === sim.stageObjId;
      this.matchRing.material.color.setHex(match ? 0x3df5a8 : 0xff5544);
      this.matchRing.material.opacity = 0.35 + 0.45 * (0.5 + 0.5 * Math.sin(t * (match ? 5 : 9)));
      this.matchRing.scale.setScalar(1 + 0.05 * Math.sin(t * 4));
      if (this.stageHold > 0) this.stageHold -= dt;

      // WASD pan: move camera and orbit target together on the XZ plane
      const dist = this.camera.position.distanceTo(this.controls.target);
      const sp = Math.min(9, Math.max(2, dist * 0.55)) * dt;
      const fwd = new THREE.Vector3();
      this.camera.getWorldDirection(fwd); fwd.y = 0; fwd.normalize();
      const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0)).normalize();
      const mv = new THREE.Vector3();
      if (this.keys["w"]) mv.add(fwd);
      if (this.keys["s"]) mv.sub(fwd);
      if (this.keys["d"]) mv.add(right);
      if (this.keys["a"]) mv.sub(right);
      if (mv.lengthSq() > 0) {
        mv.normalize().multiplyScalar(sp);
        this.camera.position.add(mv);
        this.controls.target.add(mv);
      }

      this._updateTokens(sim, dt);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    }

    resize() {
      const w = this.container.clientWidth || 960;
      const h = this.container.clientHeight || 540;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
  }

  global.LanguageScene = LanguageScene;
})(typeof globalThis !== "undefined" ? globalThis : this);
