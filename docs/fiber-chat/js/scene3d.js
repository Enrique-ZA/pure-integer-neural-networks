/*
 * scene3d.js -- FiberChat3D hero stage: one articulated 3D robot facing the
 * viewer with a transparent glass brain dome (NO transmission), glowing
 * QNeuron nodes, horizontal lateral fiber arcs driven by live integer
 * activations, LED eyes and a chest emitter that pulses per emitted word/byte.
 *
 * Uses the bundled Three.js + OrbitControls, zero external assets.
 */
(function (global) {
  "use strict";
  const THREE = global.THREE;
  const OrbitControls = global.OrbitControls;

  const C = {
    bg: 0x070c16,
    ground: 0x0b1422,
    gridA: 0x1a3a5c,
    gridB: 0x0f2138,
    shell: 0x416f9e,
    shellLight: 0x9fb9d4,
    dark: 0x121a2a,
    cyan: 0x63e8ff,
    cyanSoft: 0x3fb8e8,
    amber: 0xffb35c,
    glass: 0xa8dcff
  };

  const RING_COUNT = 8;
  const RING_NODES = 22;

  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }

  class FiberChatScene {
    constructor(container) {
      this.container = container;
      this.time = 0;
      this.lastT = 0;
      this.pulseLevel = 0;
      this.bytePulse = 0;
      this.wordPulse = 0;
      this.thinking = false;
      this.speaking = false;
      this.ringBoost = new Array(RING_COUNT).fill(0);
      this.ringAct = new Array(RING_COUNT).fill(0);
      this.pointerX = 0;
      this.pointerY = 0;
      this.headYaw = 0;
      this.headPitch = 0;
      this.keys = Object.create(null);
      this.dust = [];

      this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
      this.renderer.setPixelRatio(Math.min(global.devicePixelRatio || 1, 2));
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.08;
      this.renderer.setClearColor(C.bg, 1);
      container.appendChild(this.renderer.domElement);
      this.canvas = this.renderer.domElement;
      this.canvas.style.display = "block";
      this.canvas.style.width = "100%";
      this.canvas.style.height = "100%";

      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(C.bg);
      this.scene.fog = new THREE.Fog(C.bg, 11, 28);

      this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 80);
      this.homePos = new THREE.Vector3(0, 1.78, 7.2);
      this.homeTarget = new THREE.Vector3(0, 1.52, 0);
      this.camera.position.copy(this.homePos);

      this.controls = new OrbitControls(this.camera, this.canvas);
      this.controls.target.copy(this.homeTarget);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.07;
      this.controls.minDistance = 4.1;
      this.controls.maxDistance = 15;
      this.controls.minPolarAngle = Math.PI * 0.16;
      this.controls.maxPolarAngle = Math.PI * 0.515;
      this.controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
      this.controls.update();

      this._lights();
      this._studio();
      this._robot();
      this._bindEvents();
      this.resize();
    }

    _lights() {
      this.scene.add(new THREE.HemisphereLight(0x9ccfff, 0x070b14, 0.75));
      const key = new THREE.DirectionalLight(0xe8f4ff, 2.35);
      key.position.set(4.5, 8.5, 6.5);
      key.castShadow = true;
      key.shadow.mapSize.set(1024, 1024);
      key.shadow.camera.left = -5; key.shadow.camera.right = 5;
      key.shadow.camera.top = 6; key.shadow.camera.bottom = -2;
      key.shadow.bias = -0.0008;
      this.scene.add(key);

      const rimL = new THREE.DirectionalLight(0x39c9ff, 1.55);
      rimL.position.set(-5.5, 4.2, -4.2);
      this.scene.add(rimL);
      const rimR = new THREE.DirectionalLight(0xff9e57, 0.9);
      rimR.position.set(5.5, 3.0, -5.0);
      this.scene.add(rimR);

      const front = new THREE.PointLight(0x5ad8ff, 1.1, 9, 2);
      front.position.set(0, 2.1, 3.4);
      this.scene.add(front);

      const eyeLight = new THREE.PointLight(0x66e8ff, 1.2, 3.2, 2);
      eyeLight.position.set(0, 2.24, 0.75);
      this.scene.add(eyeLight);
      this.eyeLight = eyeLight;

      const chestLight = new THREE.PointLight(0x62e6ff, 1.5, 4.2, 2);
      chestLight.position.set(0, 1.42, 0.9);
      this.scene.add(chestLight);
      this.chestLight = chestLight;
    }

    _studio() {
      const floor = new THREE.Mesh(
        new THREE.CircleGeometry(11, 64),
        new THREE.MeshStandardMaterial({ color: C.ground, roughness: 0.42, metalness: 0.52 })
      );
      floor.rotation.x = -Math.PI / 2;
      floor.receiveShadow = true;
      this.scene.add(floor);

      const grid = new THREE.GridHelper(22, 22, C.gridA, C.gridB);
      grid.position.y = 0.008;
      grid.material.transparent = true;
      grid.material.opacity = 0.38;
      this.scene.add(grid);

      for (let i = 0; i < 4; i++) {
        const r = 1.45 + i * 0.85;
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(r, i === 0 ? 0.022 : 0.01, 8, 96),
          new THREE.MeshBasicMaterial({
            color: i === 0 ? 0x4bd8ff : 0x23557d,
            transparent: true,
            opacity: i === 0 ? 0.60 : 0.34
          })
        );
        ring.rotation.x = -Math.PI / 2;
        ring.position.y = 0.015 + i * 0.002;
        this.scene.add(ring);
        if (i === 0) this.floorRing = ring;
      }

      // Back studio halo arches.
      const halo1 = new THREE.Mesh(
        new THREE.TorusGeometry(2.25, 0.024, 8, 96),
        new THREE.MeshBasicMaterial({ color: 0x2f9fd6, transparent: true, opacity: 0.34 })
      );
      halo1.position.set(0, 1.72, -2.5);
      this.scene.add(halo1);
      const halo2 = new THREE.Mesh(
        new THREE.TorusGeometry(2.62, 0.012, 8, 96),
        new THREE.MeshBasicMaterial({ color: 0xff9d58, transparent: true, opacity: 0.18 })
      );
      halo2.position.set(0, 1.72, -2.8);
      this.scene.add(halo2);
      this.halo1 = halo1;
      this.halo2 = halo2;

      // Console pedestal under the hovering robot.
      const ped = new THREE.Mesh(
        new THREE.CylinderGeometry(1.15, 1.32, 0.16, 48),
        new THREE.MeshStandardMaterial({ color: 0x16243a, roughness: 0.32, metalness: 0.78 })
      );
      ped.position.y = 0.08;
      ped.receiveShadow = true;
      ped.castShadow = true;
      this.scene.add(ped);
      const pedRing = new THREE.Mesh(
        new THREE.TorusGeometry(1.08, 0.025, 10, 64),
        new THREE.MeshBasicMaterial({ color: 0x52dcff, transparent: true, opacity: 0.7 })
      );
      pedRing.rotation.x = -Math.PI / 2;
      pedRing.position.y = 0.175;
      this.scene.add(pedRing);
      this.pedRing = pedRing;

      // Studio light bars in the back.
      for (const side of [-1, 1]) {
        const bar = new THREE.Mesh(
          new THREE.BoxGeometry(0.09, 2.5, 0.09),
          new THREE.MeshBasicMaterial({
            color: side < 0 ? 0x3ac7ff : 0xffa45e,
            transparent: true,
            opacity: 0.28
          })
        );
        bar.position.set(side * 2.9, 1.45, -2.0);
        this.scene.add(bar);
      }

      // Floating dust motes.
      const dustGeo = new THREE.BufferGeometry();
      const n = 90;
      const pos = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const x = ((i * 37) % 100) / 100 - 0.5;
        const y = ((i * 53) % 100) / 100;
        const z = ((i * 71) % 100) / 100 - 0.5;
        pos[i * 3] = x * 9;
        pos[i * 3 + 1] = 0.4 + y * 3.6;
        pos[i * 3 + 2] = z * 7 - 1.5;
        this.dust.push({ baseY: pos[i * 3 + 1], phase: i * 0.73 });
      }
      dustGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      this.dustPoints = new THREE.Points(dustGeo, new THREE.PointsMaterial({
        color: 0x6fd6ff, size: 0.028, transparent: true, opacity: 0.42, depthWrite: false
      }));
      this.scene.add(this.dustPoints);
    }

    _makeLimb(radius, length, mat) {
      const pivot = new THREE.Group();
      const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(radius, length, 6, 14), mat);
      mesh.position.y = -(length * 0.5 + radius * 0.5);
      mesh.castShadow = true;
      pivot.add(mesh);
      return { pivot, mesh };
    }

    _robot() {
      const root = new THREE.Group();
      root.position.set(0, 0.18, 0);
      root.scale.setScalar(1.08);
      this.scene.add(root);
      this.robot = root;

      const shell = new THREE.MeshStandardMaterial({ color: C.shell, roughness: 0.30, metalness: 0.72 });
      const shellLight = new THREE.MeshStandardMaterial({ color: C.shellLight, roughness: 0.34, metalness: 0.58 });
      const dark = new THREE.MeshStandardMaterial({ color: C.dark, roughness: 0.42, metalness: 0.68 });
      const glow = new THREE.MeshBasicMaterial({ color: C.cyan });

      // Hover base / jet.
      const baseCone = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.56, 0.28, 28), dark);
      baseCone.position.y = 0.30;
      baseCone.castShadow = true;
      root.add(baseCone);
      const baseRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.41, 0.035, 10, 36),
        new THREE.MeshStandardMaterial({ color: 0x3b8fc2, roughness: 0.25, metalness: 0.8, emissive: 0x0c4a6a, emissiveIntensity: 0.8 })
      );
      baseRing.rotation.x = Math.PI / 2;
      baseRing.position.y = 0.19;
      root.add(baseRing);
      const jet = new THREE.Mesh(
        new THREE.ConeGeometry(0.30, 0.38, 24, 1, true),
        new THREE.MeshBasicMaterial({ color: 0x44d7ff, transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false })
      );
      jet.rotation.x = Math.PI;
      jet.position.y = 0.04;
      root.add(jet);
      this.jet = jet;

      // Torso.
      const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.43, 0.68, 10, 24), shell);
      torso.position.y = 1.13;
      torso.castShadow = true;
      torso.receiveShadow = true;
      root.add(torso);
      this.torso = torso;

      const chestPlate = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.40, 0.16), dark);
      chestPlate.position.set(0, 1.18, 0.38);
      chestPlate.castShadow = true;
      root.add(chestPlate);
      const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.30, 0.36, 0.12, 24), dark);
      collar.position.y = 1.62;
      root.add(collar);
      const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.14, 0.20, 18), dark);
      neck.position.y = 1.76;
      root.add(neck);
      const neckRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.13, 0.018, 8, 28),
        new THREE.MeshBasicMaterial({ color: 0x55d8ff, transparent: true, opacity: 0.72 })
      );
      neckRing.rotation.x = Math.PI / 2;
      neckRing.position.y = 1.79;
      root.add(neckRing);

      // Waist belt.
      const belt = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.035, 10, 36), dark);
      belt.rotation.x = Math.PI / 2;
      belt.position.y = 0.78;
      root.add(belt);

      // Chest emitter (pulses live per byte/word).
      const emitterGroup = new THREE.Group();
      emitterGroup.position.set(0, 1.18, 0.48);
      root.add(emitterGroup);
      const emitterRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.145, 0.022, 10, 40),
        new THREE.MeshStandardMaterial({ color: 0x76e8ff, emissive: 0x2bbbe8, emissiveIntensity: 1.4, roughness: 0.2, metalness: 0.6 })
      );
      emitterGroup.add(emitterRing);
      const emitterCore = new THREE.Mesh(new THREE.SphereGeometry(0.078, 20, 14), glow.clone());
      emitterCore.position.z = 0.015;
      emitterGroup.add(emitterCore);
      const emitterHalo = new THREE.Mesh(
        new THREE.TorusGeometry(0.18, 0.012, 8, 40),
        new THREE.MeshBasicMaterial({ color: 0x8ff1ff, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false })
      );
      emitterGroup.add(emitterHalo);
      this.emitter = { group: emitterGroup, core: emitterCore, ring: emitterRing, halo: emitterHalo };

      // Two chest side vents.
      for (const side of [-1, 1]) {
        const vent = new THREE.Mesh(
          new THREE.BoxGeometry(0.06, 0.20, 0.03),
          new THREE.MeshBasicMaterial({ color: 0x45c7f2, transparent: true, opacity: 0.55 })
        );
        vent.position.set(side * 0.20, 1.18, 0.474);
        root.add(vent);
      }

      // Arms.
      this.arms = [];
      for (const side of [-1, 1]) {
        const shoulder = new THREE.Group();
        shoulder.position.set(side * 0.55, 1.50, 0.0);
        root.add(shoulder);
        const shoulderBall = new THREE.Mesh(new THREE.SphereGeometry(0.17, 20, 14), dark);
        shoulderBall.castShadow = true;
        shoulder.add(shoulderBall);
        const pauldron = new THREE.Mesh(new THREE.SphereGeometry(0.22, 20, 14, 0, Math.PI * 2, 0, Math.PI * 0.58), shellLight);
        pauldron.position.y = 0.02;
        pauldron.scale.set(1, 0.9, 1);
        pauldron.castShadow = true;
        shoulder.add(pauldron);

        const upper = this._makeLimb(0.105, 0.34, shell);
        upper.pivot.position.y = 0;
        upper.pivot.rotation.z = side * 0.23;
        upper.pivot.rotation.x = -0.16;
        shoulder.add(upper.pivot);

        const elbow = new THREE.Group();
        elbow.position.y = -0.50;
        upper.pivot.add(elbow);
        const elbowBall = new THREE.Mesh(new THREE.SphereGeometry(0.115, 16, 12), dark);
        elbow.add(elbowBall);

        const fore = this._makeLimb(0.092, 0.32, dark);
        fore.pivot.rotation.x = 0.42;
        elbow.add(fore.pivot);

        const wrist = new THREE.Group();
        wrist.position.y = -0.48;
        fore.pivot.add(wrist);
        const hand = new THREE.Mesh(new THREE.SphereGeometry(0.125, 18, 14), shellLight);
        hand.scale.set(0.86, 1.08, 0.72);
        hand.castShadow = true;
        wrist.add(hand);
        const finger = new THREE.Mesh(new THREE.CapsuleGeometry(0.032, 0.10, 4, 8), dark);
        finger.position.set(side * -0.04, -0.10, 0.04);
        finger.rotation.z = side * 0.28;
        wrist.add(finger);
        this.arms.push({ side, shoulder, upper, elbow, fore, wrist });
      }

      // Head group.
      const head = new THREE.Group();
      head.position.set(0, 2.10, 0);
      root.add(head);
      this.head = head;

      // Transparent glass brain dome (NO transmission).
      const domeMat = new THREE.MeshStandardMaterial({
        color: C.glass,
        transparent: true,
        opacity: 0.13,
        roughness: 0.06,
        metalness: 0.16,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      const dome = new THREE.Mesh(new THREE.SphereGeometry(0.60, 40, 28), domeMat);
      dome.renderOrder = 4;
      head.add(dome);
      const domeWire = new THREE.Mesh(
        new THREE.SphereGeometry(0.602, 22, 14),
        new THREE.MeshBasicMaterial({ color: 0x7ccfff, wireframe: true, transparent: true, opacity: 0.085, depthWrite: false })
      );
      head.add(domeWire);

      const domeRim = new THREE.Mesh(
        new THREE.TorusGeometry(0.435, 0.022, 10, 56),
        new THREE.MeshBasicMaterial({ color: 0x6ad6ff, transparent: true, opacity: 0.72 })
      );
      domeRim.rotation.x = Math.PI / 2;
      domeRim.position.y = -0.405;
      head.add(domeRim);
      const domeCap = new THREE.Mesh(
        new THREE.SphereGeometry(0.075, 16, 10),
        new THREE.MeshStandardMaterial({ color: 0x9fcde8, roughness: 0.3, metalness: 0.75 })
      );
      domeCap.position.y = 0.60;
      head.add(domeCap);
      const antenna = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.016, 0.20, 8), dark);
      antenna.position.y = 0.74;
      head.add(antenna);
      const antennaTip = new THREE.Mesh(new THREE.SphereGeometry(0.042, 14, 10), glow);
      antennaTip.position.y = 0.85;
      head.add(antennaTip);
      this.antennaTip = antennaTip;

      // Side ear caps.
      for (const side of [-1, 1]) {
        const ear = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.11, 0.07, 18), dark);
        ear.rotation.z = Math.PI / 2;
        ear.position.set(side * 0.59, 0.0, 0.0);
        head.add(ear);
        const earRing = new THREE.Mesh(
          new THREE.TorusGeometry(0.075, 0.012, 8, 24),
          new THREE.MeshBasicMaterial({ color: side < 0 ? 0x5ce0ff : 0xffb35c, transparent: true, opacity: 0.65 })
        );
        earRing.rotation.y = Math.PI / 2;
        earRing.position.set(side * 0.628, 0.0, 0.0);
        head.add(earRing);
      }

      // Dark face band inside dome + glowing LED eyes facing +Z.
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.20, 0.13), dark);
      visor.position.set(0, 0.075, 0.40);
      head.add(visor);
      const eyeGeo = new THREE.SphereGeometry(0.076, 20, 14);
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xb9f8ff });
      const eyeL = new THREE.Mesh(eyeGeo, eyeMat);
      const eyeR = new THREE.Mesh(eyeGeo, eyeMat.clone());
      eyeL.scale.set(1.18, 0.78, 0.46);
      eyeR.scale.set(1.18, 0.78, 0.46);
      eyeL.position.set(-0.185, 0.085, 0.485);
      eyeR.position.set(0.185, 0.085, 0.485);
      head.add(eyeL, eyeR);
      const eyeGlowMat = new THREE.MeshBasicMaterial({ color: 0x4fd9ff, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false });
      const eyeGlowL = new THREE.Mesh(eyeGeo, eyeGlowMat);
      const eyeGlowR = new THREE.Mesh(eyeGeo, eyeGlowMat.clone());
      eyeGlowL.scale.set(1.65, 1.15, 0.28);
      eyeGlowR.scale.set(1.65, 1.15, 0.28);
      eyeGlowL.position.copy(eyeL.position); eyeGlowR.position.copy(eyeR.position);
      eyeGlowL.position.z -= 0.01; eyeGlowR.position.z -= 0.01;
      head.add(eyeGlowL, eyeGlowR);
      this.eyes = { eyeL, eyeR, eyeGlowL, eyeGlowR, matL: eyeL.material, matR: eyeR.material };

      // Mouth grille.
      const mouth = new THREE.Mesh(
        new THREE.BoxGeometry(0.20, 0.035, 0.02),
        new THREE.MeshBasicMaterial({ color: 0x4dbbdf, transparent: true, opacity: 0.65 })
      );
      mouth.position.set(0, -0.065, 0.475);
      head.add(mouth);

      // Glowing QNeuron nodes in 8 horizontal rings (8 scales).
      const nodePositions = new Float32Array(RING_COUNT * RING_NODES * 3);
      const nodeColors = new Float32Array(RING_COUNT * RING_NODES * 3);
      const linePositions = new Float32Array(RING_COUNT * RING_NODES * 2 * 3);
      const lineColors = new Float32Array(RING_COUNT * RING_NODES * 2 * 3);
      const nodeRing = new Int32Array(RING_COUNT * RING_NODES);
      const ringPts = [];
      for (let r = 0; r < RING_COUNT; r++) {
        const t = RING_COUNT === 1 ? 0 : r / (RING_COUNT - 1);
        const y = -0.36 + t * 0.72;
        const rr = Math.sqrt(Math.max(0.04, 0.50 * 0.50 - y * y));
        const pts = [];
        for (let i = 0; i < RING_NODES; i++) {
          const a = (i / RING_NODES) * Math.PI * 2 + r * 0.27;
          const x = Math.cos(a) * rr;
          const z = Math.sin(a) * rr;
          const idx = r * RING_NODES + i;
          nodePositions[idx * 3] = x;
          nodePositions[idx * 3 + 1] = y + 0.01 * Math.sin(a * 5 + r);
          nodePositions[idx * 3 + 2] = z;
          nodeRing[idx] = r;
          pts.push(new THREE.Vector3(x, y, z));
        }
        ringPts.push(pts);
      }
      for (let r = 0; r < RING_COUNT; r++) {
        for (let i = 0; i < RING_NODES; i++) {
          const idx = r * RING_NODES + i;
          const j = (i + 1) % RING_NODES;
          const p = ringPts[r][i], q = ringPts[r][j];
          const li = (idx * 2) * 3;
          linePositions[li] = p.x; linePositions[li + 1] = p.y; linePositions[li + 2] = p.z;
          linePositions[li + 3] = q.x; linePositions[li + 4] = q.y; linePositions[li + 5] = q.z;
        }
      }
      const ngeo = new THREE.BufferGeometry();
      ngeo.setAttribute("position", new THREE.BufferAttribute(nodePositions, 3));
      ngeo.setAttribute("color", new THREE.BufferAttribute(nodeColors, 3));
      this.nodeRing = nodeRing;
      this.nodeColors = nodeColors;
      // Points on the ring are somewhat larger for a visible glowing brain.
      const pointsMat = new THREE.PointsMaterial({
        size: 0.036,
        vertexColors: true,
        transparent: true,
        opacity: 0.96,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        sizeAttenuation: true
      });
      this.brainPoints = new THREE.Points(ngeo, pointsMat);
      this.brainPoints.renderOrder = 2;
      head.add(this.brainPoints);

      const lgeo = new THREE.BufferGeometry();
      lgeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
      lgeo.setAttribute("color", new THREE.BufferAttribute(lineColors, 3));
      this.lineGeo = lgeo;
      this.lineColors = lineColors;
      const lines = new THREE.LineSegments(lgeo, new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
        blending: THREE.AdditiveBlending
      }));
      lines.renderOrder = 1;
      this.fiberLines = lines;
      head.add(lines);

      // Extra lateral inter-ring fiber arcs.
      const arcPts = [];
      for (let r = 0; r < RING_COUNT - 1; r++) {
        for (let k = 0; k < 5; k++) {
          const i = (r * 7 + k * 5) % RING_NODES;
          const j = (i + 6 + r) % RING_NODES;
          arcPts.push(ringPts[r][i], ringPts[r + 1][j]);
        }
      }
      const arcPos = new Float32Array(arcPts.length * 3);
      const arcCol = new Float32Array(arcPts.length * 3);
      for (let i = 0; i < arcPts.length; i++) {
        arcPos[i * 3] = arcPts[i].x; arcPos[i * 3 + 1] = arcPts[i].y; arcPos[i * 3 + 2] = arcPts[i].z;
      }
      const ageo = new THREE.BufferGeometry();
      ageo.setAttribute("position", new THREE.BufferAttribute(arcPos, 3));
      ageo.setAttribute("color", new THREE.BufferAttribute(arcCol, 3));
      this.arcColors = arcCol;
      this.arcCount = arcPts.length / 2;
      const arcs = new THREE.LineSegments(ageo, new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.46,
        depthWrite: false,
        blending: THREE.AdditiveBlending
      }));
      head.add(arcs);
      this.lateralArcs = arcs;

      this.lightCore = new THREE.PointLight(0x4fd8ff, 0.9, 2.0, 2);
      this.lightCore.position.set(0, 2.12, 0);
      root.add(this.lightCore);

      this._updateBrainLook(0);
    }

    _bindEvents() {
      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      global.addEventListener("pointermove", (e) => {
        const r = this.canvas.getBoundingClientRect();
        if (r.width < 1 || r.height < 1) return;
        this.pointerX = clamp(((e.clientX - r.left) / r.width) * 2 - 1, -1, 1);
        this.pointerY = clamp(((e.clientY - r.top) / r.height) * 2 - 1, -1, 1);
      });
      global.addEventListener("keydown", (e) => {
        const tag = e.target && e.target.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || (e.target && e.target.isContentEditable)) return;
        this.keys[e.key.toLowerCase()] = true;
      });
      global.addEventListener("keyup", (e) => {
        this.keys[e.key.toLowerCase()] = false;
      });
      global.addEventListener("blur", () => { this.keys = Object.create(null); });
    }

    resize() {
      const w = this.container.clientWidth || 640;
      const h = this.container.clientHeight || 600;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }

    resetCamera() {
      this.camera.position.copy(this.homePos);
      this.controls.target.copy(this.homeTarget);
      this.controls.update();
    }

    pulse(statsSnapshot, weight) {
      const w = weight === undefined ? 1 : weight;
      this.pulseLevel = Math.max(this.pulseLevel, w);
      this.bytePulse = 1;
      if (statsSnapshot) {
        const act = statsSnapshot.qnAct || [];
        const ampX = statsSnapshot.qnAmpX || [];
        for (let s = 0; s < RING_COUNT; s++) {
          const a = act[s] === undefined ? 0 : act[s];
          const ax = ampX[s] === undefined ? 0 : ampX[s];
          const mag = clamp((a + (ax < 0 ? -ax : ax)) / 255, 0, 1);
          this.ringAct[s] = mag;
          if (mag > this.ringBoost[s]) this.ringBoost[s] = Math.max(0.32, mag);
        }
      } else {
        for (let s = 0; s < RING_COUNT; s++) {
          if (0.42 > this.ringBoost[s]) this.ringBoost[s] = 0.42;
        }
      }
    }

    pulseWord(statsSnapshot) {
      this.wordPulse = 1;
      this.pulse(statsSnapshot, 0.85);
    }

    setThinking(on) {
      this.thinking = !!on;
    }

    setSpeaking(on) {
      this.speaking = !!on;
    }

    _updateBrainLook(dt) {
      const t = this.time;
      const globalBoost = Math.max(this.pulseLevel, this.thinking ? 0.55 : 0);
      const pointCol = this.nodeColors;
      const ringAct = this.nodeRing;
      for (let idx = 0; idx < ringAct.length; idx++) {
        const r = ringAct[idx];
        const e = clamp(this.ringBoost[r] * 0.75 + globalBoost * 0.4, 0, 1);
        const shimmer = 0.65 + 0.35 * Math.sin(t * 3.1 + idx * 0.47);
        const base = 0.11 + 0.25 * e * shimmer;
        const i3 = idx * 3;
        pointCol[i3] = base * 0.26 + e * 0.16;
        pointCol[i3 + 1] = base * 0.78 + e * 0.84;
        pointCol[i3 + 2] = base * 1.0 + e * 0.72;
      }
      this.brainPoints.geometry.attributes.color.needsUpdate = true;

      const lc = this.lineColors;
      const segCount = RING_COUNT * RING_NODES;
      for (let idx = 0; idx < segCount; idx++) {
        const r = (idx / RING_NODES) | 0;
        const e = clamp(this.ringBoost[r] * 0.9 + globalBoost * 0.35, 0, 1);
        const shade = 0.22 + 0.78 * e;
        const i6 = idx * 6;
        for (let k = 0; k < 2; k++) {
          lc[i6 + k * 3] = 0.10 * shade + e * 0.14;
          lc[i6 + k * 3 + 1] = 0.40 * shade + e * 0.62;
          lc[i6 + k * 3 + 2] = 0.72 * shade + e * 0.42;
        }
      }
      this.lineGeo.attributes.color.needsUpdate = true;

      const ac = this.arcColors;
      for (let i = 0; i < this.arcCount; i++) {
        const r = (i / 5) | 0;
        const e = clamp(this.ringBoost[r] * 0.8 + globalBoost * 0.5, 0, 1);
        const flick = 0.55 + 0.45 * Math.sin(t * 5.3 + i * 1.7);
        const i6 = i * 6;
        for (let k = 0; k < 2; k++) {
          ac[i6 + k * 3] = (0.08 + e * 0.32) * flick;
          ac[i6 + k * 3 + 1] = (0.26 + e * 0.62) * flick;
          ac[i6 + k * 3 + 2] = (0.54 + e * 0.82) * flick;
        }
      }
      this.lateralArcs.geometry.attributes.color.needsUpdate = true;
    }

    update(dtRaw) {
      const dt = dtRaw > 0.1 ? 0.1 : dtRaw;
      this.time += dt;
      const t = this.time;

      this.pulseLevel = Math.max(0, this.pulseLevel - dt * 2.8);
      this.bytePulse = Math.max(0, this.bytePulse - dt * 5.5);
      this.wordPulse = Math.max(0, this.wordPulse - dt * 2.2);
      for (let s = 0; s < RING_COUNT; s++) {
        this.ringBoost[s] = Math.max(0, this.ringBoost[s] - dt * 1.35);
        this.ringAct[s] = Math.max(0, this.ringAct[s] - dt * 0.8);
      }

      // Subtle robot breathing + hover.
      const breath = Math.sin(t * 1.55) * 0.025;
      this.robot.position.y = 0.18 + Math.sin(t * 1.1) * 0.038;
      this.robot.position.x = Math.sin(t * 0.42) * 0.025;
      this.torso.scale.set(1 + breath * 0.18, 1 + breath * 0.25, 1 + breath * 0.14);
      this.torso.rotation.z = Math.sin(t * 0.62) * 0.012;
      this.jet.scale.setScalar(0.94 + 0.08 * Math.sin(t * 8.5));
      this.jet.material.opacity = 0.34 + 0.12 * Math.sin(t * 10.5);

      // Arms gentle articulated idle.
      for (let i = 0; i < this.arms.length; i++) {
        const arm = this.arms[i];
        const ph = i === 0 ? 0 : 1.7;
        arm.shoulder.rotation.x = 0.06 + 0.05 * Math.sin(t * 1.25 + ph);
        arm.shoulder.rotation.z = arm.side * (0.05 + 0.025 * Math.sin(t * 1.1 + ph));
        arm.elbow.rotation.x = 0.04 + 0.04 * Math.sin(t * 1.35 + ph + 0.5);
        arm.fore.pivot.rotation.x = 0.38 + 0.05 * Math.sin(t * 1.4 + ph);
      }

      // Head tracking toward cursor / chat focus.
      const targetYaw = clamp(this.pointerX * 0.38, -0.42, 0.42) + Math.sin(t * 0.35) * 0.025 + (this.thinking ? -0.08 : 0);
      const targetPitch = clamp(-this.pointerY * 0.17, -0.20, 0.16) + Math.sin(t * 0.47) * 0.015;
      this.headYaw += (targetYaw - this.headYaw) * Math.min(1, dt * 4.5);
      this.headPitch += (targetPitch - this.headPitch) * Math.min(1, dt * 4.5);
      this.head.rotation.y = this.headYaw;
      this.head.rotation.x = this.headPitch;
      this.head.rotation.z = Math.sin(t * 0.55) * 0.012;

      // LED eyes: glow with thinking/speaking pulse and occasional blink.
      const blinkPhase = (t % 5.4);
      const blink = blinkPhase > 5.28 ? Math.max(0.12, Math.abs(blinkPhase - 5.34) / 0.06) : 1;
      const eyeGlow = 0.72 + 0.28 * this.pulseLevel + (this.speaking ? 0.16 : 0) + (this.thinking ? 0.22 : 0);
      this.eyes.matL.color.setRGB(0.68 * eyeGlow + 0.2, 0.95 * eyeGlow, 1.0);
      this.eyes.matR.color.setRGB(0.68 * eyeGlow + 0.2, 0.95 * eyeGlow, 1.0);
      this.eyes.eyeL.scale.y = 0.78 * blink;
      this.eyes.eyeR.scale.y = 0.78 * blink;
      this.eyes.eyeGlowL.material.opacity = 0.28 + 0.32 * eyeGlow;
      this.eyes.eyeGlowR.material.opacity = 0.28 + 0.32 * eyeGlow;
      this.eyeLight.intensity = 0.9 + 0.9 * eyeGlow + this.pulseLevel * 0.8;

      // Chest emitter pulses per emitted word/byte.
      const cp = clamp(this.bytePulse * 0.7 + this.wordPulse * 0.8 + (this.speaking ? 0.16 : 0), 0, 1);
      const es = 1 + cp * 0.38 + 0.05 * Math.sin(t * 5.5);
      this.emitter.core.scale.setScalar(es);
      this.emitter.ring.scale.setScalar(0.96 + cp * 0.22);
      this.emitter.halo.scale.setScalar(1 + cp * 0.8);
      this.emitter.halo.material.opacity = 0.20 + cp * 0.66;
      this.emitter.ring.material.emissiveIntensity = 0.9 + cp * 2.4;
      this.chestLight.intensity = 0.85 + cp * 2.1;
      this.antennaTip.material.color.setRGB(0.45 + cp * 0.3, 0.9 + cp * 0.08, 1.0);
      this.lightCore.intensity = 0.55 + 1.1 * clamp(this.pulseLevel + (this.thinking ? 0.4 : 0), 0, 1);

      // Studio motion.
      this.floorRing.rotation.z = t * 0.08;
      this.pedRing.material.opacity = 0.45 + 0.28 * Math.sin(t * 2.2) + this.pulseLevel * 0.18;
      this.halo1.rotation.z = t * 0.045;
      this.halo2.rotation.z = -t * 0.035;
      this.halo1.material.opacity = 0.24 + 0.12 * Math.sin(t * 1.3) + this.pulseLevel * 0.2;
      this.halo2.material.opacity = 0.12 + 0.07 * Math.sin(t * 1.7 + 1) + (this.speaking ? 0.1 : 0);
      this.dustPoints.rotation.y = t * 0.025;
      const dustPos = this.dustPoints.geometry.attributes.position;
      for (let i = 0; i < this.dust.length; i++) {
        dustPos.array[i * 3 + 1] = this.dust[i].baseY + Math.sin(t * 0.6 + this.dust[i].phase) * 0.08;
      }
      dustPos.needsUpdate = true;

      this._updateBrainLook(dt);

      // WASD pan moves camera + orbit target together on the XZ plane.
      const dist = this.camera.position.distanceTo(this.controls.target);
      const sp = Math.min(7, Math.max(2, dist * 0.5)) * dt;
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

      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    }
  }

  global.FiberChatScene = FiberChatScene;
})(typeof globalThis !== "undefined" ? globalThis : this);
