/*
 * scene3d.js -- WeaveChat3D Space-Orange Orbital WeaveBot Hero Stage.
 *
 * Articulated space-gunmetal & burnt-orange robot facing the viewer with a
 * transparent glass brain dome (no opaque transmission) housing 8 scales of
 * glowing WeaveQNeuron v2 nodes and BIDIRECTIONAL crossing wave filaments:
 *   - West -> East forward soliton waves (space-orange / amber)
 *   - East -> West backward soliton waves (electric cyan / gold collision flare)
 *
 * Controls: Right-drag rotate, WASD pan (moves camera + target together),
 * Scroll zoom, Reset View button. Zero external assets.
 */
(function (global) {
  "use strict";
  const THREE = global.THREE;
  const OrbitControls = global.OrbitControls;

  const C = {
    bg: 0x080a0e,
    ground: 0x0e1117,
    gridA: 0x5c3314,
    gridB: 0x24170e,
    hull: 0x28303b,
    hullOrange: 0xd9681c,
    hullCopper: 0xe89342,
    dark: 0x12161e,
    orange: 0xff8c2a,
    orangeHot: 0xff5e14,
    gold: 0xffd27a,
    cyan: 0x55dcff,
    glass: 0xffcfa3
  };

  const RING_COUNT = 8;
  const RING_NODES = 24;

  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }

  class WeaveChatScene {
    constructor(container) {
      this.container = container;
      this.time = 0;
      this.pulseLevel = 0;
      this.collisionFlash = 0;
      this.thinking = false;
      this.speaking = false;
      this.ringFwd = new Array(RING_COUNT).fill(0);
      this.ringBwd = new Array(RING_COUNT).fill(0);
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
      this.renderer.toneMappingExposure = 1.12;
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
      this.homePos = new THREE.Vector3(0, 1.82, 7.15);
      this.homeTarget = new THREE.Vector3(0, 1.54, 0);
      this.camera.position.copy(this.homePos);

      this.controls = new OrbitControls(this.camera, this.canvas);
      this.controls.target.copy(this.homeTarget);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.07;
      this.controls.minDistance = 4.0;
      this.controls.maxDistance = 15;
      this.controls.minPolarAngle = Math.PI * 0.16;
      this.controls.maxPolarAngle = Math.PI * 0.52;
      this.controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
      this.controls.update();

      this._lights();
      this._studio();
      this._robot();
      this._bindEvents();
      this.resize();
    }

    _lights() {
      this.scene.add(new THREE.HemisphereLight(0xffcfa0, 0x0b0e14, 0.8));

      const key = new THREE.DirectionalLight(0xffe7cf, 2.35);
      key.position.set(4.5, 8.5, 6.5);
      key.castShadow = true;
      key.shadow.mapSize.set(1024, 1024);
      key.shadow.camera.left = -5; key.shadow.camera.right = 5;
      key.shadow.camera.top = 6; key.shadow.camera.bottom = -2;
      key.shadow.bias = -0.0008;
      this.scene.add(key);

      const rimL = new THREE.DirectionalLight(0xff7d24, 1.9);
      rimL.position.set(-5.5, 4.2, -4.2);
      this.scene.add(rimL);

      const rimR = new THREE.DirectionalLight(0x55dcff, 1.15);
      rimR.position.set(5.5, 3.2, -4.8);
      this.scene.add(rimR);

      const front = new THREE.PointLight(0xff9c42, 1.25, 9, 2);
      front.position.set(0, 2.1, 3.4);
      this.scene.add(front);

      this.eyeLight = new THREE.PointLight(0xffa43b, 1.3, 3.4, 2);
      this.eyeLight.position.set(0, 2.24, 0.78);
      this.scene.add(this.eyeLight);

      this.chestLight = new THREE.PointLight(0xff7b1f, 1.75, 4.5, 2);
      this.chestLight.position.set(0, 1.42, 0.92);
      this.scene.add(this.chestLight);
    }

    _studio() {
      const floor = new THREE.Mesh(
        new THREE.CircleGeometry(11, 64),
        new THREE.MeshStandardMaterial({ color: C.ground, roughness: 0.44, metalness: 0.56 })
      );
      floor.rotation.x = -Math.PI / 2;
      floor.receiveShadow = true;
      this.scene.add(floor);

      const grid = new THREE.GridHelper(22, 22, C.gridA, C.gridB);
      grid.position.y = 0.008;
      grid.material.transparent = true;
      grid.material.opacity = 0.45;
      this.scene.add(grid);

      for (let i = 0; i < 4; i++) {
        const r = 1.45 + i * 0.85;
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(r, i === 0 ? 0.024 : 0.011, 8, 96),
          new THREE.MeshBasicMaterial({
            color: i === 0 ? C.orange : (i === 1 ? 0x994a16 : 0x5c2e12),
            transparent: true,
            opacity: i === 0 ? 0.72 : 0.36
          })
        );
        ring.rotation.x = -Math.PI / 2;
        ring.position.y = 0.015 + i * 0.002;
        this.scene.add(ring);
        if (i === 0) this.floorRing = ring;
      }

      // Orbital gantry halo arches behind WeaveBot
      this.halo1 = new THREE.Mesh(
        new THREE.TorusGeometry(2.26, 0.026, 8, 96),
        new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.36 })
      );
      this.halo1.position.set(0, 1.74, -2.5);
      this.scene.add(this.halo1);

      this.halo2 = new THREE.Mesh(
        new THREE.TorusGeometry(2.65, 0.013, 8, 96),
        new THREE.MeshBasicMaterial({ color: C.cyan, transparent: true, opacity: 0.22 })
      );
      this.halo2.position.set(0, 1.74, -2.8);
      this.scene.add(this.halo2);

      const ped = new THREE.Mesh(
        new THREE.CylinderGeometry(1.16, 1.34, 0.16, 48),
        new THREE.MeshStandardMaterial({ color: 0x1a1e26, roughness: 0.34, metalness: 0.8 })
      );
      ped.position.y = 0.08;
      ped.receiveShadow = true;
      ped.castShadow = true;
      this.scene.add(ped);

      this.pedRing = new THREE.Mesh(
        new THREE.TorusGeometry(1.09, 0.028, 10, 64),
        new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.78 })
      );
      this.pedRing.rotation.x = -Math.PI / 2;
      this.pedRing.position.y = 0.175;
      this.scene.add(this.pedRing);

      // Left (West->East space-orange) & Right (East->West cyan) vertical studio beacons
      for (const side of [-1, 1]) {
        const bar = new THREE.Mesh(
          new THREE.BoxGeometry(0.09, 2.55, 0.09),
          new THREE.MeshBasicMaterial({
            color: side < 0 ? C.orange : C.cyan,
            transparent: true,
            opacity: 0.34
          })
        );
        bar.position.set(side * 2.9, 1.48, -2.0);
        this.scene.add(bar);
      }

      // Warm space dust motes
      const dustGeo = new THREE.BufferGeometry();
      const n = 96;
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
        color: 0xffb366, size: 0.03, transparent: true, opacity: 0.48, depthWrite: false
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

      const hull = new THREE.MeshStandardMaterial({ color: C.hull, roughness: 0.34, metalness: 0.78 });
      const orangeArmor = new THREE.MeshStandardMaterial({ color: C.hullOrange, roughness: 0.28, metalness: 0.62 });
      const copper = new THREE.MeshStandardMaterial({ color: C.hullCopper, roughness: 0.32, metalness: 0.68 });
      const dark = new THREE.MeshStandardMaterial({ color: C.dark, roughness: 0.44, metalness: 0.72 });
      const glow = new THREE.MeshBasicMaterial({ color: C.orange });

      // Hover thruster base
      const baseCone = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.56, 0.28, 28), dark);
      baseCone.position.y = 0.30;
      baseCone.castShadow = true;
      root.add(baseCone);

      const baseRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.41, 0.036, 10, 36),
        new THREE.MeshStandardMaterial({ color: C.orange, roughness: 0.24, metalness: 0.8, emissive: 0xb8460c, emissiveIntensity: 0.9 })
      );
      baseRing.rotation.x = Math.PI / 2;
      baseRing.position.y = 0.19;
      root.add(baseRing);

      this.jet = new THREE.Mesh(
        new THREE.ConeGeometry(0.30, 0.38, 24, 1, true),
        new THREE.MeshBasicMaterial({ color: C.orangeHot, transparent: true, opacity: 0.46, side: THREE.DoubleSide, depthWrite: false })
      );
      this.jet.rotation.x = Math.PI;
      this.jet.position.y = 0.04;
      root.add(this.jet);

      // Torso (gunmetal titanium + space-orange trim)
      this.torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.43, 0.68, 10, 24), hull);
      this.torso.position.y = 1.13;
      this.torso.castShadow = true;
      this.torso.receiveShadow = true;
      root.add(this.torso);

      const chestPlate = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.42, 0.17), dark);
      chestPlate.position.set(0, 1.18, 0.38);
      chestPlate.castShadow = true;
      root.add(chestPlate);

      const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.31, 0.37, 0.12, 24), orangeArmor);
      collar.position.y = 1.62;
      root.add(collar);

      const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.14, 0.20, 18), dark);
      neck.position.y = 1.76;
      root.add(neck);

      const neckRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.132, 0.018, 8, 28),
        new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.82 })
      );
      neckRing.rotation.x = Math.PI / 2;
      neckRing.position.y = 1.79;
      root.add(neckRing);

      const belt = new THREE.Mesh(new THREE.TorusGeometry(0.39, 0.036, 10, 36), orangeArmor);
      belt.rotation.x = Math.PI / 2;
      belt.position.y = 0.78;
      root.add(belt);

      // Space-orange Chest Reactor Core
      const emitterGroup = new THREE.Group();
      emitterGroup.position.set(0, 1.18, 0.485);
      root.add(emitterGroup);

      const emitterRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.148, 0.023, 10, 40),
        new THREE.MeshStandardMaterial({ color: C.gold, emissive: C.orangeHot, emissiveIntensity: 1.5, roughness: 0.2, metalness: 0.6 })
      );
      emitterGroup.add(emitterRing);

      const emitterCore = new THREE.Mesh(new THREE.SphereGeometry(0.08, 20, 14), glow.clone());
      emitterCore.position.z = 0.015;
      emitterGroup.add(emitterCore);

      const emitterHalo = new THREE.Mesh(
        new THREE.TorusGeometry(0.185, 0.013, 8, 40),
        new THREE.MeshBasicMaterial({ color: C.gold, transparent: true, opacity: 0.58, blending: THREE.AdditiveBlending, depthWrite: false })
      );
      emitterGroup.add(emitterHalo);
      this.emitter = { group: emitterGroup, core: emitterCore, ring: emitterRing, halo: emitterHalo };

      for (const side of [-1, 1]) {
        const vent = new THREE.Mesh(
          new THREE.BoxGeometry(0.06, 0.22, 0.03),
          new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.65 })
        );
        vent.position.set(side * 0.21, 1.18, 0.478);
        root.add(vent);
      }

      // Arms with space-orange orbital pauldrons
      this.arms = [];
      for (const side of [-1, 1]) {
        const shoulder = new THREE.Group();
        shoulder.position.set(side * 0.55, 1.50, 0.0);
        root.add(shoulder);
        const shoulderBall = new THREE.Mesh(new THREE.SphereGeometry(0.17, 20, 14), dark);
        shoulderBall.castShadow = true;
        shoulder.add(shoulderBall);
        const pauldron = new THREE.Mesh(new THREE.SphereGeometry(0.225, 20, 14, 0, Math.PI * 2, 0, Math.PI * 0.58), orangeArmor);
        pauldron.position.y = 0.025;
        pauldron.scale.set(1, 0.92, 1);
        pauldron.castShadow = true;
        shoulder.add(pauldron);

        const upper = this._makeLimb(0.105, 0.34, hull);
        upper.pivot.rotation.z = side * 0.23;
        upper.pivot.rotation.x = -0.16;
        shoulder.add(upper.pivot);

        const elbow = new THREE.Group();
        elbow.position.y = -0.50;
        upper.pivot.add(elbow);
        elbow.add(new THREE.Mesh(new THREE.SphereGeometry(0.115, 16, 12), copper));

        const fore = this._makeLimb(0.092, 0.32, dark);
        fore.pivot.rotation.x = 0.42;
        elbow.add(fore.pivot);

        const wrist = new THREE.Group();
        wrist.position.y = -0.48;
        fore.pivot.add(wrist);
        const hand = new THREE.Mesh(new THREE.SphereGeometry(0.125, 18, 14), copper);
        hand.scale.set(0.86, 1.08, 0.72);
        hand.castShadow = true;
        wrist.add(hand);
        this.arms.push({ side, shoulder, upper, elbow, fore, wrist });
      }

      // Head + Transparent Glass WeaveBrain Dome (no opaque transmission)
      const head = new THREE.Group();
      head.position.set(0, 2.10, 0);
      root.add(head);
      this.head = head;

      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.60, 40, 28),
        new THREE.MeshStandardMaterial({
          color: C.glass, transparent: true, opacity: 0.13,
          roughness: 0.06, metalness: 0.18, side: THREE.DoubleSide, depthWrite: false
        })
      );
      dome.renderOrder = 4;
      head.add(dome);

      const domeWire = new THREE.Mesh(
        new THREE.SphereGeometry(0.603, 22, 14),
        new THREE.MeshBasicMaterial({ color: C.orange, wireframe: true, transparent: true, opacity: 0.09, depthWrite: false })
      );
      head.add(domeWire);

      const domeRim = new THREE.Mesh(
        new THREE.TorusGeometry(0.435, 0.024, 10, 56),
        new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.85 })
      );
      domeRim.rotation.x = Math.PI / 2;
      domeRim.position.y = -0.405;
      head.add(domeRim);

      const domeCap = new THREE.Mesh(new THREE.SphereGeometry(0.078, 16, 10), copper);
      domeCap.position.y = 0.60;
      head.add(domeCap);

      const antenna = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.016, 0.20, 8), dark);
      antenna.position.y = 0.74;
      head.add(antenna);

      this.antennaTip = new THREE.Mesh(new THREE.SphereGeometry(0.044, 14, 10), glow.clone());
      this.antennaTip.position.y = 0.85;
      head.add(this.antennaTip);

      // Left (orange) & Right (cyan) ear transceiver rings symbolizing bidirectional waves
      for (const side of [-1, 1]) {
        const ear = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.11, 0.07, 18), dark);
        ear.rotation.z = Math.PI / 2;
        ear.position.set(side * 0.59, 0, 0);
        head.add(ear);
        const earRing = new THREE.Mesh(
          new THREE.TorusGeometry(0.076, 0.013, 8, 24),
          new THREE.MeshBasicMaterial({ color: side < 0 ? C.orange : C.cyan, transparent: true, opacity: 0.8 })
        );
        earRing.rotation.y = Math.PI / 2;
        earRing.position.set(side * 0.628, 0, 0);
        head.add(earRing);
      }

      // Visor + glowing warm space-orange LED eyes facing +Z
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.20, 0.13), dark);
      visor.position.set(0, 0.075, 0.40);
      head.add(visor);

      const eyeGeo = new THREE.SphereGeometry(0.076, 20, 14);
      const eyeMatL = new THREE.MeshBasicMaterial({ color: 0xffd79a });
      const eyeMatR = new THREE.MeshBasicMaterial({ color: 0xffd79a });
      const eyeL = new THREE.Mesh(eyeGeo, eyeMatL);
      const eyeR = new THREE.Mesh(eyeGeo, eyeMatR);
      eyeL.scale.set(1.18, 0.78, 0.46);
      eyeR.scale.set(1.18, 0.78, 0.46);
      eyeL.position.set(-0.185, 0.085, 0.485);
      eyeR.position.set(0.185, 0.085, 0.485);
      head.add(eyeL, eyeR);

      const eyeGlowL = new THREE.Mesh(eyeGeo, new THREE.MeshBasicMaterial({
        color: C.orange, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false
      }));
      const eyeGlowR = new THREE.Mesh(eyeGeo, new THREE.MeshBasicMaterial({
        color: C.orange, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false
      }));
      eyeGlowL.scale.set(1.68, 1.18, 0.28);
      eyeGlowR.scale.set(1.68, 1.18, 0.28);
      eyeGlowL.position.set(-0.185, 0.085, 0.475);
      eyeGlowR.position.set(0.185, 0.085, 0.475);
      head.add(eyeGlowL, eyeGlowR);
      this.eyes = { eyeL, eyeR, eyeGlowL, eyeGlowR, matL: eyeMatL, matR: eyeMatR };

      const mouth = new THREE.Mesh(
        new THREE.BoxGeometry(0.20, 0.035, 0.02),
        new THREE.MeshBasicMaterial({ color: C.orange, transparent: true, opacity: 0.78 })
      );
      mouth.position.set(0, -0.065, 0.475);
      head.add(mouth);

      // 8-Scale Bidirectional WeaveQNeuron v2 Soliton Lattice inside the Glass Dome
      const nodePositions = new Float32Array(RING_COUNT * RING_NODES * 3);
      const nodeColors = new Float32Array(RING_COUNT * RING_NODES * 3);
      const linePositions = new Float32Array(RING_COUNT * RING_NODES * 2 * 3);
      const lineColors = new Float32Array(RING_COUNT * RING_NODES * 2 * 3);
      const nodeRing = new Int32Array(RING_COUNT * RING_NODES);
      const ringPts = [];

      for (let r = 0; r < RING_COUNT; r++) {
        const t = r / (RING_COUNT - 1);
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
      this.brainPoints = new THREE.Points(ngeo, new THREE.PointsMaterial({
        size: 0.038, vertexColors: true, transparent: true, opacity: 0.96,
        depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true
      }));
      this.brainPoints.renderOrder = 2;
      head.add(this.brainPoints);

      const lgeo = new THREE.BufferGeometry();
      lgeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
      lgeo.setAttribute("color", new THREE.BufferAttribute(lineColors, 3));
      this.lineGeo = lgeo;
      this.lineColors = lineColors;
      this.fiberLines = new THREE.LineSegments(lgeo, new THREE.LineBasicMaterial({
        vertexColors: true, transparent: true, opacity: 0.78,
        depthWrite: false, blending: THREE.AdditiveBlending
      }));
      this.fiberLines.renderOrder = 1;
      head.add(this.fiberLines);

      // Crossing bidirectional inter-ring soliton weave strands
      const arcPts = [];
      for (let r = 0; r < RING_COUNT - 1; r++) {
        for (let k = 0; k < 6; k++) {
          const i = (r * 7 + k * 4) % RING_NODES;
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
      this.arcGeo = ageo;
      this.arcColors = arcCol;
      this.lateralArcs = new THREE.LineSegments(ageo, new THREE.LineBasicMaterial({
        vertexColors: true, transparent: true, opacity: 0.76,
        depthWrite: false, blending: THREE.AdditiveBlending
      }));
      this.lateralArcs.renderOrder = 2;
      head.add(this.lateralArcs);
    }

    _bindEvents() {
      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      this.canvas.addEventListener("pointermove", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          this.pointerX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
          this.pointerY = ((e.clientY - rect.top) / rect.height) * 2 - 1;
        }
      });
      global.addEventListener("keydown", (e) => {
        const tag = e.target && e.target.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA") return;
        const k = e.key.toLowerCase();
        if (k === "w" || k === "a" || k === "s" || k === "d") this.keys[k] = true;
      });
      global.addEventListener("keyup", (e) => {
        const k = e.key.toLowerCase();
        if (k === "w" || k === "a" || k === "s" || k === "d") this.keys[k] = false;
      });
      global.addEventListener("resize", () => this.resize());
    }

    resetCamera() {
      this.camera.position.copy(this.homePos);
      this.controls.target.copy(this.homeTarget);
      this.controls.update();
    }

    resize() {
      const w = Math.max(1, this.container.clientWidth);
      const h = Math.max(1, this.container.clientHeight);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
      this.renderer.render(this.scene, this.camera);
    }

    setThinking(on) { this.thinking = !!on; }
    setSpeaking(on) { this.speaking = !!on; }

    pulse(stats, strength) {
      this.pulseLevel = Math.min(1, this.pulseLevel + (strength || 0.5));
      this.collisionFlash = Math.min(1, this.collisionFlash + (strength || 0.4));
      if (stats && stats.qnAct) {
        for (let r = 0; r < RING_COUNT; r++) {
          this.ringAct[r] = Math.min(1, (stats.qnAct[r] || 0) / 140);
          this.ringFwd[r] = Math.min(1, Math.abs(stats.qnFwd[r] || 0) / 100);
          this.ringBwd[r] = Math.min(1, Math.abs(stats.qnBwd[r] || 0) / 100);
        }
      }
    }

    update(dt) {
      const step = clamp(dt || 0.016, 0.001, 0.05);
      this.time += step;
      this.pulseLevel = Math.max(0, this.pulseLevel - step * 1.8);
      this.collisionFlash = Math.max(0, this.collisionFlash - step * 2.2);

      // WASD pan moving camera and target together
      const panSpeed = 2.6 * step;
      let dx = 0, dz = 0;
      if (this.keys.w) dz -= 1;
      if (this.keys.s) dz += 1;
      if (this.keys.a) dx -= 1;
      if (this.keys.d) dx += 1;
      if (dx !== 0 || dz !== 0) {
        const fwd = new THREE.Vector3();
        this.camera.getWorldDirection(fwd);
        fwd.y = 0;
        if (fwd.lengthSq() > 0.0001) fwd.normalize();
        const right = new THREE.Vector3().crossVectors(fwd, THREE.Object3D.DEFAULT_UP).normalize();
        const delta = new THREE.Vector3();
        delta.addScaledVector(right, dx * panSpeed);
        delta.addScaledVector(fwd, -dz * panSpeed);
        this.camera.position.add(delta);
        this.controls.target.add(delta);
      }
      this.controls.update();

      const t = this.time;
      const actBoost = this.thinking ? 0.85 : (this.speaking ? 0.65 : 0.16);
      const glowEnergy = clamp(actBoost + this.pulseLevel * 0.7, 0.15, 1.5);

      // Hovering motion + subtle attentive head tracking
      this.robot.position.y = 0.18 + Math.sin(t * 2.0) * 0.045;
      const targetYaw = clamp(this.pointerX * 0.24, -0.32, 0.32);
      const targetPitch = clamp(this.pointerY * 0.12, -0.18, 0.18);
      this.headYaw += (targetYaw - this.headYaw) * Math.min(1, step * 5);
      this.headPitch += (targetPitch - this.headPitch) * Math.min(1, step * 5);
      this.head.rotation.y = this.headYaw + (this.thinking ? Math.sin(t * 3.1) * 0.08 : 0);
      this.head.rotation.x = this.headPitch;

      for (let i = 0; i < this.arms.length; i++) {
        const a = this.arms[i];
        a.upper.pivot.rotation.x = -0.16 + Math.sin(t * 1.7 + a.side) * 0.06 - (this.speaking ? 0.12 : 0);
      }

      // Chest core + eye pulse
      const coreScale = 1 + 0.14 * Math.sin(t * (this.thinking ? 11 : 3.5)) + this.pulseLevel * 0.22;
      this.emitter.core.scale.setScalar(coreScale);
      this.emitter.halo.rotation.z = t * (this.thinking ? 2.4 : 0.7);
      this.chestLight.intensity = 1.4 + glowEnergy * 1.4;
      this.eyeLight.intensity = 1.1 + glowEnergy * 0.9;
      this.jet.scale.y = 0.9 + 0.18 * Math.sin(t * 14);
      this.halo1.rotation.z = t * 0.12;
      this.halo2.rotation.z = -t * 0.09;

      // Bidirectional crossing waves inside the glass brain dome:
      // West->East = Space-Orange (#ff7a18) | East->West = Cyan (#4ad8ff) | Collision = Bright Gold (#ffe699)
      const nc = this.nodeColors;
      const lc = this.lineColors;
      const speed = this.thinking ? 5.6 : (this.speaking ? 4.2 : 1.7);
      for (let r = 0; r < RING_COUNT; r++) {
        const rAct = 0.25 + this.ringAct[r] * 0.55 + this.pulseLevel * 0.35;
        for (let i = 0; i < RING_NODES; i++) {
          const idx = r * RING_NODES + i;
          const phi = (i / RING_NODES) * Math.PI * 2;
          const fwdWave = 0.5 + 0.5 * Math.sin(phi - t * speed + r * 0.7);
          const bwdWave = 0.5 + 0.5 * Math.sin(-phi - t * (speed * 0.92) + r * 1.1);
          const collide = fwdWave * bwdWave * (0.65 + this.collisionFlash * 0.75);

          const cr = clamp((0.95 * fwdWave + 0.25 * bwdWave + 0.85 * collide) * rAct, 0.08, 1.0);
          const cg = clamp((0.46 * fwdWave + 0.78 * bwdWave + 0.72 * collide) * rAct, 0.05, 1.0);
          const cb = clamp((0.10 * fwdWave + 0.95 * bwdWave + 0.35 * collide) * rAct, 0.03, 1.0);

          nc[idx * 3] = cr; nc[idx * 3 + 1] = cg; nc[idx * 3 + 2] = cb;
          const li = idx * 6;
          lc[li] = cr * 0.85; lc[li + 1] = cg * 0.85; lc[li + 2] = cb * 0.85;
          lc[li + 3] = cr * 0.75; lc[li + 4] = cg * 0.75; lc[li + 5] = cb * 0.75;
        }
      }
      this.brainPoints.geometry.attributes.color.needsUpdate = true;
      this.lineGeo.attributes.color.needsUpdate = true;

      // Lateral crossing arcs flash gold/orange during wave collisions
      const ac = this.arcColors;
      const nArcVerts = ac.length / 3;
      for (let i = 0; i < nArcVerts; i += 2) {
        const w = 0.45 + 0.55 * Math.sin(t * (speed * 1.15) + i * 0.41);
        const isFwd = ((i >> 1) & 1) === 0;
        const e = (0.35 + glowEnergy * 0.55) * w;
        const rC = isFwd ? clamp(1.0 * e, 0.1, 1.0) : clamp(0.32 * e + this.collisionFlash * 0.5, 0.05, 1.0);
        const gC = isFwd ? clamp(0.54 * e + this.collisionFlash * 0.35, 0.06, 1.0) : clamp(0.84 * e, 0.08, 1.0);
        const bC = isFwd ? clamp(0.14 * e, 0.02, 1.0) : clamp(1.0 * e, 0.1, 1.0);
        ac[i * 3] = rC; ac[i * 3 + 1] = gC; ac[i * 3 + 2] = bC;
        ac[(i + 1) * 3] = rC * 0.8; ac[(i + 1) * 3 + 1] = gC * 0.8; ac[(i + 1) * 3 + 2] = bC * 0.8;
      }
      this.arcGeo.attributes.color.needsUpdate = true;

      // Floating space dust
      const dp = this.dustPoints.geometry.attributes.position.array;
      for (let i = 0; i < this.dust.length; i++) {
        dp[i * 3 + 1] = this.dust[i].baseY + Math.sin(t * 0.7 + this.dust[i].phase) * 0.14;
      }
      this.dustPoints.geometry.attributes.position.needsUpdate = true;

      this.renderer.render(this.scene, this.camera);
    }
  }

  global.WeaveChatScene = WeaveChatScene;
})(typeof window !== "undefined" ? window : globalThis);
