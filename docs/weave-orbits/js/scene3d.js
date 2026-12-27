/*
 * scene3d.js -- 3D Astrophysical Observatory / Planetarium renderer for
 * WeaveOrbits3D (NASA JPL Solar System, Figure-8, Trisolaris, Slingshot).
 *
 * Camera controls:
 *   - Right-drag: orbit (contextmenu prevented)
 *   - WASD: pan camera + target together
 *   - Scroll wheel: zoom
 */
(function (global) {
  "use strict";
  const OB = global.WeaveOrbitBrain;
  const PS = Number(OB.POS_SCALE);

  function buildGlowSprite(hexColor) {
    const c = document.createElement("canvas");
    c.width = 128; c.height = 128;
    const g = c.getContext("2d");
    const col = new THREE.Color(hexColor);
    const r = Math.round(col.r * 255), gr = Math.round(col.g * 255), b = Math.round(col.b * 255);
    const grad = g.createRadialGradient(64, 64, 4, 64, 64, 62);
    grad.addColorStop(0.0, `rgba(255,255,255,0.95)`);
    grad.addColorStop(0.22, `rgba(${r},${gr},${b},0.75)`);
    grad.addColorStop(0.55, `rgba(${r},${gr},${b},0.22)`);
    grad.addColorStop(1.0, `rgba(${r},${gr},${b},0.0)`);
    g.fillStyle = grad;
    g.fillRect(0, 0, 128, 128);
    const tex = new THREE.CanvasTexture(c);
    return new THREE.SpriteMaterial({ map: tex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
  }

  function makeLabelSprite(text, hexColor) {
    const c = document.createElement("canvas");
    c.width = 256; c.height = 64;
    const g = c.getContext("2d");
    g.font = "bold 24px monospace";
    g.textAlign = "center";
    g.fillStyle = "rgba(6,9,15,0.55)";
    g.fillRect(28, 14, 200, 34);
    g.fillStyle = "#" + new THREE.Color(hexColor).getHexString();
    g.fillText(text, 128, 39);
    const tex = new THREE.CanvasTexture(c);
    const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
    const sp = new THREE.Sprite(mat);
    sp.scale.set(5.4, 1.35, 1);
    return sp;
  }

  class WeaveOrbitsScene {
    constructor(canvas) {
      this.canvas = canvas;
      this.userYaw = 0.55;
      this.userPitch = 0.56;
      this.userDist = 42;
      this.panOffset = new THREE.Vector3(0, 0, 0);
      this.keys = { w: false, a: false, s: false, d: false };
      this.dragging = false;
      this.lastMouseX = 0;
      this.lastMouseY = 0;
      this.visualScale = "log";
      this.showTruth = false;

      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.12;

      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(0x05080f);

      this.camera = new THREE.PerspectiveCamera(46, 16 / 9, 0.1, 2000);

      // Lighting
      this.scene.add(new THREE.AmbientLight(0x7d8fa8, 0.72));
      this.sunLight = new THREE.PointLight(0xffe0a8, 2.8, 420, 0.4);
      this.scene.add(this.sunLight);
      const fill = new THREE.DirectionalLight(0x88aad0, 0.55);
      fill.position.set(40, 80, 60);
      this.scene.add(fill);

      this._buildStarfield();
      this._buildEclipticGrid();

      this.bodyGroup = new THREE.Group();
      this.trailGroup = new THREE.Group();
      this.ghostGroup = new THREE.Group();
      this.scene.add(this.bodyGroup);
      this.scene.add(this.trailGroup);
      this.scene.add(this.ghostGroup);

      this.bodyMeshes = [];
      this.ghostMeshes = [];
      this.trails = [];
      this.maxTrail = 280;

      this._bindControls();
      this.resize();
    }

    _buildStarfield() {
      const count = 2200;
      const pos = new Float32Array(count * 3);
      const col = new Float32Array(count * 3);
      const palette = [0xfff4e0, 0xd8e8ff, 0xffd2a1, 0xcbd8ff, 0xffe6c2];
      let seed = 1337;
      const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
      const c = new THREE.Color();
      for (let i = 0; i < count; i++) {
        const u = rnd() * 2 - 1;
        const th = rnd() * Math.PI * 2;
        const r = 340 + rnd() * 480;
        const sq = Math.sqrt(1 - u * u);
        pos[i * 3] = r * sq * Math.cos(th);
        pos[i * 3 + 1] = r * u;
        pos[i * 3 + 2] = r * sq * Math.sin(th);
        c.setHex(palette[i % palette.length]);
        const dim = 0.55 + 0.45 * rnd();
        col[i * 3] = c.r * dim;
        col[i * 3 + 1] = c.g * dim;
        col[i * 3 + 2] = c.b * dim;
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
      const mat = new THREE.PointsMaterial({ size: 1.45, vertexColors: true, transparent: true, opacity: 0.85 });
      this.scene.add(new THREE.Points(geo, mat));
    }

    _buildEclipticGrid() {
      this.gridGroup = new THREE.Group();
      const ringMat = new THREE.LineBasicMaterial({ color: 0xe8b86d, transparent: true, opacity: 0.13 });
      for (const r of [6, 12, 18, 25, 32]) {
        const pts = [];
        for (let i = 0; i <= 72; i++) {
          const a = (i / 72) * Math.PI * 2;
          pts.push(new THREE.Vector3(Math.cos(a) * r, -0.05, Math.sin(a) * r));
        }
        this.gridGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
      }
      this.scene.add(this.gridGroup);
    }

    mapCoords(xUnit, yUnit, zUnit) {
      if (this.visualScale === "log") {
        // Smooth radial log mapping so Mercury (0.39 AU) .. Neptune (30.1 AU) all fill the observatory!
        const r = Math.hypot(xUnit, yUnit, zUnit);
        if (r < 1e-6) return [0, 0, 0];
        const rVis = 7.4 * Math.log(1 + r * 2.15);
        const s = rVis / r;
        return [xUnit * s, yUnit * s, zUnit * s];
      }
      const scale = this.visualScale === "linear14" ? 13.5 : 10.5;
      return [xUnit * scale, yUnit * scale, zUnit * scale];
    }

    clearBodies() {
      while (this.bodyGroup.children.length) this.bodyGroup.remove(this.bodyGroup.children[0]);
      while (this.trailGroup.children.length) this.trailGroup.remove(this.trailGroup.children[0]);
      while (this.ghostGroup.children.length) this.ghostGroup.remove(this.ghostGroup.children[0]);
      this.bodyMeshes = [];
      this.ghostMeshes = [];
      this.trails = [];
    }

    loadSystem(sys) {
      this.clearBodies();
      this.visualScale = sys.visualScale || "log";
      this.panOffset.set(0, 0, 0);
      this.userDist = sys.id === "figure8" ? 36 : (sys.id === "trisolaris" ? 38 : 48);
      this.userPitch = sys.id === "figure8" ? 0.92 : 0.56;
      for (let i = 0; i < sys.meta.length; i++) {
        this.addBodyVisual(sys.meta[i], i === 0 && sys.id !== "figure8");
      }
    }

    addBodyVisual(meta, isPrimaryStar) {
      const grp = new THREE.Group();
      const isStar = isPrimaryStar || meta.m >= 0.5;
      const mat = isStar
        ? new THREE.MeshBasicMaterial({ color: meta.color })
        : new THREE.MeshStandardMaterial({ color: meta.color, roughness: 0.52, metalness: 0.12 });
      const sphere = new THREE.Mesh(new THREE.SphereGeometry(meta.radiusVis, 22, 16), mat);
      grp.add(sphere);

      if (isStar || meta.isProbe) {
        const sp = new THREE.Sprite(buildGlowSprite(meta.color));
        const gs = isStar ? meta.radiusVis * 4.4 : 3.2;
        sp.scale.set(gs, gs, 1);
        grp.add(sp);
      }

      if (meta.hasRings) {
        const rGeo = new THREE.RingGeometry(meta.radiusVis * 1.4, meta.radiusVis * 2.35, 36);
        rGeo.rotateX(Math.PI / 2 - 0.42);
        const rMat = new THREE.MeshBasicMaterial({
          color: 0xd9c294, transparent: true, opacity: 0.58, side: THREE.DoubleSide
        });
        grp.add(new THREE.Mesh(rGeo, rMat));
      }

      const lbl = makeLabelSprite(meta.name, meta.color);
      lbl.position.y = meta.radiusVis + 1.15;
      grp.add(lbl);

      this.bodyGroup.add(grp);
      this.bodyMeshes.push(grp);

      // Ghost wireframe sphere for Exact Truth Overlay
      const gMesh = new THREE.Mesh(
        new THREE.SphereGeometry(meta.radiusVis * 1.38, 12, 8),
        new THREE.MeshBasicMaterial({ color: 0x3dd68c, wireframe: true, transparent: true, opacity: 0.72 })
      );
      gMesh.visible = this.showTruth;
      this.ghostGroup.add(gMesh);
      this.ghostMeshes.push(gMesh);

      // Orbital ribbon trail
      const geo = new THREE.BufferGeometry();
      const buf = new Float32Array(this.maxTrail * 3);
      geo.setAttribute("position", new THREE.BufferAttribute(buf, 3));
      geo.setDrawRange(0, 0);
      const line = new THREE.Line(
        geo,
        new THREE.LineBasicMaterial({ color: meta.color, transparent: true, opacity: meta.isProbe ? 0.92 : 0.56 })
      );
      this.trailGroup.add(line);
      this.trails.push({ line, pts: [] });
    }

    clearTrails() {
      for (const tr of this.trails) {
        tr.pts.length = 0;
        tr.line.geometry.setDrawRange(0, 0);
      }
    }

    setShowTruth(v) {
      this.showTruth = !!v;
      for (const gm of this.ghostMeshes) gm.visible = this.showTruth;
    }

    _bindControls() {
      const el = this.canvas;
      el.addEventListener("contextmenu", (e) => e.preventDefault());
      el.addEventListener("mousedown", (e) => {
        if (e.button === 2) {
          this.dragging = true;
          this.lastMouseX = e.clientX;
          this.lastMouseY = e.clientY;
        }
      });
      window.addEventListener("mouseup", () => { this.dragging = false; });
      window.addEventListener("mousemove", (e) => {
        if (!this.dragging) return;
        const dx = e.clientX - this.lastMouseX;
        const dy = e.clientY - this.lastMouseY;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
        this.userYaw -= dx * 0.006;
        this.userPitch = Math.max(-1.35, Math.min(1.48, this.userPitch + dy * 0.005));
      });
      el.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.userDist = Math.max(10, Math.min(180, this.userDist * (1 + e.deltaY * 0.001)));
      }, { passive: false });

      window.addEventListener("keydown", (e) => {
        const k = e.key.toLowerCase();
        if (k in this.keys) this.keys[k] = true;
      });
      window.addEventListener("keyup", (e) => {
        const k = e.key.toLowerCase();
        if (k in this.keys) this.keys[k] = false;
      });
      window.addEventListener("resize", () => this.resize());
    }

    resize() {
      const parent = this.canvas.parentElement;
      const w = Math.max(1, parent ? parent.clientWidth : window.innerWidth);
      const h = Math.max(1, parent ? parent.clientHeight : window.innerHeight);
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }

    update(st, truthSt, dt) {
      for (let i = 0; i < st.n && i < this.bodyMeshes.length; i++) {
        const [vx, vy, vz] = this.mapCoords(
          Number(st.px[i]) / PS,
          Number(st.py[i]) / PS,
          Number(st.pz[i]) / PS
        );
        this.bodyMeshes[i].position.set(vx, vy, vz);
        if (i === 0) this.sunLight.position.set(vx, vy, vz);

        const tr = this.trails[i];
        const last = tr.pts[tr.pts.length - 1];
        if (!last || Math.hypot(vx - last[0], vy - last[1], vz - last[2]) > 0.22) {
          tr.pts.push([vx, vy, vz]);
          if (tr.pts.length > this.maxTrail) tr.pts.shift();
          const arr = tr.line.geometry.attributes.position.array;
          for (let k = 0; k < tr.pts.length; k++) {
            arr[k * 3] = tr.pts[k][0];
            arr[k * 3 + 1] = tr.pts[k][1];
            arr[k * 3 + 2] = tr.pts[k][2];
          }
          tr.line.geometry.attributes.position.needsUpdate = true;
          tr.line.geometry.setDrawRange(0, tr.pts.length);
        }

        if (truthSt && i < truthSt.n && this.ghostMeshes[i]) {
          this.ghostMeshes[i].visible = this.showTruth;
          if (this.showTruth) {
            const [gx, gy, gz] = this.mapCoords(
              Number(truthSt.px[i]) / PS,
              Number(truthSt.py[i]) / PS,
              Number(truthSt.pz[i]) / PS
            );
            this.ghostMeshes[i].position.set(gx, gy, gz);
          }
        }
      }

      // WASD pan
      const panSpeed = 28 * Math.max(0.016, dt);
      const fwd = new THREE.Vector3(-Math.sin(this.userYaw), 0, -Math.cos(this.userYaw));
      const right = new THREE.Vector3(Math.cos(this.userYaw), 0, -Math.sin(this.userYaw));
      if (this.keys.w) this.panOffset.addScaledVector(fwd, panSpeed);
      if (this.keys.s) this.panOffset.addScaledVector(fwd, -panSpeed);
      if (this.keys.d) this.panOffset.addScaledVector(right, panSpeed);
      if (this.keys.a) this.panOffset.addScaledVector(right, -panSpeed);

      const cp = Math.cos(this.userPitch);
      this.camera.position.set(
        this.panOffset.x + Math.sin(this.userYaw) * cp * this.userDist,
        this.panOffset.y + Math.sin(this.userPitch) * this.userDist,
        this.panOffset.z + Math.cos(this.userYaw) * cp * this.userDist
      );
      this.camera.lookAt(this.panOffset);
      this.renderer.render(this.scene, this.camera);
    }
  }

  global.WeaveOrbitsScene = WeaveOrbitsScene;
})(typeof globalThis !== "undefined" ? globalThis : this);
