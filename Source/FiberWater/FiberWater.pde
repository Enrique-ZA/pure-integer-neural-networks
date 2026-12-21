/**
 * FiberWater -- 100,000-QNeuron Pure-Integer FiberBrain Neural Fluid Simulation
 *
 * Every single water molecule (100,000 on a 1600x900 canvas) IS one QNeuron
 * inside a MAP_SHARED QuantumLattice, running a shared pure-integer multi-hop
 * FiberBrain molecular law (int8 Q7 weights + int16 CRAM phaseAmp + intTanh64).
 *
 * Starts from RANDOM untrained weights so you literally watch 100,000 chaotic
 * QNeurons learn 2D Navier-Stokes water physics live in real time (~5 seconds).
 * Once learned, press 'T' (or wait for auto-graduation) to turn the NS teacher
 * 100% OFF: the FiberBrain network *IS* the water!
 *
 * Controls:
 *   Left-Drag   : Stir / push / splash water
 *   Right-Click : Place a circular rock (water splashes over it)
 *   [ / ]       : Shrink / grow rock radius
 *   X / Middle  : Remove rock under cursor   |   C : Clear all rocks
 *   T           : Toggle Online NS Training ON / OFF (Pure Neural Inference)
 *   M           : Cycle Mode (LIVE TRAIN -> PURE FIBERBRAIN -> NS REFERENCE)
 *   V           : Toggle Visuals (Ocean Water <-> QNeuron Quantum State)
 *   N           : Wipe brain to random untrained weights & re-learn from scratch
 *   1 / 2 / 3 / 4 : Presets (Dam Break / Twin Waves / Rock Cascade / Calm Basin)
 *   G           : Cycle Gravity (Down / Right / Left / Zero-G / Up)
 *   S / L       : Save / Load trained FiberBrain genome (fiber_water.brain)
 *   SPACE       : Pause / Resume   |   H : Toggle HUD
 */

import batchrenderer.*;
import java.io.File;

static final int CANVAS_W = 1600;
static final int CANVAS_H = 900;
static final int NUM_MOLECULES = 100000;
static final float DROPLET_SIZE = 6.5f;
static final long LATTICE_SEED = 20260514L;

BatchRenderer renderer;
QuantumLattice qlattice;
EntityList entities;
FiberFluid fluid;
PImage dropletTex;

boolean paused = false;
boolean showHud = true;
boolean autoGraduated = false;
boolean autoGraduateEnabled = true;

float placeRockRadius = 56f;
int gravityPreset = 0; // 0=Down, 1=Right-Tilt, 2=Left-Tilt, 3=Zero-G, 4=Up
String statusBanner = "Training 100,000 QNeurons from random weights -> watch water emerge!";
int statusBannerTicks = 240;

float smoothFps = 60f;
float smoothSimMs = 11f;
float smoothRenderMs = 3.5f;

// Cached HUD strings (refreshed every 6 frames to avoid per-frame String.format GC)
String hudSpeedLine = "";
String hudFitLine = "";
String hudTrainLine = "";
String hudViewLine = "";
int hudRefreshTick = 0;

void settings() {
  size(CANVAS_W, CANVAS_H, P2D);
  pixelDensity(1);
}

void setup() {
  surface.setTitle("FiberWater | 100,000-QNeuron Pure-Integer FiberBrain Fluid");
  frameRate(62);
  textFont(createFont("Monospaced", 13, true));

  // Single GPU batch big enough for all 100,000 water droplets + rocks + highlights
  renderer = new BatchRenderer(this, NUM_MOLECULES + 2048);
  qlattice = renderer.createQuantumLattice(NUM_MOLECULES, LATTICE_SEED);
  entities = renderer.createEntityList(NUM_MOLECULES);
  for (int i = 0; i < NUM_MOLECULES; i++) {
    entities.spawn(0, 0, DROPLET_SIZE, DROPLET_SIZE, 0xFF1482C8);
  }

  dropletTex = buildDropletTexture(32);

  fluid = new FiberFluid(qlattice, width, height);
  fluid.setMode(FiberFluid.MODE_TRAIN);
  fluid.setTrainBatchSize(1536);
  fluid.setTrainLrQ4(12);

  setupDamBreakScene();
}

void draw() {
  // Deep ocean-slate tank backdrop
  background(9, 16, 28);

  // Mouse hydrodynamic stirrer (Left button drag)
  if (mousePressed && mouseButton == LEFT) {
    float dx = (mouseX - pmouseX) * 0.65f;
    float dy = (mouseY - pmouseY) * 0.65f;
    fluid.setMouseStir(true, mouseX, mouseY, dx, dy);
  } else {
    fluid.setMouseStir(false, 0, 0, 0, 0);
  }

  // Step all 100,000 QNeurons in parallel across CPU cores
  if (!paused) {
    fluid.step(entities, DROPLET_SIZE);
    smoothSimMs = lerp(smoothSimMs, fluid.getLastStepMs(), 0.12f);

    // Auto-graduate to Pure Neural Inference once FiberBrain masters Navier-Stokes!
    if (autoGraduateEnabled && !autoGraduated && fluid.getMode() == FiberFluid.MODE_TRAIN
        && fluid.getTrainSteps() >= 120000 && fluid.getLastR2() >= 0.975f) {
      fluid.setMode(FiberFluid.MODE_NEURAL);
      autoGraduated = true;
      setBanner("GRADUATED! NS teacher OFF -- 100% Pure-Integer O(2) FiberBrain IS the water!", 300);
    }
  }

  // Single-pass GPU batched draw of all 100,000 water droplets + shaded rocks!
  long tRen0 = System.nanoTime();
  renderer.begin();

  // Subtle tank floor & side-wall caustic guide lines
  renderer.rect(0, height - 4, width, 4, 0xFF1D3554);
  renderer.rect(0, 0, 4, height, 0xFF1D3554);
  renderer.rect(width - 4, 0, 4, height, 0xFF1D3554);

  // All 100,000 QNeuron water molecules rendered as smooth glowing circular droplets!
  renderer.drawEntities(entities, dropletTex);

  // Draw solid interactive rocks with crisp 3D stone shading
  int nRocks = fluid.getRockCount();
  for (int r = 0; r < nRocks; r++) {
    float rx = fluid.rockX[r];
    float ry = fluid.rockY[r];
    float rr = fluid.rockR[r];
    // Dark contact shadow rim
    renderer.ellipse(rx - rr - 3, ry - rr - 2, (rr + 3) * 2, (rr + 3) * 2, 0xCC060C16, 32);
    // Main basalt rock body
    renderer.ellipse(rx - rr, ry - rr, rr * 2, rr * 2, 0xFF3E4B5B, 32);
    // Inner stone core
    renderer.ellipse(rx - rr * 0.86f, ry - rr * 0.88f, rr * 1.72f, rr * 1.72f, 0xFF526275, 28);
    // Top-left wet specular highlight
    renderer.ellipse(rx - rr * 0.56f, ry - rr * 0.62f, rr * 0.62f, rr * 0.44f, 0x55B8D8F0, 20);
  }

  // Mouse paddle / rock placement preview ring
  if (mousePressed && mouseButton == LEFT) {
    float mr = fluid.getMouseRadius();
    renderer.ellipseOutline(mouseX - mr, mouseY - mr, mr * 2, mr * 2, 2.0f, 0x886CE8FF, 32);
  } else {
    // Faint preview cursor for right-click rock placement
    renderer.ellipseOutline(mouseX - placeRockRadius, mouseY - placeRockRadius,
        placeRockRadius * 2, placeRockRadius * 2, 1.2f, 0x339AB8D4, 28);
  }

  renderer.end();
  float renMs = (System.nanoTime() - tRen0) * 1e-6f;
  smoothRenderMs = lerp(smoothRenderMs, renMs, 0.15f);
  smoothFps = lerp(smoothFps, frameRate, 0.10f);

  if (showHud) {
    drawHudOverlay();
  }
  if (statusBannerTicks > 0) {
    statusBannerTicks--;
  }
}

void drawHudOverlay() {
  noStroke();
  fill(8, 14, 24, 205);
  rect(14, 14, 470, 224, 10);
  stroke(52, 118, 178, 140);
  strokeWeight(1);
  noFill();
  rect(14, 14, 470, 224, 10);
  noStroke();

  int m = fluid.getMode();
  String modeStr = (m == FiberFluid.MODE_TRAIN) ? "LIVE ONLINE TRAINING (NS Teacher ON)"
                 : (m == FiberFluid.MODE_NEURAL) ? "PURE FIBERBRAIN WATER (NS Teacher OFF!)"
                 : "NAVIER-STOKES REFERENCE (Ground Truth)";
  int modeCol = (m == FiberFluid.MODE_TRAIN) ? color(255, 210, 90)
              : (m == FiberFluid.MODE_NEURAL) ? color(80, 245, 185)
              : color(135, 195, 255);

  fill(225, 242, 255);
  textAlign(LEFT, TOP);
  text("FIBERWATER  |  100,000 QNeurons = 100,000 Molecules", 26, 24);

  fill(modeCol);
  text("Engine : " + modeStr, 26, 44);

  fill(175, 215, 245);
  if (hudRefreshTick++ % 6 == 0 || hudSpeedLine.length() == 0) {
    String viewStr = (fluid.getViewMode() == FiberFluid.VIEW_WATER) ? "Ocean Water" : "QNeuron Quantum State";
    hudSpeedLine = String.format("Speed  : %4.1f FPS  |  Sim: %4.1f ms  |  GPU: %3.1f ms",
        smoothFps, smoothSimMs, smoothRenderMs);
    hudFitLine = String.format("NS Fit : R2 = %6.3f  |  Cos = %6.3f  |  MAE = %.4f",
        fluid.getLastR2(), fluid.getLastCosine(), fluid.getLastMae());
    hudTrainLine = String.format("Trained: %,d samples  |  Rocks: %d (r=%.0f)  |  Grav: %s",
        fluid.getTrainSteps(), fluid.getRockCount(), placeRockRadius, gravityLabel());
    hudViewLine = "View   : " + viewStr + "  |  Splash/Tunnels: " + fluid.getTunnelBurstCount();
  }
  text(hudSpeedLine, 26, 64);
  text(hudFitLine, 26, 84);
  text(hudTrainLine, 26, 104);
  text(hudViewLine, 26, 124);

  // Live R^2 Learning Curve sparkline
  drawLearningGraph(26, 146, 446, 78);

  // Compact controls bar at top-right
  noStroke();
  fill(8, 14, 24, 195);
  rect(width - 434, 14, 420, 122, 10);
  stroke(52, 118, 178, 110);
  noFill();
  rect(width - 434, 14, 420, 122, 10);
  noStroke();

  fill(185, 215, 240);
  int cx = width - 420;
  text("L-Drag: Stir Water   R-Click: Drop Rock ([/] size)", cx, 24);
  text("X/Mid : Remove Rock  C: Clear Rocks   SPACE: Pause", cx, 42);
  text("T: Toggle NS Train   M: Mode (Train/Neural/NS Ref)", cx, 60);
  text("V: Water/QNeuron     N: Wipe Brain (Re-learn!)    ", cx, 78);
  text("1:Dam  2:Twin  3:Cascade  4:Basin   G: Gravity    ", cx, 96);
  text("S/L: Save/Load Brain               H: Toggle HUD  ", cx, 114);

  // Status banner along bottom center
  if (statusBannerTicks > 0 && statusBanner != null) {
    float tw = textWidth(statusBanner) + 32;
    float bx = (width - tw) * 0.5f;
    float by = height - 44;
    fill(10, 22, 38, 215);
    rect(bx, by, tw, 30, 8);
    fill(115, 245, 210);
    textAlign(CENTER, CENTER);
    text(statusBanner, width * 0.5f, by + 15);
    textAlign(LEFT, TOP);
  }
}

void drawLearningGraph(float gx, float gy, float gw, float gh) {
  fill(6, 12, 22, 220);
  rect(gx, gy, gw, gh, 6);
  stroke(40, 80, 120, 140);
  strokeWeight(1);
  // 0.0 and 0.95 reference lines (header strip reserved cleanly above yTop)
  float yZero = gy + gh - 8;
  float yTop = gy + 24;
  line(gx + 6, yZero, gx + gw - 6, yZero);
  stroke(60, 190, 140, 110);
  float y95 = map(0.95f, 0f, 1f, yZero, yTop);
  line(gx + 6, y95, gx + gw - 6, y95);

  int hc = fluid.getHistoryCount();
  if (hc > 1) {
    float[] hist = fluid.getR2History();
    stroke(80, 245, 190);
    strokeWeight(2);
    noFill();
    beginShape();
    for (int i = 0; i < hc; i++) {
      float x = gx + 6 + (gw - 12) * (i / (float) Math.max(1, FiberFluid.HISTORY_LEN - 1));
      float v = constrain(hist[i], 0f, 1f);
      float y = map(v, 0f, 1f, yZero, yTop);
      vertex(x, y);
    }
    endShape();
  }
  noStroke();
  fill(145, 210, 235);
  text("Live NS Fit R2 (0.0 -> 1.0)  [O(2) Symmetric]", gx + 8, gy + 4);
}

/** Builds a smooth anti-aliased glowing circular water droplet sprite texture. */
PImage buildDropletTexture(int size) {
  PImage img = createImage(size, size, ARGB);
  img.loadPixels();
  float half = (size - 1) * 0.5f;
  float invR = 1.0f / (size * 0.5f);
  for (int y = 0; y < size; y++) {
    for (int x = 0; x < size; x++) {
      float dx = (x - half) * invR;
      float dy = (y - half) * invR;
      float d = sqrt(dx * dx + dy * dy);
      if (d >= 1.0f) {
        img.pixels[y * size + x] = 0x00000000;
      } else {
        // Smooth circular falloff + subtle upper-left specular glint
        float alpha = constrain((1.0f - d * d) * 1.45f, 0f, 1f);
        float spec = max(0f, 1.0f - dist(dx, dy, -0.28f, -0.28f) * 1.65f);
        int lum = constrain(round(220 + spec * 35), 0, 255);
        int a = constrain(round(alpha * 255f), 0, 255);
        img.pixels[y * size + x] = (a << 24) | (lum << 16) | (lum << 8) | 255;
      }
    }
  }
  img.updatePixels();
  return img;
}

void setupDamBreakScene() {
  fluid.clearRocks();
  fluid.resetDamBreak();
  fluid.addRock(width * 0.58f, height * 0.78f, 64f);
  fluid.addRock(width * 0.78f, height * 0.68f, 52f);
}

void mousePressed() {
  if (mouseButton == RIGHT) {
    int idx = fluid.addRock(mouseX, mouseY, placeRockRadius);
    if (idx >= 0) setBanner("Placed rock #" + (idx + 1) + " (r=" + round(placeRockRadius) + ")", 90);
  } else if (mouseButton == CENTER) {
    if (fluid.removeRockAt(mouseX, mouseY, 16f)) {
      setBanner("Removed rock", 90);
    }
  }
}

void keyPressed() {
  if (key == ' ') {
    paused = !paused;
    setBanner(paused ? "Paused" : "Resumed", 90);
  } else if (key == 'h' || key == 'H') {
    showHud = !showHud;
  } else if (key == 't' || key == 'T') {
    autoGraduateEnabled = false;
    if (fluid.getMode() == FiberFluid.MODE_TRAIN) {
      fluid.setMode(FiberFluid.MODE_NEURAL);
      setBanner("NS Teacher OFF -- 100% Pure-Integer FiberBrain IS the water!", 180);
    } else {
      fluid.setMode(FiberFluid.MODE_TRAIN);
      setBanner("Live Online NS Training ON -- FiberBrain learning in real time", 180);
    }
  } else if (key == 'm' || key == 'M') {
    autoGraduateEnabled = false;
    int next = (fluid.getMode() + 1) % 3;
    fluid.setMode(next);
    String name = (next == FiberFluid.MODE_TRAIN) ? "LIVE TRAIN"
                : (next == FiberFluid.MODE_NEURAL) ? "PURE FIBERBRAIN (NS OFF)"
                : "NAVIER-STOKES REFERENCE";
    setBanner("Switched Engine -> " + name, 180);
  } else if (key == 'v' || key == 'V') {
    int nv = (fluid.getViewMode() == FiberFluid.VIEW_WATER)
        ? FiberFluid.VIEW_QNEURON : FiberFluid.VIEW_WATER;
    fluid.setViewMode(nv);
    setBanner(nv == FiberFluid.VIEW_WATER ? "View: Ocean Water" : "View: QNeuron Quantum Phase Lattice", 140);
  } else if (key == 'n' || key == 'N') {
    fluid.randomizeBrain(System.nanoTime());
    fluid.setMode(FiberFluid.MODE_TRAIN);
    autoGraduated = false;
    autoGraduateEnabled = true;
    setupDamBreakScene();
    setBanner("Wiped FiberBrain to RANDOM weights -- watching it re-learn water from chaos!", 240);
  } else if (key == '1') {
    setupDamBreakScene();
    setBanner("Preset 1: Dam Break into Rocks", 120);
  } else if (key == '2') {
    fluid.clearRocks();
    fluid.resetTwinWaves();
    fluid.addRock(width * 0.50f, height * 0.78f, 58f);
    setBanner("Preset 2: Twin Colliding Waves", 120);
  } else if (key == '3') {
    fluid.resetCascade();
    setBanner("Preset 3: Waterfall Cascade over Rocks", 120);
  } else if (key == '4') {
    fluid.clearRocks();
    fluid.resetBasin();
    setBanner("Preset 4: Calm Basin (Right-click to drop rocks, Left-drag to splash!)", 160);
  } else if (key == 'g' || key == 'G') {
    gravityPreset = (gravityPreset + 1) % 5;
    applyGravityPreset();
    setBanner("Gravity -> " + gravityLabel(), 120);
  } else if (key == 'c' || key == 'C') {
    fluid.clearRocks();
    setBanner("Cleared all rocks", 90);
  } else if (key == 'x' || key == 'X') {
    if (fluid.removeRockAt(mouseX, mouseY, 24f)) setBanner("Removed rock", 90);
  } else if (key == '[') {
    placeRockRadius = max(18f, placeRockRadius - 8f);
  } else if (key == ']') {
    placeRockRadius = min(130f, placeRockRadius + 8f);
  } else if (key == 's' || key == 'S') {
    try {
      File f = new File(sketchPath("fiber_water.brain"));
      fluid.saveBrain(f);
      setBanner("Saved trained FiberBrain -> fiber_water.brain (R2=" + nf(fluid.getLastR2(), 1, 3) + ")", 200);
    } catch (Exception e) {
      setBanner("Save failed: " + e.getMessage(), 200);
    }
  } else if (key == 'l' || key == 'L') {
    try {
      File f = new File(sketchPath("fiber_water.brain"));
      fluid.loadBrain(f);
      fluid.setMode(FiberFluid.MODE_NEURAL);
      autoGraduated = true;
      setBanner("Loaded trained FiberBrain (Pure Neural Mode, R2=" + nf(fluid.getLastR2(), 1, 3) + ")", 200);
    } catch (Exception e) {
      setBanner("No saved fiber_water.brain yet (press S after training)", 200);
    }
  }
}

void applyGravityPreset() {
  if (gravityPreset == 0)      fluid.setGravity(0f, 1f, 1.0f);
  else if (gravityPreset == 1) fluid.setGravity(0.55f, 0.85f, 1.0f);
  else if (gravityPreset == 2) fluid.setGravity(-0.55f, 0.85f, 1.0f);
  else if (gravityPreset == 3) fluid.setGravity(0f, 0f, 0.0f);
  else                         fluid.setGravity(0f, -1f, 1.0f);
}

String gravityLabel() {
  if (gravityPreset == 0) return "DOWN";
  if (gravityPreset == 1) return "RIGHT-TILT";
  if (gravityPreset == 2) return "LEFT-TILT";
  if (gravityPreset == 3) return "ZERO-G";
  return "UP";
}

void setBanner(String msg, int ticks) {
  statusBanner = msg;
  statusBannerTicks = ticks;
}
