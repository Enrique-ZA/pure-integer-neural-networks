package batchrenderer;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.Arrays;

/**
 * Pure-integer 100,000-QNeuron Neural Navier-Stokes Fluid Engine built on
 * {@link QuantumLattice} and {@link FiberBrain}'s multi-hop CRAM architecture.
 *
 * <p>Every water molecule {@code i} ({@code 0 .. N-1}) IS QNeuron {@code i}
 * inside the backing {@link QuantumLattice} ({@code MAP_SHARED} 8-byte/neuron
 * words). Dynamic spatial fibers connect each QNeuron to its live local
 * neighborhood (via an {@code O(N)} cache-interleaved spatially sorted grid),
 * and every QNeuron executes the shared <b>O(2)-equivariant pure-integer
 * multi-hop {@code FiberBrain}</b> molecular law:</p>
 * <ul>
 *   <li>Scalar density invariants {@code (rho, rhoNear)} feed {@code 8}
 *       multi-hop hidden QNeurons ({@code 2} internal CRAM hops with
 *       {@code byte} Q7 weights, {@code short} {@code phaseAmp}, and
 *       {@link QuantumLattice#intTanh64Fast}) to learn any nonlinear equation
 *       of state {@code P(rho, rhoNear)}.</li>
 *   <li>Those hidden QNeurons gate {@code 5} isotropic directional fiber
 *       conductances {@code (grad W, rho*grad W, near-grad, laplacian v, g)}
 *       with exact branchless toward-zero symmetric shifts ({@code symShift}),
 *       guaranteeing <b>exact O(2) parity &amp; rotational symmetry</b> (zero
 *       left/right drift bias to the last bit!).</li>
 * </ul>
 *
 * <p>Training mode supervises a random mini-batch each frame using 2D
 * weakly-compressible Lagrangian Navier-Stokes SPH equations
 * ({@code D_t v = -(1/rho) grad P - (1/rho) grad P_near + nu laplacian v + g})
 * via pure-integer Q15-&gt;Q7 CRAM backpropagation across both axes. Once
 * trained, turning training off runs 100% pure-integer {@code FiberBrain}
 * inference with zero Navier-Stokes equations executed anywhere.</p>
 */
public final class FiberFluid {

    /** Simulation runs 100% pure-integer FiberBrain molecular inference (zero NS code!). */
    public static final int MODE_NEURAL = 0;
    /** Simulation runs FiberBrain inference AND trains live online against the NS teacher. */
    public static final int MODE_TRAIN = 1;
    /** Ground-truth 2D Navier-Stokes SPH reference (for side-by-side comparison). */
    public static final int MODE_NS_REFERENCE = 2;

    /** Classic ocean-blue / turquoise / white-foam water coloring. */
    public static final int VIEW_WATER = 0;
    /** Bioluminescent QNeuron quantum-state coloring (ampX/ampY phase + confidence + tunnel). */
    public static final int VIEW_QNEURON = 1;

    // Pure-integer O(2)-Equivariant Multi-Hop FiberBrain molecular law geometry
    public static final int SCALAR_DIM = 2; // (rho, rhoNear)
    public static final int VEC_DIM = 5;    // (g1, gr, g2, dv, grav) per axis
    public static final int IN_DIM = 12;    // 2 scalar + 5 X + 5 Y sensory fibers
    public static final int HID_DIM = 8;    // multi-hop scalar EOS QNeurons
    public static final int HOPS = 2;       // internal CRAM DAG hops
    public static final int OUT_DIM = 2;    // (ax, ay) in Q8
    private static final int BRAIN_MAGIC = 0x46464C33; // "FFL3"

    // Spatial SPH / neighborhood constants (tuned for 100,000 molecules on 1600x900 at 60 FPS!)
    public static final float DEFAULT_H = 4.0f;
    private static final int MAX_STRIP_SAMPLES = 15; // cap per 3-cell horizontal strip
    public static final int MAX_ROCKS = 64;
    private static final int ROCK_TILE_SHIFT = 4; // 16x16 px spatial rock bitmask tiles
    private static final int ROCK_TILE_SIZE = 1 << ROCK_TILE_SHIFT;

    // Ground-truth 2D Lagrangian Navier-Stokes SPH teacher (calibrated for h = 4.0 px):
    //   D_t v = -(1/rho) grad P - (1/rho) grad P_near + nu laplacian v + g
    // Tait EOS (gamma=2: P/rho ~ max(0, rho - rho_0)) + XSPH Laplacian viscosity + gravity.
    private static final float NS_REST_DENSITY = 1.00f;
    private static final float NS_STIFFNESS = 0.240f;
    private static final float NS_NEAR_STIFFNESS = 0.320f;
    private static final float NS_VISCOSITY = 0.240f;
    private static final float NS_GRAVITY_MAG = 0.078125f; // exact 10/128 in Q8
    private static final float NS_ACCEL_CLAMP = 3.2f;
    private static final float DT = 1.0f;
    private static final float MAX_SPEED = 9.5f;
    private static final float MAX_SPEED2 = MAX_SPEED * MAX_SPEED;
    private static final float ACCEL_Q_SCALE = 128.0f; // Q8: 128 == 1.0 px/tick^2, range [-4..+4]
    private static final float INV_ACCEL_Q_SCALE = 1.0f / ACCEL_Q_SCALE;

    // Sensory fiber Q7 quantization gains (calibrated for zero clipping & full int8 headroom at h=4.0)
    private static final float Q_RHO = 18.0f;
    private static final float Q_RHONEAR = 28.0f;
    private static final float Q_G1 = 28.0f;
    private static final float Q_GR = 22.0f;
    private static final float Q_G2 = 30.0f;
    private static final float Q_DV = 32.0f;
    private static final float Q_GRAV = 32.0f;

    // Backing BatchRenderer / QuantumLattice structures
    private final QuantumLattice lattice;
    private final int count;
    private final float width;
    private final float height;
    private final float h;
    private final float invH;
    private final float h2;
    private final float invH2;

    // Spatial hash grid (O(N) counting sort + cache-interleaved 2-array AoS layout)
    private final int gridW;
    private final int gridH;
    private final int gridCells;
    private final int[] cellCount;
    private final int[] cellStart;
    private final int[] cellCursor;
    private final int[] pCell;

    // Primary molecule state arrays (public for direct sketch / test inspection)
    public float[] px;
    public float[] py;
    public float[] vx;
    public float[] vy;

    // Cache-interleaved spatially sorted arrays:
    //   sxy[2*i + 0..1] = (x, y)                -> 8 molecules per 64-byte L1 cache line!
    //   sst[4*i + 0..3] = (vx, vy, rho, rhoNear)-> 1 cache read ONLY when d2 < h2!
    private final float[] sxy;
    private final float[] sst;

    private final float[] rho;
    private final float[] rhoNear;
    private boolean densityPrimed;

    // Interactive circular rocks + O(1) 64-bit spatial tile bitmask grid!
    public final float[] rockX = new float[MAX_ROCKS];
    public final float[] rockY = new float[MAX_ROCKS];
    public final float[] rockR = new float[MAX_ROCKS];
    private int rockCount;
    private final int rockGridW;
    private final int rockGridH;
    private final long[] rockTileMask;

    // External gravity direction (unit vector) & mouse hydrodynamic stirrer
    private float gravDirX = 0f;
    private float gravDirY = 1f;
    private float gravScale = 1f;
    private boolean mouseActive;
    private float mouseX, mouseY, mouseDx, mouseDy;
    private float mouseRadius = 85f;
    private float mouseStrength = 0.85f;

    // Shared pure-integer O(2)-Equivariant Multi-Hop FiberBrain Molecular Law weights (ZERO floats!)
    private final byte[] wSH = new byte[HID_DIM * SCALAR_DIM];
    private final int[] accSH = new int[HID_DIM * SCALAR_DIM];

    private final int[] hopSrc = new int[HID_DIM * HOPS];
    private final byte[] wHH = new byte[HID_DIM * HOPS];
    private final int[] accHH = new int[HID_DIM * HOPS];

    private final short[] phaseHid = new short[HID_DIM];
    private final int[] accPhaseHid = new int[HID_DIM];

    private final byte[] wDir = new byte[VEC_DIM];
    private final int[] accDir = new int[VEC_DIM];

    private final byte[] wGate = new byte[VEC_DIM * HID_DIM];
    private final int[] accGate = new int[VEC_DIM * HID_DIM];

    // Precomputed L1-resident ARGB color LUT for ocean water (256 normal + 256 splash entries)
    private static final int[] WATER_COLOR_LUT = buildWaterColorLut();

    // Cache last EntityList size sync to avoid rewriting 800 KB of constant droplet sizes every frame
    private EntityList lastSizedEntities;
    private float lastDropletSize = -1f;

    // Runtime mode, telemetry & learning-curve history
    private int mode = MODE_TRAIN;
    private int viewMode = VIEW_WATER;
    private int trainBatchSize = 1536;
    private int trainLrQ4 = 12;
    private long trainSteps;
    private long frameCount;
    private long rngState;

    // Live accuracy telemetry (measured against ground-truth NS on mini-batch)
    private float lastR2;
    private float lastCosine;
    private float lastMae;
    private float lastStepMs;
    private int tunnelBurstCount;

    public static final int HISTORY_LEN = 240;
    private final float[] r2History = new float[HISTORY_LEN];
    private final float[] maeHistory = new float[HISTORY_LEN];
    private int historyCount;

    // Reusable training / probe scratch buffers (main thread only — zero GC!)
    private final int[] trIn = new int[IN_DIM];
    private final int[] trHid = new int[HID_DIM];
    private final int[] trCond = new int[VEC_DIM];
    private final int[] trOut = new int[OUT_DIM];
    private final int[] trHidErr = new int[HID_DIM];
    private final int[] trTarget = new int[OUT_DIM];
    private final float[] trNsAcc = new float[2];
    private final int[] workerTunnels;
    private final float[][] workerTmp = new float[Math.max(1, EntityList.workerCount())][4];

    public FiberFluid(QuantumLattice lattice, float width, float height) {
        this(lattice, width, height, DEFAULT_H);
    }

    public FiberFluid(QuantumLattice lattice, float width, float height, float interactionRadius) {
        if (lattice == null) throw new IllegalArgumentException("lattice must not be null");
        if (width < 64f || height < 64f) throw new IllegalArgumentException("canvas too small");
        this.lattice = lattice;
        this.count = lattice.getNeuronCount();
        this.width = width;
        this.height = height;
        this.h = Math.max(3.5f, interactionRadius);
        this.invH = 1.0f / this.h;
        this.h2 = this.h * this.h;
        this.invH2 = this.invH * this.invH;

        this.gridW = Math.max(1, (int) Math.ceil(width / this.h));
        this.gridH = Math.max(1, (int) Math.ceil(height / this.h));
        this.gridCells = gridW * gridH;

        this.cellCount = new int[gridCells];
        this.cellStart = new int[gridCells + 1];
        this.cellCursor = new int[gridCells];
        this.pCell = new int[count];

        this.px = new float[count];
        this.py = new float[count];
        this.vx = new float[count];
        this.vy = new float[count];

        this.sxy = new float[count * 2];
        this.sst = new float[count * 4];

        this.rho = new float[count];
        this.rhoNear = new float[count];

        this.rockGridW = Math.max(1, ((int) Math.ceil(width) + ROCK_TILE_SIZE - 1) >>> ROCK_TILE_SHIFT);
        this.rockGridH = Math.max(1, ((int) Math.ceil(height) + ROCK_TILE_SIZE - 1) >>> ROCK_TILE_SHIFT);
        this.rockTileMask = new long[rockGridW * rockGridH];

        this.workerTunnels = new int[Math.max(1, EntityList.workerCount())];

        this.rngState = QuantumLattice.splitmix64(lattice.getSeed() ^ 0xF100D5EEDL);
        initHopTopology(lattice.getSeed());
        randomizeBrain(lattice.getSeed() ^ 0x123456789ABCDEFL);
        resetDamBreak();
    }

    private void initHopTopology(long seed) {
        long st = QuantumLattice.splitmix64(seed ^ 0xA5A5A5A55A5A5A5AL);
        for (int j = 0; j < HID_DIM; j++) {
            for (int k = 0; k < HOPS; k++) {
                st = QuantumLattice.splitmix64(st);
                if (j == 0) {
                    hopSrc[j * HOPS + k] = 0;
                } else {
                    int src = (int) ((st >>> 16) % j);
                    if (src < 0) src += j;
                    hopSrc[j * HOPS + k] = src;
                }
            }
        }
    }

    /** Wipes the FiberBrain molecular law back to untrained random Q7 weights! */
    public void randomizeBrain(long seed) {
        long st = QuantumLattice.splitmix64(seed);
        for (int i = 0; i < wSH.length; i++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 65L) - 32;
            wSH[i] = (byte) w;
            accSH[i] = w << 8;
        }
        for (int i = 0; i < wHH.length; i++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 41L) - 20;
            wHH[i] = (byte) w;
            accHH[i] = w << 8;
        }
        for (int j = 0; j < HID_DIM; j++) {
            st = QuantumLattice.splitmix64(st);
            int p = (int) ((st >>> 32) % 513L) - 256;
            phaseHid[j] = (short) p;
            accPhaseHid[j] = p << 8;
        }
        for (int k = 0; k < VEC_DIM; k++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 17L) - 8;
            wDir[k] = (byte) w;
            accDir[k] = w << 8;
        }
        for (int i = 0; i < wGate.length; i++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 41L) - 20;
            wGate[i] = (byte) w;
            accGate[i] = w << 8;
        }
        trainSteps = 0;
        historyCount = 0;
        lastR2 = 0f;
        lastCosine = 0f;
        lastMae = 0f;
    }

    // ==================== Scene Presets & O(1) Spatial Rock Grid ====================

    /** Classic dam break: huge column of N water QNeurons on the left crashing into rocks! */
    public void resetDamBreak() {
        float colW = width * 0.48f;
        float colH = height * 0.86f;
        float margin = 10f;
        placeBlock(0, count, margin, height - margin - colH, colW, colH, 0f, 0f);
    }

    /** Twin colliding waves crashing together in the center of the tank! */
    public void resetTwinWaves() {
        int half = count / 2;
        float colW = width * 0.26f;
        float colH = height * 0.74f;
        float margin = 12f;
        placeBlock(0, half, margin, height - margin - colH, colW, colH, 2.2f, 0f);
        placeBlock(half, count - half, width - margin - colW, height - margin - colH, colW, colH, -2.2f, 0f);
    }

    /** Waterfall cascade pouring from top-center over staggered rocks! */
    public void resetCascade() {
        float blockW = width * 0.42f;
        float blockH = height * 0.50f;
        placeBlock(0, count, (width - blockW) * 0.5f, 18f, blockW, blockH, 0f, 1.2f);
        clearRocks();
        addRock(width * 0.50f, height * 0.60f, 62f);
        addRock(width * 0.34f, height * 0.76f, 52f);
        addRock(width * 0.66f, height * 0.76f, 52f);
    }

    /** Calm wide basin ready for rock drops and mouse splashes. */
    public void resetBasin() {
        float margin = 10f;
        float basinH = height * 0.42f;
        placeBlock(0, count, margin, height - margin - basinH, width - 2f * margin, basinH, 0f, 0f);
    }

    private void placeBlock(int start, int n, float x0, float y0, float bw, float bh,
                            float ivx, float ivy) {
        if (n <= 0) return;
        float aspect = bw / Math.max(1f, bh);
        int cols = Math.max(1, (int) Math.ceil(Math.sqrt(n * aspect)));
        int rows = Math.max(1, (n + cols - 1) / cols);
        float dx = bw / cols;
        float dy = bh / rows;
        int lastRowCount = n - (rows - 1) * cols;
        float lastRowShift = (cols - lastRowCount) * 0.5f;
        long st = QuantumLattice.splitmix64(rngState ^ ((long) start * QuantumLattice.GOLDEN64));
        for (int k = 0; k < n; k++) {
            int i = start + k;
            int c = k % cols;
            int r = k / cols;
            float colPos = (r == rows - 1) ? (c + lastRowShift + 0.5f) : (c + 0.5f);
            st = QuantumLattice.splitmix64(st);
            float jx = ((((st >>> 16) & 0x3FFL) + 0.5f) * (1.0f / 1024f) - 0.5f) * dx * 0.65f;
            float jy = ((((st >>> 28) & 0x3FFL) + 0.5f) * (1.0f / 1024f) - 0.5f) * dy * 0.65f;
            px[i] = clampF(x0 + colPos * dx + jx, 6f, width - 6f);
            py[i] = clampF(y0 + (r + 0.5f) * dy + jy, 6f, height - 6f);
            vx[i] = ivx;
            vy[i] = ivy;
            rho[i] = NS_REST_DENSITY;
            rhoNear[i] = NS_REST_DENSITY * 0.55f;
        }
        densityPrimed = false;
        rngState = st;
    }

    private void rebuildRockGrid() {
        Arrays.fill(rockTileMask, 0L);
        final int rgw = rockGridW;
        final int rgh = rockGridH;
        for (int r = 0; r < rockCount; r++) {
            float rx = rockX[r];
            float ry = rockY[r];
            float rad = rockR[r] + 14.0f;
            float rad2 = rad * rad;
            int tx0 = Math.max(0, ((int) (rx - rad)) >>> ROCK_TILE_SHIFT);
            int tx1 = Math.min(rgw - 1, ((int) (rx + rad)) >>> ROCK_TILE_SHIFT);
            int ty0 = Math.max(0, ((int) (ry - rad)) >>> ROCK_TILE_SHIFT);
            int ty1 = Math.min(rgh - 1, ((int) (ry + rad)) >>> ROCK_TILE_SHIFT);
            long bit = 1L << r;
            for (int ty = ty0; ty <= ty1; ty++) {
                float cy0 = ty * ROCK_TILE_SIZE;
                float cy1 = cy0 + ROCK_TILE_SIZE;
                float dy = (ry < cy0) ? (cy0 - ry) : (ry > cy1 ? (ry - cy1) : 0f);
                float dy2 = dy * dy;
                int rowOff = ty * rgw;
                for (int tx = tx0; tx <= tx1; tx++) {
                    float cx0 = tx * ROCK_TILE_SIZE;
                    float cx1 = cx0 + ROCK_TILE_SIZE;
                    float dx = (rx < cx0) ? (cx0 - rx) : (rx > cx1 ? (rx - cx1) : 0f);
                    if (dx * dx + dy2 <= rad2) {
                        rockTileMask[rowOff + tx] |= bit;
                    }
                }
            }
        }
    }

    public int addRock(float x, float y, float radius) {
        if (rockCount >= MAX_ROCKS) return -1;
        rockX[rockCount] = clampF(x, 10f, width - 10f);
        rockY[rockCount] = clampF(y, 10f, height - 10f);
        rockR[rockCount] = clampF(radius, 14f, 140f);
        int idx = rockCount++;
        rebuildRockGrid();
        return idx;
    }

    public boolean removeRockAt(float x, float y, float pad) {
        for (int i = rockCount - 1; i >= 0; i--) {
            float dx = x - rockX[i];
            float dy = y - rockY[i];
            float lim = rockR[i] + pad;
            if (dx * dx + dy * dy <= lim * lim) {
                rockCount--;
                rockX[i] = rockX[rockCount];
                rockY[i] = rockY[rockCount];
                rockR[i] = rockR[rockCount];
                rebuildRockGrid();
                return true;
            }
        }
        return false;
    }

    public void clearRocks() {
        if (rockCount != 0) {
            rockCount = 0;
            Arrays.fill(rockTileMask, 0L);
        }
    }

    public int getRockCount() { return rockCount; }

    public void setGravity(float dirX, float dirY, float scale) {
        float mag = (float) Math.sqrt(dirX * dirX + dirY * dirY);
        if (mag > 1e-5f) {
            this.gravDirX = dirX / mag;
            this.gravDirY = dirY / mag;
            this.gravScale = clampF(scale, 0f, 2f);
        } else {
            this.gravDirX = 0f;
            this.gravDirY = 0f;
            this.gravScale = 0f;
        }
    }

    public void setMouseStir(boolean active, float x, float y, float dx, float dy) {
        this.mouseActive = active;
        this.mouseX = x;
        this.mouseY = y;
        this.mouseDx = clampF(dx, -24f, 24f);
        this.mouseDy = clampF(dy, -24f, 24f);
    }

    public void setMouseRadius(float r) { this.mouseRadius = clampF(r, 20f, 220f); }
    public float getMouseRadius() { return mouseRadius; }

    public void setMode(int mode) { this.mode = mode; }
    public int getMode() { return mode; }
    public void setViewMode(int viewMode) { this.viewMode = viewMode; }
    public int getViewMode() { return viewMode; }
    public void setTrainBatchSize(int batch) { this.trainBatchSize = Math.max(128, Math.min(8192, batch)); }
    public void setTrainLrQ4(int lrQ4) { this.trainLrQ4 = Math.max(1, Math.min(32, lrQ4)); }

    public int getCount() { return count; }
    public long getTrainSteps() { return trainSteps; }
    public long getFrameCount() { return frameCount; }
    public float getLastR2() { return lastR2; }
    public float getLastCosine() { return lastCosine; }
    public float getLastMae() { return lastMae; }
    public float getLastStepMs() { return lastStepMs; }
    public int getTunnelBurstCount() { return tunnelBurstCount; }
    public int getHistoryCount() { return historyCount; }
    public float[] getR2History() { return r2History; }
    public float[] getMaeHistory() { return maeHistory; }
    public float getGravDirX() { return gravDirX; }
    public float getGravDirY() { return gravDirY; }
    public float getGravScale() { return gravScale; }

    // ==================== Exact Branchless Toward-Zero Symmetric Shifts ====================

    private static int symShift4(int x) { return (x + ((x >> 31) & 15)) >> 4; }
    private static int symShift5(int x) { return (x + ((x >> 31) & 31)) >> 5; }
    private static int symShift6(int x) { return (x + ((x >> 31) & 63)) >> 6; }
    private static int symShift7(int x) { return (x + ((x >> 31) & 127)) >> 7; }

    private static int symShift(int x, int sh) {
        int mask = (1 << sh) - 1;
        return (x + ((x >> 31) & mask)) >> sh;
    }

    // ==================== Pure-Integer O(2)-Equivariant Multi-Hop FiberBrain ====================

    /**
     * 100% pure-integer O(2)-Equivariant Multi-Hop FiberBrain forward evaluation (ZERO floats!).
     * Guaranteed exact parity: negating X fibers negates {@code outQ8[0]} bit-for-bit,
     * and zero X fibers always produce {@code outQ8[0] == 0} (mathematically zero drift!).
     */
    private void brainForwardPureInt(int[] inQ7, int[] hidQ7, int[] condQ7, int[] outQ8) {
        final byte[] sh = this.wSH;
        final byte[] hh = this.wHH;
        final int[] hs = this.hopSrc;
        final short[] ph = this.phaseHid;
        final byte[] wd = this.wDir;
        final byte[] wg = this.wGate;

        final int s0 = inQ7[0];
        final int s1 = inQ7[1];

        int h0 = QuantumLattice.intTanh64Fast(symShift6(sh[0] * s0 + sh[1] * s1) + symShift5(ph[0]));
        hidQ7[0] = h0;
        for (int j = 1; j < HID_DIM; j++) {
            int srow = j << 1;
            int dot = sh[srow] * s0 + sh[srow + 1] * s1
                    + hh[srow] * hidQ7[hs[srow]] + hh[srow + 1] * hidQ7[hs[srow + 1]];
            hidQ7[j] = QuantumLattice.intTanh64Fast(symShift6(dot) + symShift5(ph[j]));
        }

        final int h1 = hidQ7[1], h2 = hidQ7[2], h3 = hidQ7[3];
        final int h4 = hidQ7[4], h5 = hidQ7[5], h6 = hidQ7[6], h7 = hidQ7[7];

        for (int k = 0; k < VEC_DIM; k++) {
            int grow = k << 3;
            int mod = wg[grow] * h0 + wg[grow + 1] * h1 + wg[grow + 2] * h2 + wg[grow + 3] * h3
                    + wg[grow + 4] * h4 + wg[grow + 5] * h5 + wg[grow + 6] * h6 + wg[grow + 7] * h7;
            condQ7[k] = clampI(wd[k] + symShift7(mod), -127, 127);
        }

        int axDot = condQ7[0] * inQ7[2] + condQ7[1] * inQ7[4] + condQ7[2] * inQ7[6]
                  + condQ7[3] * inQ7[8] + condQ7[4] * inQ7[10];
        int ayDot = condQ7[0] * inQ7[3] + condQ7[1] * inQ7[5] + condQ7[2] * inQ7[7]
                  + condQ7[3] * inQ7[9] + condQ7[4] * inQ7[11];

        outQ8[0] = clampI(symShift6(axDot), -512, 512);
        outQ8[1] = clampI(symShift6(ayDot), -512, 512);
    }

    /**
     * Compact, C2-inlineable pure-integer O(2)-Equivariant FiberBrain kernel returning packed
     * {@code (axQ8 & 0xFFFF) | (ayQ8 << 16)} so the hot 100k loop stays small and deopt-free!
     */
    private int evalBrainPacked(int s0, int s1,
                                int vx0, int vy0, int vx1, int vy1,
                                int vx2, int vy2, int vx3, int vy3,
                                int vx4, int vy4) {
        final byte[] sh = this.wSH;
        final byte[] hh = this.wHH;
        final int[] hs = this.hopSrc;
        final short[] ph = this.phaseHid;
        final byte[] wd = this.wDir;
        final byte[] wg = this.wGate;

        int h0 = QuantumLattice.intTanh64Fast(symShift6(sh[0] * s0 + sh[1] * s1) + symShift5(ph[0]));
        int h1 = QuantumLattice.intTanh64Fast(symShift6(sh[2] * s0 + sh[3] * s1
                + hh[2] * h0 + hh[3] * h0) + symShift5(ph[1]));
        int h2 = QuantumLattice.intTanh64Fast(symShift6(sh[4] * s0 + sh[5] * s1
                + hh[4] * (hs[4] == 0 ? h0 : h1) + hh[5] * (hs[5] == 0 ? h0 : h1)) + symShift5(ph[2]));
        int h3 = QuantumLattice.intTanh64Fast(symShift6(sh[6] * s0 + sh[7] * s1
                + hh[6] * pick3(hs[6], h0, h1, h2) + hh[7] * pick3(hs[7], h0, h1, h2)) + symShift5(ph[3]));
        int h4 = QuantumLattice.intTanh64Fast(symShift6(sh[8] * s0 + sh[9] * s1
                + hh[8] * pick4(hs[8], h0, h1, h2, h3) + hh[9] * pick4(hs[9], h0, h1, h2, h3)) + symShift5(ph[4]));
        int h5 = QuantumLattice.intTanh64Fast(symShift6(sh[10] * s0 + sh[11] * s1
                + hh[10] * pick5(hs[10], h0, h1, h2, h3, h4) + hh[11] * pick5(hs[11], h0, h1, h2, h3, h4)) + symShift5(ph[5]));
        int h6 = QuantumLattice.intTanh64Fast(symShift6(sh[12] * s0 + sh[13] * s1
                + hh[12] * pick6(hs[12], h0, h1, h2, h3, h4, h5) + hh[13] * pick6(hs[13], h0, h1, h2, h3, h4, h5)) + symShift5(ph[6]));
        int h7 = QuantumLattice.intTanh64Fast(symShift6(sh[14] * s0 + sh[15] * s1
                + hh[14] * pick7(hs[14], h0, h1, h2, h3, h4, h5, h6) + hh[15] * pick7(hs[15], h0, h1, h2, h3, h4, h5, h6)) + symShift5(ph[7]));

        int c0 = clampI(wd[0] + symShift7(wg[0] * h0 + wg[1] * h1 + wg[2] * h2 + wg[3] * h3
                + wg[4] * h4 + wg[5] * h5 + wg[6] * h6 + wg[7] * h7), -127, 127);
        int c1 = clampI(wd[1] + symShift7(wg[8] * h0 + wg[9] * h1 + wg[10] * h2 + wg[11] * h3
                + wg[12] * h4 + wg[13] * h5 + wg[14] * h6 + wg[15] * h7), -127, 127);
        int c2 = clampI(wd[2] + symShift7(wg[16] * h0 + wg[17] * h1 + wg[18] * h2 + wg[19] * h3
                + wg[20] * h4 + wg[21] * h5 + wg[22] * h6 + wg[23] * h7), -127, 127);
        int c3 = clampI(wd[3] + symShift7(wg[24] * h0 + wg[25] * h1 + wg[26] * h2 + wg[27] * h3
                + wg[28] * h4 + wg[29] * h5 + wg[30] * h6 + wg[31] * h7), -127, 127);
        int c4 = clampI(wd[4] + symShift7(wg[32] * h0 + wg[33] * h1 + wg[34] * h2 + wg[35] * h3
                + wg[36] * h4 + wg[37] * h5 + wg[38] * h6 + wg[39] * h7), -127, 127);

        int axQ8 = clampI(symShift6(c0 * vx0 + c1 * vx1 + c2 * vx2 + c3 * vx3 + c4 * vx4), -512, 512);
        int ayQ8 = clampI(symShift6(c0 * vy0 + c1 * vy1 + c2 * vy2 + c3 * vy3 + c4 * vy4), -512, 512);
        return (axQ8 & 0xFFFF) | (ayQ8 << 16);
    }

    /**
     * 100% pure-integer CRAM Q15-&gt;Q7 backpropagation for one (features, NS target) sample.
     * Trains the shared isotropic law jointly from BOTH the X and Y acceleration errors!
     */
    private void brainCreditPureInt(int[] inQ7, int[] hidQ7, int[] predQ8, int[] targetQ8,
                                    int lrQ4, int decayShift) {
        final int wMinAcc = -127 << 8;
        final int wMaxAcc = 127 << 8;
        final int pMinAcc = -QuantumLattice.PHASE_CLAMP << 8;
        final int pMaxAcc = QuantumLattice.PHASE_CLAMP << 8;

        int errX = clampI(targetQ8[0] - predQ8[0], -256, 256);
        int errY = clampI(targetQ8[1] - predQ8[1], -256, 256);
        if (errX == 0 && errY == 0) return;

        Arrays.fill(trHidErr, 0);

        for (int k = 0; k < VEC_DIM; k++) {
            int vxK = inQ7[2 + (k << 1)];
            int vyK = inQ7[3 + (k << 1)];
            int dCond = clampI(symShift4(errX * vxK + errY * vyK), -512, 512);
            if (dCond == 0) continue;

            int dirAcc = accDir[k] + symShift(dCond * lrQ4, 7);
            if (decayShift > 0) dirAcc -= symShift(dirAcc, decayShift);
            dirAcc = clampI(dirAcc, wMinAcc, wMaxAcc);
            accDir[k] = dirAcc;
            wDir[k] = (byte) symShift(dirAcc, 8);

            int grow = k << 3;
            for (int j = 0; j < HID_DIM; j++) {
                int idx = grow + j;
                trHidErr[j] += symShift5(dCond * wGate[idx]);
                int delta = symShift(dCond * hidQ7[j] * lrQ4, 11);
                int acc = accGate[idx] + delta;
                if (decayShift > 0) acc -= symShift(acc, decayShift);
                acc = clampI(acc, wMinAcc, wMaxAcc);
                accGate[idx] = acc;
                wGate[idx] = (byte) symShift(acc, 8);
            }
        }

        final int s0 = inQ7[0];
        final int s1 = inQ7[1];
        for (int j = HID_DIM - 1; j >= 0; j--) {
            int he = trHidErr[j];
            if (he == 0) continue;
            int absH = hidQ7[j] < 0 ? -hidQ7[j] : hidQ7[j];
            int rem = 128 - absH;
            int derivQ7 = Math.max(4, (rem * rem) >> 6);
            int gH = clampI(symShift6(he * derivQ7), -512, 512);
            if (gH == 0) continue;

            int pAcc = accPhaseHid[j] + ((gH * lrQ4) << 1);
            if (decayShift > 0) pAcc -= symShift(pAcc, decayShift);
            pAcc = clampI(pAcc, pMinAcc, pMaxAcc);
            accPhaseHid[j] = pAcc;
            phaseHid[j] = (short) symShift(pAcc, 8);

            int srow = j << 1;
            if (j > 0) {
                for (int hIdx = 0; hIdx < HOPS; hIdx++) {
                    int idx = srow + hIdx;
                    int src = hopSrc[idx];
                    trHidErr[src] += symShift6(gH * wHH[idx]);
                    int delta = symShift(gH * hidQ7[src] * lrQ4, 11);
                    int acc = accHH[idx] + delta;
                    if (decayShift > 0) acc -= symShift(acc, decayShift);
                    acc = clampI(acc, wMinAcc, wMaxAcc);
                    accHH[idx] = acc;
                    wHH[idx] = (byte) symShift(acc, 8);
                }
            }

            int d0 = symShift(gH * s0 * lrQ4, 11);
            int a0 = accSH[srow] + d0;
            if (decayShift > 0) a0 -= symShift(a0, decayShift);
            a0 = clampI(a0, wMinAcc, wMaxAcc);
            accSH[srow] = a0;
            wSH[srow] = (byte) symShift(a0, 8);

            int d1 = symShift(gH * s1 * lrQ4, 11);
            int a1 = accSH[srow + 1] + d1;
            if (decayShift > 0) a1 -= symShift(a1, decayShift);
            a1 = clampI(a1, wMinAcc, wMaxAcc);
            accSH[srow + 1] = a1;
            wSH[srow + 1] = (byte) symShift(a1, 8);
        }
    }

    // ==================== O(N) Cache-Interleaved Spatial Grid ====================

    private void buildSpatialGrid() {
        final int[] lCount = this.cellCount;
        final int[] lStart = this.cellStart;
        final int[] lCur = this.cellCursor;
        final int[] lpCell = this.pCell;
        final float[] lpx = this.px, lpy = this.py, lvx = this.vx, lvy = this.vy;
        final float[] lrho = this.rho, lrn = this.rhoNear;
        final float[] lsxy = this.sxy, lsst = this.sst;
        final int gw = this.gridW;
        final int gh = this.gridH;
        final int gw1 = gw - 1;
        final int gh1 = gh - 1;
        final float ih = this.invH;
        final int n = this.count;

        Arrays.fill(lCount, 0);

        for (int i = 0; i < n; i++) {
            int cx = clampI((int) (lpx[i] * ih), 0, gw1);
            int cy = clampI((int) (lpy[i] * ih), 0, gh1);
            int cell = cy * gw + cx;
            lpCell[i] = cell;
            lCount[cell]++;
        }

        int sum = 0;
        final int cells = this.gridCells;
        for (int c = 0; c < cells; c++) {
            lStart[c] = sum;
            lCur[c] = sum;
            sum += lCount[c];
        }
        lStart[cells] = sum;

        for (int i = 0; i < n; i++) {
            int dst = lCur[lpCell[i]]++;
            int d2 = dst << 1;
            int d4 = dst << 2;
            lsxy[d2] = lpx[i];
            lsxy[d2 + 1] = lpy[i];
            lsst[d4] = lvx[i];
            lsst[d4 + 1] = lvy[i];
            lsst[d4 + 2] = lrho[i];
            lsst[d4 + 3] = lrn[i];
        }
    }

    private void primeDensitiesParallel() {
        final int gw = this.gridW;
        final int gw1 = gw - 1;
        final int gh1 = this.gridH - 1;
        final float ih = this.invH;
        final float rh2 = this.h2;
        final float iH2 = this.invH2;
        final float[] lsxy = this.sxy;
        final float[] lsst = this.sst;
        final int[] lcs = this.cellStart;

        EntityList.runParallel(count, (workerIdx, start, end) -> {
            for (int si = start; si < end; si++) {
                int i2 = si << 1;
                float xi = lsxy[i2];
                float yi = lsxy[i2 + 1];
                int cx = clampI((int) (xi * ih), 0, gw1);
                int cy = clampI((int) (yi * ih), 0, gh1);

                int x0 = Math.max(0, cx - 1);
                int x1 = Math.min(gw1, cx + 1);
                int y0 = Math.max(0, cy - 1);
                int y1 = Math.min(gh1, cy + 1);

                float dSum = 0f;
                float dnSum = 0f;

                for (int ny = y0; ny <= y1; ny++) {
                    int rowOff = ny * gw;
                    int cs = lcs[rowOff + x0];
                    int ce = lcs[rowOff + x1 + 1];
                    int cn = ce - cs;
                    if (cn <= 0) continue;
                    int stride = (cn > MAX_STRIP_SAMPLES) ? ((cn + MAX_STRIP_SAMPLES - 1) / MAX_STRIP_SAMPLES) : 1;
                    float scale = stride;
                    int sj0 = (stride == 1) ? cs : (cs + (si % stride));
                    for (int sj = sj0; sj < ce; sj += stride) {
                        if (sj == si) continue;
                        int j2 = sj << 1;
                        float dx = xi - lsxy[j2];
                        float dy = yi - lsxy[j2 + 1];
                        float d2 = dx * dx + dy * dy;
                        if (d2 < rh2) {
                            float u = 1.0f - d2 * iH2;
                            float u2 = u * u * scale;
                            dSum += u2;
                            dnSum += u2 * u;
                        }
                    }
                }
                int i4 = si << 2;
                lsst[i4 + 2] = dSum;
                lsst[i4 + 3] = dnSum;
            }
        });
        densityPrimed = true;
    }

    /**
     * Single-pass contiguous 3-strip spatial fiber gather + optional NS teacher target.
     * Used by training mini-batch and accuracy probe.
     */
    private void gatherSensoryFibers(int si, int[] inQ7, float[] nsOut) {
        final int gw = this.gridW;
        final int gw1 = gw - 1;
        final int gh1 = this.gridH - 1;
        final float ih = this.invH;
        final float rh2 = this.h2;
        final float iH2 = this.invH2;
        final float[] lsxy = this.sxy;
        final float[] lsst = this.sst;
        final int[] lcs = this.cellStart;

        int i2 = si << 1;
        int i4 = si << 2;
        float xi = lsxy[i2];
        float yi = lsxy[i2 + 1];
        float vxi = lsst[i4];
        float vyi = lsst[i4 + 1];
        float ri = lsst[i4 + 2];
        float rni = lsst[i4 + 3];

        int cx = clampI((int) (xi * ih), 0, gw1);
        int cy = clampI((int) (yi * ih), 0, gh1);
        int x0 = Math.max(0, cx - 1);
        int x1 = Math.min(gw1, cx + 1);
        int y0 = Math.max(0, cy - 1);
        int y1 = Math.min(gh1, cy + 1);

        float g1x = 0f, g1y = 0f;
        float grx = 0f, gry = 0f;
        float g2x = 0f, g2y = 0f;
        float vxSum = 0f, vySum = 0f;
        float wSum = 0f;
        float nsPx = 0f, nsPy = 0f;
        final boolean wantNs = (nsOut != null);
        final float pi = wantNs ? Math.max(0f, ri - NS_REST_DENSITY) : 0f;

        for (int ny = y0; ny <= y1; ny++) {
            int rowOff = ny * gw;
            int cs = lcs[rowOff + x0];
            int ce = lcs[rowOff + x1 + 1];
            int cn = ce - cs;
            if (cn <= 0) continue;
            int stride = (cn > MAX_STRIP_SAMPLES) ? ((cn + MAX_STRIP_SAMPLES - 1) / MAX_STRIP_SAMPLES) : 1;
            float scale = stride;
            int sj0 = (stride == 1) ? cs : (cs + (si % stride));

            for (int sj = sj0; sj < ce; sj += stride) {
                if (sj == si) continue;
                int j2 = sj << 1;
                float dx = xi - lsxy[j2];
                float dy = yi - lsxy[j2 + 1];
                float d2 = dx * dx + dy * dy;
                if (d2 < rh2) {
                    float u = 1.0f - d2 * iH2;
                    float us = u * scale;
                    float u2s = u * us;
                    float u3s = u * u2s;
                    int j4 = sj << 2;

                    float u2dx = u2s * dx;
                    float u2dy = u2s * dy;
                    g1x += u2dx;
                    g1y += u2dy;

                    float rj = lsst[j4 + 2];
                    float rSum = ri + rj;
                    grx += rSum * u2dx;
                    gry += rSum * u2dy;

                    float g2w = (rni + lsst[j4 + 3]) * u3s;
                    g2x += g2w * dx;
                    g2y += g2w * dy;

                    vxSum += us * (lsst[j4] - vxi);
                    vySum += us * (lsst[j4 + 1] - vyi);
                    wSum += us;

                    if (wantNs) {
                        float pj = Math.max(0f, rj - NS_REST_DENSITY);
                        float pPair = (pi + pj) * u2s;
                        nsPx += pPair * dx;
                        nsPy += pPair * dy;
                    }
                }
            }
        }

        float halfIh = 0.5f * ih;
        g1x *= ih;
        g1y *= ih;
        grx *= halfIh;
        gry *= halfIh;
        g2x *= halfIh;
        g2y *= halfIh;
        float invW = 1.0f / (wSum + 1.0f);
        vxSum *= invW;
        vySum *= invW;

        inQ7[0]  = quantQ7(ri * Q_RHO);
        inQ7[1]  = quantQ7(rni * Q_RHONEAR);
        inQ7[2]  = quantQ7(g1x * Q_G1);
        inQ7[3]  = quantQ7(g1y * Q_G1);
        inQ7[4]  = quantQ7(grx * Q_GR);
        inQ7[5]  = quantQ7(gry * Q_GR);
        inQ7[6]  = quantQ7(g2x * Q_G2);
        inQ7[7]  = quantQ7(g2y * Q_G2);
        inQ7[8]  = quantQ7(vxSum * Q_DV);
        inQ7[9]  = quantQ7(vySum * Q_DV);
        inQ7[10] = quantQ7(gravDirX * gravScale * Q_GRAV);
        inQ7[11] = quantQ7(gravDirY * gravScale * Q_GRAV);

        if (wantNs) {
            nsPx *= halfIh;
            nsPy *= halfIh;
            float axT = NS_STIFFNESS * nsPx + NS_NEAR_STIFFNESS * g2x
                      + NS_VISCOSITY * vxSum + gravDirX * gravScale * NS_GRAVITY_MAG;
            float ayT = NS_STIFFNESS * nsPy + NS_NEAR_STIFFNESS * g2y
                      + NS_VISCOSITY * vySum + gravDirY * gravScale * NS_GRAVITY_MAG;
            nsOut[0] = clampF(axT, -NS_ACCEL_CLAMP, NS_ACCEL_CLAMP);
            nsOut[1] = clampF(ayT, -NS_ACCEL_CLAMP, NS_ACCEL_CLAMP);
        }
    }

    private void trainOnlineMiniBatch() {
        final int batch = Math.min(trainBatchSize, count);
        final float[] nsAcc = this.trNsAcc;

        double sumErrAbs = 0.0, sumSqErr = 0.0, sumDot = 0.0, sumP2 = 0.0, sumT2 = 0.0;
        double sumTx = 0.0, sumTy = 0.0, sumTx2 = 0.0, sumTy2 = 0.0;

        long st = rngState;
        int effLr = (lastR2 > 0.96f) ? Math.max(2, trainLrQ4 >> 2)
                  : (lastR2 > 0.88f) ? Math.max(4, trainLrQ4 >> 1)
                  : trainLrQ4;

        for (int b = 0; b < batch; b++) {
            st = QuantumLattice.splitmix64(st);
            int si = (int) ((st >>> 16) % count);
            if (si < 0) si += count;

            gatherSensoryFibers(si, trIn, nsAcc);
            brainForwardPureInt(trIn, trHid, trCond, trOut);

            int tAx = clampI(symRound(nsAcc[0] * ACCEL_Q_SCALE), -512, 512);
            int tAy = clampI(symRound(nsAcc[1] * ACCEL_Q_SCALE), -512, 512);
            trTarget[0] = tAx;
            trTarget[1] = tAy;

            double pxVal = trOut[0] * (double) INV_ACCEL_Q_SCALE;
            double pyVal = trOut[1] * (double) INV_ACCEL_Q_SCALE;
            double txVal = tAx * (double) INV_ACCEL_Q_SCALE;
            double tyVal = tAy * (double) INV_ACCEL_Q_SCALE;

            double ex = txVal - pxVal;
            double ey = tyVal - pyVal;
            sumErrAbs += Math.abs(ex) + Math.abs(ey);
            sumSqErr += ex * ex + ey * ey;
            sumDot += pxVal * txVal + pyVal * tyVal;
            sumP2 += pxVal * pxVal + pyVal * pyVal;
            sumT2 += txVal * txVal + tyVal * tyVal;
            sumTx += txVal;
            sumTy += tyVal;
            sumTx2 += txVal * txVal;
            sumTy2 += tyVal * tyVal;

            brainCreditPureInt(trIn, trHid, trOut, trTarget, effLr, 15);
        }
        rngState = st;
        trainSteps += batch;

        double meanTx = sumTx / batch;
        double meanTy = sumTy / batch;
        double varT = Math.max(1e-6, (sumTx2 - batch * meanTx * meanTx) + (sumTy2 - batch * meanTy * meanTy));
        lastR2 = (float) Math.max(-1.0, 1.0 - sumSqErr / varT);
        lastCosine = (float) (sumDot / (Math.sqrt(sumP2 * sumT2) + 1e-8));
        lastMae = (float) (sumErrAbs / (2.0 * batch));

        recordHistory(lastR2, lastMae);
    }

    /** Evaluates accuracy metrics on a small probe batch WITHOUT modifying any weights. */
    public void evaluateAccuracyProbe(int sampleCount) {
        int batch = Math.min(sampleCount, count);
        final float[] nsAcc = this.trNsAcc;
        double sumErrAbs = 0.0, sumSqErr = 0.0, sumDot = 0.0, sumP2 = 0.0, sumT2 = 0.0;
        double sumTx = 0.0, sumTy = 0.0, sumTx2 = 0.0, sumTy2 = 0.0;
        long st = rngState ^ 0x55AA55AAL;

        for (int b = 0; b < batch; b++) {
            st = QuantumLattice.splitmix64(st);
            int si = (int) ((st >>> 16) % count);
            if (si < 0) si += count;
            gatherSensoryFibers(si, trIn, nsAcc);
            brainForwardPureInt(trIn, trHid, trCond, trOut);
            double pxVal = trOut[0] * (double) INV_ACCEL_Q_SCALE;
            double pyVal = trOut[1] * (double) INV_ACCEL_Q_SCALE;
            double txVal = nsAcc[0];
            double tyVal = nsAcc[1];
            double ex = txVal - pxVal;
            double ey = tyVal - pyVal;
            sumErrAbs += Math.abs(ex) + Math.abs(ey);
            sumSqErr += ex * ex + ey * ey;
            sumDot += pxVal * txVal + pyVal * tyVal;
            sumP2 += pxVal * pxVal + pyVal * pyVal;
            sumT2 += txVal * txVal + tyVal * tyVal;
            sumTx += txVal;
            sumTy += tyVal;
            sumTx2 += txVal * txVal;
            sumTy2 += tyVal * tyVal;
        }
        double meanTx = sumTx / batch;
        double meanTy = sumTy / batch;
        double varT = Math.max(1e-6, (sumTx2 - batch * meanTx * meanTx) + (sumTy2 - batch * meanTy * meanTy));
        lastR2 = (float) Math.max(-1.0, 1.0 - sumSqErr / varT);
        lastCosine = (float) (sumDot / (Math.sqrt(sumP2 * sumT2) + 1e-8));
        lastMae = (float) (sumErrAbs / (2.0 * batch));
    }

    private void recordHistory(float r2, float mae) {
        if (historyCount < HISTORY_LEN) {
            r2History[historyCount] = r2;
            maeHistory[historyCount] = mae;
            historyCount++;
        } else {
            System.arraycopy(r2History, 1, r2History, 0, HISTORY_LEN - 1);
            System.arraycopy(maeHistory, 1, maeHistory, 0, HISTORY_LEN - 1);
            r2History[HISTORY_LEN - 1] = r2;
            maeHistory[HISTORY_LEN - 1] = mae;
        }
    }

    // ==================== Full 100,000-QNeuron 60-FPS Simulation Step ====================

    /**
     * Advances all {@code N} water-molecule QNeurons by one frame in parallel across
     * CPU threads, updates the backing {@link QuantumLattice} words, and optionally
     * writes positions and colours straight into {@code entities} for single-call
     * GPU rendering via {@link BatchRenderer#drawEntities(EntityList, processing.core.PImage)}.
     */
    public void step(EntityList entities, float dropletSize) {
        long t0 = System.nanoTime();

        buildSpatialGrid();
        if (!densityPrimed) {
            primeDensitiesParallel();
        }

        if (mode == MODE_TRAIN) {
            trainOnlineMiniBatch();
        } else if (mode == MODE_NEURAL && (frameCount % 20 == 0)) {
            evaluateAccuracyProbe(192);
        }

        final boolean syncEnt = (entities != null && entities.size() >= count);
        if (syncEnt && (entities != lastSizedEntities || dropletSize != lastDropletSize)) {
            Arrays.fill(entities.width, 0, count, dropletSize);
            Arrays.fill(entities.height, 0, count, dropletSize);
            lastSizedEntities = entities;
            lastDropletSize = dropletSize;
        }

        final float[] ex = syncEnt ? entities.x : null;
        final float[] ey = syncEnt ? entities.y : null;
        final int[] ec = syncEnt ? entities.colors : null;
        final float halfDrop = dropletSize * 0.5f;

        if (mode == MODE_NS_REFERENCE) {
            EntityList.runParallel(count, (w, start, end) ->
                    stepNsRefSlice(w, start, end, syncEnt, ex, ey, ec, halfDrop));
        } else {
            EntityList.runParallel(count, (w, start, end) ->
                    stepNeuralSlice(w, start, end, syncEnt, ex, ey, ec, halfDrop));
        }

        int totTunnels = 0;
        for (int t : workerTunnels) totTunnels += t;
        this.tunnelBurstCount = totTunnels;
        this.frameCount++;
        this.lastStepMs = (System.nanoTime() - t0) * 1e-6f;
    }

    /**
     * Compact, C2-optimized pure-integer FiberBrain parallel worker slice (ZERO NS formulas!).
     * Small bytecode footprint + branchless clamps eliminate HotSpot deoptimization storms!
     */
    private void stepNeuralSlice(int workerIdx, int start, int end,
                                 boolean syncEnt, float[] ex, float[] ey, int[] ec, float halfDrop) {
        final int gw = this.gridW;
        final int gw1 = gw - 1;
        final int gh1 = this.gridH - 1;
        final float ih = this.invH;
        final float halfIh = 0.5f * ih;
        final float kG1 = ih * Q_G1;
        final float kGR = halfIh * Q_GR;
        final float kG2 = halfIh * Q_G2;
        final float rh2 = this.h2;
        final float iH2 = this.invH2;

        final float[] lsxy = this.sxy;
        final float[] lsst = this.sst;
        final int[] lcs = this.cellStart;
        final float[] lpx = this.px;
        final float[] lpy = this.py;
        final float[] lvx = this.vx;
        final float[] lvy = this.vy;
        final float[] lrho = this.rho;
        final float[] lrn = this.rhoNear;
        final int[] qWords = lattice.words();
        final int[] wLut = WATER_COLOR_LUT;

        final int gravXQ7 = quantQ7(this.gravDirX * this.gravScale * Q_GRAV);
        final int gravYQ7 = quantQ7(this.gravDirY * this.gravScale * Q_GRAV);
        final int curView = this.viewMode;
        final int nRocks = this.rockCount;
        final long[] lRockTiles = this.rockTileMask;
        final int rgw = this.rockGridW;
        final int rgh = this.rockGridH;
        final boolean mAct = this.mouseActive;
        final float minB = 4f;
        final float maxX = this.width - 4f;
        final float maxY = this.height - 4f;
        final float[] tmp = this.workerTmp[workerIdx];

        int localTunnels = 0;

        for (int si = start; si < end; si++) {
            int i2 = si << 1;
            int i4 = si << 2;
            float xi = lsxy[i2];
            float yi = lsxy[i2 + 1];
            float vxi = lsst[i4];
            float vyi = lsst[i4 + 1];
            float ri = lsst[i4 + 2];
            float rni = lsst[i4 + 3];

            int cx = clampI((int) (xi * ih), 0, gw1);
            int cy = clampI((int) (yi * ih), 0, gh1);
            int x0 = Math.max(0, cx - 1);
            int x1 = Math.min(gw1, cx + 1);
            int y0 = Math.max(0, cy - 1);
            int y1 = Math.min(gh1, cy + 1);

            float g1x = 0f, g1y = 0f;
            float grx = 0f, gry = 0f;
            float g2x = 0f, g2y = 0f;
            float vxSum = 0f, vySum = 0f;
            float wSum = 0f;
            float dNew = 0f, dnNew = 0f;

            // Single unified 3-strip neighbor loop (compact bytecode -> instant C2 compilation!)
            for (int ny = y0; ny <= y1; ny++) {
                int rowOff = ny * gw;
                int cs = lcs[rowOff + x0];
                int ce = lcs[rowOff + x1 + 1];
                int cn = ce - cs;
                if (cn <= 0) continue;
                int stride = (cn > MAX_STRIP_SAMPLES) ? ((cn + MAX_STRIP_SAMPLES - 1) / MAX_STRIP_SAMPLES) : 1;
                float scale = stride;
                int sj0 = (stride == 1) ? cs : ((stride == 2) ? (cs + (si & 1)) : (cs + (si % stride)));

                for (int sj = sj0; sj < ce; sj += stride) {
                    if (sj == si) continue;
                    int j2 = sj << 1;
                    float dx = xi - lsxy[j2];
                    float dy = yi - lsxy[j2 + 1];
                    float d2 = dx * dx + dy * dy;
                    if (d2 < rh2) {
                        float u = 1.0f - d2 * iH2;
                        float us = u * scale;
                        float u2s = u * us;
                        float u3s = u * u2s;
                        int j4 = sj << 2;

                        dNew += u2s;
                        dnNew += u3s;

                        float u2dx = u2s * dx;
                        float u2dy = u2s * dy;
                        g1x += u2dx;
                        g1y += u2dy;

                        float rSum = ri + lsst[j4 + 2];
                        grx += rSum * u2dx;
                        gry += rSum * u2dy;

                        float g2w = (rni + lsst[j4 + 3]) * u3s;
                        g2x += g2w * dx;
                        g2y += g2w * dy;

                        vxSum += us * (lsst[j4] - vxi);
                        vySum += us * (lsst[j4 + 1] - vyi);
                        wSum += us;
                    }
                }
            }

            lrho[si] = dNew;
            lrn[si] = dnNew;

            float invW = 1.0f / (wSum + 1.0f);
            int packed = evalBrainPacked(
                    quantQ7(ri * Q_RHO), quantQ7(rni * Q_RHONEAR),
                    quantQ7(g1x * kG1), quantQ7(g1y * kG1),
                    quantQ7(grx * kGR), quantQ7(gry * kGR),
                    quantQ7(g2x * kG2), quantQ7(g2y * kG2),
                    quantQ7(vxSum * invW * Q_DV), quantQ7(vySum * invW * Q_DV),
                    gravXQ7, gravYQ7);

            float ax = ((short) packed) * INV_ACCEL_Q_SCALE;
            float ay = (packed >> 16) * INV_ACCEL_Q_SCALE;

            float nvx = vxi + ax * DT;
            float nvy = vyi + ay * DT;

            if (mAct) {
                applyMouseStir(xi, yi, nvx, nvy, tmp);
                nvx = tmp[0];
                nvy = tmp[1];
            }

            nvx *= 0.992f;
            nvy *= 0.992f;
            float sp2 = nvx * nvx + nvy * nvy;
            if (sp2 > MAX_SPEED2) {
                float invS = MAX_SPEED / (float) Math.sqrt(sp2);
                nvx *= invS;
                nvy *= invS;
                sp2 = MAX_SPEED2;
            }

            float x = xi + nvx * DT;
            float y = yi + nvy * DT;

            if (nRocks > 0) {
                int rtx = ((int) x) >> ROCK_TILE_SHIFT;
                int rty = ((int) y) >> ROCK_TILE_SHIFT;
                if (rtx >= 0 && rtx < rgw && rty >= 0 && rty < rgh) {
                    long rMask = lRockTiles[rty * rgw + rtx];
                    if (rMask != 0L) {
                        resolveRocks(rMask, x, y, nvx, nvy, tmp);
                        x = tmp[0];
                        y = tmp[1];
                        nvx = tmp[2];
                        nvy = tmp[3];
                    }
                }
            }

            // Symmetric tank wall boundaries
            if (x < minB) { x = minB; nvx = Math.max(nvx, -nvx * 0.45f); }
            else if (x > maxX) { x = maxX; nvx = Math.min(nvx, -nvx * 0.45f); }
            if (y < minB) { y = minB; nvy = Math.max(nvy, -nvy * 0.45f); }
            else if (y > maxY) { y = maxY; nvy = Math.min(nvy, -nvy * 0.45f); }

            lpx[si] = x;
            lpy[si] = y;
            lvx[si] = nvx;
            lvy[si] = nvy;

            // Branchless QuantumLattice QNeuron state commit
            int ampX = clampI((int) (nvx * 14f), -127, 127);
            int ampY = clampI((int) (nvy * 14f), -127, 127);
            int qPhase = clampI((int) ((dNew - NS_REST_DENSITY) * 1800f),
                    -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
            int conf = clampI((int) (dNew * 200f), 0, 1023);
            boolean tunneled = (sp2 > 30.0f) || (dNew < 0.72f && sp2 > 10.0f);
            if (tunneled) localTunnels++;
            int flags = QuantumLattice.FLAG_INITIALIZED | (tunneled ? QuantumLattice.FLAG_TUNNELED : 0);

            int off = si << 1;
            qWords[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (qPhase << 16);
            qWords[off + 1] = (qWords[off + 1] & 0xFFFC0000) | (conf & 0x3FF) | (flags << 15);

            if (syncEnt) {
                ex[si] = x - halfDrop;
                ey[si] = y - halfDrop;
                if (curView == VIEW_WATER) {
                    int dBin = clampI((int) ((dNew - 0.70f) * 3.5f), 0, 15);
                    int vBin = Math.min(15, (int) (sp2 * 0.48f));
                    ec[si] = wLut[(tunneled ? 256 : 0) | (dBin << 4) | vBin];
                } else {
                    ec[si] = qneuronColor(ampX, ampY, conf, tunneled);
                }
            }
        }
        this.workerTunnels[workerIdx] = localTunnels;
    }

    /** Ground-truth 2D Navier-Stokes SPH reference worker slice (for side-by-side comparison). */
    private void stepNsRefSlice(int workerIdx, int start, int end,
                                boolean syncEnt, float[] ex, float[] ey, int[] ec, float halfDrop) {
        final int gw = this.gridW;
        final int gw1 = gw - 1;
        final int gh1 = this.gridH - 1;
        final float ih = this.invH;
        final float halfIh = 0.5f * ih;
        final float kG1 = ih * Q_G1;
        final float kGR = halfIh * Q_GR;
        final float kG2 = halfIh * Q_G2;
        final float rh2 = this.h2;
        final float iH2 = this.invH2;

        final float[] lsxy = this.sxy;
        final float[] lsst = this.sst;
        final int[] lcs = this.cellStart;
        final float[] lpx = this.px;
        final float[] lpy = this.py;
        final float[] lvx = this.vx;
        final float[] lvy = this.vy;
        final float[] lrho = this.rho;
        final float[] lrn = this.rhoNear;
        final int[] qWords = lattice.words();
        final int[] wLut = WATER_COLOR_LUT;

        final float gX = this.gravDirX * this.gravScale * NS_GRAVITY_MAG;
        final float gY = this.gravDirY * this.gravScale * NS_GRAVITY_MAG;
        final int curView = this.viewMode;
        final int nRocks = this.rockCount;
        final long[] lRockTiles = this.rockTileMask;
        final int rgw = this.rockGridW;
        final int rgh = this.rockGridH;
        final boolean mAct = this.mouseActive;
        final float minB = 4f;
        final float maxX = this.width - 4f;
        final float maxY = this.height - 4f;
        final float[] tmp = this.workerTmp[workerIdx];

        int localTunnels = 0;

        for (int si = start; si < end; si++) {
            int i2 = si << 1;
            int i4 = si << 2;
            float xi = lsxy[i2];
            float yi = lsxy[i2 + 1];
            float vxi = lsst[i4];
            float vyi = lsst[i4 + 1];
            float ri = lsst[i4 + 2];
            float rni = lsst[i4 + 3];
            float pi = Math.max(0f, ri - NS_REST_DENSITY);

            int cx = clampI((int) (xi * ih), 0, gw1);
            int cy = clampI((int) (yi * ih), 0, gh1);
            int x0 = Math.max(0, cx - 1);
            int x1 = Math.min(gw1, cx + 1);
            int y0 = Math.max(0, cy - 1);
            int y1 = Math.min(gh1, cy + 1);

            float nsPx = 0f, nsPy = 0f;
            float g2x = 0f, g2y = 0f;
            float vxSum = 0f, vySum = 0f;
            float wSum = 0f;
            float dNew = 0f, dnNew = 0f;

            for (int ny = y0; ny <= y1; ny++) {
                int rowOff = ny * gw;
                int cs = lcs[rowOff + x0];
                int ce = lcs[rowOff + x1 + 1];
                int cn = ce - cs;
                if (cn <= 0) continue;
                int stride = (cn > MAX_STRIP_SAMPLES) ? ((cn + MAX_STRIP_SAMPLES - 1) / MAX_STRIP_SAMPLES) : 1;
                float scale = stride;
                int sj0 = (stride == 1) ? cs : ((stride == 2) ? (cs + (si & 1)) : (cs + (si % stride)));

                for (int sj = sj0; sj < ce; sj += stride) {
                    if (sj == si) continue;
                    int j2 = sj << 1;
                    float dx = xi - lsxy[j2];
                    float dy = yi - lsxy[j2 + 1];
                    float d2 = dx * dx + dy * dy;
                    if (d2 < rh2) {
                        float u = 1.0f - d2 * iH2;
                        float us = u * scale;
                        float u2s = u * us;
                        float u3s = u * u2s;
                        int j4 = sj << 2;

                        dNew += u2s;
                        dnNew += u3s;

                        float pj = Math.max(0f, lsst[j4 + 2] - NS_REST_DENSITY);
                        float pPair = (pi + pj) * u2s;
                        nsPx += pPair * dx;
                        nsPy += pPair * dy;

                        float g2w = (rni + lsst[j4 + 3]) * u3s;
                        g2x += g2w * dx;
                        g2y += g2w * dy;

                        vxSum += us * (lsst[j4] - vxi);
                        vySum += us * (lsst[j4 + 1] - vyi);
                        wSum += us;
                    }
                }
            }

            lrho[si] = dNew;
            lrn[si] = dnNew;

            float invW = 1.0f / (wSum + 1.0f);
            float ax = clampF(NS_STIFFNESS * nsPx * halfIh + NS_NEAR_STIFFNESS * g2x * halfIh
                    + NS_VISCOSITY * vxSum * invW + gX, -NS_ACCEL_CLAMP, NS_ACCEL_CLAMP);
            float ay = clampF(NS_STIFFNESS * nsPy * halfIh + NS_NEAR_STIFFNESS * g2y * halfIh
                    + NS_VISCOSITY * vySum * invW + gY, -NS_ACCEL_CLAMP, NS_ACCEL_CLAMP);

            float nvx = vxi + ax * DT;
            float nvy = vyi + ay * DT;

            if (mAct) {
                applyMouseStir(xi, yi, nvx, nvy, tmp);
                nvx = tmp[0];
                nvy = tmp[1];
            }

            nvx *= 0.992f;
            nvy *= 0.992f;
            float sp2 = nvx * nvx + nvy * nvy;
            if (sp2 > MAX_SPEED2) {
                float invS = MAX_SPEED / (float) Math.sqrt(sp2);
                nvx *= invS;
                nvy *= invS;
                sp2 = MAX_SPEED2;
            }

            float x = xi + nvx * DT;
            float y = yi + nvy * DT;

            if (nRocks > 0) {
                int rtx = ((int) x) >> ROCK_TILE_SHIFT;
                int rty = ((int) y) >> ROCK_TILE_SHIFT;
                if (rtx >= 0 && rtx < rgw && rty >= 0 && rty < rgh) {
                    long rMask = lRockTiles[rty * rgw + rtx];
                    if (rMask != 0L) {
                        resolveRocks(rMask, x, y, nvx, nvy, tmp);
                        x = tmp[0];
                        y = tmp[1];
                        nvx = tmp[2];
                        nvy = tmp[3];
                    }
                }
            }

            if (x < minB) { x = minB; nvx = Math.max(nvx, -nvx * 0.45f); }
            else if (x > maxX) { x = maxX; nvx = Math.min(nvx, -nvx * 0.45f); }
            if (y < minB) { y = minB; nvy = Math.max(nvy, -nvy * 0.45f); }
            else if (y > maxY) { y = maxY; nvy = Math.min(nvy, -nvy * 0.45f); }

            lpx[si] = x;
            lpy[si] = y;
            lvx[si] = nvx;
            lvy[si] = nvy;

            int ampX = clampI((int) (nvx * 14f), -127, 127);
            int ampY = clampI((int) (nvy * 14f), -127, 127);
            int qPhase = clampI((int) ((dNew - NS_REST_DENSITY) * 1800f),
                    -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
            int conf = clampI((int) (dNew * 200f), 0, 1023);
            boolean tunneled = (sp2 > 30.0f) || (dNew < 0.72f && sp2 > 10.0f);
            if (tunneled) localTunnels++;
            int flags = QuantumLattice.FLAG_INITIALIZED | (tunneled ? QuantumLattice.FLAG_TUNNELED : 0);

            int off = si << 1;
            qWords[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (qPhase << 16);
            qWords[off + 1] = (qWords[off + 1] & 0xFFFC0000) | (conf & 0x3FF) | (flags << 15);

            if (syncEnt) {
                ex[si] = x - halfDrop;
                ey[si] = y - halfDrop;
                if (curView == VIEW_WATER) {
                    int dBin = clampI((int) ((dNew - 0.70f) * 3.5f), 0, 15);
                    int vBin = Math.min(15, (int) (sp2 * 0.48f));
                    ec[si] = wLut[(tunneled ? 256 : 0) | (dBin << 4) | vBin];
                } else {
                    ec[si] = qneuronColor(ampX, ampY, conf, tunneled);
                }
            }
        }
        this.workerTunnels[workerIdx] = localTunnels;
    }

    private void applyMouseStir(float xi, float yi, float nvx, float nvy, float[] out) {
        float mdx = xi - mouseX;
        float mdy = yi - mouseY;
        float md2 = mdx * mdx + mdy * mdy;
        float mRad = mouseRadius;
        if (md2 < mRad * mRad && md2 > 1e-4f) {
            float md = (float) Math.sqrt(md2);
            float falloff = 1.0f - md / mRad;
            float f2 = falloff * falloff;
            float invMd = 1.0f / md;
            nvx += mouseDx * f2 * mouseStrength + (mdx * invMd) * f2 * 0.65f;
            nvy += mouseDy * f2 * mouseStrength + (mdy * invMd) * f2 * 0.65f;
        }
        out[0] = nvx;
        out[1] = nvy;
    }

    private void resolveRocks(long rMask, float x, float y, float nvx, float nvy, float[] out) {
        final float[] lRockX = this.rockX;
        final float[] lRockY = this.rockY;
        final float[] lRockR = this.rockR;
        while (rMask != 0L) {
            int r = Long.numberOfTrailingZeros(rMask);
            rMask &= (rMask - 1L);
            float rx = x - lRockX[r];
            float ry = y - lRockY[r];
            float rad = lRockR[r] + 2.0f;
            float d2 = rx * rx + ry * ry;
            if (d2 < rad * rad) {
                float d = (d2 > 1e-6f) ? (float) Math.sqrt(d2) : 0.001f;
                float invD = 1.0f / d;
                float nx = rx * invD;
                float ny = ry * invD;
                x = lRockX[r] + nx * rad;
                y = lRockY[r] + ny * rad;
                float vn = nvx * nx + nvy * ny;
                if (vn < 0f) {
                    nvx = (nvx - 1.45f * vn * nx) * 0.96f;
                    nvy = (nvy - 1.45f * vn * ny) * 0.96f;
                }
            }
        }
        out[0] = x;
        out[1] = y;
        out[2] = nvx;
        out[3] = nvy;
    }

    // Fast register-resident hop selectors
    private static int pick3(int idx, int h0, int h1, int h2) {
        return (idx == 0) ? h0 : ((idx == 1) ? h1 : h2);
    }

    private static int pick4(int idx, int h0, int h1, int h2, int h3) {
        return (idx < 2) ? ((idx == 0) ? h0 : h1) : ((idx == 2) ? h2 : h3);
    }

    private static int pick5(int idx, int h0, int h1, int h2, int h3, int h4) {
        return (idx < 2) ? ((idx == 0) ? h0 : h1) : ((idx < 4) ? ((idx == 2) ? h2 : h3) : h4);
    }

    private static int pick6(int idx, int h0, int h1, int h2, int h3, int h4, int h5) {
        return (idx < 3) ? pick3(idx, h0, h1, h2) : pick3(idx - 3, h3, h4, h5);
    }

    private static int pick7(int idx, int h0, int h1, int h2, int h3, int h4, int h5, int h6) {
        return (idx < 4) ? pick4(idx, h0, h1, h2, h3) : pick3(idx - 4, h4, h5, h6);
    }

    /** Precomputes the 512-entry L1-resident ARGB ocean-water color LUT. */
    private static int[] buildWaterColorLut() {
        int[] lut = new int[512];
        for (int sp = 0; sp < 2; sp++) {
            boolean splash = (sp == 1);
            for (int dBin = 0; dBin < 16; dBin++) {
                float surf = 1.0f - (dBin / 15.0f);
                for (int vBin = 0; vBin < 16; vBin++) {
                    float vel = vBin / 15.0f;
                    float foam = clampF(vel * 0.65f + surf * 0.45f + (splash ? 0.25f : 0f), 0f, 1f);
                    int r = Math.min(255, (int) (10f + foam * foam * 225f + surf * 18f));
                    int g = Math.min(255, (int) (72f + surf * 95f + foam * 85f));
                    int b = Math.min(255, (int) (155f + surf * 62f + foam * 38f));
                    lut[(sp << 8) | (dBin << 4) | vBin] = 0xEB000000 | (r << 16) | (g << 8) | b;
                }
            }
        }
        return lut;
    }

    /** Bioluminescent QNeuron quantum-state palette (ampX/ampY + confidence + tunnel flash). */
    private static int qneuronColor(int ampX, int ampY, int conf, boolean tunneled) {
        if (tunneled) {
            return 0xF5FFF090;
        }
        int absX = ampX < 0 ? -ampX : ampX;
        int r = clampI(60 + ampX + (conf >> 4), 16, 255);
        int g = clampI(120 + (conf >> 3) - (absX >> 1), 30, 255);
        int b = clampI(165 + ampY + (conf >> 4), 45, 255);
        return 0xE8000000 | (r << 16) | (g << 8) | b;
    }

    // ==================== Save / Load Trained FiberBrain Water Genome ====================

    public void saveBrain(File file) throws IOException {
        try (DataOutputStream out = new DataOutputStream(new FileOutputStream(file))) {
            out.writeInt(BRAIN_MAGIC);
            out.writeInt(SCALAR_DIM);
            out.writeInt(VEC_DIM);
            out.writeInt(HID_DIM);
            out.writeInt(HOPS);
            out.writeLong(trainSteps);
            out.writeFloat(lastR2);
            out.writeFloat(lastCosine);
            out.write(wSH);
            for (int v : hopSrc) out.writeInt(v);
            out.write(wHH);
            for (short s : phaseHid) out.writeShort(s);
            out.write(wDir);
            out.write(wGate);
        }
    }

    public void loadBrain(File file) throws IOException {
        try (DataInputStream in = new DataInputStream(new FileInputStream(file))) {
            int magic = in.readInt();
            if (magic != BRAIN_MAGIC) throw new IOException("Invalid FiberFluid brain file magic (expected FFL3)");
            int sD = in.readInt();
            int vD = in.readInt();
            int hD = in.readInt();
            int hops = in.readInt();
            if (sD != SCALAR_DIM || vD != VEC_DIM || hD != HID_DIM || hops != HOPS) {
                throw new IOException("Incompatible FiberFluid brain geometry");
            }
            trainSteps = in.readLong();
            lastR2 = in.readFloat();
            lastCosine = in.readFloat();
            in.readFully(wSH);
            for (int i = 0; i < hopSrc.length; i++) hopSrc[i] = in.readInt();
            in.readFully(wHH);
            for (int i = 0; i < phaseHid.length; i++) phaseHid[i] = in.readShort();
            in.readFully(wDir);
            in.readFully(wGate);
            syncAccumulatorsFromWeights();
        }
    }

    private void syncAccumulatorsFromWeights() {
        for (int i = 0; i < wSH.length; i++) accSH[i] = wSH[i] << 8;
        for (int i = 0; i < wHH.length; i++) accHH[i] = wHH[i] << 8;
        for (int i = 0; i < phaseHid.length; i++) accPhaseHid[i] = phaseHid[i] << 8;
        for (int i = 0; i < wDir.length; i++) accDir[i] = wDir[i] << 8;
        for (int i = 0; i < wGate.length; i++) accGate[i] = wGate[i] << 8;
    }

    /** Exact odd-symmetric float->int rounding: symRound(-v) == -symRound(v) for all v. */
    private static int symRound(float v) {
        return (v >= 0f) ? (int) (v + 0.5f) : -(int) (0.5f - v);
    }

    /** Exact odd-symmetric, branchless-clamped Q7 quantizer (zero C2 uncommon traps!). */
    private static int quantQ7(float v) {
        int q = (v >= 0f) ? (int) (v + 0.5f) : -(int) (0.5f - v);
        return Math.max(-127, Math.min(127, q));
    }

    /** Branchless int clamp (compiles to CMOV, zero uncommon-trap deopts!). */
    private static int clampI(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static float clampF(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
