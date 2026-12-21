package batchrenderer;

import java.util.Arrays;

/**
 * 50,000-QNeuron Chimera Oscillators, Spiral Waves &amp; Chladni Cymatics Engine
 * built on {@link QuantumLattice} and {@link FiberBrain}'s multi-hop CRAM architecture.
 *
 * <p>Every grid cell {@code i} ({@code 250 x 200 = 50,000} on {@code 1600 x 900})
 * IS QNeuron {@code i} inside the backing {@link QuantumLattice}. Each QNeuron is a
 * coupled phase oscillator {@code theta[i]} driven by a shared <b>pure-integer
 * multi-hop {@code FiberBrain}</b> ({@code 6} sensory fibers -&gt; {@code 6} hidden
 * QNeurons ({@code 2} hops) -&gt; {@code 1} Q8 phase-velocity output {@code dThetaQ8})
 * trained online against nonlocal Kuramoto-Sakaguchi + Chladni standing-wave coupling.</p>
 */
public final class FiberWave {

    public static final int MODE_NEURAL = 0;
    public static final int MODE_TRAIN = 1;
    public static final int MODE_REFERENCE = 2;

    public static final int VIEW_PHASE = 0;
    public static final int VIEW_CHIMERA = 1;
    public static final int VIEW_CHLADNI = 2;

    public static final int GRID_W = 250;
    public static final int GRID_H = 200;
    public static final int COUNT = GRID_W * GRID_H; // 50,000 QNeurons

    public static final int IN_DIM = 6;
    public static final int HID_DIM = 6;
    public static final int HOPS = 2;
    public static final int MAX_RESONATORS = 32;

    private static final int LUT_SIZE = 1024;
    private static final int LUT_MASK = LUT_SIZE - 1;
    private static final float TWO_PI = (float) (Math.PI * 2.0);
    private static final float RAD_TO_LUT = LUT_SIZE / TWO_PI;
    private static final float[] COS_LUT = new float[LUT_SIZE];
    private static final float[] SIN_LUT = new float[LUT_SIZE];
    private static final int[] PHASE_COLOR_LUT = new int[LUT_SIZE];
    private static final int[] CHIMERA_COLOR_LUT = new int[256];
    private static final int[] CHLADNI_COLOR_LUT = new int[256];

    static {
        for (int i = 0; i < LUT_SIZE; i++) {
            double a = (i * Math.PI * 2.0) / LUT_SIZE;
            COS_LUT[i] = (float) Math.cos(a);
            SIN_LUT[i] = (float) Math.sin(a);

            // Cyclic bioluminescent phase palette (cyan -> violet -> magenta -> gold -> cyan)
            int r = (int) (127.5 + 120.0 * Math.cos(a));
            int g = (int) (127.5 + 115.0 * Math.cos(a + 2.094));
            int b = (int) (135.0 + 115.0 * Math.cos(a + 4.188));
            PHASE_COLOR_LUT[i] = 0xF0000000 | (clampI(r, 10, 255) << 16)
                    | (clampI(g, 10, 255) << 8) | clampI(b, 10, 255);
        }
        for (int i = 0; i < 256; i++) {
            float t = i / 255.0f;
            // Chaotic = deep crimson/amber, Synchronized = electric cyan/white
            int r = (int) (245f * (1f - t) + 60f * t * t);
            int g = (int) (55f * (1f - t) + 230f * t);
            int b = (int) (75f * (1f - t) + 255f * t);
            CHIMERA_COLOR_LUT[i] = 0xF0000000 | (clampI(r, 10, 255) << 16)
                    | (clampI(g, 10, 255) << 8) | clampI(b, 10, 255);

            // Chladni standing-wave nodal lines (bright gold/white on deep indigo)
            float nodal = 1.0f - Math.abs(t * 2.0f - 1.0f);
            float glow = nodal * nodal * nodal;
            int cr = (int) (14f + glow * 241f);
            int cg = (int) (22f + glow * 218f + t * 25f);
            int cb = (int) (52f + glow * 165f + (1f - t) * 40f);
            CHLADNI_COLOR_LUT[i] = 0xF2000000 | (clampI(cr, 8, 255) << 16)
                    | (clampI(cg, 10, 255) << 8) | clampI(cb, 20, 255);
        }
    }

    private final QuantumLattice lattice;
    private final float width;
    private final float height;
    private final float cellW;
    private final float cellH;

    // Oscillator state
    public final float[] theta = new float[COUNT];
    public final float[] omega = new float[COUNT];
    private final float[] cosT = new float[COUNT];
    private final float[] sinT = new float[COUNT];
    private final float[] localSync = new float[COUNT];

    // Separable O(N) nonlocal coupling scratch buffers
    private final float[] tmpCos = new float[COUNT];
    private final float[] tmpSin = new float[COUNT];
    private final float[] nearCos = new float[COUNT];
    private final float[] nearSin = new float[COUNT];
    private final float[] farCos = new float[COUNT];
    private final float[] farSin = new float[COUNT];

    // Interactive resonators & mouse wave poke
    public final float[] resX = new float[MAX_RESONATORS];
    public final float[] resY = new float[MAX_RESONATORS];
    public final float[] resFreq = new float[MAX_RESONATORS];
    private int resonatorCount;
    private boolean mouseActive;
    private float mouseX, mouseY;
    private float mouseRadius = 110f;

    // Pure-integer Multi-Hop FiberBrain weights (6 -> 6 (2 hops) -> 1)
    private final byte[] wIH = new byte[HID_DIM * IN_DIM];
    private final int[] accIH = new int[HID_DIM * IN_DIM];
    private final int[] hopSrc = new int[HID_DIM * HOPS];
    private final byte[] wHH = new byte[HID_DIM * HOPS];
    private final int[] accHH = new int[HID_DIM * HOPS];
    private final short[] phaseHid = new short[HID_DIM];
    private final int[] accPhaseHid = new int[HID_DIM];
    private final byte[] wHO = new byte[HID_DIM];
    private final int[] accHO = new int[HID_DIM];
    private final byte[] wIO = new byte[IN_DIM];
    private final int[] accIO = new int[IN_DIM];
    private short phaseOut;
    private int accPhaseOut;

    // Mode, presets & Chladni/Kuramoto parameters
    private int mode = MODE_TRAIN;
    private int viewMode = VIEW_PHASE;
    private int preset = 0; // 0=Chimera, 1=Spiral, 2=Chladni, 3=Ripples
    private float chladniN = 3.0f;
    private float chladniM = 5.0f;
    private float alphaLag = 1.15f; // Kuramoto-Sakaguchi phase lag (creates chimeras!)
    private int trainBatchSize = 1024;
    private int trainLrQ4 = 12;
    private long trainSteps;
    private long frameCount;
    private long rngState;

    // Telemetry & Audio bands
    private float lastR2;
    private float lastCosine;
    private float lastStepMs;
    private float orderR;
    private float chimeraSyncFrac;
    private final float[] audioBands = new float[8];
    private final float[] workerSumCos;
    private final float[] workerSumSin;
    private final int[] workerSyncCount;

    private final int[] trIn = new int[IN_DIM];
    private final int[] trHid = new int[HID_DIM];
    private final int[] trHidErr = new int[HID_DIM];

    private EntityList lastSizedEntities;
    private float lastDotSize = -1f;

    public FiberWave(QuantumLattice lattice, float width, float height) {
        if (lattice == null) throw new IllegalArgumentException("lattice must not be null");
        if (lattice.getNeuronCount() < COUNT) {
            throw new IllegalArgumentException("QuantumLattice must have >= " + COUNT + " neurons");
        }
        this.lattice = lattice;
        this.width = width;
        this.height = height;
        this.cellW = width / GRID_W;
        this.cellH = height / GRID_H;

        int workers = Math.max(1, EntityList.workerCount());
        this.workerSumCos = new float[workers];
        this.workerSumSin = new float[workers];
        this.workerSyncCount = new int[workers];

        this.rngState = QuantumLattice.splitmix64(lattice.getSeed() ^ 0xCAFEBABE1234L);
        initHopTopology(lattice.getSeed());
        randomizeBrain(lattice.getSeed() ^ 0x55AA55AA1122L);
        resetChimera();
    }

    private void initHopTopology(long seed) {
        long st = QuantumLattice.splitmix64(seed ^ 0xA5A5A5A55A5A5A5AL);
        for (int j = 0; j < HID_DIM; j++) {
            for (int k = 0; k < HOPS; k++) {
                st = QuantumLattice.splitmix64(st);
                if (j == 0) hopSrc[j * HOPS + k] = 0;
                else {
                    int src = (int) ((st >>> 16) % j);
                    if (src < 0) src += j;
                    hopSrc[j * HOPS + k] = src;
                }
            }
        }
    }

    public void randomizeBrain(long seed) {
        long st = QuantumLattice.splitmix64(seed);
        for (int i = 0; i < wIH.length; i++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 49L) - 24;
            wIH[i] = (byte) w; accIH[i] = w << 8;
        }
        for (int i = 0; i < wHH.length; i++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 33L) - 16;
            wHH[i] = (byte) w; accHH[i] = w << 8;
        }
        for (int j = 0; j < HID_DIM; j++) {
            st = QuantumLattice.splitmix64(st);
            int p = (int) ((st >>> 32) % 257L) - 128;
            phaseHid[j] = (short) p; accPhaseHid[j] = p << 8;
        }
        for (int i = 0; i < wHO.length; i++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 33L) - 16;
            wHO[i] = (byte) w; accHO[i] = w << 8;
        }
        for (int i = 0; i < wIO.length; i++) {
            st = QuantumLattice.splitmix64(st);
            int w = (int) ((st >>> 32) % 25L) - 12;
            wIO[i] = (byte) w; accIO[i] = w << 8;
        }
        phaseOut = 0;
        accPhaseOut = 0;
        trainSteps = 0;
        lastR2 = 0f;
        lastCosine = 0f;
    }

    // ==================== Presets ====================

    /** Preset 1: Chimera State — half synchronized, half chaotic. */
    public void resetChimera() {
        preset = 0;
        alphaLag = 1.18f;
        long st = QuantumLattice.splitmix64(rngState ^ 0x1111L);
        for (int y = 0; y < GRID_H; y++) {
            for (int x = 0; x < GRID_W; x++) {
                int i = y * GRID_W + x;
                st = QuantumLattice.splitmix64(st);
                float noise = ((st >>> 16) & 0xFFFFL) / 65536f;
                // Left half starts smooth/synchronized, right half starts chaotic!
                if (x < GRID_W / 2) {
                    theta[i] = 0.4f * (float) Math.sin(x * 0.04f + y * 0.04f);
                } else {
                    theta[i] = noise * TWO_PI;
                }
                omega[i] = 0.06f + (noise - 0.5f) * 0.015f;
            }
        }
        rngState = st;
    }

    /** Preset 2: Rotating Spiral Waves. */
    public void resetSpiral() {
        preset = 1;
        alphaLag = 0.85f;
        for (int y = 0; y < GRID_H; y++) {
            for (int x = 0; x < GRID_W; x++) {
                int i = y * GRID_W + x;
                float dx1 = x - GRID_W * 0.35f, dy1 = y - GRID_H * 0.5f;
                float dx2 = x - GRID_W * 0.65f, dy2 = y - GRID_H * 0.5f;
                float a1 = (float) Math.atan2(dy1, dx1);
                float a2 = (float) Math.atan2(dy2, dx2);
                theta[i] = wrapAngle(a1 - a2);
                omega[i] = 0.07f;
            }
        }
    }

    /** Preset 3: Chladni Cymatics standing-wave patterns. */
    public void resetChladni(float n, float m) {
        preset = 2;
        alphaLag = 0.35f;
        this.chladniN = n;
        this.chladniM = m;
        for (int y = 0; y < GRID_H; y++) {
            float ny = y / (float) GRID_H;
            for (int x = 0; x < GRID_W; x++) {
                float nx = x / (float) GRID_W;
                int i = y * GRID_W + x;
                float amp = (float) (Math.cos(n * Math.PI * nx) * Math.cos(m * Math.PI * ny)
                                   - Math.cos(m * Math.PI * nx) * Math.cos(n * Math.PI * ny));
                theta[i] = wrapAngle(amp * 2.5f);
                omega[i] = 0.04f + amp * 0.05f;
            }
        }
    }

    /** Preset 4: Concentric Sync Ripples. */
    public void resetRipples() {
        preset = 3;
        alphaLag = 0.65f;
        for (int y = 0; y < GRID_H; y++) {
            for (int x = 0; x < GRID_W; x++) {
                int i = y * GRID_W + x;
                float dx = x - GRID_W * 0.5f, dy = y - GRID_H * 0.5f;
                float d = (float) Math.sqrt(dx * dx + dy * dy);
                theta[i] = wrapAngle(d * 0.22f);
                omega[i] = 0.065f;
            }
        }
    }

    public int addResonator(float x, float y, float freq) {
        if (resonatorCount >= MAX_RESONATORS) return -1;
        resX[resonatorCount] = x;
        resY[resonatorCount] = y;
        resFreq[resonatorCount] = freq;
        return resonatorCount++;
    }

    public boolean removeResonatorAt(float x, float y, float rad) {
        for (int i = resonatorCount - 1; i >= 0; i--) {
            float dx = x - resX[i], dy = y - resY[i];
            if (dx * dx + dy * dy <= rad * rad) {
                resonatorCount--;
                resX[i] = resX[resonatorCount];
                resY[i] = resY[resonatorCount];
                resFreq[i] = resFreq[resonatorCount];
                return true;
            }
        }
        return false;
    }

    public void clearResonators() { resonatorCount = 0; }
    public int getResonatorCount() { return resonatorCount; }

    public void setMousePoke(boolean active, float x, float y) {
        this.mouseActive = active;
        this.mouseX = x;
        this.mouseY = y;
    }

    public void setMode(int mode) { this.mode = mode; }
    public int getMode() { return mode; }
    public void setViewMode(int viewMode) { this.viewMode = viewMode; }
    public int getViewMode() { return viewMode; }
    public int getPreset() { return preset; }
    public float getOrderR() { return orderR; }
    public float getChimeraSyncFrac() { return chimeraSyncFrac; }
    public float[] getAudioBands() { return audioBands; }
    public float getLastR2() { return lastR2; }
    public float getLastCosine() { return lastCosine; }
    public long getTrainSteps() { return trainSteps; }
    public float getLastStepMs() { return lastStepMs; }
    public int getCount() { return COUNT; }

    // ==================== Pure-Integer Multi-Hop FiberBrain ====================

    private static int symShift5(int x) { return (x + ((x >> 31) & 31)) >> 5; }
    private static int symShift6(int x) { return (x + ((x >> 31) & 63)) >> 6; }
    private static int symShift7(int x) { return (x + ((x >> 31) & 127)) >> 7; }
    private static int symShift(int x, int sh) {
        int mask = (1 << sh) - 1;
        return (x + ((x >> 31) & mask)) >> sh;
    }

    private int brainForwardPureInt(int[] inQ7, int[] hidQ7) {
        for (int j = 0; j < HID_DIM; j++) {
            int row = j * IN_DIM;
            int dot = wIH[row] * inQ7[0] + wIH[row + 1] * inQ7[1]
                    + wIH[row + 2] * inQ7[2] + wIH[row + 3] * inQ7[3]
                    + wIH[row + 4] * inQ7[4] + wIH[row + 5] * inQ7[5];
            if (j > 0) {
                int hrow = j * HOPS;
                dot += wHH[hrow] * hidQ7[hopSrc[hrow]] + wHH[hrow + 1] * hidQ7[hopSrc[hrow + 1]];
            }
            hidQ7[j] = QuantumLattice.intTanh64Fast(symShift6(dot) + symShift5(phaseHid[j]));
        }
        int dotH = wHO[0] * hidQ7[0] + wHO[1] * hidQ7[1] + wHO[2] * hidQ7[2]
                 + wHO[3] * hidQ7[3] + wHO[4] * hidQ7[4] + wHO[5] * hidQ7[5];
        int dotI = wIO[0] * inQ7[0] + wIO[1] * inQ7[1] + wIO[2] * inQ7[2]
                 + wIO[3] * inQ7[3] + wIO[4] * inQ7[4] + wIO[5] * inQ7[5];
        return clampI(symShift7(dotH) + symShift6(dotI) + symShift5(phaseOut), -256, 256);
    }

    private void brainCreditPureInt(int[] inQ7, int[] hidQ7, int predQ8, int targetQ8, int lrQ4) {
        int err = clampI(targetQ8 - predQ8, -256, 256);
        if (err == 0) return;
        final int wMin = -127 << 8, wMax = 127 << 8;

        int pAcc = clampI(accPhaseOut + (err * lrQ4), -QuantumLattice.PHASE_CLAMP << 8, QuantumLattice.PHASE_CLAMP << 8);
        accPhaseOut = pAcc;
        phaseOut = (short) symShift(pAcc, 8);

        for (int i = 0; i < IN_DIM; i++) {
            int acc = clampI(accIO[i] + symShift(err * inQ7[i] * lrQ4, 11), wMin, wMax);
            accIO[i] = acc; wIO[i] = (byte) symShift(acc, 8);
        }
        Arrays.fill(trHidErr, 0);
        for (int j = 0; j < HID_DIM; j++) {
            trHidErr[j] += symShift(err * wHO[j], 6);
            int acc = clampI(accHO[j] + symShift(err * hidQ7[j] * lrQ4, 11), wMin, wMax);
            accHO[j] = acc; wHO[j] = (byte) symShift(acc, 8);
        }

        for (int j = HID_DIM - 1; j >= 0; j--) {
            int he = trHidErr[j];
            if (he == 0) continue;
            int absH = hidQ7[j] < 0 ? -hidQ7[j] : hidQ7[j];
            int rem = 128 - absH;
            int derivQ7 = Math.max(4, (rem * rem) >> 6);
            int gH = clampI(symShift(he * derivQ7, 7), -512, 512);
            if (gH == 0) continue;

            int phAcc = clampI(accPhaseHid[j] + ((gH * lrQ4) << 1), -QuantumLattice.PHASE_CLAMP << 8, QuantumLattice.PHASE_CLAMP << 8);
            accPhaseHid[j] = phAcc; phaseHid[j] = (short) symShift(phAcc, 8);

            if (j > 0) {
                int hrow = j * HOPS;
                for (int k = 0; k < HOPS; k++) {
                    int idx = hrow + k;
                    int src = hopSrc[idx];
                    trHidErr[src] += symShift(gH * wHH[idx], 6);
                    int acc = clampI(accHH[idx] + symShift(gH * hidQ7[src] * lrQ4, 11), wMin, wMax);
                    accHH[idx] = acc; wHH[idx] = (byte) symShift(acc, 8);
                }
            }
            int irow = j * IN_DIM;
            for (int i = 0; i < IN_DIM; i++) {
                int idx = irow + i;
                int acc = clampI(accIH[idx] + symShift(gH * inQ7[i] * lrQ4, 11), wMin, wMax);
                accIH[idx] = acc; wIH[idx] = (byte) symShift(acc, 8);
            }
        }
    }

    // ==================== O(N) Separable Nonlocal Box-Filter ====================

    private void computeNonlocalFields() {
        // 1. Precompute cos/sin via LUT
        EntityList.runParallel(COUNT, (w, start, end) -> {
            for (int i = start; i < end; i++) {
                int idx = ((int) (theta[i] * RAD_TO_LUT)) & LUT_MASK;
                cosT[i] = COS_LUT[idx];
                sinT[i] = SIN_LUT[idx];
            }
        });

        // 2. Near field (radius = 2 -> 5x5 average) & Far field (radius = 7 -> 15x15 average)
        boxBlur2D(cosT, sinT, nearCos, nearSin, 2, 1.0f / 25.0f);
        boxBlur2D(cosT, sinT, farCos, farSin, 7, 1.0f / 225.0f);
    }

    private void boxBlur2D(float[] inC, float[] inS, float[] outC, float[] outS, int r, float invArea) {
        final int w = GRID_W, h = GRID_H;
        // Horizontal pass (parallel over rows)
        EntityList.runParallel(h, (wk, y0, y1) -> {
            for (int y = y0; y < y1; y++) {
                int row = y * w;
                float sumC = 0f, sumS = 0f;
                for (int dx = -r; dx <= r; dx++) {
                    int x = (dx + w) % w;
                    sumC += inC[row + x];
                    sumS += inS[row + x];
                }
                for (int x = 0; x < w; x++) {
                    tmpCos[row + x] = sumC;
                    tmpSin[row + x] = sumS;
                    int xOld = (x - r + w) % w;
                    int xNew = (x + r + 1) % w;
                    sumC += inC[row + xNew] - inC[row + xOld];
                    sumS += inS[row + xNew] - inS[row + xOld];
                }
            }
        });
        // Vertical pass (parallel over columns)
        EntityList.runParallel(w, (wk, x0, x1) -> {
            for (int x = x0; x < x1; x++) {
                float sumC = 0f, sumS = 0f;
                for (int dy = -r; dy <= r; dy++) {
                    int y = (dy + h) % h;
                    int idx = y * w + x;
                    sumC += tmpCos[idx];
                    sumS += tmpSin[idx];
                }
                for (int y = 0; y < h; y++) {
                    int idx = y * w + x;
                    outC[idx] = sumC * invArea;
                    outS[idx] = sumS * invArea;
                    int yOld = ((y - r + h) % h) * w + x;
                    int yNew = ((y + r + 1) % h) * w + x;
                    sumC += tmpCos[yNew] - tmpCos[yOld];
                    sumS += tmpSin[yNew] - tmpSin[yOld];
                }
            }
        });
    }

    // ==================== Full 50,000-QNeuron Simulation Step ====================

    public void step(EntityList entities, float dotSize) {
        long t0 = System.nanoTime();

        computeNonlocalFields();

        if (mode == MODE_TRAIN) {
            trainOnlineMiniBatch();
        } else if (mode == MODE_NEURAL && (frameCount % 20 == 0)) {
            evaluateAccuracyProbe(256);
        }

        final boolean syncEnt = (entities != null && entities.size() >= COUNT);
        if (syncEnt && (entities != lastSizedEntities || dotSize != lastDotSize)) {
            Arrays.fill(entities.width, 0, COUNT, dotSize);
            Arrays.fill(entities.height, 0, COUNT, dotSize);
            lastSizedEntities = entities;
            lastDotSize = dotSize;
        }

        final float[] ex = syncEnt ? entities.x : null;
        final float[] ey = syncEnt ? entities.y : null;
        final int[] ec = syncEnt ? entities.colors : null;
        final int[] qWords = lattice.words();
        final int curMode = this.mode;
        final int curView = this.viewMode;
        final float lag = this.alphaLag;
        final int lagIdx = ((int) (lag * RAD_TO_LUT)) & LUT_MASK;
        final float cosLag = COS_LUT[lagIdx];
        final float sinLag = SIN_LUT[lagIdx];
        final boolean isChladni = (preset == 2);
        final float cN = this.chladniN, cM = this.chladniM;
        final float cw = this.cellW, ch = this.cellH;
        final float halfDot = dotSize * 0.5f;

        Arrays.fill(workerSumCos, 0f);
        Arrays.fill(workerSumSin, 0f);
        Arrays.fill(workerSyncCount, 0);

        EntityList.runParallel(COUNT, (wk, start, end) -> {
            int[] inQ7 = new int[IN_DIM];
            int[] hidQ7 = new int[HID_DIM];
            float wCos = 0f, wSin = 0f;
            int wSync = 0;

            for (int i = start; i < end; i++) {
                float cI = cosT[i], sI = sinT[i];
                float nc = nearCos[i], ns = nearSin[i];
                float fc = farCos[i], fs = farSin[i];

                // sin(near - theta - alpha) & cos(near - theta - alpha)
                float nearSinDiff = (ns * cI - nc * sI) * cosLag - (nc * cI + ns * sI) * sinLag;
                float nearCosDiff = (nc * cI + ns * sI) * cosLag + (ns * cI - nc * sI) * sinLag;
                float farSinDiff = (fs * cI - fc * sI) * cosLag - (fc * cI + fs * sI) * sinLag;
                float farCosDiff = (fc * cI + fs * sI) * cosLag + (fs * cI - fc * sI) * sinLag;

                float chladniDrv = 0f;
                if (isChladni) {
                    int gx = i % GRID_W;
                    int gy = i / GRID_W;
                    float nx = gx / (float) GRID_W;
                    float ny = gy / (float) GRID_H;
                    chladniDrv = (float) (Math.cos(cN * Math.PI * nx) * Math.cos(cM * Math.PI * ny)
                                        - Math.cos(cM * Math.PI * nx) * Math.cos(cN * Math.PI * ny));
                }

                float dTheta;
                if (curMode == MODE_REFERENCE) {
                    dTheta = omega[i] + 0.16f * nearSinDiff + 0.08f * farSinDiff + 0.05f * chladniDrv;
                } else {
                    inQ7[0] = quantQ7(nearSinDiff * 96f);
                    inQ7[1] = quantQ7(nearCosDiff * 96f);
                    inQ7[2] = quantQ7(farSinDiff * 96f);
                    inQ7[3] = quantQ7(farCosDiff * 96f);
                    inQ7[4] = quantQ7(omega[i] * 800f);
                    inQ7[5] = quantQ7(chladniDrv * 64f);
                    int outQ8 = brainForwardPureInt(inQ7, hidQ7);
                    dTheta = outQ8 * (1.0f / 256.0f);
                }

                // Interactive resonators & mouse wave poke
                int gx = i % GRID_W;
                int gy = i / GRID_W;
                float px = (gx + 0.5f) * cw;
                float py = (gy + 0.5f) * ch;

                if (mouseActive) {
                    float dx = px - mouseX, dy = py - mouseY;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < mouseRadius * mouseRadius) {
                        dTheta += 0.35f * (1.0f - (float) Math.sqrt(d2) / mouseRadius);
                    }
                }
                for (int r = 0; r < resonatorCount; r++) {
                    float dx = px - resX[r], dy = py - resY[r];
                    if (dx * dx + dy * dy < 3600f) {
                        dTheta += resFreq[r];
                    }
                }

                float nt = wrapAngle(theta[i] + dTheta);
                theta[i] = nt;

                float sync = (float) Math.sqrt(nc * nc + ns * ns);
                localSync[i] = sync;
                if (sync > 0.72f) wSync++;
                wCos += cI;
                wSin += sI;

                // Commit to QuantumLattice QNeuron i
                int ampX = clampI((int) (cI * 127f), -127, 127);
                int ampY = clampI((int) (sI * 127f), -127, 127);
                int qPhase = clampI((int) ((nt - (float) Math.PI) * 5000f),
                        -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
                int conf = clampI((int) (sync * 1023f), 0, 1023);
                boolean tunneled = (sync < 0.25f);
                int flags = QuantumLattice.FLAG_INITIALIZED | (tunneled ? QuantumLattice.FLAG_TUNNELED : 0);
                int off = i << 1;
                qWords[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (qPhase << 16);
                qWords[off + 1] = (qWords[off + 1] & 0xFFFC0000) | (conf & 0x3FF) | (flags << 15);

                if (syncEnt) {
                    ex[i] = px - halfDot;
                    ey[i] = py - halfDot;
                    if (curView == VIEW_PHASE) {
                        ec[i] = PHASE_COLOR_LUT[((int) (nt * RAD_TO_LUT)) & LUT_MASK];
                    } else if (curView == VIEW_CHIMERA) {
                        ec[i] = CHIMERA_COLOR_LUT[clampI((int) (sync * 255f), 0, 255)];
                    } else {
                        ec[i] = CHLADNI_COLOR_LUT[clampI((int) ((sI * 0.5f + 0.5f) * 255f), 0, 255)];
                    }
                }
            }
            workerSumCos[wk] = wCos;
            workerSumSin[wk] = wSin;
            workerSyncCount[wk] = wSync;
        });

        float totC = 0f, totS = 0f;
        int totSync = 0;
        for (int w = 0; w < workerSumCos.length; w++) {
            totC += workerSumCos[w];
            totS += workerSumSin[w];
            totSync += workerSyncCount[w];
        }
        this.orderR = (float) Math.sqrt(totC * totC + totS * totS) / COUNT;
        this.chimeraSyncFrac = totSync / (float) COUNT;

        // Compute 8 audio frequency bands from spatial slices for live ambient synth
        for (int b = 0; b < 8; b++) {
            int idx = (b * COUNT) / 8 + (int) (frameCount % 64);
            audioBands[b] = localSync[idx % COUNT];
        }

        this.frameCount++;
        this.lastStepMs = (System.nanoTime() - t0) * 1e-6f;
    }

    private void trainOnlineMiniBatch() {
        int batch = Math.min(trainBatchSize, COUNT);
        double sumSqErr = 0.0, sumT2 = 0.0, sumDot = 0.0, sumP2 = 0.0;
        double sumT = 0.0;
        long st = rngState;
        int effLr = (lastR2 > 0.94f) ? Math.max(2, trainLrQ4 >> 2)
                  : (lastR2 > 0.85f) ? Math.max(4, trainLrQ4 >> 1) : trainLrQ4;

        final float lag = this.alphaLag;
        final int lagIdx = ((int) (lag * RAD_TO_LUT)) & LUT_MASK;
        final float cosLag = COS_LUT[lagIdx], sinLag = SIN_LUT[lagIdx];
        final boolean isChladni = (preset == 2);

        for (int b = 0; b < batch; b++) {
            st = QuantumLattice.splitmix64(st);
            int i = (int) ((st >>> 16) % COUNT);
            if (i < 0) i += COUNT;

            float cI = cosT[i], sI = sinT[i];
            float nc = nearCos[i], ns = nearSin[i];
            float fc = farCos[i], fs = farSin[i];
            float nearSinDiff = (ns * cI - nc * sI) * cosLag - (nc * cI + ns * sI) * sinLag;
            float nearCosDiff = (nc * cI + ns * sI) * cosLag + (ns * cI - nc * sI) * sinLag;
            float farSinDiff = (fs * cI - fc * sI) * cosLag - (fc * cI + fs * sI) * sinLag;
            float farCosDiff = (fc * cI + fs * sI) * cosLag + (fs * cI - fc * sI) * sinLag;
            float chladniDrv = 0f;
            if (isChladni) {
                float nx = (i % GRID_W) / (float) GRID_W;
                float ny = (i / GRID_W) / (float) GRID_H;
                chladniDrv = (float) (Math.cos(chladniN * Math.PI * nx) * Math.cos(chladniM * Math.PI * ny)
                                    - Math.cos(chladniM * Math.PI * nx) * Math.cos(chladniN * Math.PI * ny));
            }

            float target = omega[i] + 0.16f * nearSinDiff + 0.08f * farSinDiff + 0.05f * chladniDrv;
            int targetQ8 = clampI(Math.round(target * 256.0f), -256, 256);

            trIn[0] = quantQ7(nearSinDiff * 96f);
            trIn[1] = quantQ7(nearCosDiff * 96f);
            trIn[2] = quantQ7(farSinDiff * 96f);
            trIn[3] = quantQ7(farCosDiff * 96f);
            trIn[4] = quantQ7(omega[i] * 800f);
            trIn[5] = quantQ7(chladniDrv * 64f);

            int predQ8 = brainForwardPureInt(trIn, trHid);
            double pv = predQ8 / 256.0, tv = targetQ8 / 256.0;
            double e = tv - pv;
            sumSqErr += e * e;
            sumDot += pv * tv;
            sumP2 += pv * pv;
            sumT2 += tv * tv;
            sumT += tv;

            brainCreditPureInt(trIn, trHid, predQ8, targetQ8, effLr);
        }
        rngState = st;
        trainSteps += batch;
        double meanT = sumT / batch;
        double varT = Math.max(1e-6, sumT2 - batch * meanT * meanT);
        lastR2 = (float) Math.max(-1.0, 1.0 - sumSqErr / varT);
        lastCosine = (float) (sumDot / (Math.sqrt(sumP2 * sumT2) + 1e-8));
    }

    public void evaluateAccuracyProbe(int sampleCount) {
        int batch = Math.min(sampleCount, COUNT);
        double sumSqErr = 0.0, sumT2 = 0.0, sumDot = 0.0, sumP2 = 0.0, sumT = 0.0;
        long st = rngState ^ 0x55AA55AAL;
        final int lagIdx = ((int) (alphaLag * RAD_TO_LUT)) & LUT_MASK;
        final float cosLag = COS_LUT[lagIdx], sinLag = SIN_LUT[lagIdx];
        final boolean isChladni = (preset == 2);

        for (int b = 0; b < batch; b++) {
            st = QuantumLattice.splitmix64(st);
            int i = (int) ((st >>> 16) % COUNT);
            if (i < 0) i += COUNT;

            float cI = cosT[i], sI = sinT[i];
            float nc = nearCos[i], ns = nearSin[i];
            float fc = farCos[i], fs = farSin[i];
            float nearSinDiff = (ns * cI - nc * sI) * cosLag - (nc * cI + ns * sI) * sinLag;
            float nearCosDiff = (nc * cI + ns * sI) * cosLag + (ns * cI - nc * sI) * sinLag;
            float farSinDiff = (fs * cI - fc * sI) * cosLag - (fc * cI + fs * sI) * sinLag;
            float farCosDiff = (fc * cI + fs * sI) * cosLag + (fs * cI - fc * sI) * sinLag;
            float chladniDrv = 0f;
            if (isChladni) {
                float nx = (i % GRID_W) / (float) GRID_W;
                float ny = (i / GRID_W) / (float) GRID_H;
                chladniDrv = (float) (Math.cos(chladniN * Math.PI * nx) * Math.cos(chladniM * Math.PI * ny)
                                    - Math.cos(chladniM * Math.PI * nx) * Math.cos(chladniN * Math.PI * ny));
            }

            float target = omega[i] + 0.16f * nearSinDiff + 0.08f * farSinDiff + 0.05f * chladniDrv;
            trIn[0] = quantQ7(nearSinDiff * 96f);
            trIn[1] = quantQ7(nearCosDiff * 96f);
            trIn[2] = quantQ7(farSinDiff * 96f);
            trIn[3] = quantQ7(farCosDiff * 96f);
            trIn[4] = quantQ7(omega[i] * 800f);
            trIn[5] = quantQ7(chladniDrv * 64f);

            int predQ8 = brainForwardPureInt(trIn, trHid);
            double pv = predQ8 / 256.0, tv = target;
            double e = tv - pv;
            sumSqErr += e * e;
            sumDot += pv * tv;
            sumP2 += pv * pv;
            sumT2 += tv * tv;
            sumT += tv;
        }
        double meanT = sumT / batch;
        double varT = Math.max(1e-6, sumT2 - batch * meanT * meanT);
        lastR2 = (float) Math.max(-1.0, 1.0 - sumSqErr / varT);
        lastCosine = (float) (sumDot / (Math.sqrt(sumP2 * sumT2) + 1e-8));
    }

    private static float wrapAngle(float a) {
        a %= TWO_PI;
        if (a < 0f) a += TWO_PI;
        return a;
    }

    private static int quantQ7(float v) {
        int q = (v >= 0f) ? (int) (v + 0.5f) : -(int) (0.5f - v);
        return Math.max(-127, Math.min(127, q));
    }

    private static int clampI(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
