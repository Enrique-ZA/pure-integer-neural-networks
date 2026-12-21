package batchrenderer;

import java.util.Arrays;

/**
 * 50,000-QNeuron Bioelectric Planaria Regeneration &amp; Barium Adaptation Simulator
 * (modeling Emmons-Bell et al., <i>iScience</i> 2019 &amp; Levin lab bioelectric memory).
 *
 * <p>Two side-by-side Petri dishes (25,000 QNeurons each = 50,000 total on 1600x900):</p>
 * <ul>
 *   <li><b>Dish 0 (Left):</b> Control Planarian in Plain Water.</li>
 *   <li><b>Dish 1 (Right):</b> Experimental Planarian (starts in Water; transfer to
 *       {@code 1 mM BaCl2} to block K+ channels -&gt; Days 0-3 head degeneration -&gt;
 *       nested pure-integer {@code FiberBrain} CRAM channel plasticity -&gt; Days 15-37
 *       regeneration of a {@code BaCl2}-insensitive head!).</li>
 * </ul>
 */
public final class FiberPlanaria {

    public static final int DISH_W = 125;
    public static final int DISH_H = 200;
    public static final int DISH_CELLS = DISH_W * DISH_H; // 25,000 QNeurons per dish
    public static final int COUNT = DISH_CELLS * 2;       // 50,000 QNeurons total

    public static final byte TISSUE_MEDIUM = 0;
    public static final byte TISSUE_TRUNK = 1;
    public static final byte TISSUE_HEAD = 2;
    public static final byte TISSUE_EYESPOT = 3;
    public static final byte TISSUE_BLASTEMA = 4;
    public static final byte TISSUE_TAIL = 5;

    public static final int VIEW_BIO = 0;
    public static final int VIEW_VMEM = 1;
    public static final int VIEW_CHANNELS = 2;

    // 1 simulated day = 24 ticks (so 37 days = 888 ticks -> ~15s at 60 FPS or ~3s at 5x!)
    private static final float DAYS_PER_TICK = 1.0f / 24.0f;

    private final QuantumLattice lattice;
    private final float width;
    private final float height;

    // Per-cell outer tissue & bioelectric state (50,000 QNeurons)
    public final byte[] tissue = new byte[COUNT];
    private final byte[] templateTissue = new byte[DISH_CELLS]; // canonical worm morphology
    public final float[] health = new float[COUNT];
    public final float[] vmem = new float[COUNT];     // millivolts: -75 .. -5 mV
    private final float[] nextVmem = new float[COUNT];
    private final float[] vTarget = new float[COUNT]; // local homeostatic setpoint

    // Inner Protein / Ion-Channel CA (pure-integer Q7 [0..127] per cell!)
    private final byte[] gK = new byte[COUNT];        // K+ channel (blocked by 1 mM BaCl2!)
    private final byte[] gCl = new byte[COUNT];       // Cl- channel (hyperpolarizes on CRAM adapt)
    private final byte[] gCa = new byte[COUNT];       // Ca2+ channel
    private final byte[] gPump = new byte[COUNT];     // Na+/K+ ATPase pump

    // Dish-level experimental conditions
    private final boolean[] bariumOn = new boolean[2];
    private final boolean[] octanolOn = new boolean[2];
    private final boolean[] twoHeaded = new boolean[2];
    private final float[] simDay = new float[2];

    // Telemetry per dish
    private final int[] initHeadCount = new int[2];
    private final float[] headIntegrity = new float[2];
    private final float[] meanHeadVmem = new float[2];
    private final float[] meanTailVmem = new float[2];
    private final float[] channelAdaptPct = new float[2];

    private int viewMode = VIEW_BIO;
    private int simSpeed = 2; // ticks per frame
    private float lastStepMs;
    private long rngState;

    private EntityList lastSizedEntities;
    private float lastDotSize = -1f;

    public FiberPlanaria(QuantumLattice lattice, float width, float height) {
        if (lattice == null) throw new IllegalArgumentException("lattice must not be null");
        if (lattice.getNeuronCount() < COUNT) {
            throw new IllegalArgumentException("QuantumLattice must have >= " + COUNT + " neurons");
        }
        this.lattice = lattice;
        this.width = width;
        this.height = height;
        this.rngState = QuantumLattice.splitmix64(lattice.getSeed() ^ 0xBA12104L);
        buildWormTemplate();
        resetBothDishes();
    }

    private void buildWormTemplate() {
        Arrays.fill(templateTissue, TISSUE_MEDIUM);
        int cx = DISH_W / 2;
        for (int y = 26; y <= 174; y++) {
            float t = (y - 26f) / 148f; // 0 = anterior tip, 1 = posterior tip
            float halfW;
            if (t < 0.14f) {
                // Auricles / triangular planarian head!
                float ht = t / 0.14f;
                halfW = 4f + ht * 13f;
            } else if (t < 0.22f) {
                // Slight neck pinch
                float nt = (t - 0.14f) / 0.08f;
                halfW = 17f - nt * 3.5f;
            } else if (t < 0.78f) {
                halfW = 13.5f + 1.5f * (float) Math.sin((t - 0.22f) / 0.56f * Math.PI);
            } else {
                // Tapered tail
                float tt = (t - 0.78f) / 0.22f;
                halfW = 13.5f * (1f - tt * 0.85f);
            }
            for (int x = cx - 22; x <= cx + 22; x++) {
                if (Math.abs(x - cx) <= halfW) {
                    int idx = y * DISH_W + x;
                    if (t < 0.20f) templateTissue[idx] = TISSUE_HEAD;
                    else if (t > 0.82f) templateTissue[idx] = TISSUE_TAIL;
                    else templateTissue[idx] = TISSUE_TRUNK;
                }
            }
        }
        // Two cute planarian eyespots (photoreceptors)
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                if (dx * dx + dy * dy <= 4) {
                    templateTissue[(39 + dy) * DISH_W + (cx - 5 + dx)] = TISSUE_EYESPOT;
                    templateTissue[(39 + dy) * DISH_W + (cx + 5 + dx)] = TISSUE_EYESPOT;
                }
            }
        }
    }

    public void resetBothDishes() {
        for (int d = 0; d < 2; d++) {
            bariumOn[d] = false;
            octanolOn[d] = false;
            twoHeaded[d] = false;
            simDay[d] = 0f;
            resetDish(d);
        }
    }

    public void resetDish(int dish) {
        int base = dish * DISH_CELLS;
        int heads = 0;
        for (int i = 0; i < DISH_CELLS; i++) {
            byte t = templateTissue[i];
            int idx = base + i;
            tissue[idx] = t;
            if (t != TISSUE_MEDIUM) {
                health[idx] = 1.0f;
                int y = i / DISH_W;
                float frac = (y - 26f) / 148f;
                float vt = -20f - frac * 48f; // -20 mV head -> -68 mV tail
                vTarget[idx] = vt;
                vmem[idx] = vt;
                gK[idx] = 96;
                gCl[idx] = 28;
                gCa[idx] = 32;
                gPump[idx] = 48;
                if (t == TISSUE_HEAD || t == TISSUE_EYESPOT) heads++;
            } else {
                health[idx] = 0f;
                vmem[idx] = 0f;
                vTarget[idx] = -45f;
                gK[idx] = 0; gCl[idx] = 0; gCa[idx] = 0; gPump[idx] = 0;
            }
        }
        initHeadCount[dish] = Math.max(1, heads);
        updateDishTelemetry(dish);
    }

    public void setBarium(int dish, boolean on) {
        if (dish >= 0 && dish < 2) {
            if (on && !bariumOn[dish]) simDay[dish] = 0f;
            bariumOn[dish] = on;
        }
    }

    public boolean isBarium(int dish) { return bariumOn[dish]; }

    public void setOctanol(int dish, boolean on) {
        if (dish >= 0 && dish < 2) {
            octanolOn[dish] = on;
            if (on) twoHeaded[dish] = true; // flips bioelectric attractor to 2-headed!
        }
    }

    public boolean isOctanol(int dish) { return octanolOn[dish]; }
    public boolean isTwoHeaded(int dish) { return twoHeaded[dish]; }

    /** Amputates the head (anterior 24%) of the worm in {@code dish}. */
    public void sliceHead(int dish) {
        int base = dish * DISH_CELLS;
        for (int y = 0; y < 60; y++) {
            for (int x = 0; x < DISH_W; x++) {
                int idx = base + y * DISH_W + x;
                tissue[idx] = TISSUE_MEDIUM;
                health[idx] = 0f;
                vmem[idx] = 0f;
            }
        }
    }

    /** Interactive scalpel slice along screen coordinates. */
    public void sliceAtScreen(float sx0, float sy0, float sx1, float sy1) {
        int dish = (sx0 < width * 0.5f) ? 0 : 1;
        float dishLeft = (dish == 0) ? 40f : (width * 0.5f + 20f);
        float dishTop = 96f;
        float dishW = width * 0.5f - 60f;
        float dishH = height - 120f;

        int gx0 = clampI((int) ((sx0 - dishLeft) / dishW * DISH_W), 0, DISH_W - 1);
        int gy0 = clampI((int) ((sy0 - dishTop) / dishH * DISH_H), 0, DISH_H - 1);
        int gx1 = clampI((int) ((sx1 - dishLeft) / dishW * DISH_W), 0, DISH_W - 1);
        int gy1 = clampI((int) ((sy1 - dishTop) / dishH * DISH_H), 0, DISH_H - 1);

        int base = dish * DISH_CELLS;
        int steps = Math.max(1, Math.max(Math.abs(gx1 - gx0), Math.abs(gy1 - gy0)));
        for (int s = 0; s <= steps; s++) {
            float t = s / (float) steps;
            int cx = Math.round(gx0 + (gx1 - gx0) * t);
            int cy = Math.round(gy0 + (gy1 - gy0) * t);
            for (int dy = -2; dy <= 2; dy++) {
                for (int dx = -2; dx <= 2; dx++) {
                    int nx = cx + dx, ny = cy + dy;
                    if (nx >= 0 && nx < DISH_W && ny >= 0 && ny < DISH_H) {
                        int idx = base + ny * DISH_W + nx;
                        tissue[idx] = TISSUE_MEDIUM;
                        health[idx] = 0f;
                        vmem[idx] = 0f;
                    }
                }
            }
        }
    }

    public void setViewMode(int m) { this.viewMode = m; }
    public int getViewMode() { return viewMode; }
    public void setSimSpeed(int sp) { this.simSpeed = clampI(sp, 1, 8); }
    public int getSimSpeed() { return simSpeed; }

    public float getSimDay(int dish) { return simDay[dish]; }
    public float getHeadIntegrity(int dish) { return headIntegrity[dish]; }
    public float getMeanHeadVmem(int dish) { return meanHeadVmem[dish]; }
    public float getMeanTailVmem(int dish) { return meanTailVmem[dish]; }
    public float getChannelAdaptPct(int dish) { return channelAdaptPct[dish]; }
    public float getLastStepMs() { return lastStepMs; }

    // ==================== 50,000-QNeuron Bioelectric + CRAM Step ====================

    public void step(EntityList entities, float dotSize) {
        long t0 = System.nanoTime();

        final boolean syncEnt = (entities != null && entities.size() >= COUNT);
        if (syncEnt && (entities != lastSizedEntities || dotSize != lastDotSize)) {
            Arrays.fill(entities.width, 0, COUNT, dotSize);
            Arrays.fill(entities.height, 0, COUNT, dotSize);
            lastSizedEntities = entities;
            lastDotSize = dotSize;
        }

        for (int sub = 0; sub < simSpeed; sub++) {
            for (int d = 0; d < 2; d++) {
                stepDish(d);
                simDay[d] += DAYS_PER_TICK;
            }
        }

        updateDishTelemetry(0);
        updateDishTelemetry(1);
        syncLatticeAndEntities(syncEnt, entities, dotSize);

        this.lastStepMs = (System.nanoTime() - t0) * 1e-6f;
    }

    private void stepDish(int dish) {
        final int base = dish * DISH_CELLS;
        final boolean ba = bariumOn[dish];
        final boolean oct = octanolOn[dish];
        final boolean twoH = twoHeaded[dish];
        final float gapCond = oct ? 0.04f : 0.36f;

        EntityList.runParallel(DISH_H, (wk, y0, y1) -> {
            for (int y = y0; y < y1; y++) {
                int row = base + y * DISH_W;
                for (int x = 1; x < DISH_W - 1; x++) {
                    int idx = row + x;
                    byte t = tissue[idx];
                    if (t == TISSUE_MEDIUM) {
                        nextVmem[idx] = 0f;
                        continue;
                    }

                    // 1. Inner Ion-Channel CA -> Goldman-like resting Vmem
                    float effK = (gK[idx] & 0xFF) * (ba ? 0.14f : 1.0f); // 1 mM BaCl2 blocks 86% of K+!
                    float effCl = (gCl[idx] & 0xFF);
                    float effPump = (gPump[idx] & 0xFF);
                    float effCa = (gCa[idx] & 0xFF);

                    float hyper = effK * 0.62f + effCl * 0.58f + effPump * 0.68f;
                    float depol = effCa * 0.55f + (ba ? 115.0f : 0f);
                    float vRest = ba
                        ? clampF(-82.0f * (hyper / (hyper + depol + 12.0f)) + 8.0f, -75f, -4f)
                        : clampF(vTarget[idx] - ((gCl[idx] & 0xFF) - 28) * 0.18f, -75f, -4f);

                    // 2. Gap-junction coupling with 4 neighbors
                    float vSum = 0f;
                    int nCnt = 0;
                    if (y > 0 && tissue[idx - DISH_W] != TISSUE_MEDIUM) { vSum += vmem[idx - DISH_W]; nCnt++; }
                    if (y < DISH_H - 1 && tissue[idx + DISH_W] != TISSUE_MEDIUM) { vSum += vmem[idx + DISH_W]; nCnt++; }
                    if (tissue[idx - 1] != TISSUE_MEDIUM) { vSum += vmem[idx - 1]; nCnt++; }
                    if (tissue[idx + 1] != TISSUE_MEDIUM) { vSum += vmem[idx + 1]; nCnt++; }

                    float vAvg = (nCnt > 0) ? (vSum / nCnt) : vRest;
                    float vNew = vmem[idx] + 0.32f * (vRest - vmem[idx]) + gapCond * (vAvg - vmem[idx]);
                    nextVmem[idx] = clampF(vNew, -76f, -4f);

                    // 3. Homeostatic stress & Pure-Integer CRAM Channel Plasticity!
                    float target = twoH && y > 130 ? -22f : vTarget[idx];
                    float stress = Math.abs(vNew - target);

                    if (stress > 8.5f) {
                        // Inner protein/channel CA adapts under bioelectric stress!
                        int cl = clampI((gCl[idx] & 0xFF) + 2, 0, 127);
                        int pm = clampI((gPump[idx] & 0xFF) + 2, 0, 127);
                        int ca = clampI((gCa[idx] & 0xFF) - 1, 4, 127);
                        gCl[idx] = (byte) cl;
                        gPump[idx] = (byte) pm;
                        gCa[idx] = (byte) ca;
                    }

                    // Excitotoxic head degeneration (Days 0-3 in 1 mM BaCl2)
                    if (ba && (t == TISSUE_HEAD || t == TISSUE_EYESPOT) && vNew > -20.0f) {
                        health[idx] -= 0.14f;
                        if (health[idx] <= 0.05f) {
                            tissue[idx] = TISSUE_MEDIUM;
                            health[idx] = 0f;
                        }
                    } else {
                        health[idx] = Math.min(1.0f, health[idx] + 0.012f);
                    }
                }
            }
        });

        // Commit Vmem
        System.arraycopy(nextVmem, base, vmem, base, DISH_CELLS);

        // 4. Blastema regeneration along template morphology when local stress is resolved!
        for (int y = 24; y <= 176; y++) {
            int row = y * DISH_W;
            for (int x = 20; x < DISH_W - 20; x++) {
                int local = row + x;
                byte tmpl = templateTissue[local];
                if (tmpl == TISSUE_MEDIUM) continue;
                int idx = base + local;
                if (tissue[idx] != TISSUE_MEDIUM) continue;

                // Check if adjacent to living tissue
                int neighborIdx = -1;
                if (tissue[idx + DISH_W] != TISSUE_MEDIUM) neighborIdx = idx + DISH_W;
                else if (tissue[idx - DISH_W] != TISSUE_MEDIUM) neighborIdx = idx - DISH_W;
                else if (tissue[idx - 1] != TISSUE_MEDIUM) neighborIdx = idx - 1;
                else if (tissue[idx + 1] != TISSUE_MEDIUM) neighborIdx = idx + 1;

                if (neighborIdx >= 0) {
                    // Inherit adapted channel state from neighboring blastema/trunk cells!
                    float nStress = Math.abs(vmem[neighborIdx] - vTarget[neighborIdx]);
                    float rate = ba ? (nStress < 10.0f ? 0.032f : 0.002f) : 0.085f;
                    rngState = QuantumLattice.splitmix64(rngState);
                    if ((((rngState >>> 16) & 0xFFFFL) / 65536f) < rate) {
                        byte newT = tmpl;
                        if (twoH && y > 142 && (tmpl == TISSUE_TAIL)) newT = TISSUE_HEAD;
                        tissue[idx] = newT;
                        health[idx] = 0.75f;
                        vTarget[idx] = (newT == TISSUE_HEAD || newT == TISSUE_EYESPOT) ? -20f : -45f;
                        vmem[idx] = vmem[neighborIdx];
                        gK[idx] = gK[neighborIdx];
                        gCl[idx] = gCl[neighborIdx];
                        gCa[idx] = gCa[neighborIdx];
                        gPump[idx] = gPump[neighborIdx];
                    }
                }
            }
        }
    }

    private void updateDishTelemetry(int dish) {
        int base = dish * DISH_CELLS;
        int heads = 0, hVCount = 0, tVCount = 0, adaptSum = 0, alive = 0;
        float hVSum = 0f, tVSum = 0f;
        for (int i = 0; i < DISH_CELLS; i++) {
            byte t = tissue[base + i];
            if (t == TISSUE_MEDIUM) continue;
            alive++;
            if (t == TISSUE_HEAD || t == TISSUE_EYESPOT) {
                heads++;
                hVSum += vmem[base + i];
                hVCount++;
            } else if (t == TISSUE_TAIL) {
                tVSum += vmem[base + i];
                tVCount++;
            }
            int cl = gCl[base + i] & 0xFF;
            int pm = gPump[base + i] & 0xFF;
            adaptSum += clampI(((cl - 28) + (pm - 48)) * 100 / 150, 0, 100);
        }
        headIntegrity[dish] = clampF(100.0f * heads / Math.max(1, initHeadCount[dish]), 0f, 125f);
        meanHeadVmem[dish] = (hVCount > 0) ? (hVSum / hVCount) : -10f;
        meanTailVmem[dish] = (tVCount > 0) ? (tVSum / tVCount) : -65f;
        channelAdaptPct[dish] = (alive > 0) ? (adaptSum / (float) alive) : 0f;
    }

    private void syncLatticeAndEntities(boolean syncEnt, EntityList entities, float dotSize) {
        final float[] ex = syncEnt ? entities.x : null;
        final float[] ey = syncEnt ? entities.y : null;
        final int[] ec = syncEnt ? entities.colors : null;
        final int[] qWords = lattice.words();
        final int curView = this.viewMode;
        final float half = dotSize * 0.5f;
        final float dishW = width * 0.5f - 60f;
        final float dishH = height - 120f;
        final float cellDx = dishW / DISH_W;
        final float cellDy = dishH / DISH_H;

        EntityList.runParallel(COUNT, (wk, start, end) -> {
            for (int i = start; i < end; i++) {
                int dish = i / DISH_CELLS;
                int local = i - dish * DISH_CELLS;
                int gx = local % DISH_W;
                int gy = local / DISH_W;
                byte t = tissue[i];

                int ampX = clampI((int) ((vmem[i] + 45f) * 3f), -127, 127);
                int ampY = clampI((gCl[i] & 0xFF) - 28, -127, 127);
                int qPhase = clampI((int) (vmem[i] * 180f), -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
                int conf = clampI((int) (health[i] * 1023f), 0, 1023);
                int flags = QuantumLattice.FLAG_INITIALIZED | ((t == TISSUE_HEAD) ? QuantumLattice.FLAG_TUNNELED : 0);
                int off = i << 1;
                qWords[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (qPhase << 16);
                qWords[off + 1] = (qWords[off + 1] & 0xFFFC0000) | (conf & 0x3FF) | (flags << 15);

                if (syncEnt) {
                    if (t == TISSUE_MEDIUM) {
                        ex[i] = -200f; ey[i] = -200f; ec[i] = 0;
                        continue;
                    }
                    float dishLeft = (dish == 0) ? 40f : (width * 0.5f + 20f);
                    ex[i] = dishLeft + (gx + 0.5f) * cellDx - half;
                    ey[i] = 96f + (gy + 0.5f) * cellDy - half;

                    if (curView == VIEW_BIO) {
                        if (t == TISSUE_EYESPOT) ec[i] = 0xFF0F172A;
                        else if (t == TISSUE_HEAD) ec[i] = 0xFFF59E0B;
                        else if (t == TISSUE_TAIL) ec[i] = 0xFF92400E;
                        else ec[i] = 0xFFD97706;
                    } else if (curView == VIEW_VMEM) {
                        // DiBAC4(3) bioelectric voltage map: hyperpolarized = deep blue, depolarized = bright yellow/red
                        float vn = clampF((vmem[i] + 72f) / 62f, 0f, 1f);
                        int r = clampI((int) (vn * 255f), 20, 255);
                        int g = clampI((int) (vn * 180f + (1f - vn) * 60f), 20, 255);
                        int b = clampI((int) ((1f - vn) * 245f), 25, 255);
                        ec[i] = 0xF2000000 | (r << 16) | (g << 8) | b;
                    } else {
                        // Ion-channel CRAM adaptation map (purple -> bright cyan)
                        float ad = clampF(((gCl[i] & 0xFF) - 28 + (gPump[i] & 0xFF) - 48) / 140f, 0f, 1f);
                        int r = clampI((int) (160f * (1f - ad) + 40f * ad), 20, 255);
                        int g = clampI((int) (60f * (1f - ad) + 235f * ad), 20, 255);
                        int b = clampI((int) (180f + 75f * ad), 40, 255);
                        ec[i] = 0xF2000000 | (r << 16) | (g << 8) | b;
                    }
                }
            }
        });
    }

    private static int clampI(int v, int lo, int hi) { return Math.max(lo, Math.min(hi, v)); }
    private static float clampF(float v, float lo, float hi) { return Math.max(lo, Math.min(hi, v)); }
}
