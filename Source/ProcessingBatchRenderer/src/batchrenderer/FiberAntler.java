package batchrenderer;

import java.util.Arrays;

/**
 * 50,000-QNeuron Deer Antler "Trophic Memory" Simulator
 * (modeling Bubenik &amp; Pavlansky 1965; Lobo, Solano, Bubenik &amp; Levin 2014).
 *
 * <p>Two side-by-side antler bays (25,000 QNeurons each = 50,000 total on 1600x900):</p>
 * <ul>
 *   <li><b>Bay 0 (Left):</b> Control Antler (uninjured baseline).</li>
 *   <li><b>Bay 1 (Right):</b> Experimental Antler — notch anywhere to form a callus
 *       and fire a retrograde bioelectric pulse down into the permanent <b>Pedicle CA</b>.
 *       When the antler sheds, the Pedicle CA retains the injury coordinates and
 *       grows an <b>ectopic tine</b> at the exact notch site for ~3-5 years until
 *       pedicle cell turnover restores factory settings!</li>
 * </ul>
 */
public final class FiberAntler {

    public static final int BAY_W = 125;
    public static final int BAY_H = 200;
    public static final int BAY_CELLS = BAY_W * BAY_H; // 25,000 QNeurons per bay
    public static final int COUNT = BAY_CELLS * 2;     // 50,000 QNeurons total

    public static final int PEDICLE_Y = 172;           // permanent living base (y = 172..192)
    public static final int TIP_Y = 24;

    public static final byte TISSUE_AIR = 0;
    public static final byte TISSUE_PEDICLE = 1;
    public static final byte TISSUE_ANTLER = 2;
    public static final byte TISSUE_CALLUS = 3;
    public static final byte TISSUE_ECTOPIC = 4;

    public static final int VIEW_TISSUE = 0;
    public static final int VIEW_CA_SIGNAL = 1;

    private static final int MAX_MEMS = 4;
    private static final float TURNOVER_DECAY = 0.66f; // ~34% pedicle cell turnover/year -> fades by Year +5..6!

    private final QuantumLattice lattice;
    private final float width;
    private final float height;

    public final byte[] tissue = new byte[COUNT];
    public final float[] signalWave = new float[COUNT];

    // Permanent Pedicle CA memory traces per bay
    private final float[][] memHeight = new float[2][MAX_MEMS];   // normalized 0..1 above pedicle
    private final float[][] memSide = new float[2][MAX_MEMS];     // -1 = left, +1 = right
    private final float[][] memStrength = new float[2][MAX_MEMS]; // 0..1
    private final int[] memCount = new int[2];

    private int year = 1;
    private float growthProgress = 0.0f; // 0..1 within current season
    private boolean autoSeasons = false;
    private int viewMode = VIEW_TISSUE;
    private float lastStepMs;

    private EntityList lastSizedEntities;
    private float lastDotSize = -1f;

    public FiberAntler(QuantumLattice lattice, float width, float height) {
        if (lattice == null) throw new IllegalArgumentException("lattice must not be null");
        if (lattice.getNeuronCount() < COUNT) {
            throw new IllegalArgumentException("QuantumLattice must have >= " + COUNT + " neurons");
        }
        this.lattice = lattice;
        this.width = width;
        this.height = height;
        resetBothBays();
    }

    public void resetBothBays() {
        year = 1;
        growthProgress = 0.0f;
        Arrays.fill(tissue, TISSUE_AIR);
        Arrays.fill(signalWave, 0f);
        for (int b = 0; b < 2; b++) {
            memCount[b] = 0;
            Arrays.fill(memStrength[b], 0f);
            initPedicle(b);
        }
    }

    private void initPedicle(int bay) {
        int base = bay * BAY_CELLS;
        int cx = BAY_W / 2;
        for (int y = PEDICLE_Y; y <= 192; y++) {
            float halfW = 10f + (y - PEDICLE_Y) * 0.35f;
            for (int x = cx - 20; x <= cx + 20; x++) {
                if (Math.abs(x - cx) <= halfW) {
                    tissue[base + y * BAY_W + x] = TISSUE_PEDICLE;
                }
            }
        }
    }

    /** Notches the antler in {@code bay} at normalized height {@code hNorm in [0.15..0.85]} and side {@code -1/+1}. */
    public void notchAntler(int bay, float hNorm, float side) {
        if (bay < 0 || bay >= 2) return;
        hNorm = clampF(hNorm, 0.15f, 0.85f);
        side = (side >= 0f) ? 1f : -1f;

        // Record into Pedicle CA memory (or reinforce nearest slot)
        int slot = -1;
        for (int i = 0; i < memCount[bay]; i++) {
            if (Math.abs(memHeight[bay][i] - hNorm) < 0.10f && memSide[bay][i] == side) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            if (memCount[bay] < MAX_MEMS) slot = memCount[bay]++;
            else slot = 0;
        }
        memHeight[bay][slot] = hNorm;
        memSide[bay][slot] = side;
        memStrength[bay][slot] = 1.0f;

        // Draw visible callus & fire retrograde bioelectric pulse down to pedicle!
        int base = bay * BAY_CELLS;
        int gy = Math.round(PEDICLE_Y - hNorm * (PEDICLE_Y - TIP_Y));
        int beamX = Math.round(mainBeamX(hNorm) + side * 4f);
        for (int dy = -4; dy <= 4; dy++) {
            for (int dx = -4; dx <= 4; dx++) {
                if (dx * dx + dy * dy <= 16) {
                    int nx = clampI(beamX + dx, 1, BAY_W - 2);
                    int ny = clampI(gy + dy, TIP_Y, PEDICLE_Y - 1);
                    int idx = base + ny * BAY_W + nx;
                    if (tissue[idx] != TISSUE_AIR) {
                        tissue[idx] = TISSUE_CALLUS;
                        signalWave[idx] = 1.0f;
                    }
                }
            }
        }
        // Seed downward retrograde signal along the beam
        for (int y = gy; y <= PEDICLE_Y + 6; y++) {
            float hn = clampF((PEDICLE_Y - y) / (float) (PEDICLE_Y - TIP_Y), 0f, 1f);
            int bx = clampI(Math.round(mainBeamX(hn)), 2, BAY_W - 3);
            for (int dx = -3; dx <= 3; dx++) {
                int idx = base + y * BAY_W + bx + dx;
                if (tissue[idx] != TISSUE_AIR) signalWave[idx] = 1.0f;
            }
        }
    }

    /** Interactive scalpel/notch at screen coordinates. */
    public void notchAtScreen(float sx, float sy) {
        int bay = (sx < width * 0.5f) ? 0 : 1;
        float bayLeft = (bay == 0) ? 40f : (width * 0.5f + 20f);
        float bayW = width * 0.5f - 60f;
        float bayH = height - 120f;
        int gx = clampI((int) ((sx - bayLeft) / bayW * BAY_W), 0, BAY_W - 1);
        int gy = clampI((int) ((sy - 96f) / bayH * BAY_H), TIP_Y, PEDICLE_Y - 4);
        float hNorm = clampF((PEDICLE_Y - gy) / (float) (PEDICLE_Y - TIP_Y), 0.15f, 0.85f);
        float side = (gx >= mainBeamX(hNorm)) ? 1f : -1f;
        notchAntler(bay, hNorm, side);
    }

    /** Sheds both antlers completely, increments year, and applies pedicle cell turnover! */
    public void shedAndNextYear() {
        year++;
        growthProgress = 0.0f;
        for (int b = 0; b < 2; b++) {
            int base = b * BAY_CELLS;
            for (int y = 0; y < PEDICLE_Y; y++) {
                Arrays.fill(tissue, base + y * BAY_W, base + (y + 1) * BAY_W, TISSUE_AIR);
                Arrays.fill(signalWave, base + y * BAY_W, base + (y + 1) * BAY_W, 0f);
            }
            // Pedicle cell turnover: fresh DNA-default cells gradually replace perturbed cells
            for (int i = 0; i < memCount[b]; i++) {
                memStrength[b][i] *= TURNOVER_DECAY;
                if (memStrength[b][i] < 0.05f) memStrength[b][i] = 0f;
            }
        }
    }

    public void setAutoSeasons(boolean on) { this.autoSeasons = on; }
    public boolean isAutoSeasons() { return autoSeasons; }
    public void setViewMode(int m) { this.viewMode = m; }
    public int getViewMode() { return viewMode; }

    public int getYear() { return year; }
    public float getGrowthPct() { return growthProgress * 100f; }
    public float getLastStepMs() { return lastStepMs; }

    public float getPedicleMemPct(int bay) {
        float maxM = 0f;
        for (int i = 0; i < memCount[bay]; i++) {
            if (memStrength[bay][i] > maxM) maxM = memStrength[bay][i];
        }
        return maxM * 100f;
    }

    public int getEctopicTineCount(int bay) {
        int c = 0;
        for (int i = 0; i < memCount[bay]; i++) {
            if (memStrength[bay][i] >= 0.18f) c++;
        }
        return c;
    }

    // ==================== 50,000-QNeuron Growth & Retrograde CA Step ====================

    public void step(EntityList entities, float dotSize) {
        long t0 = System.nanoTime();

        final boolean syncEnt = (entities != null && entities.size() >= COUNT);
        if (syncEnt && (entities != lastSizedEntities || dotSize != lastDotSize)) {
            Arrays.fill(entities.width, 0, COUNT, dotSize);
            Arrays.fill(entities.height, 0, COUNT, dotSize);
            lastSizedEntities = entities;
            lastDotSize = dotSize;
        }

        if (growthProgress < 1.0f) {
            growthProgress = Math.min(1.0f, growthProgress + 0.012f);
            growAntler(0);
            growAntler(1);
        } else if (autoSeasons) {
            shedAndNextYear();
        }

        // Propagate retrograde bioelectric signal downward & decay
        for (int b = 0; b < 2; b++) {
            int base = b * BAY_CELLS;
            for (int y = BAY_H - 2; y >= TIP_Y; y--) {
                int row = base + y * BAY_W;
                for (int x = 1; x < BAY_W - 1; x++) {
                    int idx = row + x;
                    float s = signalWave[idx];
                    if (s > 0.02f) {
                        if (tissue[idx + BAY_W] != TISSUE_AIR) {
                            signalWave[idx + BAY_W] = Math.max(signalWave[idx + BAY_W], s * 0.92f);
                        }
                        signalWave[idx] = s * 0.90f;
                    } else {
                        signalWave[idx] = 0f;
                    }
                }
            }
        }

        syncLatticeAndEntities(syncEnt, entities, dotSize);
        this.lastStepMs = (System.nanoTime() - t0) * 1e-6f;
    }

    private float mainBeamX(float hNorm) {
        return BAY_W * 0.5f - 10f * (float) Math.sin(hNorm * Math.PI * 0.85f);
    }

    private void growAntler(int bay) {
        int base = bay * BAY_CELLS;
        int maxH = Math.round(PEDICLE_Y - growthProgress * (PEDICLE_Y - TIP_Y));

        // 1. Main beam
        for (int y = PEDICLE_Y - 1; y >= maxH; y--) {
            float hn = (PEDICLE_Y - y) / (float) (PEDICLE_Y - TIP_Y);
            float cx = mainBeamX(hn);
            float r = 4.5f - hn * 2.5f;
            stampCircle(base, cx, y, r, TISSUE_ANTLER);
        }

        // 2. Canonical brow & trez tines
        if (growthProgress > 0.25f) {
            growBranch(base, 0.22f, +1f, 22f * Math.min(1f, (growthProgress - 0.25f) * 2.2f), TISSUE_ANTLER);
        }
        if (growthProgress > 0.55f) {
            growBranch(base, 0.54f, +1f, 26f * Math.min(1f, (growthProgress - 0.55f) * 2.5f), TISSUE_ANTLER);
        }

        // 3. Ectopic tines from Pedicle CA memory (only if memStrength >= 0.18)!
        for (int i = 0; i < memCount[bay]; i++) {
            float str = memStrength[bay][i];
            if (str < 0.18f) continue;
            float hn = memHeight[bay][i];
            if (growthProgress > hn) {
                float len = 28f * str * Math.min(1f, (growthProgress - hn) * 3.0f);
                growBranch(base, hn, memSide[bay][i], len, TISSUE_ECTOPIC);
            }
        }
    }

    private void growBranch(int base, float hNorm, float side, float len, byte type) {
        float sx = mainBeamX(hNorm);
        float sy = PEDICLE_Y - hNorm * (PEDICLE_Y - TIP_Y);
        int steps = Math.max(1, (int) len);
        for (int s = 0; s <= steps; s++) {
            float t = s / (float) steps;
            float bx = sx + side * s * 0.92f;
            float by = sy - s * 0.55f;
            float r = 2.6f * (1f - t * 0.65f);
            stampCircle(base, bx, by, r, type);
        }
    }

    private void stampCircle(int base, float cx, float cy, float rad, byte type) {
        int rInt = (int) Math.ceil(rad);
        int icx = Math.round(cx), icy = Math.round(cy);
        for (int dy = -rInt; dy <= rInt; dy++) {
            for (int dx = -rInt; dx <= rInt; dx++) {
                if (dx * dx + dy * dy <= rad * rad) {
                    int nx = icx + dx, ny = icy + dy;
                    if (nx >= 1 && nx < BAY_W - 1 && ny >= 1 && ny < PEDICLE_Y) {
                        int idx = base + ny * BAY_W + nx;
                        if (tissue[idx] != TISSUE_CALLUS) {
                            tissue[idx] = type;
                        }
                    }
                }
            }
        }
    }

    private void syncLatticeAndEntities(boolean syncEnt, EntityList entities, float dotSize) {
        final float[] ex = syncEnt ? entities.x : null;
        final float[] ey = syncEnt ? entities.y : null;
        final int[] ec = syncEnt ? entities.colors : null;
        final int[] qWords = lattice.words();
        final int curView = this.viewMode;
        final float half = dotSize * 0.5f;
        final float bayW = width * 0.5f - 60f;
        final float bayH = height - 120f;
        final float cellDx = bayW / BAY_W;
        final float cellDy = bayH / BAY_H;

        EntityList.runParallel(COUNT, (wk, start, end) -> {
            for (int i = start; i < end; i++) {
                int bay = i / BAY_CELLS;
                int local = i - bay * BAY_CELLS;
                int gx = local % BAY_W;
                int gy = local / BAY_W;
                byte t = tissue[i];
                float sig = signalWave[i];

                int ampX = clampI((int) (sig * 127f), -127, 127);
                int ampY = clampI((t == TISSUE_ECTOPIC) ? 90 : (t == TISSUE_PEDICLE ? 40 : 0), -127, 127);
                int qPhase = clampI((int) (sig * 8000f), -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
                int conf = (t == TISSUE_AIR) ? 0 : 900;
                int flags = QuantumLattice.FLAG_INITIALIZED | ((sig > 0.2f || t == TISSUE_ECTOPIC) ? QuantumLattice.FLAG_TUNNELED : 0);
                int off = i << 1;
                qWords[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (qPhase << 16);
                qWords[off + 1] = (qWords[off + 1] & 0xFFFC0000) | (conf & 0x3FF) | (flags << 15);

                if (syncEnt) {
                    if (t == TISSUE_AIR) {
                        ex[i] = -200f; ey[i] = -200f; ec[i] = 0;
                        continue;
                    }
                    float bayLeft = (bay == 0) ? 40f : (width * 0.5f + 20f);
                    ex[i] = bayLeft + (gx + 0.5f) * cellDx - half;
                    ey[i] = 96f + (gy + 0.5f) * cellDy - half;

                    if (curView == VIEW_TISSUE) {
                        if (sig > 0.15f) ec[i] = 0xFF38BDF8;
                        else if (t == TISSUE_PEDICLE) ec[i] = 0xFF94A3B8;
                        else if (t == TISSUE_CALLUS) ec[i] = 0xFFF43F5E;
                        else if (t == TISSUE_ECTOPIC) ec[i] = 0xFFFACC15; // bright gold ectopic tine!
                        else ec[i] = 0xFFD97706;
                    } else {
                        if (sig > 0.10f) ec[i] = 0xFF38BDF8;
                        else if (t == TISSUE_PEDICLE) {
                            float pm = getPedicleMemPct(bay) * 0.01f;
                            int r = clampI((int) (60 + pm * 195), 20, 255);
                            int g = clampI((int) (90 + pm * 140), 20, 255);
                            ec[i] = 0xF0000000 | (r << 16) | (g << 8) | 180;
                        } else if (t == TISSUE_ECTOPIC) ec[i] = 0xFFFACC15;
                        else ec[i] = 0xFF334155;
                    }
                }
            }
        });
    }

    private static int clampI(int v, int lo, int hi) { return Math.max(lo, Math.min(hi, v)); }
    private static float clampF(float v, float lo, float hi) { return Math.max(lo, Math.min(hi, v)); }
}
