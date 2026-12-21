package batchrenderer;

import java.util.Arrays;

/**
 * 50,000-QNeuron Pure-Integer Particle-Life &amp; Evolutionary Biological Ecosystem
 * built on {@link QuantumLattice} and {@link FiberBrain}'s multi-hop CRAM architecture.
 *
 * <p>Every biological slot {@code i} ({@code 0 .. N-1}) IS QNeuron {@code i} inside
 * the backing {@link QuantumLattice} ({@code MAP_SHARED} 8-byte/neuron words).
 * There are {@code 13} distinct species:</p>
 * <ul>
 *   <li><b>3 Plant Species ({@code 0..2}):</b> {@code Kelp}, {@code Moss}, {@code Coral}
 *       — photosynthetic producers that harvest sunlight + mouse nutrient blooms and
 *       divide into nearby dormant slots.</li>
 *   <li><b>10 Single-Cell Motile Species ({@code 3..12}):</b> {@code Grazer}, {@code Swarmer},
 *       {@code Armored}, {@code Hunter}, {@code Viper}, {@code Omnivore}, {@code Colonial},
 *       {@code Leech}, {@code Titan}, {@code Spark} — each with a Particle-Life interaction
 *       matrix, evolvable genes ({@code speed, attack, armor, diet, metab}), and a
 *       per-species <b>O(2)-equivariant pure-integer multi-hop {@code FiberBrain}</b>
 *       ({@code 2} scalar inputs -&gt; {@code 4} hidden QNeurons ({@code 2} hops) -&gt;
 *       {@code 4} gated isotropic conductances on {@code (plant, prey, pred, kin)}).</li>
 * </ul>
 */
public final class FiberLife {

    /** Classic bioluminescent 13-species biological view. */
    public static final int VIEW_BIO = 0;
    /** QuantumLattice QNeuron phase/confidence/tunnel view. */
    public static final int VIEW_QNEURON = 1;

    public static final int NUM_PLANTS = 3;
    public static final int NUM_CELL_SPECIES = 10;
    public static final int NUM_SPECIES = NUM_PLANTS + NUM_CELL_SPECIES; // 13

    // Pure-integer O(2)-Equivariant Multi-Hop FiberBrain per species
    public static final int HID_DIM = 4;
    public static final int HOPS = 2;
    public static final int VEC_DIM = 4; // (plantVec, preyVec, predVec, kinVec)

    // Spatial neighborhood constants (tuned for 50,000 QNeurons on 1600x900 at 60 FPS!)
    public static final float DEFAULT_R = 14.0f;
    private static final int MAX_STRIP_SAMPLES = 12;
    public static final int MAX_ROCKS = 64;
    private static final int ROCK_TILE_SHIFT = 4; // 16x16 px spatial rock bitmask tiles
    private static final int ROCK_TILE_SIZE = 1 << ROCK_TILE_SHIFT;

    private static final float MAX_SPEED = 4.2f;
    private static final float MAX_SPEED2 = MAX_SPEED * MAX_SPEED;
    private static final float ACCEL_Q_SCALE = 128.0f;
    private static final float INV_ACCEL_Q_SCALE = 1.0f / ACCEL_Q_SCALE;
    private static final float DT = 1.0f;

    public static final String[] SPECIES_NAMES = {
        "Kelp", "Moss", "Coral",
        "Grazer", "Swarmer", "Armored", "Hunter", "Viper",
        "Omnivore", "Colonial", "Leech", "Titan", "Spark"
    };

    // Vivid 24-bit RGB base colors for the 13 species
    public static final int[] SPECIES_COLORS = {
        0x22C55E, // 0 Kelp (emerald)
        0x84CC16, // 1 Moss (lime)
        0xF59E0B, // 2 Coral (amber)
        0x38BDF8, // 3 Grazer (sky cyan)
        0xA78BFA, // 4 Swarmer (violet)
        0x60A5FA, // 5 Armored (cobalt)
        0xF43F5E, // 6 Hunter (crimson)
        0xFB7185, // 7 Viper (rose-red)
        0x2DD4BF, // 8 Omnivore (teal)
        0xC084FC, // 9 Colonial (orchid)
        0xF97316, // 10 Leech (orange)
        0x94A3B8, // 11 Titan (silver-slate)
        0xFDE047  // 12 Spark (electric yellow)
    };

    private final QuantumLattice lattice;
    private final int count;
    private final float width;
    private final float height;
    private final float rMax;
    private final float invR;
    private final float r2Max;
    private final float invR2;

    // Spatial hash grid (O(N) counting sort + cache-interleaved 2-array AoS layout)
    private final int gridW;
    private final int gridH;
    private final int gridCells;
    private final int[] cellCount;
    private final int[] cellStart;
    private final int[] cellCursor;
    private final int[] pCell;

    // Primary cell state arrays (public for direct sketch / test inspection)
    public final float[] px;
    public final float[] py;
    public final float[] vx;
    public final float[] vy;
    public final float[] energy;
    public final byte[] species; // 0..12, or -1 if dormant/dead
    public final byte[] flash;   // >0 on recent birth/kill flash

    // Evolvable per-cell biological genes (0..127)
    public final byte[] geneSpeed;
    public final byte[] geneAttack;
    public final byte[] geneArmor;
    public final byte[] geneDiet;      // 0 = pure herbivore, 127 = pure carnivore
    public final byte[] geneMetab;     // reproduction threshold & efficiency
    public final byte[] geneNocturnal; // 0 = diurnal (day), 127 = nocturnal (night vision)

    // Cache-interleaved spatially sorted arrays:
    //   sxy[2*i + 0..1] = (x, y)
    //   sst[4*i + 0..3] = (vx, vy, energy, packedMetaBits)
    private final float[] sxy;
    private final float[] sst;
    private final int[] sOrigIdx; // maps sorted index -> primary index
    private final byte[] sSpecies;
    private final byte[] sSpeed;
    private final byte[] sAttack;
    private final byte[] sArmor;
    private final byte[] sDiet;
    private final byte[] sMetab;
    private final byte[] sNocturnal;

    // Per-frame accumulated deltas (written by parallel workers, applied in biological pass)
    private final float[] dEnergy;
    private final int[] killerHint; // sorted index of attacker if killed
    private final int[] mateHint;   // sorted index of nearby healthy mate for crossover

    // Interactive circular rocks + O(1) 64-bit spatial tile bitmask grid
    public final float[] rockX = new float[MAX_ROCKS];
    public final float[] rockY = new float[MAX_ROCKS];
    public final float[] rockR = new float[MAX_ROCKS];
    private int rockCount;
    private final int rockGridW;
    private final int rockGridH;
    private final long[] rockTileMask;

    // Mouse nutrient / sunlight bloom & gentle stir
    private boolean mouseActive;
    private float mouseX, mouseY, mouseDx, mouseDy;
    private float mouseRadius = 95f;

    // Particle-Life 13x13 interaction matrix in Q7 [-127..127]
    private final byte[] matrix = new byte[NUM_SPECIES * NUM_SPECIES];

    // Per-species pure-integer O(2)-Equivariant Multi-Hop FiberBrain weights
    private final byte[] wSH = new byte[NUM_SPECIES * HID_DIM * 2];
    private final int[] hopSrc = new int[HID_DIM * HOPS];
    private final byte[] wHH = new byte[NUM_SPECIES * HID_DIM * HOPS];
    private final short[] phaseHid = new short[NUM_SPECIES * HID_DIM];
    private final byte[] wDir = new byte[NUM_SPECIES * VEC_DIM];
    private final byte[] wGate = new byte[NUM_SPECIES * VEC_DIM * HID_DIM];

    // Runtime settings & telemetry
    private int viewMode = VIEW_BIO;
    private boolean evolutionEnabled = true;
    private boolean autoReseed = true;
    private boolean dayNightEnabled = true;
    private float dayLight = 1.0f; // 0.0 = midnight, 1.0 = noon
    private int mutationSpeed = 3; // 1..10x Darwinian mutation & CRAM learning rate
    private long frameCount;
    private long totalBirths;
    private long totalKills;
    private long totalMutations;
    private long totalCrossbreeds;
    private int aliveCount;
    private int tunnelBurstCount;
    private float lastStepMs;
    private long rngState;

    private final int[] speciesCounts = new int[NUM_SPECIES];
    private final float[] speciesAvgAttack = new float[NUM_SPECIES];
    private final float[] speciesAvgSpeed = new float[NUM_SPECIES];
    private final int[] workerTunnels;
    private final float[][] workerTmp;

    // Dormant slot ring for fast O(1) reproduction
    private final int[] deadSlots;
    private int deadCount;

    private EntityList lastSizedEntities;
    private float lastCellSize = -1f;

    public FiberLife(QuantumLattice lattice, float width, float height) {
        this(lattice, width, height, DEFAULT_R);
    }

    public FiberLife(QuantumLattice lattice, float width, float height, float interactionRadius) {
        if (lattice == null) throw new IllegalArgumentException("lattice must not be null");
        if (width < 64f || height < 64f) throw new IllegalArgumentException("canvas too small");
        this.lattice = lattice;
        this.count = lattice.getNeuronCount();
        this.width = width;
        this.height = height;
        this.rMax = Math.max(6f, interactionRadius);
        this.invR = 1.0f / this.rMax;
        this.r2Max = this.rMax * this.rMax;
        this.invR2 = this.invR * this.invR;

        this.gridW = Math.max(1, (int) Math.ceil(width / this.rMax));
        this.gridH = Math.max(1, (int) Math.ceil(height / this.rMax));
        this.gridCells = gridW * gridH;

        this.cellCount = new int[gridCells];
        this.cellStart = new int[gridCells + 1];
        this.cellCursor = new int[gridCells];
        this.pCell = new int[count];

        this.px = new float[count];
        this.py = new float[count];
        this.vx = new float[count];
        this.vy = new float[count];
        this.energy = new float[count];
        this.species = new byte[count];
        this.flash = new byte[count];

        this.geneSpeed = new byte[count];
        this.geneAttack = new byte[count];
        this.geneArmor = new byte[count];
        this.geneDiet = new byte[count];
        this.geneMetab = new byte[count];
        this.geneNocturnal = new byte[count];

        this.sxy = new float[count * 2];
        this.sst = new float[count * 4];
        this.sOrigIdx = new int[count];
        this.sSpecies = new byte[count];
        this.sSpeed = new byte[count];
        this.sAttack = new byte[count];
        this.sArmor = new byte[count];
        this.sDiet = new byte[count];
        this.sMetab = new byte[count];
        this.sNocturnal = new byte[count];

        this.dEnergy = new float[count];
        this.killerHint = new int[count];
        this.mateHint = new int[count];
        this.deadSlots = new int[count];

        this.rockGridW = Math.max(1, ((int) Math.ceil(width) + ROCK_TILE_SIZE - 1) >>> ROCK_TILE_SHIFT);
        this.rockGridH = Math.max(1, ((int) Math.ceil(height) + ROCK_TILE_SIZE - 1) >>> ROCK_TILE_SHIFT);
        this.rockTileMask = new long[rockGridW * rockGridH];

        int workers = Math.max(1, EntityList.workerCount());
        this.workerTunnels = new int[workers];
        this.workerTmp = new float[workers][4];

        this.rngState = QuantumLattice.splitmix64(lattice.getSeed() ^ 0xB101061C5EEDL);
        initHopTopology(lattice.getSeed());
        randomizeEcosystem(lattice.getSeed() ^ 0x9E3779B97F4A7C15L);
        resetEcosystem();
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

    /** Generates a fresh Particle-Life interaction matrix + per-species FiberBrain weights. */
    public void randomizeEcosystem(long seed) {
        long st = QuantumLattice.splitmix64(seed);
        for (int a = 0; a < NUM_SPECIES; a++) {
            for (int b = 0; b < NUM_SPECIES; b++) {
                st = QuantumLattice.splitmix64(st);
                int val;
                if (a < NUM_PLANTS) {
                    // Plants gently spread into organic meadows instead of collapsing into tight balls
                    val = (a == b) ? -6 : -18;
                } else if (b < NUM_PLANTS) {
                    // Motile cells: herbivores/omnivores attracted to plants
                    val = (a == 3 || a == 4 || a == 8 || a == 9 || a == 12) ? 72 : 18;
                } else if (a == b) {
                    // Kin cohesion (strong for Colonial & Swarmer)
                    val = (a == 4 || a == 9) ? 72 : ((a == 6 || a == 7) ? -18 : 26);
                } else {
                    val = (int) ((st >>> 32) % 161L) - 80;
                }
                matrix[a * NUM_SPECIES + b] = (byte) clampI(val, -127, 127);
            }
        }

        // Initialize per-species pure-integer FiberBrain weights
        for (int s = 0; s < NUM_SPECIES; s++) {
            int shOff = s * HID_DIM * 2;
            for (int i = 0; i < HID_DIM * 2; i++) {
                st = QuantumLattice.splitmix64(st);
                wSH[shOff + i] = (byte) ((int) ((st >>> 32) % 65L) - 32);
            }
            int hhOff = s * HID_DIM * HOPS;
            for (int i = 0; i < HID_DIM * HOPS; i++) {
                st = QuantumLattice.splitmix64(st);
                wHH[hhOff + i] = (byte) ((int) ((st >>> 32) % 41L) - 20);
            }
            int phOff = s * HID_DIM;
            for (int j = 0; j < HID_DIM; j++) {
                st = QuantumLattice.splitmix64(st);
                phaseHid[phOff + j] = (short) ((int) ((st >>> 32) % 257L) - 128);
            }
            int dOff = s * VEC_DIM;
            // Ecologically sensible priors: seek plants/prey, avoid predators, mild kin cohesion
            wDir[dOff]     = (byte) (s < NUM_PLANTS ? 8 : (s == 6 || s == 7 ? 10 : 42));  // plantVec
            wDir[dOff + 1] = (byte) (s < NUM_PLANTS ? 0 : (s == 6 || s == 7 ? 56 : 24));  // preyVec
            wDir[dOff + 2] = (byte) (s < NUM_PLANTS ? 0 : -46);                           // predVec (flee!)
            wDir[dOff + 3] = (byte) (s < NUM_PLANTS ? 18 : (s == 9 || s == 4 ? 36 : 12)); // kinVec

            int gOff = s * VEC_DIM * HID_DIM;
            for (int i = 0; i < VEC_DIM * HID_DIM; i++) {
                st = QuantumLattice.splitmix64(st);
                wGate[gOff + i] = (byte) ((int) ((st >>> 32) % 33L) - 16);
            }
        }
        rngState = st;
    }

    // ==================== Ecosystem Presets ====================

    /** Preset 1: Balanced Primordial Soup — all 13 species mixed across the tank. */
    public void resetEcosystem() {
        resetCounts();
        long st = QuantumLattice.splitmix64(rngState ^ 0x1111222233334444L);
        int activeTarget = (int) (count * 0.72f); // leave 28% dormant slots for births!
        for (int i = 0; i < count; i++) {
            st = QuantumLattice.splitmix64(st);
            if (i < activeTarget) {
                float x = 16f + ((st >>> 16) & 0xFFFFL) * ((width - 32f) / 65536f);
                st = QuantumLattice.splitmix64(st);
                float y = 16f + ((st >>> 16) & 0xFFFFL) * ((height - 32f) / 65536f);
                int sp = pickInitialSpecies(i, activeTarget);
                spawnCell(i, sp, x, y, 0f, 0f);
            } else {
                species[i] = -1;
                energy[i] = 0f;
                px[i] = -100f;
                py[i] = -100f;
            }
        }
        rngState = st;
        rebuildDeadSlots();
    }

    /** Preset 2: Reef Garden — lush plant beds in the center-bottom, predators patrolling outside. */
    public void resetGarden() {
        resetCounts();
        long st = QuantumLattice.splitmix64(rngState ^ 0x5555666677778888L);
        int activeTarget = (int) (count * 0.72f);
        for (int i = 0; i < count; i++) {
            st = QuantumLattice.splitmix64(st);
            if (i < activeTarget) {
                int sp = pickInitialSpecies(i, activeTarget);
                float ang = ((st >>> 16) & 0xFFFFL) * (6.2831853f / 65536f);
                st = QuantumLattice.splitmix64(st);
                float rad = (float) Math.sqrt(((st >>> 16) & 0xFFFFL) / 65536.0);
                float rx = (sp < NUM_PLANTS) ? (rad * 260f) : (180f + rad * 260f);
                float ry = (sp < NUM_PLANTS) ? (rad * 220f) : (140f + rad * 240f);
                float x = clampF(width * 0.5f + (float) Math.cos(ang) * rx, 16f, width - 16f);
                float y = clampF(height * 0.5f + (float) Math.sin(ang) * ry, 16f, height - 16f);
                spawnCell(i, sp, x, y, 0f, 0f);
            } else {
                species[i] = -1;
                energy[i] = 0f;
                px[i] = -100f;
                py[i] = -100f;
            }
        }
        rngState = st;
        rebuildDeadSlots();
    }

    /** Preset 3: Gladiator Arena — 10 motile species in outer ring, 3 plant islands in center. */
    public void resetArena() {
        resetCounts();
        long st = QuantumLattice.splitmix64(rngState ^ 0x9999AAAABBBBCCCCL);
        int activeTarget = (int) (count * 0.72f);
        for (int i = 0; i < count; i++) {
            st = QuantumLattice.splitmix64(st);
            if (i < activeTarget) {
                int sp = pickInitialSpecies(i, activeTarget);
                float x, y;
                if (sp < NUM_PLANTS) {
                    float cx = width * (0.28f + 0.22f * sp);
                    float cy = height * 0.50f;
                    float ang = ((st >>> 16) & 0xFFFFL) * (6.2831853f / 65536f);
                    st = QuantumLattice.splitmix64(st);
                    float rad = ((st >>> 16) & 0xFFFFL) * (110f / 65536f);
                    x = clampF(cx + (float) Math.cos(ang) * rad, 16f, width - 16f);
                    y = clampF(cy + (float) Math.sin(ang) * rad, 16f, height - 16f);
                } else {
                    float ang = (sp - NUM_PLANTS) * (6.2831853f / NUM_CELL_SPECIES)
                              + (((st >>> 16) & 0xFFFFL) / 65536f - 0.5f) * 0.45f;
                    st = QuantumLattice.splitmix64(st);
                    float rad = 260f + ((st >>> 16) & 0xFFFFL) * (150f / 65536f);
                    x = clampF(width * 0.5f + (float) Math.cos(ang) * rad * 1.45f, 16f, width - 16f);
                    y = clampF(height * 0.5f + (float) Math.sin(ang) * rad * 0.9f, 16f, height - 16f);
                }
                spawnCell(i, sp, x, y, 0f, 0f);
            } else {
                species[i] = -1;
                energy[i] = 0f;
                px[i] = -100f;
                py[i] = -100f;
            }
        }
        rngState = st;
        rebuildDeadSlots();
    }

    /** Preset 4: Symmetric Rings — tests zero-drift parity & concentric predator-prey waves. */
    public void resetRings() {
        resetCounts();
        long st = QuantumLattice.splitmix64(rngState ^ 0xDDDDEEEEFFFF0000L);
        int activeTarget = (int) (count * 0.72f);
        for (int i = 0; i < count; i++) {
            st = QuantumLattice.splitmix64(st);
            if (i < activeTarget) {
                int sp = pickInitialSpecies(i, activeTarget);
                float ang = ((st >>> 16) & 0xFFFFL) * (6.2831853f / 65536f);
                float ringR = 50f + sp * 28f;
                float x = clampF(width * 0.5f + (float) Math.cos(ang) * ringR * 1.45f, 16f, width - 16f);
                float y = clampF(height * 0.5f + (float) Math.sin(ang) * ringR * 0.95f, 16f, height - 16f);
                spawnCell(i, sp, x, y, 0f, 0f);
            } else {
                species[i] = -1;
                energy[i] = 0f;
                px[i] = -100f;
                py[i] = -100f;
            }
        }
        rngState = st;
        rebuildDeadSlots();
    }

    private int pickInitialSpecies(int idx, int total) {
        // ~42% plants (3 species), ~58% motile cells (10 species)
        int plantCutoff = (total * 42) / 100;
        if (idx < plantCutoff) {
            return idx % NUM_PLANTS;
        }
        return NUM_PLANTS + ((idx - plantCutoff) % NUM_CELL_SPECIES);
    }

    private void spawnCell(int i, int sp, float x, float y, float ivx, float ivy) {
        species[i] = (byte) sp;
        px[i] = x;
        py[i] = y;
        vx[i] = ivx;
        vy[i] = ivy;
        energy[i] = (sp < NUM_PLANTS) ? 0.65f : 0.80f;
        flash[i] = 0;
        initSpeciesGenes(i, sp);
    }

    private void initSpeciesGenes(int i, int sp) {
        // Baseline archetype genes per species (0..127), then free to evolve!
        switch (sp) {
            case 0: case 1: case 2: // Plants (Coral glows at night!)
                geneSpeed[i] = 4; geneAttack[i] = 0; geneArmor[i] = 18; geneDiet[i] = 0; geneMetab[i] = 64;
                geneNocturnal[i] = (byte) (sp == 2 ? 100 : 20);
                break;
            case 3: // Grazer (diurnal herd herbivore)
                geneSpeed[i] = 74; geneAttack[i] = 20; geneArmor[i] = 35; geneDiet[i] = 10; geneMetab[i] = 74;
                geneNocturnal[i] = 22;
                break;
            case 4: // Swarmer (nocturnal herbivore/omnivore)
                geneSpeed[i] = 98; geneAttack[i] = 32; geneArmor[i] = 22; geneDiet[i] = 28; geneMetab[i] = 82;
                geneNocturnal[i] = 96;
                break;
            case 5: // Armored (diurnal tank)
                geneSpeed[i] = 46; geneAttack[i] = 48; geneArmor[i] = 104; geneDiet[i] = 40; geneMetab[i] = 58;
                geneNocturnal[i] = 28;
                break;
            case 6: // Hunter (diurnal apex carnivore)
                geneSpeed[i] = 88; geneAttack[i] = 102; geneArmor[i] = 54; geneDiet[i] = 114; geneMetab[i] = 64;
                geneNocturnal[i] = 24;
                break;
            case 7: // Viper (nocturnal ambush carnivore)
                geneSpeed[i] = 104; geneAttack[i] = 94; geneArmor[i] = 34; geneDiet[i] = 108; geneMetab[i] = 72;
                geneNocturnal[i] = 106;
                break;
            case 8: // Omnivore (twilight generalist)
                geneSpeed[i] = 68; geneAttack[i] = 54; geneArmor[i] = 60; geneDiet[i] = 58; geneMetab[i] = 70;
                geneNocturnal[i] = 60;
                break;
            case 9: // Colonial (twilight colonial herbivore)
                geneSpeed[i] = 58; geneAttack[i] = 42; geneArmor[i] = 74; geneDiet[i] = 24; geneMetab[i] = 78;
                geneNocturnal[i] = 56;
                break;
            case 10: // Leech (nocturnal parasite-carnivore)
                geneSpeed[i] = 84; geneAttack[i] = 76; geneArmor[i] = 38; geneDiet[i] = 96; geneMetab[i] = 68;
                geneNocturnal[i] = 100;
                break;
            case 11: // Titan (diurnal juggernaut)
                geneSpeed[i] = 38; geneAttack[i] = 92; geneArmor[i] = 116; geneDiet[i] = 86; geneMetab[i] = 50;
                geneNocturnal[i] = 18;
                break;
            default: // 12 Spark (nocturnal sprinter herbivore)
                geneSpeed[i] = 112; geneAttack[i] = 42; geneArmor[i] = 26; geneDiet[i] = 18; geneMetab[i] = 86;
                geneNocturnal[i] = 104;
                break;
        }
    }

    private void resetCounts() {
        frameCount = 0;
        totalBirths = 0;
        totalKills = 0;
        totalMutations = 0;
        totalCrossbreeds = 0;
    }

    private void rebuildDeadSlots() {
        int dc = 0;
        for (int i = 0; i < count; i++) {
            if (species[i] < 0) deadSlots[dc++] = i;
        }
        deadCount = dc;
    }

    // ==================== Rocks & Mouse Bloom ====================

    private void rebuildRockGrid() {
        Arrays.fill(rockTileMask, 0L);
        final int rgw = rockGridW;
        final int rgh = rockGridH;
        for (int r = 0; r < rockCount; r++) {
            float rx = rockX[r];
            float ry = rockY[r];
            float rad = rockR[r] + 12.0f;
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

    public void setMouseBloom(boolean active, float x, float y, float dx, float dy) {
        this.mouseActive = active;
        this.mouseX = x;
        this.mouseY = y;
        this.mouseDx = clampF(dx, -20f, 20f);
        this.mouseDy = clampF(dy, -20f, 20f);
    }

    public float getMouseRadius() { return mouseRadius; }
    public void setViewMode(int viewMode) { this.viewMode = viewMode; }
    public int getViewMode() { return viewMode; }
    public void setEvolutionEnabled(boolean enabled) { this.evolutionEnabled = enabled; }
    public boolean isEvolutionEnabled() { return evolutionEnabled; }
    public void setAutoReseed(boolean enabled) { this.autoReseed = enabled; }
    public boolean isAutoReseed() { return autoReseed; }
    public void setMutationSpeed(int speed) { this.mutationSpeed = clampI(speed, 1, 10); }
    public int getMutationSpeed() { return mutationSpeed; }
    public void setDayNightEnabled(boolean enabled) { this.dayNightEnabled = enabled; if (!enabled) this.dayLight = 1.0f; }
    public boolean isDayNightEnabled() { return dayNightEnabled; }
    public float getDayLight() { return dayLight; }

    public int getCount() { return count; }
    public int getAliveCount() { return aliveCount; }
    public long getFrameCount() { return frameCount; }
    public long getTotalBirths() { return totalBirths; }
    public long getTotalKills() { return totalKills; }
    public long getTotalMutations() { return totalMutations; }
    public long getTotalCrossbreeds() { return totalCrossbreeds; }
    public int getTunnelBurstCount() { return tunnelBurstCount; }
    public float getLastStepMs() { return lastStepMs; }
    public int[] getSpeciesCounts() { return speciesCounts; }
    public float[] getSpeciesAvgAttack() { return speciesAvgAttack; }
    public float[] getSpeciesAvgSpeed() { return speciesAvgSpeed; }

    // ==================== Pure-Integer O(2)-Equivariant FiberBrain ====================

    private static int symShift5(int x) { return (x + ((x >> 31) & 31)) >> 5; }
    private static int symShift6(int x) { return (x + ((x >> 31) & 63)) >> 6; }
    private static int symShift7(int x) { return (x + ((x >> 31) & 127)) >> 7; }

    private int evalSpeciesBrainPacked(int sp, int s0, int s1,
                                       int vx0, int vy0, int vx1, int vy1,
                                       int vx2, int vy2, int vx3, int vy3) {
        int shOff = sp * 8;
        int hhOff = sp * 8;
        int phOff = sp * 4;
        int dOff = sp * 4;
        int gOff = sp * 16;

        int h0 = QuantumLattice.intTanh64Fast(symShift6(wSH[shOff] * s0 + wSH[shOff + 1] * s1)
                + symShift5(phaseHid[phOff]));
        int h1 = QuantumLattice.intTanh64Fast(symShift6(wSH[shOff + 2] * s0 + wSH[shOff + 3] * s1
                + wHH[hhOff + 2] * h0 + wHH[hhOff + 3] * h0) + symShift5(phaseHid[phOff + 1]));
        int h2s0 = (hopSrc[4] == 0) ? h0 : h1;
        int h2s1 = (hopSrc[5] == 0) ? h0 : h1;
        int h2 = QuantumLattice.intTanh64Fast(symShift6(wSH[shOff + 4] * s0 + wSH[shOff + 5] * s1
                + wHH[hhOff + 4] * h2s0 + wHH[hhOff + 5] * h2s1) + symShift5(phaseHid[phOff + 2]));
        int h3s0 = (hopSrc[6] == 0) ? h0 : ((hopSrc[6] == 1) ? h1 : h2);
        int h3s1 = (hopSrc[7] == 0) ? h0 : ((hopSrc[7] == 1) ? h1 : h2);
        int h3 = QuantumLattice.intTanh64Fast(symShift6(wSH[shOff + 6] * s0 + wSH[shOff + 7] * s1
                + wHH[hhOff + 6] * h3s0 + wHH[hhOff + 7] * h3s1) + symShift5(phaseHid[phOff + 3]));

        int c0 = clampI(wDir[dOff] + symShift7(wGate[gOff] * h0 + wGate[gOff + 1] * h1
                + wGate[gOff + 2] * h2 + wGate[gOff + 3] * h3), -127, 127);
        int c1 = clampI(wDir[dOff + 1] + symShift7(wGate[gOff + 4] * h0 + wGate[gOff + 5] * h1
                + wGate[gOff + 6] * h2 + wGate[gOff + 7] * h3), -127, 127);
        int c2 = clampI(wDir[dOff + 2] + symShift7(wGate[gOff + 8] * h0 + wGate[gOff + 9] * h1
                + wGate[gOff + 10] * h2 + wGate[gOff + 11] * h3), -127, 127);
        int c3 = clampI(wDir[dOff + 3] + symShift7(wGate[gOff + 12] * h0 + wGate[gOff + 13] * h1
                + wGate[gOff + 14] * h2 + wGate[gOff + 15] * h3), -127, 127);

        int axQ8 = clampI(symShift6(c0 * vx0 + c1 * vx1 + c2 * vx2 + c3 * vx3), -512, 512);
        int ayQ8 = clampI(symShift6(c0 * vy0 + c1 * vy1 + c2 * vy2 + c3 * vy3), -512, 512);
        return (axQ8 & 0xFFFF) | (ayQ8 << 16);
    }

    // ==================== O(N) Spatial Grid ====================

    private void buildSpatialGrid() {
        Arrays.fill(cellCount, 0);
        final int gw = this.gridW;
        final int gw1 = gw - 1;
        final int gh1 = this.gridH - 1;
        final float ih = this.invR;
        final int n = this.count;

        for (int i = 0; i < n; i++) {
            if (species[i] < 0) {
                pCell[i] = -1;
                continue;
            }
            int cx = clampI((int) (px[i] * ih), 0, gw1);
            int cy = clampI((int) (py[i] * ih), 0, gh1);
            int cell = cy * gw + cx;
            pCell[i] = cell;
            cellCount[cell]++;
        }

        int sum = 0;
        for (int c = 0; c < gridCells; c++) {
            cellStart[c] = sum;
            cellCursor[c] = sum;
            sum += cellCount[c];
        }
        cellStart[gridCells] = sum;
        this.aliveCount = sum;

        for (int i = 0; i < n; i++) {
            int cell = pCell[i];
            if (cell < 0) continue;
            int dst = cellCursor[cell]++;
            int d2 = dst << 1;
            int d4 = dst << 2;
            sxy[d2] = px[i];
            sxy[d2 + 1] = py[i];
            sst[d4] = vx[i];
            sst[d4 + 1] = vy[i];
            sst[d4 + 2] = energy[i];
            sst[d4 + 3] = 0f;
            sOrigIdx[dst] = i;
            sSpecies[dst] = species[i];
            sSpeed[dst] = geneSpeed[i];
            sAttack[dst] = geneAttack[i];
            sArmor[dst] = geneArmor[i];
            sDiet[dst] = geneDiet[i];
            sMetab[dst] = geneMetab[i];
            sNocturnal[dst] = geneNocturnal[i];
        }
    }

    // ==================== Full 50,000-QNeuron Ecosystem Step ====================

    public void step(EntityList entities, float cellSize) {
        long t0 = System.nanoTime();

        if (dayNightEnabled) {
            dayLight = 0.5f + 0.5f * (float) Math.cos(frameCount * (2.0 * Math.PI / 1200.0));
        }

        buildSpatialGrid();

        final int active = this.aliveCount;
        final boolean syncEnt = (entities != null && entities.size() >= count);
        if (syncEnt && (entities != lastSizedEntities || cellSize != lastCellSize)) {
            Arrays.fill(entities.width, 0, count, cellSize);
            Arrays.fill(entities.height, 0, count, cellSize);
            lastSizedEntities = entities;
            lastCellSize = cellSize;
        }

        if (active > 0) {
            Arrays.fill(dEnergy, 0, active, 0f);
            Arrays.fill(killerHint, 0, active, -1);
            Arrays.fill(mateHint, 0, active, -1);

            EntityList.runParallel(active, (w, start, end) ->
                    stepActiveSlice(w, start, end));
        }

        // Sequential biological resolution: energy, births, kills, evolution, auto-reseed, EntityList sync
        resolveBiologyAndSync(active, syncEnt, entities, cellSize);

        this.frameCount++;
        this.lastStepMs = (System.nanoTime() - t0) * 1e-6f;
    }

    private void stepActiveSlice(int workerIdx, int start, int end) {
        final int gw = this.gridW;
        final int gw1 = gw - 1;
        final int gh1 = this.gridH - 1;
        final float ir = this.invR;
        final float rr2 = this.r2Max;
        final float iR2 = this.invR2;

        final float[] lsxy = this.sxy;
        final float[] lsst = this.sst;
        final int[] lcs = this.cellStart;
        final byte[] lSp = this.sSpecies;
        final byte[] lAtk = this.sAttack;
        final byte[] lArm = this.sArmor;
        final byte[] lDiet = this.sDiet;
        final byte[] lMetab = this.sMetab;
        final byte[] lSpd = this.sSpeed;
        final byte[] lNoct = this.sNocturnal;
        final float curDayLight = this.dayLight;
        final byte[] mat = this.matrix;
        final float[] ldE = this.dEnergy;
        final int[] lKill = this.killerHint;
        final int[] lMate = this.mateHint;
        final int[] qWords = lattice.words();

        final int nRocks = this.rockCount;
        final long[] lRockTiles = this.rockTileMask;
        final int rgw = this.rockGridW;
        final int rgh = this.rockGridH;
        final boolean mAct = this.mouseActive;
        final float mX = this.mouseX;
        final float mY = this.mouseY;
        final float mDx = this.mouseDx;
        final float mDy = this.mouseDy;
        final float mRad = this.mouseRadius;
        final float mRad2 = mRad * mRad;

        final float minB = 4f;
        final float maxX = this.width - 4f;
        final float maxY = this.height - 4f;
        final float[] tmp = this.workerTmp[workerIdx];

        // Sunlight patch phase (gentle drifting photosynthesis)
        final float sunPhase = this.frameCount * 0.015f;
        int localTunnels = 0;

        for (int si = start; si < end; si++) {
            int i2 = si << 1;
            int i4 = si << 2;
            float xi = lsxy[i2];
            float yi = lsxy[i2 + 1];
            float vxi = lsst[i4];
            float vyi = lsst[i4 + 1];
            float ei = lsst[i4 + 2];

            int sp = lSp[si];
            boolean isPlant = (sp < NUM_PLANTS);
            int myAtk = lAtk[si] & 0xFF;
            int myArm = lArm[si] & 0xFF;
            int myDiet = lDiet[si] & 0xFF;
            int myMetab = lMetab[si] & 0xFF;
            int mySpd = lSpd[si] & 0xFF;
            int myNoct = lNoct[si] & 0xFF;
            boolean nearGlow = false;

            int cx = clampI((int) (xi * ir), 0, gw1);
            int cy = clampI((int) (yi * ir), 0, gh1);
            int x0 = Math.max(0, cx - 1);
            int x1 = Math.min(gw1, cx + 1);
            int y0 = Math.max(0, cy - 1);
            int y1 = Math.min(gh1, cy + 1);

            float plX = 0f, plY = 0f;
            float pyX = 0f, pyY = 0f;
            float pdX = 0f, pdY = 0f;
            float knX = 0f, knY = 0f;
            float plFx = 0f, plFy = 0f;
            int nCount = 0;
            float energyDelta = 0f;
            int bestAttacker = -1;
            int bestMate = -1;
            float worstHit = 0f;

            int matRow = sp * NUM_SPECIES;

            for (int ny = y0; ny <= y1; ny++) {
                int rowOff = ny * gw;
                int cs = lcs[rowOff + x0];
                int ce = lcs[rowOff + x1 + 1];
                int cn = ce - cs;
                if (cn <= 0) continue;
                int stride = (cn > MAX_STRIP_SAMPLES) ? ((cn + MAX_STRIP_SAMPLES - 1) / MAX_STRIP_SAMPLES) : 1;
                int sj0 = (stride == 1) ? cs : (cs + (si % stride));

                for (int sj = sj0; sj < ce; sj += stride) {
                    if (sj == si) continue;
                    int j2 = sj << 1;
                    float dx = lsxy[j2] - xi;
                    float dy = lsxy[j2 + 1] - yi;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < rr2 && d2 > 1e-4f) {
                        nCount++;
                        float distNorm2 = d2 * iR2; // (d/R)^2 in (0..1)
                        float invD = ir / (float) Math.sqrt(distNorm2 + 1e-4f);
                        float ux = dx * invD;
                        float uy = dy * invD;
                        int spJ = lSp[sj];

                        // Particle-Life force: short-range hard-core repulsion + mid-range matrix force
                        float f;
                        if (distNorm2 < 0.08f) {
                            f = -1.35f * (1.0f - distNorm2 * 12.5f);
                        } else {
                            float attr = mat[matRow + spJ] * (1.0f / 127.0f);
                            float mid = 1.0f - Math.abs(2.0f * (float) Math.sqrt(distNorm2) - 1.28f);
                            f = attr * Math.max(0f, mid) * 0.55f;
                        }
                        plFx += ux * f;
                        plFy += uy * f;

                        if (!isPlant) {
                            if (spJ == 2) nearGlow = true; // Bioluminescent Coral illuminates nearby cells!
                            if (spJ < NUM_PLANTS) {
                                plX += ux;
                                plY += uy;
                                // Grazing on plants when close (pure carnivores myDiet > 80 get 0 plant energy!)
                                if (distNorm2 < 0.22f && myDiet <= 80) {
                                    float herb = (80 - myDiet) * (1.0f / 80.0f);
                                    energyDelta += 0.032f * herb;
                                }
                            } else if (spJ == sp) {
                                knX += ux;
                                knY += uy;
                                if (distNorm2 < 0.28f && lsst[(sj << 2) + 2] > 0.75f) {
                                    bestMate = sj;
                                }
                            } else {
                                int jAtk = lAtk[sj] & 0xFF;
                                int jArm = lArm[sj] & 0xFF;
                                int jDiet = lDiet[sj] & 0xFF;
                                if (distNorm2 < 0.28f && bestMate < 0
                                        && lsst[(sj << 2) + 2] > 0.75f
                                        && Math.abs(myDiet - jDiet) < 35) {
                                    bestMate = sj; // cross-species hybrid mate!
                                }
                                if (myAtk > jArm * 0.70f) {
                                    pyX += ux;
                                    pyY += uy;
                                } else {
                                    pdX += ux;
                                    pdY += uy;
                                }
                                // Close combat & rewarding predation (with >=50% shared-gene anti-cannibalism & energy conservation!)
                                if (distNorm2 < 0.22f) {
                                    int shared = 0;
                                    if (Math.abs(mySpd - (lSpd[sj] & 0xFF)) <= 24) shared++;
                                    if (Math.abs(myAtk - jAtk) <= 24) shared++;
                                    if (Math.abs(myArm - jArm) <= 24) shared++;
                                    if (Math.abs(myDiet - jDiet) <= 24) shared++;
                                    if (Math.abs(myMetab - (lMetab[sj] & 0xFF)) <= 24) shared++;
                                    if (Math.abs(myNoct - (lNoct[sj] & 0xFF)) <= 24) shared++;
                                    if (shared < 3) {
                                        float dmgDealt = (myAtk * 0.00085f) / (1.0f + jArm * 0.012f);
                                        float dmgTaken = (jAtk * 0.00085f) / (1.0f + myArm * 0.012f);
                                        float carn = myDiet * (1.0f / 127.0f);
                                        energyDelta += dmgDealt * (0.30f + 0.45f * carn) - dmgTaken;
                                        if (dmgTaken > worstHit) {
                                            worstHit = dmgTaken;
                                            bestAttacker = sj;
                                        }
                                    }
                                }
                            }
                        } else if (spJ >= NUM_PLANTS && distNorm2 < 0.22f) {
                            // Plant gets grazed by non-carnivore motile cell
                            if ((lDiet[sj] & 0xFF) <= 80) {
                                energyDelta -= 0.0022f;
                            }
                        }
                    }
                }
            }

            float ax = plFx * 0.25f;
            float ay = plFy * 0.25f;

            // Smooth inward wall repulsion so cells/plants don't clump along screen edges
            final float wallMargin = 48.0f;
            if (xi < wallMargin) ax += (wallMargin - xi) * 0.012f;
            else if (xi > maxX - wallMargin) ax -= (xi - (maxX - wallMargin)) * 0.012f;
            if (yi < wallMargin) ay += (wallMargin - yi) * 0.012f;
            else if (yi > maxY - wallMargin) ay -= (yi - (maxY - wallMargin)) * 0.012f;

            if (!isPlant) {
                float noct = myNoct * (1.0f / 127.0f);
                float locLight = Math.max(curDayLight, nearGlow ? 0.85f : 0f);
                float visEff = clampF(1.0f - Math.abs(locLight - (1.0f - noct)) * 1.15f, 0.18f, 1.0f);

                int s0 = clampI((int) ((ei - 0.5f) * 120f), -127, 127);
                int s1 = clampI(nCount * 10 - 60, -127, 127);
                int packed = evalSpeciesBrainPacked(sp, s0, s1,
                        quantQ7(plX * 28f), quantQ7(plY * 28f),
                        quantQ7(pyX * 28f), quantQ7(pyY * 28f),
                        quantQ7(pdX * 28f), quantQ7(pdY * 28f),
                        quantQ7(knX * 28f), quantQ7(knY * 28f));

                float speedScale = (0.45f + (mySpd * (1.0f / 127.0f)) * 0.85f) * (0.45f + 0.55f * visEff);
                if (myDiet < 55 && (pdX != 0f || pdY != 0f)) {
                    speedScale *= 1.25f; // Herbivore evasion burst when predator is near!
                }
                ax += ((short) packed) * INV_ACCEL_Q_SCALE * 0.65f * speedScale;
                ay += (packed >> 16) * INV_ACCEL_Q_SCALE * 0.65f * speedScale;

                // Carnivores pay steeper hunger cost so they crash when prey is scarce (Lotka-Volterra!)
                float carnCost = (myDiet > 75) ? ((myDiet - 75) * 0.000045f) : 0f;
                energyDelta -= 0.0010f + (mySpd * 0.000007f) + (myArm * 0.000004f) + carnCost;
            } else {
                // Plant photosynthesis (sunlight wave + dayLight + crowding self-regulation)
                float sun = (0.25f + 0.75f * curDayLight) * (0.65f + 0.35f * (float) Math.sin(xi * 0.008f + sunPhase));
                if (nCount > 7) {
                    energyDelta -= 0.0020f;
                } else {
                    energyDelta += 0.0085f * sun - 0.0006f;
                }
            }

            float nvx = vxi + ax * DT;
            float nvy = vyi + ay * DT;

            if (mAct) {
                float mdx = xi - mX;
                float mdy = yi - mY;
                float md2 = mdx * mdx + mdy * mdy;
                if (md2 < mRad2 && md2 > 1e-4f) {
                    float md = (float) Math.sqrt(md2);
                    float falloff = 1.0f - md / mRad;
                    float f2 = falloff * falloff;
                    if (isPlant) energyDelta += 0.035f * falloff;
                    else {
                        energyDelta += 0.010f * falloff;
                        nvx += mDx * f2 * 0.45f;
                        nvy += mDy * f2 * 0.45f;
                    }
                }
            }

            float drag = isPlant ? 0.72f : 0.88f;
            nvx *= drag;
            nvy *= drag;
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

            if (x < minB) { x = minB; nvx = Math.max(nvx, -nvx * 0.5f); }
            else if (x > maxX) { x = maxX; nvx = Math.min(nvx, -nvx * 0.5f); }
            if (y < minB) { y = minB; nvy = Math.max(nvy, -nvy * 0.5f); }
            else if (y > maxY) { y = maxY; nvy = Math.min(nvy, -nvy * 0.5f); }

            int orig = sOrigIdx[si];
            px[orig] = x;
            py[orig] = y;
            vx[orig] = nvx;
            vy[orig] = nvy;
            ldE[si] = energyDelta;
            lKill[si] = bestAttacker;
            lMate[si] = bestMate;

            // Commit live QNeuron state to QuantumLattice
            int ampX = clampI((int) (nvx * 28f), -127, 127);
            int ampY = clampI((int) (nvy * 28f), -127, 127);
            int qPhase = clampI((int) ((ei - 0.5f) * 3200f),
                    -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
            int conf = clampI((int) (ei * 600f), 0, 1023);
            boolean tunneled = (sp2 > 4.5f) || (ei > 1.15f);
            if (tunneled) localTunnels++;
            int flags = QuantumLattice.FLAG_INITIALIZED | (tunneled ? QuantumLattice.FLAG_TUNNELED : 0);

            int off = orig << 1;
            qWords[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (qPhase << 16);
            qWords[off + 1] = (qWords[off + 1] & 0xFFFC0000) | (conf & 0x3FF) | (flags << 15);
        }
        workerTunnels[workerIdx] = localTunnels;
    }

    private void resolveBiologyAndSync(int active, boolean syncEnt, EntityList entities, float cellSize) {
        final int maxPlants = (int) (count * 0.20f); // 10,000 max plants
        final int maxMotile = (int) (count * 0.30f); // 15,000 max motile -> <=25k alive = locked 60 FPS!
        int curPlants = 0;
        int curMotile = 0;
        for (int s = 0; s < NUM_PLANTS; s++) curPlants += speciesCounts[s];
        for (int s = NUM_PLANTS; s < NUM_SPECIES; s++) curMotile += speciesCounts[s];

        Arrays.fill(speciesCounts, 0);
        Arrays.fill(speciesAvgAttack, 0f);
        Arrays.fill(speciesAvgSpeed, 0f);

        long st = rngState;
        for (int si = 0; si < active; si++) {
            int orig = sOrigIdx[si];
            int sp = species[orig];
            if (sp < 0) continue;

            float e = energy[orig] + dEnergy[si];
            if (flash[orig] > 0) flash[orig]--;

            if (e <= 0f) {
                // Cell dies
                species[orig] = -1;
                energy[orig] = 0f;
                px[orig] = -100f;
                py[orig] = -100f;
                if (deadCount < count) deadSlots[deadCount++] = orig;
                if (sp >= NUM_PLANTS && killerHint[si] >= 0) {
                    totalKills++;
                    int kOrig = sOrigIdx[killerHint[si]];
                    if (species[kOrig] >= 0) {
                        energy[kOrig] = Math.min(energy[kOrig] + 0.18f, 1.65f);
                        flash[kOrig] = 6;
                    }
                }
                continue;
            }

            boolean isPlant = (sp < NUM_PLANTS);
            float reproThresh = isPlant ? 1.15f : (1.10f + (127 - (geneMetab[orig] & 0xFF)) * 0.003f);
            boolean canDivide = isPlant ? (curPlants < maxPlants) : (curMotile < maxMotile);
            if (e >= reproThresh && deadCount > 0 && canDivide) {
                // Mitosis / division into a dormant slot!
                int child = deadSlots[--deadCount];
                e *= 0.50f;
                st = QuantumLattice.splitmix64(st);
                float spread = isPlant ? 36f : 10f;
                float ox = (((st >>> 16) & 0xFFL) / 256f - 0.5f) * spread;
                float oy = (((st >>> 24) & 0xFFL) / 256f - 0.5f) * spread;
                species[child] = (byte) sp;
                px[child] = clampF(px[orig] + ox, 6f, width - 6f);
                py[child] = clampF(py[orig] + oy, 6f, height - 6f);
                vx[child] = vx[orig];
                vy[child] = vy[orig];
                energy[child] = e;
                flash[child] = 5;
                flash[orig] = 4;
                lattice.words()[(child << 1) + 1] |= (QuantumLattice.FLAG_INITIALIZED << 15);
                if (isPlant) curPlants++; else curMotile++;

                if (evolutionEnabled) {
                    int mIdx = (!isPlant && mateHint[si] >= 0) ? sOrigIdx[mateHint[si]] : -1;
                    if (mIdx >= 0 && species[mIdx] >= 0) {
                        st = crossoverAndMutate(orig, mIdx, child, sp, st);
                        flash[child] = 7;
                        totalCrossbreeds++;
                    } else {
                        st = inheritAndMutate(orig, child, sp, st);
                    }
                } else {
                    geneSpeed[child] = geneSpeed[orig];
                    geneAttack[child] = geneAttack[orig];
                    geneArmor[child] = geneArmor[orig];
                    geneDiet[child] = geneDiet[orig];
                    geneMetab[child] = geneMetab[orig];
                    geneNocturnal[child] = geneNocturnal[orig];
                }
                totalBirths++;
            }

            energy[orig] = Math.min(e, 1.65f);
            speciesCounts[sp]++;
            speciesAvgAttack[sp] += (geneAttack[orig] & 0xFF);
            speciesAvgSpeed[sp] += (geneSpeed[orig] & 0xFF);
        }

        // Auto-reseed extinct/endangered species so the ecosystem stays diverse
        if (autoReseed && (frameCount % 20 == 0)) {
            for (int sp = 0; sp < NUM_SPECIES; sp++) {
                int minFloor = (sp < NUM_PLANTS) ? 40 : 18;
                while (speciesCounts[sp] < minFloor) {
                    int slot = -1;
                    if (deadCount > 0) {
                        slot = deadSlots[--deadCount];
                    } else if (sp >= NUM_PLANTS) {
                        // Replace a random plant slot if tank is completely full
                        for (int tries = 0; tries < 16; tries++) {
                            st = QuantumLattice.splitmix64(st);
                            int cand = (int) ((st >>> 16) % count);
                            if (cand < 0) cand += count;
                            if (species[cand] >= 0 && species[cand] < NUM_PLANTS) {
                                speciesCounts[species[cand]]--;
                                slot = cand;
                                break;
                            }
                        }
                    }
                    if (slot < 0) break;
                    st = QuantumLattice.splitmix64(st);
                    float x = 24f + ((st >>> 16) & 0xFFFFL) * ((width - 48f) / 65536f);
                    st = QuantumLattice.splitmix64(st);
                    float y = 24f + ((st >>> 16) & 0xFFFFL) * ((height - 48f) / 65536f);
                    spawnCell(slot, sp, x, y, 0f, 0f);
                    flash[slot] = 6;
                    lattice.words()[(slot << 1) + 1] |= (QuantumLattice.FLAG_INITIALIZED << 15);
                    speciesCounts[sp]++;
                }
            }
        }
        rngState = st;

        int aliveNow = 0;
        for (int sp = 0; sp < NUM_SPECIES; sp++) {
            aliveNow += speciesCounts[sp];
            if (speciesCounts[sp] > 0) {
                speciesAvgAttack[sp] /= speciesCounts[sp];
                speciesAvgSpeed[sp] /= speciesCounts[sp];
            }
        }
        this.aliveCount = aliveNow;

        int totTunnels = 0;
        for (int t : workerTunnels) totTunnels += t;
        this.tunnelBurstCount = totTunnels;

        if (syncEnt) {
            final float[] ex = entities.x;
            final float[] ey = entities.y;
            final int[] ec = entities.colors;
            final float half = cellSize * 0.5f;
            final int curView = this.viewMode;
            final int[] qWords = lattice.words();

            for (int i = 0; i < count; i++) {
                int sp = species[i];
                if (sp < 0) {
                    ex[i] = -200f;
                    ey[i] = -200f;
                    ec[i] = 0x00000000;
                    continue;
                }
                ex[i] = px[i] - half;
                ey[i] = py[i] - half;
                if (curView == VIEW_BIO) {
                    if (flash[i] > 0) {
                        ec[i] = 0xFFF8FAFC;
                    } else if (sp == 2 && dayLight < 0.45f) {
                        // Bioluminescent Coral glows bright warm gold in the dark!
                        ec[i] = 0xFFFBBF24;
                    } else {
                        int base = SPECIES_COLORS[sp];
                        float bright = clampF(0.45f + energy[i] * 0.55f, 0.35f, 1.0f);
                        int r = Math.min(255, (int) (((base >> 16) & 0xFF) * bright));
                        int g = Math.min(255, (int) (((base >> 8) & 0xFF) * bright));
                        int b = Math.min(255, (int) ((base & 0xFF) * bright));
                        ec[i] = 0xEE000000 | (r << 16) | (g << 8) | b;
                    }
                } else {
                    int w0 = qWords[i << 1];
                    int ampX = (byte) (w0 & 0xFF);
                    int ampY = (byte) ((w0 >> 8) & 0xFF);
                    int r = clampI(70 + ampX * 2, 20, 255);
                    int g = clampI(120 + (int) (energy[i] * 80f), 25, 255);
                    int b = clampI(165 + ampY * 2, 40, 255);
                    ec[i] = 0xEA000000 | (r << 16) | (g << 8) | b;
                }
            }
        }
    }

    private long crossoverAndMutate(int p1, int p2, int child, int sp, long st) {
        st = QuantumLattice.splitmix64(st);
        geneSpeed[child]  = mutateGene(((st & 1L) != 0L) ? geneSpeed[p1] : geneSpeed[p2], st);
        st = QuantumLattice.splitmix64(st);
        geneAttack[child] = mutateGene(((st & 1L) != 0L) ? geneAttack[p1] : geneAttack[p2], st);
        st = QuantumLattice.splitmix64(st);
        geneArmor[child]  = mutateGene(((st & 1L) != 0L) ? geneArmor[p1] : geneArmor[p2], st);
        st = QuantumLattice.splitmix64(st);
        geneDiet[child]   = clampDietForSpecies(sp, mutateGene(((st & 1L) != 0L) ? geneDiet[p1] : geneDiet[p2], st) & 0xFF);
        st = QuantumLattice.splitmix64(st);
        geneMetab[child]  = mutateGene(((st & 1L) != 0L) ? geneMetab[p1] : geneMetab[p2], st);
        st = QuantumLattice.splitmix64(st);
        geneNocturnal[child] = mutateGene(((st & 1L) != 0L) ? geneNocturnal[p1] : geneNocturnal[p2], st);

        // Accelerated CRAM evolutionary reinforcement on FiberBrain + Particle-Life matrix
        if ((st & 0x3L) == 0L) {
            int dOff = sp * VEC_DIM + (int) ((st >>> 8) & 3L);
            int step = 1 + (mutationSpeed >> 1);
            int delta = ((st & 16L) != 0L) ? step : -step;
            wDir[dOff] = (byte) clampI(wDir[dOff] + delta, -127, 127);
            totalMutations++;
        }
        return st;
    }

    private long inheritAndMutate(int parent, int child, int sp, long st) {
        geneSpeed[child] = mutateGene(geneSpeed[parent], st);
        st = QuantumLattice.splitmix64(st);
        geneAttack[child] = mutateGene(geneAttack[parent], st);
        st = QuantumLattice.splitmix64(st);
        geneArmor[child] = mutateGene(geneArmor[parent], st);
        st = QuantumLattice.splitmix64(st);
        geneDiet[child] = clampDietForSpecies(sp, mutateGene(geneDiet[parent], st) & 0xFF);
        st = QuantumLattice.splitmix64(st);
        geneMetab[child] = mutateGene(geneMetab[parent], st);
        st = QuantumLattice.splitmix64(st);
        geneNocturnal[child] = mutateGene(geneNocturnal[parent], st);

        // Online CRAM evolutionary reinforcement on the species' FiberBrain
        if ((st & 0x3L) == 0L) {
            int dOff = sp * VEC_DIM + (int) ((st >>> 8) & 3L);
            int step = 1 + (mutationSpeed >> 1);
            int delta = ((st & 16L) != 0L) ? step : -step;
            wDir[dOff] = (byte) clampI(wDir[dOff] + delta, -127, 127);
            totalMutations++;
        }
        return st;
    }

    private static byte clampDietForSpecies(int sp, int diet) {
        if (sp < NUM_PLANTS) return 0;
        if (sp == 3 || sp == 4 || sp == 9 || sp == 12) return (byte) clampI(diet, 0, 45);   // Strict Herbivores
        if (sp == 5 || sp == 8)                        return (byte) clampI(diet, 46, 80);  // Omnivores
        return (byte) clampI(diet, 85, 127);                                                // Strict Carnivores
    }

    private byte mutateGene(byte g, long st) {
        int v = g & 0xFF;
        int span = 3 + mutationSpeed * 2; // 1x -> +-5, 3x -> +-9, 10x -> +-23
        if ((st & 0x1L) == 0L) {
            int delta = (int) ((st >>> 8) % (span * 2L + 1L)) - span;
            v = clampI(v + delta, 0, 127);
            totalMutations++;
        }
        return (byte) v;
    }

    private void resolveRocks(long rMask, float x, float y, float nvx, float nvy, float[] out) {
        while (rMask != 0L) {
            int r = Long.numberOfTrailingZeros(rMask);
            rMask &= (rMask - 1L);
            float rx = x - rockX[r];
            float ry = y - rockY[r];
            float rad = rockR[r] + 2.0f;
            float d2 = rx * rx + ry * ry;
            if (d2 < rad * rad) {
                float d = (d2 > 1e-6f) ? (float) Math.sqrt(d2) : 0.001f;
                float invD = 1.0f / d;
                float nx = rx * invD;
                float ny = ry * invD;
                x = rockX[r] + nx * rad;
                y = rockY[r] + ny * rad;
                float vn = nvx * nx + nvy * ny;
                if (vn < 0f) {
                    nvx = (nvx - 1.45f * vn * nx) * 0.92f;
                    nvy = (nvy - 1.45f * vn * ny) * 0.92f;
                }
            }
        }
        out[0] = x;
        out[1] = y;
        out[2] = nvx;
        out[3] = nvy;
    }

    private static int quantQ7(float v) {
        int q = (v >= 0f) ? (int) (v + 0.5f) : -(int) (0.5f - v);
        return Math.max(-127, Math.min(127, q));
    }

    private static int clampI(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static float clampF(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
