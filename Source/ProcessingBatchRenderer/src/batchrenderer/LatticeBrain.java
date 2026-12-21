package batchrenderer;

/**
 * An interconnected, pure-integer CRAM Quantum Lattice brain carved out of a
 * {@link QuantumLattice} neuron slice ({@code base .. base + size - 1}).
 *
 * <p>Modelled on the CRAM-QLattice v9 / PICA-1 architecture: every QNeuron in
 * the slice receives a deterministic, slot-independent multi-input sensory
 * projection (linear + pairwise bilinear interaction) and exchanges signals
 * across {@code 4} lateral inter-neuron fibers during {@code mixSteps} anchored
 * CRAM relaxation passes. All dynamic amplitudes ({@code ampX, ampY}),
 * confidence, and evolvable genes ({@code phaseAmp, bias, fw0, fw1}) live
 * directly in {@link QuantumLattice#words()} (8 bytes per neuron):</p>
 * <ul>
 *   <li>{@code phaseAmp} ({@code [-16000..16000]}): 16-bit CRAM basin readout weight</li>
 *   <li>{@code bias} ({@code [-8..7]}): neuron firing threshold</li>
 *   <li>{@code fw0} ({@code [-4..3]}): sensory X-channel gain (never zero-kills)</li>
 *   <li>{@code fw1} ({@code [-4..3]}): pairwise Y-channel &amp; lateral coupling weight</li>
 * </ul>
 *
 * <p>Because sensory and lateral fiber topology depends only on
 * {@code (lattice.getSeed(), localIndex)} and never on {@code base}, copying
 * genes between any two slots preserves the exact learned behavior. Distinct
 * brains touch disjoint neuron ranges and private scratch buffers, so they can
 * be stepped concurrently from different threads.</p>
 */
public final class LatticeBrain {
    private static final int LAT_FIBERS = 4;

    private final QuantumLattice lattice;
    private final int base, size, inputCount, outputCount;
    private final float[] inputs;
    private final int[] inQ;
    private final float[] outputs;
    private final int[] outAcc;
    private final int[] anchorX;
    private final int[] anchorY;
    private final int[] curAmpX;
    private final int[] curAmpY;

    // Slot-independent deterministic receptive fields & lateral fibers
    private final byte[] inWX;       // [size * inputCount] in [-127..127]
    private final byte[] inWY;       // [size * inputCount] in [-127..127]
    private final short[] inBiasX;   // [size]
    private final short[] inBiasY;   // [size]
    private final int[] pairA;       // [size]
    private final int[] pairB;       // [size]
    private final byte[] pairSign;   // [size] in {-1, +1}
    private final int[] latSrc;      // [size * LAT_FIBERS]
    private final byte[] latW;       // [size * LAT_FIBERS] in [-64..64]

    private int mixSteps = 3;
    private long rngState;

    /**
     * Snapshot of a {@link LatticeBrain}'s evolvable genes (safe to hold across
     * generation slot-reuse in roulette-wheel or tournament GAs).
     */
    public static final class Genome {
        public final int size;
        public final short[] phaseAmp;
        public final byte[] bias;
        public final byte[] fw0;
        public final byte[] fw1;

        public Genome(int size) {
            this.size = size;
            this.phaseAmp = new short[size];
            this.bias = new byte[size];
            this.fw0 = new byte[size];
            this.fw1 = new byte[size];
        }

        public Genome copy() {
            Genome g = new Genome(size);
            System.arraycopy(phaseAmp, 0, g.phaseAmp, 0, size);
            System.arraycopy(bias, 0, g.bias, 0, size);
            System.arraycopy(fw0, 0, g.fw0, 0, size);
            System.arraycopy(fw1, 0, g.fw1, 0, size);
            return g;
        }

        /** Pure-integer bounded mutation matching per-gene mutation probability {@code rate}. */
        public void mutate(float rate, long seed) {
            long st = seed;
            long thresh = (long) (Math.max(0f, Math.min(1f, rate)) * 4294967296.0);
            for (int j = 0; j < size; j++) {
                st = QuantumLattice.splitmix64(st);
                if ((st & 0xFFFFFFFFL) < thresh) {
                    long h = QuantumLattice.splitmix64(st ^ 0x1111L);
                    int delta = QuantumLattice.intGaussianStep(h, 2400);
                    if (delta == 0) delta = ((h & 1L) == 0) ? 256 : -256;
                    phaseAmp[j] = (short) QuantumLattice.clamp(phaseAmp[j] + delta,
                            -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
                }
                st = QuantumLattice.splitmix64(st);
                if ((st & 0xFFFFFFFFL) < thresh) {
                    bias[j] = (byte) QuantumLattice.clamp(bias[j] + (((st >>> 32) & 1L) == 0 ? 1 : -1), -8, 7);
                }
                st = QuantumLattice.splitmix64(st);
                if ((st & 0xFFFFFFFFL) < thresh) {
                    fw0[j] = (byte) QuantumLattice.clamp(fw0[j] + (((st >>> 32) & 1L) == 0 ? 1 : -1), -4, 3);
                }
                st = QuantumLattice.splitmix64(st);
                if ((st & 0xFFFFFFFFL) < thresh) {
                    fw1[j] = (byte) QuantumLattice.clamp(fw1[j] + (((st >>> 32) & 1L) == 0 ? 1 : -1), -4, 3);
                }
            }
        }
    }

    public LatticeBrain(QuantumLattice lattice, int base, int size, int inputCount, int outputCount) {
        if (lattice == null) throw new IllegalArgumentException("lattice must not be null");
        if (inputCount < 1 || outputCount < 1) {
            throw new IllegalArgumentException("inputCount and outputCount must be >= 1");
        }
        if (size < Math.max(inputCount, outputCount)) {
            throw new IllegalArgumentException("size must be >= max(inputCount, outputCount)");
        }
        if (base < 0 || (long) base + size > lattice.getNeuronCount()) {
            throw new IndexOutOfBoundsException("Brain range [" + base + ", " + ((long) base + size)
                    + ") out of bounds for " + lattice.getNeuronCount());
        }
        this.lattice = lattice;
        this.base = base;
        this.size = size;
        this.inputCount = inputCount;
        this.outputCount = outputCount;
        this.inputs = new float[inputCount];
        this.inQ = new int[inputCount];
        this.outputs = new float[outputCount];
        this.outAcc = new int[outputCount];
        this.anchorX = new int[size];
        this.anchorY = new int[size];
        this.curAmpX = new int[size];
        this.curAmpY = new int[size];

        this.inWX = new byte[size * inputCount];
        this.inWY = new byte[size * inputCount];
        this.inBiasX = new short[size];
        this.inBiasY = new short[size];
        this.pairA = new int[size];
        this.pairB = new int[size];
        this.pairSign = new byte[size];
        this.latSrc = new int[size * LAT_FIBERS];
        this.latW = new byte[size * LAT_FIBERS];

        final long seed = lattice.getSeed();
        this.rngState = QuantumLattice.splitmix64(seed ^ ((long) (base + 1) * QuantumLattice.GOLDEN64));

        // Build slot-independent sensory receptive fields & lateral fibers
        for (int j = 0; j < size; j++) {
            long h = QuantumLattice.splitmix64(seed ^ ((long) j * QuantumLattice.GOLDEN64) ^ 0x4C415432L);
            int sumWX = 0;
            int sumWY = 0;
            // Reserve one bias-anchor neuron per output (j < outputCount) so every output
            // has a clean, smooth evolvable baseline offset via phaseAmp.
            boolean isBiasAnchor = (j < outputCount);
            for (int i = 0; i < inputCount; i++) {
                h = QuantumLattice.splitmix64(h);
                int wx = (int) ((h & 0xFFL) - 128);
                if (wx == -128) wx = -127;
                int wy = (int) (((h >>> 8) & 0xFFL) - 128);
                if (wy == -128) wy = -127;
                if (isBiasAnchor) {
                    wx >>= 2;
                    wy >>= 2;
                }
                inWX[j * inputCount + i] = (byte) wx;
                inWY[j * inputCount + i] = (byte) wy;
                sumWX += wx;
                sumWY += wy;
            }
            h = QuantumLattice.splitmix64(h);
            int jitterX = (int) ((h & 0x7FL) - 64);
            int jitterY = (int) (((h >>> 8) & 0x7FL) - 64);
            // Center hyperplanes across [0, 1] inputs (while still spanning [-1, 1] cleanly)
            inBiasX[j] = (short) (isBiasAnchor ? 96 : (-(sumWX >> 1) + jitterX));
            inBiasY[j] = (short) (-(sumWY >> 1) + jitterY);

            int pa = (int) (((h >>> 16) & 0xFFFFL) % inputCount);
            int pb = (inputCount == 1) ? 0 : (pa + 1 + (int) (((h >>> 32) & 0xFFFFL) % (inputCount - 1))) % inputCount;
            pairA[j] = pa;
            pairB[j] = pb;
            pairSign[j] = (byte) (((h >>> 48) & 1L) == 0 ? 1 : -1);

            for (int k = 0; k < LAT_FIBERS; k++) {
                h = QuantumLattice.splitmix64(h);
                int src;
                if (size == 1) {
                    src = 0;
                } else if (k < 2 && j > 0) {
                    // Two feed-forward lateral fibers from earlier neurons
                    src = (int) ((h >>> 8) % j);
                } else {
                    // Two ring/lattice fibers across the whole group
                    src = (j + 1 + (int) ((h >>> 8) % (size - 1))) % size;
                }
                latSrc[j * LAT_FIBERS + k] = src;
                int lw = (int) (((h >>> 24) & 0x7FL) - 64);
                latW[j * LAT_FIBERS + k] = (byte) lw;
            }
        }
    }

    public int getInputCount() { return inputCount; }
    public int getOutputCount() { return outputCount; }
    public int getSize() { return size; }
    public int getBase() { return base; }
    public void setMixSteps(int n) { this.mixSteps = Math.max(1, n); }

    /** Sets input {@code i}; clamped to {@code [-1..1]}. */
    public void setInput(int i, float v) {
        inputs[i] = v < -1f ? -1f : (v > 1f ? 1f : v);
    }

    /** Copies up to {@code inputCount} values from {@code v} into the inputs. */
    public void setInputs(float[] v) {
        for (int i = 0; i < inputCount && i < v.length; i++) setInput(i, v[i]);
    }

    /** Clears transient activation amplitudes while preserving all genes. */
    public void resetState() {
        lattice.resetSliceState(base, size);
    }

    /** Randomizes all evolvable genes ({@code phaseAmp, bias, fw0, fw1}) in this brain's slice. */
    public void randomize(long seed) {
        int[] w = lattice.words();
        long st = QuantumLattice.splitmix64(seed);
        for (int j = 0; j < size; j++) {
            st = QuantumLattice.splitmix64(st);
            int phase = (int) (st % (2L * QuantumLattice.PHASE_CLAMP + 1L));
            if (phase < 0) phase += (2 * QuantumLattice.PHASE_CLAMP + 1);
            phase -= QuantumLattice.PHASE_CLAMP;
            int bias = (int) ((st >>> 20) & 0xFL) - 8;
            int fw0 = (int) ((st >>> 24) & 0x7L) - 4;
            int fw1 = (int) ((st >>> 28) & 0x7L) - 4;
            QuantumLattice.setNeuronGenes(w, (base + j) * QuantumLattice.NEURON_INTS, phase, bias, fw0, fw1);
        }
    }

    /** Copies all evolvable genes from {@code other} into this brain and resets state. */
    public void copyFrom(LatticeBrain other) {
        if (other == null || other.size != this.size) {
            throw new IllegalArgumentException("Incompatible LatticeBrain size");
        }
        int[] srcW = other.lattice.words();
        int[] dstW = this.lattice.words();
        for (int j = 0; j < size; j++) {
            int sOff = (other.base + j) * QuantumLattice.NEURON_INTS;
            int dOff = (this.base + j) * QuantumLattice.NEURON_INTS;
            int phase = (short) (srcW[sOff] >> 16);
            int w1s = srcW[sOff + 1];
            int bias = (w1s << 10) >> 28;
            int fw0 = (w1s << 7) >> 29;
            int fw1 = (w1s << 4) >> 29;
            QuantumLattice.setNeuronGenes(dstW, dOff, phase, bias, fw0, fw1);
        }
    }

    /** Particulate locus-wise crossover from two parents into this brain. */
    public void crossoverFrom(LatticeBrain parentA, LatticeBrain parentB, long seed) {
        if (parentA == null || parentB == null || parentA.size != size || parentB.size != size) {
            throw new IllegalArgumentException("Incompatible LatticeBrain parents");
        }
        int[] aW = parentA.lattice.words();
        int[] bW = parentB.lattice.words();
        int[] dW = this.lattice.words();
        long st = QuantumLattice.splitmix64(seed);
        for (int j = 0; j < size; j++) {
            st = QuantumLattice.splitmix64(st);
            int aOff = (parentA.base + j) * QuantumLattice.NEURON_INTS;
            int bOff = (parentB.base + j) * QuantumLattice.NEURON_INTS;
            int phase = (short) (((st & 1L) == 0 ? aW[aOff] : bW[bOff]) >> 16);
            int bias = ((((st & 2L) == 0 ? aW[aOff + 1] : bW[bOff + 1]) << 10) >> 28);
            int fw0 = ((((st & 4L) == 0 ? aW[aOff + 1] : bW[bOff + 1]) << 7) >> 29);
            int fw1 = ((((st & 8L) == 0 ? aW[aOff + 1] : bW[bOff + 1]) << 4) >> 29);
            QuantumLattice.setNeuronGenes(dW, (base + j) * QuantumLattice.NEURON_INTS, phase, bias, fw0, fw1);
        }
    }

    /** Mutates this brain's genes in place with per-gene probability {@code rate}. */
    public void mutate(float rate) {
        rngState = QuantumLattice.splitmix64(rngState ^ System.nanoTime());
        mutate(rate, rngState);
    }

    /** Deterministic pure-integer mutation with per-gene probability {@code rate}. */
    public void mutate(float rate, long seed) {
        Genome g = snapshot();
        g.mutate(rate, seed);
        load(g);
    }

    /** Exports this brain's genes into an independent {@link Genome} snapshot. */
    public Genome snapshot() {
        int[] w = lattice.words();
        Genome g = new Genome(size);
        for (int j = 0; j < size; j++) {
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            g.phaseAmp[j] = (short) (w[off] >> 16);
            int w1 = w[off + 1];
            g.bias[j] = (byte) ((w1 << 10) >> 28);
            g.fw0[j] = (byte) ((w1 << 7) >> 29);
            g.fw1[j] = (byte) ((w1 << 4) >> 29);
        }
        return g;
    }

    /** Loads a {@link Genome} snapshot into this brain's lattice slice and resets state. */
    public void load(Genome g) {
        if (g == null || g.size != size) {
            throw new IllegalArgumentException("Incompatible Genome size");
        }
        int[] w = lattice.words();
        for (int j = 0; j < size; j++) {
            QuantumLattice.setNeuronGenes(w, (base + j) * QuantumLattice.NEURON_INTS,
                    g.phaseAmp[j], g.bias[j], g.fw0[j], g.fw1[j]);
        }
    }

    /**
     * Runs {@code mixSteps} interconnected pure-integer CRAM lattice passes and
     * refreshes outputs.
     *
     * @param reward integer reinforcement (0 = pure inference; non-zero = Hebbian
     *               CRAM plasticity on the winning output basin)
     * @return the output array in {@code (-1..1)} (valid until the next call)
     */
    public float[] think(int reward) {
        final int[] w = lattice.words();
        final int temp = lattice.getCramTemp();

        // Quantize inputs to exact Q7 integers [-127..127]
        for (int i = 0; i < inputCount; i++) {
            inQ[i] = QuantumLattice.clamp(Math.round(inputs[i] * 127f), -127, 127);
        }

        final boolean fastTanh = (temp == 64);

        // Pass 0: crisp sensory + pairwise bilinear + feed-forward lateral collapse (zero lag)
        for (int j = 0; j < size; j++) {
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            int w1 = w[off + 1];
            int bias = (w1 << 10) >> 28;
            int fw0 = (w1 << 7) >> 29;
            int fw1 = (w1 << 4) >> 29;

            int rowIn = j * inputCount;
            int dotX = 0;
            int dotY = 0;
            for (int i = 0; i < inputCount; i++) {
                int x = inQ[i];
                dotX += inWX[rowIn + i] * x;
                dotY += inWY[rowIn + i] * x;
            }
            int sX = (dotX >> 7) + inBiasX[j];
            int pair = pairSign[j] * ((inQ[pairA[j]] * inQ[pairB[j]]) >> 7);
            int sY = (dotY >> 7) + pair + inBiasY[j];

            // Non-zero gain modulation from fw0/fw1 + evolvable threshold from bias
            int fieldX = ((sX * (8 + fw0)) >> 3) + (bias << 3);
            int fieldY = ((sY * (8 + fw1)) >> 3) - (bias << 2);

            // Feed-forward lateral fibers (k = 0, 1 connect to earlier neurons < j)
            if (j > 0) {
                int rowLat = j * LAT_FIBERS;
                int s0 = latSrc[rowLat];
                int s1 = latSrc[rowLat + 1];
                int latX = (latW[rowLat] * curAmpX[s0] + latW[rowLat + 1] * curAmpX[s1]) >> 7;
                int latY = (latW[rowLat] * curAmpY[s0] + latW[rowLat + 1] * curAmpY[s1]) >> 7;
                fieldX += latX >> 1;
                fieldY += latY >> 1;
            }

            anchorX[j] = fieldX;
            anchorY[j] = fieldY;
            curAmpX[j] = fastTanh ? QuantumLattice.intTanh64Fast(fieldX) : QuantumLattice.intTanh128(fieldX, temp);
            curAmpY[j] = fastTanh ? QuantumLattice.intTanh64Fast(fieldY) : QuantumLattice.intTanh128(fieldY, temp);
        }

        // Extra CRAM anchored lateral relaxation passes (Draft-v2.md §5.2 style: 75% anchor + 25% lateral)
        for (int s = 1; s < mixSteps; s++) {
            for (int j = 0; j < size; j++) {
                int rowLat = j * LAT_FIBERS;
                int latX = 0;
                int latY = 0;
                for (int k = 0; k < LAT_FIBERS; k++) {
                    int src = latSrc[rowLat + k];
                    int lw = latW[rowLat + k];
                    latX += lw * curAmpX[src];
                    latY += lw * curAmpY[src];
                }
                int fieldX = ((anchorX[j] * 3) >> 2) + (latX >> 9);
                int fieldY = ((anchorY[j] * 3) >> 2) + (latY >> 9);
                curAmpX[j] = fastTanh ? QuantumLattice.intTanh64Fast(fieldX) : QuantumLattice.intTanh128(fieldX, temp);
                curAmpY[j] = fastTanh ? QuantumLattice.intTanh64Fast(fieldY) : QuantumLattice.intTanh128(fieldY, temp);
            }
        }

        // Commit final amplitudes to mmap lattice words & compute multi-output CRAM basin readout
        for (int o = 0; o < outputCount; o++) outAcc[o] = 0;
        for (int j = 0; j < size; j++) {
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            int w0 = w[off];
            int w1 = w[off + 1];
            int ampX = curAmpX[j];
            int ampY = curAmpY[j];
            int phaseAmp = (short) (w0 >> 16);
            int fw0 = (w1 << 7) >> 29;
            int fw1 = (w1 << 4) >> 29;

            int mag = (ampX < 0 ? -ampX : ampX) + (ampY < 0 ? -ampY : ampY);
            int halfStep = (mag <= 12) ? 1 : 0;
            int conf = halfStep != 0 ? (mag * 42) : Math.min(1023, 512 + ((mag - 12) << 2));
            w[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (phaseAmp << 16);
            w[off + 1] = (w1 & 0xFFFC0000) | (conf & 0x3FF) | ((QuantumLattice.FLAG_INITIALIZED | halfStep) << 15);

            int oA = j % outputCount;
            int weightA = phaseAmp + ((fw0 * 2 + 1) << 8);
            outAcc[oA] += (weightA * ampX) >> 10;

            int oB = (outputCount == 1) ? 0 : (j + 1 + (j / outputCount)) % outputCount;
            outAcc[oB] += ((fw1 * 2 + 1) * ampY) >> 1;
        }

        int outScale = 256 * Math.max(1, size / outputCount);
        for (int o = 0; o < outputCount; o++) {
            int z = outAcc[o];
            outputs[o] = z / (float) (Math.abs(z) + outScale);
        }

        // Optional online CRAM Hebbian plasticity on winning action basin when reward != 0
        if (reward != 0) {
            int winner = argmax();
            for (int j = 0; j < size; j++) {
                int off = (base + j) * QuantumLattice.NEURON_INTS;
                int w0 = w[off];
                int ampX = (byte) (w0 & 0xFF);
                int phaseAmp = (short) (w0 >> 16);
                int oA = j % outputCount;
                int dir = (oA == winner) ? reward : -(reward >> 1);
                if (dir != 0 && ampX != 0) {
                    int delta = (dir * ampX) >> 2;
                    int newPhase = QuantumLattice.clamp(phaseAmp + delta,
                            -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
                    w[off] = (w0 & 0xFFFF) | (newPhase << 16);
                }
            }
        }
        return outputs;
    }

    /** Index of the largest output from the last {@link #think} call. */
    public int argmax() {
        int best = 0;
        for (int o = 1; o < outputCount; o++) if (outputs[o] > outputs[best]) best = o;
        return best;
    }

    public float getOutput(int o) { return outputs[o]; }
}
