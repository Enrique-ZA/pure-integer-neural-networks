package batchrenderer;

/**
 * An interconnected, multi-fiber pure-integer CRAM Quantum Lattice brain carved
 * out of a {@link QuantumLattice} neuron slice ({@code base .. base + size - 1}).
 *
 * <p>Directly modelled on the CRAM-QLattice v9 multi-fiber QNeuron
 * ({@code fiber_dst[K]} / {@code fiber_w[K]} + 16-bit {@code phase_amp} basin
 * readout weights) and PICA-1 pure-integer anchored relaxation loops:</p>
 * <pre>
 *   group layout:  [ inputs | hidden ... | outputs ]
 *   inputs  : neurons 0 .. inputs-1        clean Q7 sensory encoding (no lag/bias corruption)
 *   hidden  : inputs .. size-outputs-1     K Q7 weighted fibers ([-127..127]) + threshold + phaseAmp readout
 *   outputs : last `outputs` neurons       K direct Q7 fibers + collective CRAM basin readout from all hidden
 * </pre>
 *
 * <p>Wiring is feed-forward and slot-independent (derived from
 * {@code (lattice.getSeed(), localIndex)}, never {@code base}), so copying
 * genes and fiber weights across slots preserves the exact learned behavior.
 * Hidden neurons connect to all inputs without waste when
 * {@code fibers >= inputCount} plus distinct earlier hidden neurons for
 * multi-hop depth. Extra {@code mixSteps > 1} perform anchored CRAM relaxation
 * (75% sensory anchor + 25% multi-fiber update) without cross-frame lag.</p>
 *
 * <p>Distinct brains touch disjoint neuron ranges and private arrays, so
 * different brains may be stepped concurrently from different threads.</p>
 */
public final class FiberBrain {
    public static final int MIN_WEIGHT = -127;
    public static final int MAX_WEIGHT = 127;

    private final QuantumLattice lattice;
    private final int base, size, inputCount, outputCount, fibers;
    private final int[] source;     // [neuron * fibers + k] -> local source neuron
    private final byte[] weight;    // [neuron * fibers + k] -> signed Q7 weight [-127..127]
    private final float[] inputs;
    private final float[] outputs;
    private final int[] anchorX;
    private final int[] anchorY;
    private final int[] hiddenBiasCache;
    private final int[] curAmpX;
    private final int[] curAmpY;
    private final int[] outAcc;
    private int[] weightAcc;        // lazy Q15 master accumulator for smooth pure-integer learning
    private int[] hidErr;           // lazy scratch buffer for pure-integer hidden credit assignment
    private int[] outErrBuf;        // lazy scratch buffer for output errors in Q8
    private int[] headProbRaw;      // lazy scratch buffer for Boltzmann softmax
    private int mixSteps = 3;
    private long rngState;

    /**
     * Snapshot of a {@link FiberBrain}'s complete evolvable state (both neuron
     * genes and all Q7 fiber weights), safe to hold across generation slot reuse.
     */
    public static final class Genome {
        public final int size;
        public final int fibers;
        public final short[] phaseAmp;
        public final byte[] bias;
        public final byte[] fw0;
        public final byte[] fw1;
        public final byte[] weights;

        public Genome(int size, int fibers) {
            this.size = size;
            this.fibers = fibers;
            this.phaseAmp = new short[size];
            this.bias = new byte[size];
            this.fw0 = new byte[size];
            this.fw1 = new byte[size];
            this.weights = new byte[size * fibers];
        }

        public Genome copy() {
            Genome g = new Genome(size, fibers);
            System.arraycopy(phaseAmp, 0, g.phaseAmp, 0, size);
            System.arraycopy(bias, 0, g.bias, 0, size);
            System.arraycopy(fw0, 0, g.fw0, 0, size);
            System.arraycopy(fw1, 0, g.fw1, 0, size);
            System.arraycopy(weights, 0, g.weights, 0, weights.length);
            return g;
        }

        /** Pure-integer bounded Gaussian mutation with per-gene probability {@code rate}. */
        public void mutate(float rate, long seed) {
            long st = seed;
            long thresh = (long) (Math.max(0f, Math.min(1f, rate)) * 4294967296.0);
            for (int j = 0; j < size; j++) {
                st = QuantumLattice.splitmix64(st);
                if ((st & 0xFFFFFFFFL) < thresh) {
                    long h = QuantumLattice.splitmix64(st ^ 0x2222L);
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
                int row = j * fibers;
                for (int f = 0; f < fibers; f++) {
                    st = QuantumLattice.splitmix64(st);
                    if ((st & 0xFFFFFFFFL) < thresh) {
                        long h = QuantumLattice.splitmix64(st ^ 0x3333L);
                        int delta = QuantumLattice.intGaussianStep(h, 22);
                        if (delta == 0) delta = ((h & 1L) == 0) ? 4 : -4;
                        weights[row + f] = (byte) QuantumLattice.clamp(
                                weights[row + f] + delta, MIN_WEIGHT, MAX_WEIGHT);
                    }
                }
            }
        }
    }

    public FiberBrain(QuantumLattice lattice, int base, int size,
                      int inputCount, int outputCount, int fibers) {
        if (lattice == null) throw new IllegalArgumentException("lattice must not be null");
        if (inputCount < 1 || outputCount < 1 || fibers < 2) {
            throw new IllegalArgumentException("need inputCount >= 1, outputCount >= 1, fibers >= 2");
        }
        if (size < inputCount + outputCount) {
            throw new IllegalArgumentException("size must be >= inputCount + outputCount");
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
        this.fibers = fibers;
        this.source = new int[size * fibers];
        this.weight = new byte[size * fibers];
        this.inputs = new float[inputCount];
        this.outputs = new float[outputCount];
        this.anchorX = new int[size];
        this.anchorY = new int[size];
        this.hiddenBiasCache = new int[size];
        this.curAmpX = new int[size];
        this.curAmpY = new int[size];
        this.outAcc = new int[outputCount];

        final long seed = lattice.getSeed();
        this.rngState = QuantumLattice.splitmix64(seed ^ ((long) (base + 1) * QuantumLattice.GOLDEN64));

        final int firstOutput = size - outputCount;
        final int hiddenCount = firstOutput - inputCount;
        final int wSpan = MAX_WEIGHT - MIN_WEIGHT + 1;

        for (int j = 0; j < size; j++) {
            final int limit = (j >= firstOutput) ? firstOutput : j;
            for (int k = 0; k < fibers; k++) {
                long hSource = QuantumLattice.splitmix64(seed
                        ^ ((long) j * QuantumLattice.GOLDEN64) ^ ((long) (k + 1) << 56));
                long hWeight = QuantumLattice.splitmix64(seed
                        ^ ((long) (base + j) * QuantumLattice.GOLDEN64) ^ ((long) (k + 1) << 56));
                int src;
                if (j < inputCount) {
                    src = j;
                } else if (j < firstOutput) {
                    // Hidden neuron: guarantee full distinct input coverage first, then earlier hidden hops
                    int hIdx = j - inputCount;
                    if (k < inputCount) {
                        src = (hIdx + k) % inputCount;
                    } else if (j > inputCount) {
                        int availHidden = j - inputCount;
                        int pick = (int) ((hSource >>> 8) % availHidden);
                        // Spread across distinct earlier hidden neurons where possible
                        src = inputCount + ((pick + (k - inputCount)) % availHidden);
                    } else {
                        src = (int) ((hSource >>> 8) % limit);
                    }
                } else {
                    // Output neuron: k=0,1 are direct input skip links; k>=2 spread across hidden neurons
                    int oIdx = j - firstOutput;
                    if (k < 2) {
                        src = (oIdx * 2 + k) % inputCount;
                    } else if (hiddenCount > 0) {
                        int span = fibers - 2;
                        int step = Math.max(1, hiddenCount / Math.max(1, span));
                        int offset = (oIdx * Math.max(1, hiddenCount / Math.max(1, outputCount))
                                + (k - 2) * step + (int) ((hSource >>> 8) % Math.max(1, step))) % hiddenCount;
                        src = inputCount + offset;
                    } else {
                        src = (int) ((hSource >>> 8) % limit);
                    }
                }
                source[j * fibers + k] = src;
                int wVal = (int) ((hWeight >>> 40) % wSpan);
                if (wVal < 0) wVal += wSpan;
                weight[j * fibers + k] = (byte) (MIN_WEIGHT + wVal);
            }
        }
    }

    public int getInputCount() { return inputCount; }
    public int getOutputCount() { return outputCount; }
    public int getSize() { return size; }
    public int getFibers() { return fibers; }
    public int getBase() { return base; }
    public void setMixSteps(int n) { this.mixSteps = Math.max(1, n); }

    /** Direct access to this brain's signed Q7 fiber weights, {@code [neuron * fibers + k]}. */
    public byte[] weights() { return weight; }

    /** Local index of the neuron that fiber {@code k} of neuron {@code j} listens to. */
    public int sourceOf(int j, int k) { return source[j * fibers + k]; }

    /** Sets input {@code i}; clamped to {@code [-1..1]}. */
    public void setInput(int i, float v) {
        inputs[i] = v < -1f ? -1f : (v > 1f ? 1f : v);
    }

    public void setInputs(float[] v) {
        for (int i = 0; i < inputCount && i < v.length; i++) setInput(i, v[i]);
    }

    /** Clears transient activation amplitudes while keeping genes and fiber weights intact. */
    public void resetState() {
        lattice.resetSliceState(base, size);
    }

    /** Randomizes all neuron genes and Q7 fiber weights uniformly across their full ranges. */
    public void randomize(long seed) {
        int[] w = lattice.words();
        long st = QuantumLattice.splitmix64(seed);
        final int pSpan = 2 * QuantumLattice.PHASE_CLAMP + 1;
        final int wSpan = MAX_WEIGHT - MIN_WEIGHT + 1;
        for (int j = 0; j < size; j++) {
            st = QuantumLattice.splitmix64(st);
            int phase = (int) (st % pSpan);
            if (phase < 0) phase += pSpan;
            phase -= QuantumLattice.PHASE_CLAMP;
            int bias = (int) ((st >>> 20) & 0xFL) - 8;
            int fw0 = (int) ((st >>> 24) & 0x7L) - 4;
            int fw1 = (int) ((st >>> 28) & 0x7L) - 4;
            QuantumLattice.setNeuronGenes(w, (base + j) * QuantumLattice.NEURON_INTS, phase, bias, fw0, fw1);
            int row = j * fibers;
            for (int f = 0; f < fibers; f++) {
                st = QuantumLattice.splitmix64(st);
                int wv = (int) ((st >>> 32) % wSpan);
                if (wv < 0) wv += wSpan;
                weight[row + f] = (byte) (MIN_WEIGHT + wv);
            }
        }
        syncWeightAcc();
    }

    /** Copies all neuron genes and fiber weights from {@code other} into this brain and resets state. */
    public void copyFrom(FiberBrain other) {
        if (other == null || other.size != size || other.fibers != fibers) {
            throw new IllegalArgumentException("Incompatible FiberBrain");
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
        System.arraycopy(other.weight, 0, this.weight, 0, this.weight.length);
        syncWeightAcc();
    }

    /** Particulate locus-wise crossover of neuron genes and fiber weights from two parents. */
    public void crossoverFrom(FiberBrain parentA, FiberBrain parentB, long seed) {
        if (parentA == null || parentB == null
                || parentA.size != size || parentB.size != size
                || parentA.fibers != fibers || parentB.fibers != fibers) {
            throw new IllegalArgumentException("Incompatible FiberBrain parents");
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
            int row = j * fibers;
            for (int f = 0; f < fibers; f++) {
                st = QuantumLattice.splitmix64(st);
                weight[row + f] = ((st & 1L) == 0) ? parentA.weight[row + f] : parentB.weight[row + f];
            }
        }
    }

    /** Mutates neuron genes and Q7 fiber weights in place with per-gene probability {@code rate}. */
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

    /** Exports genes and fiber weights into an independent {@link Genome} snapshot. */
    public Genome snapshot() {
        int[] w = lattice.words();
        Genome g = new Genome(size, fibers);
        for (int j = 0; j < size; j++) {
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            g.phaseAmp[j] = (short) (w[off] >> 16);
            int w1 = w[off + 1];
            g.bias[j] = (byte) ((w1 << 10) >> 28);
            g.fw0[j] = (byte) ((w1 << 7) >> 29);
            g.fw1[j] = (byte) ((w1 << 4) >> 29);
        }
        System.arraycopy(weight, 0, g.weights, 0, weight.length);
        return g;
    }

    /** Loads a {@link Genome} snapshot into this brain and resets transient state. */
    public void load(Genome g) {
        if (g == null || g.size != size || g.fibers != fibers) {
            throw new IllegalArgumentException("Incompatible FiberBrain Genome");
        }
        int[] w = lattice.words();
        for (int j = 0; j < size; j++) {
            QuantumLattice.setNeuronGenes(w, (base + j) * QuantumLattice.NEURON_INTS,
                    g.phaseAmp[j], g.bias[j], g.fw0[j], g.fw1[j]);
        }
        System.arraycopy(g.weights, 0, weight, 0, weight.length);
        syncWeightAcc();
    }

    /**
     * Randomizes weights with small zero-centered fan-in scaling (ideal for
     * iterative pure-integer learning via {@link #trainHeads} / {@link #reinforceHeads}).
     * Keeps {@code phaseAmp = 0} and small centered Q7 fiber weights so softmax
     * outputs start near-uniform.
     */
    public void randomizeSmall(long seed, int maxAbsWeight) {
        int[] w = lattice.words();
        long st = QuantumLattice.splitmix64(seed);
        int cap = QuantumLattice.clamp(maxAbsWeight, 1, MAX_WEIGHT);
        int span = 2 * cap + 1;
        for (int j = 0; j < size; j++) {
            st = QuantumLattice.splitmix64(st);
            int bias = (int) ((st >>> 20) & 0x3L) - 2;
            int fw0 = 0;
            int fw1 = 0;
            QuantumLattice.setNeuronGenes(w, (base + j) * QuantumLattice.NEURON_INTS, 0, bias, fw0, fw1);
            int row = j * fibers;
            for (int f = 0; f < fibers; f++) {
                st = QuantumLattice.splitmix64(st);
                int wv = (int) ((st >>> 32) % span);
                if (wv < 0) wv += span;
                weight[row + f] = (byte) (wv - cap);
            }
        }
        syncWeightAcc();
    }

    private void ensureLearningBuffers(int maxHeadLen) {
        if (weightAcc == null) {
            weightAcc = new int[weight.length];
            syncWeightAcc();
        }
        if (hidErr == null) {
            hidErr = new int[size];
        }
        if (outErrBuf == null) {
            outErrBuf = new int[outputCount];
        }
        if (headProbRaw == null || headProbRaw.length < maxHeadLen) {
            headProbRaw = new int[Math.max(maxHeadLen, outputCount)];
        }
    }

    private void syncWeightAcc() {
        if (weightAcc != null) {
            for (int i = 0; i < weight.length; i++) {
                weightAcc[i] = weight[i] << 8;
            }
        }
    }

    /**
     * Runs {@code mixSteps} pure-integer multi-fiber CRAM passes and refreshes outputs.
     *
     * @param reward integer reinforcement (0 = pure inference; non-zero = Hebbian
     *               CRAM update on winning output basin)
     * @return outputs in {@code (-1..1)} (valid until the next call)
     */
    public float[] think(int reward) {
        final int[] w = lattice.words();
        final int temp = lattice.getCramTemp();
        final boolean fastTanh = (temp == 64);
        final int firstOut = size - outputCount;

        // 1. Input layer: exact clean Q7 sensory encoding (no random bias or IIR lag)
        for (int j = 0; j < inputCount; j++) {
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            int qX = QuantumLattice.clamp(Math.round(inputs[j] * 127f), -127, 127);
            int qY = QuantumLattice.clamp(Math.round((inputs[j] * 2f - 1f) * 127f), -127, 127);
            curAmpX[j] = qX;
            curAmpY[j] = qY;
            int w0 = w[off];
            w[off] = (qX & 0xFF) | ((qY & 0xFF) << 8) | (w0 & 0xFFFF0000);
            w[off + 1] = (w[off + 1] & 0xFFFC0000) | 1023 | (QuantumLattice.FLAG_INITIALIZED << 15);
        }

        // 2. Hidden layer (pass 0): full multi-fiber Q7 dot product + balanced threshold + pairwise Y
        for (int j = inputCount; j < firstOut; j++) {
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            int w1 = w[off + 1];
            int bias = (w1 << 10) >> 28;
            int fw0 = (w1 << 7) >> 29;
            int fw1 = (w1 << 4) >> 29;

            int row = j * fibers;
            int dotX = 0;
            int s0Amp = 0;
            int s1Amp = 0;
            for (int k = 0; k < fibers; k++) {
                int srcAmp = curAmpX[source[row + k]];
                dotX += weight[row + k] * srcAmp;
                if (k == 0) s0Amp = srcAmp;
                else if (k == 1) s1Amp = srcAmp;
            }
            // Balanced hidden threshold [-72..62] so bias complements (never drowns) sensory fibers
            int hiddenBias = (bias << 3) + (fw0 << 1);
            hiddenBiasCache[j] = hiddenBias;
            int fieldX = (dotX >> 6) + hiddenBias;
            int pairY = (((s0Amp * s1Amp) >> 7) * (fw1 * 2 + 1)) >> 2;
            int fieldY = pairY + (bias << 2);

            anchorX[j] = fieldX;
            anchorY[j] = fieldY;
            curAmpX[j] = fastTanh ? QuantumLattice.intTanh64Fast(fieldX) : QuantumLattice.intTanh128(fieldX, temp);
            curAmpY[j] = fastTanh ? QuantumLattice.intTanh64Fast(fieldY) : QuantumLattice.intTanh128(fieldY, temp);
        }

        // 3. Optional CRAM anchored relaxation passes on hidden neurons (75% anchor + 25% multi-fiber)
        for (int s = 1; s < mixSteps; s++) {
            for (int j = inputCount; j < firstOut; j++) {
                int row = j * fibers;
                int dotX = 0;
                for (int k = 0; k < fibers; k++) {
                    dotX += weight[row + k] * curAmpX[source[row + k]];
                }
                int fieldX = ((anchorX[j] * 3) + (dotX >> 6) + hiddenBiasCache[j]) >> 2;
                curAmpX[j] = fastTanh ? QuantumLattice.intTanh64Fast(fieldX) : QuantumLattice.intTanh128(fieldX, temp);
            }
        }

        // 4. Commit hidden amplitudes to mmap words & accumulate collective CRAM basin readout
        for (int o = 0; o < outputCount; o++) outAcc[o] = 0;
        for (int h = inputCount; h < firstOut; h++) {
            int off = (base + h) * QuantumLattice.NEURON_INTS;
            int w0 = w[off];
            int w1 = w[off + 1];
            int ampX = curAmpX[h];
            int ampY = curAmpY[h];
            int phaseAmp = (short) (w0 >> 16);

            int mag = (ampX < 0 ? -ampX : ampX) + (ampY < 0 ? -ampY : ampY);
            int halfStep = (mag <= 12) ? 1 : 0;
            int conf = halfStep != 0 ? (mag * 42) : Math.min(1023, 512 + ((mag - 12) << 2));
            w[off] = (ampX & 0xFF) | ((ampY & 0xFF) << 8) | (phaseAmp << 16);
            w[off + 1] = (w1 & 0xFFFC0000) | (conf & 0x3FF) | ((QuantumLattice.FLAG_INITIALIZED | halfStep) << 15);

            int oA = (h - inputCount) % outputCount;
            outAcc[oA] += (phaseAmp * ampX) >> 13;
            if (outputCount > 1) {
                int fw1 = (w1 << 4) >> 29;
                int oB = (oA + 1) % outputCount;
                outAcc[oB] += ((fw1 * 2 + 1) * ampY) >> 3;
            }
        }

        // 5. Output layer: K direct Q7 fibers + collective hidden basin + 16-bit output bias
        int outScale = 192 + 24 * Math.max(1, (firstOut - inputCount) / outputCount);
        for (int o = 0; o < outputCount; o++) {
            int j = firstOut + o;
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            int w0 = w[off];
            int w1 = w[off + 1];
            int phaseAmp = (short) (w0 >> 16);
            int bias = (w1 << 10) >> 28;

            int row = j * fibers;
            int dotX = 0;
            for (int k = 0; k < fibers; k++) {
                dotX += weight[row + k] * curAmpX[source[row + k]];
            }
            int outBias = (phaseAmp >> 7) + (bias << 2);
            int totalField = (dotX >> 6) + outAcc[o] + outBias;
            outAcc[o] = totalField;

            int outAmpX = fastTanh ? QuantumLattice.intTanh64Fast(totalField >> 1) : QuantumLattice.intTanh128(totalField >> 1, temp);
            int mag = outAmpX < 0 ? -outAmpX : outAmpX;
            int halfStep = (mag <= 12) ? 1 : 0;
            int conf = halfStep != 0 ? (mag * 42) : Math.min(1023, 512 + ((mag - 12) << 2));
            w[off] = (outAmpX & 0xFF) | (phaseAmp << 16);
            w[off + 1] = (w1 & 0xFFFC0000) | (conf & 0x3FF) | ((QuantumLattice.FLAG_INITIALIZED | halfStep) << 15);
            outputs[o] = totalField / (float) (Math.abs(totalField) + outScale);
        }

        // 6. Optional online CRAM Hebbian plasticity on winning output basin when reward != 0
        if (reward != 0) {
            int winner = argmax();
            int outJ = firstOut + winner;
            int row = outJ * fibers;
            for (int k = 0; k < fibers; k++) {
                int srcAmp = curAmpX[source[row + k]];
                if (srcAmp != 0) {
                    int delta = (reward * srcAmp) >> 5;
                    if (delta == 0) delta = (reward * srcAmp > 0) ? 1 : -1;
                    weight[row + k] = (byte) QuantumLattice.clamp(weight[row + k] + delta, MIN_WEIGHT, MAX_WEIGHT);
                }
            }
            for (int h = inputCount; h < firstOut; h++) {
                if ((h - inputCount) % outputCount != winner) continue;
                int off = (base + h) * QuantumLattice.NEURON_INTS;
                int w0 = w[off];
                int ampX = curAmpX[h];
                int phaseAmp = (short) (w0 >> 16);
                if (ampX != 0) {
                    int newPhase = QuantumLattice.clamp(phaseAmp + ((reward * ampX) >> 2),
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

    /** Argmax within output slice {@code [start, start + len)} from the last {@link #think} call. */
    public int argmaxHead(int start, int len) {
        int best = 0;
        int bestVal = outAcc[start];
        for (int i = 1; i < len; i++) {
            int v = outAcc[start + i];
            if (v > bestVal) {
                bestVal = v;
                best = i;
            }
        }
        return best;
    }

    /**
     * Pure-integer Boltzmann softmax sample from output slice
     * {@code [start, start + len)} using {@link QuantumLattice#boltzmannExp}.
     *
     * @param start     first output index of the head
     * @param len       number of choices in this head
     * @param invTempQ4 inverse temperature in Q4 (e.g. {@code 16 = 1.0x}, higher = greedier)
     * @param seed      64-bit RNG word (mixed with SplitMix64)
     * @return chosen index in {@code [0, len)}
     */
    public int sampleHead(int start, int len, int invTempQ4, long seed) {
        ensureLearningBuffers(len);
        int maxZ = outAcc[start];
        for (int i = 1; i < len; i++) {
            int v = outAcc[start + i];
            if (v > maxZ) maxZ = v;
        }
        int sum = 0;
        for (int i = 0; i < len; i++) {
            int d = ((maxZ - outAcc[start + i]) * invTempQ4) >> 7;
            int p = QuantumLattice.boltzmannExp(d);
            headProbRaw[i] = p;
            sum += p;
        }
        long h = QuantumLattice.splitmix64(seed);
        int r = (int) ((h >>> 33) % sum);
        int acc = 0;
        for (int i = 0; i < len; i++) {
            acc += headProbRaw[i];
            if (r < acc) return i;
        }
        return len - 1;
    }

    /**
     * Pure-integer multi-head supervised CRAM update (Q15 master accumulator -&gt; Q7
     * fiber weights + 16-bit {@code phaseAmp}). Call immediately after {@link #think(int)}.
     *
     * @param targets   target class index in each head
     * @param headSizes length of each contiguous output head (sum &lt;= outputCount)
     * @param invTempQ4 Boltzmann softmax inverse temperature in Q4 (e.g. 16..32)
     * @param lrQ4      learning rate in Q4 (e.g. 8..32)
     * @param decayShift right-shift weight decay (0 = none; e.g. 10..12 = gentle L2 regularization)
     */
    public void trainHeads(int[] targets, int[] headSizes, int invTempQ4, int lrQ4, int decayShift) {
        applyHeadCredit(targets, headSizes, 16, invTempQ4, lrQ4, decayShift, null);
    }

    /**
     * Like {@link #trainHeads}, and additionally writes pure-integer back-propagated
     * input credit (Q8) into {@code inErrOut[0..inputCount-1]} (useful for coupled
     * multi-agent straight-through discrete communication).
     */
    public void trainHeads(int[] targets, int[] headSizes, int invTempQ4, int lrQ4, int decayShift,
                           int[] inErrOut) {
        applyHeadCredit(targets, headSizes, 16, invTempQ4, lrQ4, decayShift, inErrOut);
    }

    /**
     * Pure-integer multi-head REINFORCE / CRAM contrastive reinforcement update.
     * Call immediately after {@link #think(int)} and {@link #sampleHead}.
     *
     * @param chosen    sampled action index in each head
     * @param headSizes length of each contiguous output head
     * @param rewardQ4  signed reinforcement in Q4 ({@code +16 = +1.0}, {@code -16 = -1.0})
     * @param invTempQ4 Boltzmann softmax inverse temperature in Q4
     * @param lrQ4      learning rate in Q4
     * @param decayShift right-shift weight decay (0 = none)
     */
    public void reinforceHeads(int[] chosen, int[] headSizes, int rewardQ4,
                               int invTempQ4, int lrQ4, int decayShift) {
        if (rewardQ4 == 0) return;
        applyHeadCredit(chosen, headSizes, rewardQ4, invTempQ4, lrQ4, decayShift, null);
    }

    /**
     * Applies externally computed pure-integer Q8 output errors {@code extErrQ8[0..outputCount-1]}
     * (e.g. straight-through discrete credit from a downstream listener {@link FiberBrain})
     * directly to this brain's output and hidden Q7 fibers via Q15 accumulators.
     */
    public void applyOutputCredit(int[] extErrQ8, int lrQ4, int decayShift, int[] inErrOut) {
        ensureLearningBuffers(outputCount);
        for (int o = 0; o < outputCount; o++) {
            outErrBuf[o] = QuantumLattice.clamp(extErrQ8[o], -512, 512);
        }
        backpropOutErr(lrQ4, decayShift, inErrOut);
    }

    /**
     * Computes pure-integer Boltzmann softmax Jacobian straight-through credit from
     * downstream input credit {@code upstreamInErrQ8[0..outputCount-1]} (per-head
     * zero-sum projection {@code p_i * (g_i - sum_j p_j g_j)}) and applies it to
     * this brain's weights.
     */
    public void applyStraightThroughHeads(int[] upstreamInErrQ8, int[] headSizes,
                                          int invTempQ4, int lrQ4, int decayShift) {
        int maxLen = 1;
        for (int len : headSizes) if (len > maxLen) maxLen = len;
        ensureLearningBuffers(maxLen);
        int offOut = 0;
        for (int head = 0; head < headSizes.length; head++) {
            int len = headSizes[head];
            int maxZ = outAcc[offOut];
            for (int i = 1; i < len; i++) {
                int v = outAcc[offOut + i];
                if (v > maxZ) maxZ = v;
            }
            int sum = 0;
            for (int i = 0; i < len; i++) {
                int d = ((maxZ - outAcc[offOut + i]) * invTempQ4) >> 7;
                int p = QuantumLattice.boltzmannExp(d);
                headProbRaw[i] = p;
                sum += p;
            }
            int dot = 0;
            for (int i = 0; i < len; i++) {
                int probQ8 = (headProbRaw[i] << 8) / sum;
                int u = upstreamInErrQ8[offOut + i];
                dot += (probQ8 * u) >> 8;
            }
            for (int i = 0; i < len; i++) {
                int probQ8 = (headProbRaw[i] << 8) / sum;
                int u = upstreamInErrQ8[offOut + i];
                // Softmax Jacobian: p_i * (u_i - dot), scaled by len so uniform p_i=1/len keeps Q8 scale,
                // and naturally vanishes to 0 when upstream error is 0 (no noise amplification!).
                int g = (probQ8 * (u - dot) * len) >> 8;
                outErrBuf[offOut + i] = QuantumLattice.clamp(g, -256, 256);
            }
            offOut += len;
        }
        backpropOutErr(lrQ4, decayShift, null);
    }

    private void applyHeadCredit(int[] chosen, int[] headSizes, int rewardQ4,
                                 int invTempQ4, int lrQ4, int decayShift, int[] inErrOut) {
        int maxLen = 1;
        for (int len : headSizes) if (len > maxLen) maxLen = len;
        ensureLearningBuffers(maxLen);
        for (int o = 0; o < outputCount; o++) outErrBuf[o] = 0;

        int offOut = 0;
        for (int head = 0; head < headSizes.length; head++) {
            int len = headSizes[head];
            int target = chosen[head];

            int maxZ = outAcc[offOut];
            for (int i = 1; i < len; i++) {
                int v = outAcc[offOut + i];
                if (v > maxZ) maxZ = v;
            }
            int sum = 0;
            for (int i = 0; i < len; i++) {
                int d = ((maxZ - outAcc[offOut + i]) * invTempQ4) >> 7;
                int p = QuantumLattice.boltzmannExp(d);
                headProbRaw[i] = p;
                sum += p;
            }
            for (int i = 0; i < len; i++) {
                int probQ8 = (headProbRaw[i] << 8) / sum;
                int rawErr = (i == target ? 256 : 0) - probQ8;
                outErrBuf[offOut + i] = QuantumLattice.clamp((rawErr * rewardQ4) >> 4, -512, 512);
            }
            offOut += len;
        }
        backpropOutErr(lrQ4, decayShift, inErrOut);
    }

    private void backpropOutErr(int lrQ4, int decayShift, int[] inErrOut) {
        final int[] w = lattice.words();
        final int firstOut = size - outputCount;
        final int wMinAcc = MIN_WEIGHT << 8;
        final int wMaxAcc = MAX_WEIGHT << 8;

        for (int h = 0; h < firstOut; h++) hidErr[h] = 0;

        // Output layer credit & fiber weight updates
        for (int o = 0; o < outputCount; o++) {
            int errQ8 = outErrBuf[o];
            if (errQ8 == 0) continue;

            int outJ = firstOut + o;
            int outWordOff = (base + outJ) * QuantumLattice.NEURON_INTS;
            int w0 = w[outWordOff];
            int phaseAmp = (short) (w0 >> 16);
            int newPhase = QuantumLattice.clamp(phaseAmp + ((errQ8 * lrQ4) >> 5),
                    -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
            w[outWordOff] = (w0 & 0xFFFF) | (newPhase << 16);

            int row = outJ * fibers;
            for (int k = 0; k < fibers; k++) {
                int idx = row + k;
                int src = source[idx];
                int srcAmp = curAmpX[src];
                int oldW = weight[idx];
                hidErr[src] += (errQ8 * oldW) >> 5;

                int delta = (errQ8 * srcAmp * lrQ4) >> 10;
                int acc = weightAcc[idx] + delta;
                if (decayShift > 0) acc -= (acc >> decayShift);
                acc = QuantumLattice.clamp(acc, wMinAcc, wMaxAcc);
                weightAcc[idx] = acc;
                weight[idx] = (byte) (acc >> 8);
            }
        }

        // Hidden layer (reverse topological order so multi-hop hidden-to-hidden fibers get exact credit)
        for (int h = firstOut - 1; h >= inputCount; h--) {
            int oA = (h - inputCount) % outputCount;
            int errQ8 = outErrBuf[oA];
            if (errQ8 != 0) {
                int hWordOff = (base + h) * QuantumLattice.NEURON_INTS;
                int hw0 = w[hWordOff];
                int hPhase = (short) (hw0 >> 16);
                hidErr[h] += (errQ8 * (hPhase >> 7)) >> 7;
                int newHPhase = QuantumLattice.clamp(hPhase + ((errQ8 * curAmpX[h] * lrQ4) >> 10),
                        -QuantumLattice.PHASE_CLAMP, QuantumLattice.PHASE_CLAMP);
                w[hWordOff] = (hw0 & 0xFFFF) | (newHPhase << 16);
            }

            // Exact pure-integer derivative of intTanh64Fast(x) = 128*x/(|x|+64):
            // dy/dx = 2 * (1 - |y|/128)^2, scaled to Q7 (~[2..256])
            int absAmp = curAmpX[h] < 0 ? -curAmpX[h] : curAmpX[h];
            int rem = 128 - absAmp;
            int derivQ7 = Math.max(2, (rem * rem) >> 6);
            int gH = QuantumLattice.clamp((hidErr[h] * derivQ7) >> 7, -1024, 1024);
            if (gH == 0) continue;

            int row = h * fibers;
            for (int k = 0; k < fibers; k++) {
                int idx = row + k;
                int src = source[idx];
                int srcAmp = curAmpX[src];
                int oldW = weight[idx];
                if (src >= inputCount || inErrOut != null) {
                    hidErr[src] += (gH * oldW) >> 5;
                }
                int delta = (gH * srcAmp * lrQ4) >> 10;
                int acc = weightAcc[idx] + delta;
                if (decayShift > 0) acc -= (acc >> decayShift);
                acc = QuantumLattice.clamp(acc, wMinAcc, wMaxAcc);
                weightAcc[idx] = acc;
                weight[idx] = (byte) (acc >> 8);
            }
        }

        if (inErrOut != null) {
            int lim = Math.min(inErrOut.length, inputCount);
            for (int i = 0; i < lim; i++) {
                inErrOut[i] = QuantumLattice.clamp(hidErr[i], -1024, 1024);
            }
        }
    }

    /**
     * Pure-integer continuous Q7 regression update (Q15 master accumulator -&gt; Q7
     * fiber weights + 16-bit {@code phaseAmp}). Call immediately after {@link #think(int)}
     * or {@link #evalPureInt(int[], int[])}.
     *
     * @param targetQ7   desired signed Q7 output targets in {@code [-127..127]}
     * @param lrQ4       learning rate in Q4 (e.g. 4..24)
     * @param decayShift right-shift weight decay (0 = none; e.g. 12..14 = gentle L2)
     */
    public void trainRegression(int[] targetQ7, int lrQ4, int decayShift) {
        ensureLearningBuffers(outputCount);
        for (int o = 0; o < outputCount; o++) {
            int predQ7 = QuantumLattice.intTanh64Fast(outAcc[o] >> 1);
            int err = (targetQ7[o] - predQ7) << 1;
            outErrBuf[o] = QuantumLattice.clamp(err, -512, 512);
        }
        backpropOutErr(lrQ4, decayShift, null);
    }

    /**
     * Zero-float pure-integer forward evaluation: takes Q7 inputs in {@code [-127..127]}
     * and writes Q7 outputs in {@code [-127..127]} into {@code outQ7}. Updates internal
     * activation traces so {@link #trainRegression} can be called immediately afterwards.
     */
    public void evalPureInt(int[] inQ7, int[] outQ7) {
        final int[] w = lattice.words();
        final int firstOut = size - outputCount;

        for (int j = 0; j < inputCount; j++) {
            curAmpX[j] = QuantumLattice.clamp(inQ7[j], -127, 127);
        }
        for (int j = inputCount; j < firstOut; j++) {
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            int w1 = w[off + 1];
            int bias = (w1 << 10) >> 28;
            int fw0 = (w1 << 7) >> 29;
            int row = j * fibers;
            int dotX = 0;
            for (int k = 0; k < fibers; k++) {
                dotX += weight[row + k] * curAmpX[source[row + k]];
            }
            int hiddenBias = (bias << 3) + (fw0 << 1);
            hiddenBiasCache[j] = hiddenBias;
            int fieldX = (dotX >> 6) + hiddenBias;
            anchorX[j] = fieldX;
            curAmpX[j] = QuantumLattice.intTanh64Fast(fieldX);
        }
        for (int s = 1; s < mixSteps; s++) {
            for (int j = inputCount; j < firstOut; j++) {
                int row = j * fibers;
                int dotX = 0;
                for (int k = 0; k < fibers; k++) {
                    dotX += weight[row + k] * curAmpX[source[row + k]];
                }
                int fieldX = ((anchorX[j] * 3) + (dotX >> 6) + hiddenBiasCache[j]) >> 2;
                curAmpX[j] = QuantumLattice.intTanh64Fast(fieldX);
            }
        }
        for (int o = 0; o < outputCount; o++) outAcc[o] = 0;
        for (int h = inputCount; h < firstOut; h++) {
            int off = (base + h) * QuantumLattice.NEURON_INTS;
            int phaseAmp = (short) (w[off] >> 16);
            int oA = (h - inputCount) % outputCount;
            outAcc[oA] += (phaseAmp * curAmpX[h]) >> 13;
        }
        for (int o = 0; o < outputCount; o++) {
            int j = firstOut + o;
            int off = (base + j) * QuantumLattice.NEURON_INTS;
            int phaseAmp = (short) (w[off] >> 16);
            int bias = (w[off + 1] << 10) >> 28;
            int row = j * fibers;
            int dotX = 0;
            for (int k = 0; k < fibers; k++) {
                dotX += weight[row + k] * curAmpX[source[row + k]];
            }
            int totalField = (dotX >> 6) + outAcc[o] + (phaseAmp >> 7) + (bias << 2);
            outAcc[o] = totalField;
            if (outQ7 != null && o < outQ7.length) {
                outQ7[o] = QuantumLattice.intTanh64Fast(totalField >> 1);
            }
        }
    }

    public float getOutput(int o) { return outputs[o]; }
    /** Raw integer pre-activation score for output {@code o} from the last {@link #think} call. */
    public int getRawOutput(int o) { return outAcc[o]; }
}
