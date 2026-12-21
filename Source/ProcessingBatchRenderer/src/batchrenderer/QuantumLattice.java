package batchrenderer;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;

/**
 * Reusable pure-integer, {@code mmap}-backed Quantum Neuron Lattice (QLattice)
 * AI engine integrated into {@link BatchRenderer}.
 *
 * <p>Modelled on the CRAM-QLattice v7 architecture ({@code qlattice_v7_core.c}):
 * every entity maps 1-to-1 to a pure-integer Quantum Neuron stored in a
 * {@code MAP_SHARED} memory-mapped file ({@link MappedByteBuffer}). Each neuron
 * occupies a cache-dense 8-byte (2-int) record (8 MB for 1,000,000 neurons)
 * containing:</p>
 * <ul>
 *   <li>2D quantum phase amplitudes {@code ampX, ampY} in {@code [-127..127]}
 *       computed via pure-integer {@link #intTanh128(int, int)} (division-free
 *       LUT fast path)</li>
 *   <li>Online CRAM {@code phaseAmp} move-basin plasticity ({@code [-16000..16000]})</li>
 *   <li>Collapse {@code confidence} in {@code [0..1023]} and half-step
 *       superposition flag</li>
 *   <li>Interwoven quantum fiber signed weights {@code fw0, fw1}, intrinsic
 *       {@code bias}, and wormhole parity</li>
 *   <li>Quantum tunneling accumulator ({@code tunnelAcc >= 16} triggers a burst/surge)</li>
 * </ul>
 *
 * <p>All parallel updates stream through L1-sized staging chunks so 1,000,000
 * quantum neurons update at 60+ FPS with zero per-frame heap allocations.</p>
 */
public final class QuantumLattice implements AutoCloseable {

    /** Binary header magic ("QLAT2\0\0\0" as little-endian long). */
    public static final long MAGIC = 0x0000003254414C51L;
    public static final int VERSION = 2;
    public static final int HEADER_BYTES = 4096;
    public static final int NEURON_INTS = 2;
    public static final int NEURON_BYTES = NEURON_INTS * Integer.BYTES; // 8 bytes

    public static final int FLAG_HALF_STEP = 0x01;
    public static final int FLAG_TUNNELED = 0x02;
    public static final int FLAG_INITIALIZED = 0x04;

    public static final int PHASE_CLAMP = 16000;
    public static final long GOLDEN64 = 0x9E3779B97F4A7C15L;

    /**
     * Pure-integer Boltzmann LUT from {@code qlattice_v7_core.c}:
     * {@code INT_EXP[d] ~= 256 * exp(-d / 8)} for {@code d = 0..63}.
     */
    private static final int[] INT_EXP = {
        256, 226, 199, 176, 155, 137, 121, 107,
         94,  83,  73,  65,  57,  50,  44,  39,
         35,  31,  27,  24,  21,  19,  16,  14,
         13,  11,  10,   9,   8,   7,   6,   5,
          5,   4,   4,   3,   3,   2,   2,   2,
          2,   2,   1,   1,   1,   1,   1,   1,
          1,   1,   1,   1,   1,   1,   1,   1,
          1,   1,   1,   1,   1,   1,   1,   1
    };

    /**
     * Precomputed division-free pure-integer {@code int_tanh_128(x, 64)} LUT
     * for {@code |x| in [0..511]} (saturates at 127).
     */
    private static final byte[] TANH64_LUT = new byte[512];
    static {
        for (int i = 0; i < TANH64_LUT.length; i++) {
            int y = (128 * i) / (i + 64);
            if (y > 127) y = 127;
            TANH64_LUT[i] = (byte) y;
        }
    }

    // Header byte offsets
    private static final int HDR_MAGIC = 0;
    private static final int HDR_VERSION = 8;
    private static final int HDR_NEURON_COUNT = 12;
    private static final int HDR_SEED = 16;
    private static final int HDR_UPDATES = 24;
    private static final int HDR_TUNNELS = 32;
    private static final int HDR_CRAM_TEMP = 40;
    private static final int HDR_CRAM_BETA_DIV = 44;
    private static final int HDR_HALF_STEP_COUNT = 48;
    private static final int HDR_AVG_CONFIDENCE = 52;
    private static final int HDR_MEAN_ENERGY = 56;

    /**
     * Functional interface for high-throughput parallel updates over a slice
     * {@code [start, end)} of the mmap-backed quantum lattice.
     */
    @FunctionalInterface
    public interface SliceUpdater {
        /**
         * Processes neurons in {@code [start, end)} on worker {@code workerIdx}.
         *
         * @param lattice   the owning lattice
         * @param workerIdx zero-based worker index
         * @param start     inclusive start neuron index
         * @param end       exclusive end neuron index
         * @param statsOut  4-element worker accumulator:
         *                  {@code [0]=updates, [1]=tunnels, [2]=halfSteps, [3]=confSum}
         */
        void updateSlice(QuantumLattice lattice, int workerIdx, int start, int end, long[] statsOut);
    }

    private final File file;
    private final boolean deleteOnClose;
    private final RandomAccessFile raf;
    private final FileChannel channel;
    private final MappedByteBuffer mmap;
    private final ByteBuffer neuronRegion;
    private final int[] neuronWords;
    private final int neuronCount;
    private final long seed;
    private final long mappedBytes;

    private int cramTemp = 64;
    private int cramBetaDiv = 4;

    private long totalUpdates;
    private long totalTunnels;
    private int lastHalfStepCount;
    private int lastAvgConfidence = 512;
    private int lastMeanEnergy;

    private final long[][] workerStats;
    private boolean closed;

    private QuantumLattice(File file, boolean deleteOnClose, int neuronCount, long seed)
            throws IOException {
        if (neuronCount <= 0) {
            throw new IllegalArgumentException("neuronCount must be >= 1 (received " + neuronCount + ")");
        }
        long bytes = HEADER_BYTES + (long) neuronCount * NEURON_BYTES;
        if (bytes > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                    "QuantumLattice exceeds single MappedByteBuffer limit: " + bytes + " bytes");
        }
        File parent = file.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        this.file = file;
        this.deleteOnClose = deleteOnClose;
        this.neuronCount = neuronCount;
        this.seed = seed;
        this.mappedBytes = bytes;
        this.workerStats = new long[Math.max(1, EntityList.workerCount())][4];

        this.raf = new RandomAccessFile(file, "rw");
        boolean existingValid = false;
        if (raf.length() >= bytes) {
            raf.seek(0);
            byte[] hdrProbe = new byte[16];
            raf.readFully(hdrProbe);
            ByteBuffer probe = ByteBuffer.wrap(hdrProbe).order(ByteOrder.LITTLE_ENDIAN);
            long magic = probe.getLong(0);
            int ver = probe.getInt(8);
            int count = probe.getInt(12);
            existingValid = (magic == MAGIC && ver == VERSION && count == neuronCount);
        }
        if (raf.length() != bytes) {
            raf.setLength(bytes);
        }
        this.channel = raf.getChannel();
        this.mmap = channel.map(FileChannel.MapMode.READ_WRITE, 0, bytes);
        this.mmap.order(ByteOrder.LITTLE_ENDIAN);

        ByteBuffer slice = mmap.duplicate();
        slice.position(HEADER_BYTES);
        slice.limit((int) bytes);
        this.neuronRegion = slice.slice().order(ByteOrder.LITTLE_ENDIAN);
        this.neuronWords = new int[neuronCount * NEURON_INTS];

        if (existingValid) {
            readHeader();
            loadFromMmap();
        } else {
            initializeLattice(seed);
            syncToMmap();
            writeHeader();
        }
    }

    /**
     * Opens or creates a persistent {@code MAP_SHARED} mmap-backed
     * {@code QuantumLattice} at {@code path}.
     */
    public static QuantumLattice open(String path, int neuronCount, long seed) {
        return open(new File(path), neuronCount, seed);
    }

    /**
     * Opens or creates a persistent {@code MAP_SHARED} mmap-backed
     * {@code QuantumLattice} at {@code file}.
     */
    public static QuantumLattice open(File file, int neuronCount, long seed) {
        try {
            return new QuantumLattice(file, false, neuronCount, seed);
        } catch (IOException ex) {
            throw new RuntimeException("Failed to open mmap QuantumLattice at " + file, ex);
        }
    }

    /**
     * Creates a temporary {@code MAP_SHARED} mmap-backed {@code QuantumLattice}
     * that deletes its backing file on {@link #close()}.
     */
    public static QuantumLattice createTemp(int neuronCount, long seed) {
        try {
            File tmp = File.createTempFile("qlattice-", ".qlat");
            tmp.deleteOnExit();
            return new QuantumLattice(tmp, true, neuronCount, seed);
        } catch (IOException ex) {
            throw new RuntimeException("Failed to create temp mmap QuantumLattice", ex);
        }
    }

    // -------------------------------------------------------------------------
    // Pure-Integer Quantum Neuron Primitives (from qlattice_v7_core.c)
    // -------------------------------------------------------------------------

    /** Exact SplitMix64 hash from {@code qlattice_v7_core.c}. */
    public static long splitmix64(long x) {
        x += GOLDEN64;
        x = (x ^ (x >>> 30)) * 0xBF58476D1CE4E5B9L;
        x = (x ^ (x >>> 27)) * 0x94D049BB133111EBL;
        return x ^ (x >>> 31);
    }

    /** Pure-integer tanh returning {@code [-128..128]} (matches {@code int_tanh_128}). */
    public static int intTanh128(int x, int temp) {
        if (temp == 64) {
            int ax = x < 0 ? -x : x;
            int y = ax < 512 ? (TANH64_LUT[ax] & 0xFF) : 127;
            return x >= 0 ? y : -y;
        }
        if (temp < 1) {
            temp = 1;
        }
        int ax = x < 0 ? -x : x;
        int y = (128 * ax) / (ax + temp);
        if (y > 128) {
            y = 128;
        }
        return x >= 0 ? y : -y;
    }

    /** Division-free fast path for default CRAM temperature 64. */
    public static int intTanh64Fast(int x) {
        int ax = x < 0 ? -x : x;
        int y = ax < 512 ? (TANH64_LUT[ax] & 0xFF) : 127;
        return x >= 0 ? y : -y;
    }

    /** Pure-integer Boltzmann factor {@code ~= 256 * exp(-d / 8)} for {@code d >= 0}. */
    public static int boltzmannExp(int d) {
        if (d <= 0) {
            return 256;
        }
        return d < INT_EXP.length ? INT_EXP[d] : 1;
    }

    /** Clamps an integer to {@code [lo, hi]}. */
    public static int clamp(int v, int lo, int hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    /**
     * Pure-integer Rule-110 32-cell elementary cellular automaton step
     * ({@code Draft-v2.md} §3.1): {@code (s ^ right) | (~left & s & right)}.
     */
    public static int rule110Step32(int state) {
        int left = Integer.rotateRight(state, 1);
        int right = Integer.rotateLeft(state, 1);
        return (state ^ right) | (~left & state & right);
    }

    /**
     * Pure-integer bipolar-ReLU nonlinearity ({@code Draft-v2.md} §5.3 Bank 4B):
     * returns {@code x >> shift} when {@code x > 0}, else {@code 0}.
     */
    public static int bipolarRelu(int x, int shift) {
        return x > 0 ? (x >> shift) : 0;
    }

    /**
     * Pure-integer approximate Gaussian delta (zero floats!) derived from a
     * single 64-bit SplitMix64 word by summing 4 signed 8-bit uniforms (Irwin-Hall
     * distribution, std ~= 0.58 * scale, range ~= [-2*scale, +2*scale]).
     */
    public static int intGaussianStep(long hash, int scale) {
        int s = ((byte) hash)
              + ((byte) (hash >>> 8))
              + ((byte) (hash >>> 16))
              + ((byte) (hash >>> 24));
        return (s * scale) >> 8;
    }

    /**
     * Crisp pure-integer CRAM QNeuron collapse directly from pre-computed
     * multi-fiber fields {@code (fieldX, fieldY)} (no 75% IIR lag and no
     * spurious tunneling spikes during zero-reward inference; matches
     * {@code qlattice_v9_core.c}).
     *
     * @param words  neuron word buffer
     * @param off    word offset ({@code neuronIndex * NEURON_INTS})
     * @param fieldX pre-activation X field
     * @param fieldY pre-activation Y field
     * @param reward integer reinforcement (0 = pure inference; non-zero = Hebbian CRAM update)
     * @param temp   CRAM temperature (default 64)
     * @param damp   if true, blends 3:1 with previous amplitude; if false, instant collapse
     * @return flags bitmask: bit 0 = half-step, bit 1 = tunneled, bit 2 = init
     */
    public static int stepNeuronDirect(
            int[] words, int off,
            int fieldX, int fieldY,
            int reward, int temp, boolean damp) {
        int w0 = words[off];
        int w1 = words[off + 1];

        int oldAmpX = (byte) (w0 & 0xFF);
        int oldAmpY = (byte) ((w0 >> 8) & 0xFF);
        int phaseAmp = (short) (w0 >> 16);
        int tunnelAcc = (w1 >>> 10) & 0x1F;
        int metaTop = w1 & 0xFFFC0000;

        int candX = (temp == 64) ? intTanh64Fast(fieldX) : intTanh128(fieldX, temp);
        int candY = (temp == 64) ? intTanh64Fast(fieldY) : intTanh128(fieldY, temp);
        int newAmpX = damp ? ((oldAmpX * 3 + candX) >> 2) : candX;
        int newAmpY = damp ? ((oldAmpY * 3 + candY) >> 2) : candY;

        int mag = (fieldX < 0 ? -fieldX : fieldX) + (fieldY < 0 ? -fieldY : fieldY);
        int halfStep = (mag <= 12) ? 1 : 0;
        int conf;
        if (halfStep != 0) {
            conf = mag * 42;
        } else {
            conf = 512 + ((mag - 12) << 2);
            if (conf > 1023) conf = 1023;
        }

        // Only accumulate/fire tunneling under negative reward (never corrupt pure inference)
        int tunneled = 0;
        if (reward < 0) {
            tunnelAcc += 4;
            if (tunnelAcc >= 16) {
                tunnelAcc = 0;
                tunneled = 1;
                int dirSign = (w1 & 0x10000000) == 0 ? 1 : -1;
                newAmpY = clamp(dirSign * 96 + (newAmpY >> 1), -127, 127);
                newAmpX = clamp(newAmpX + (fieldX >= 0 ? 32 : -32), -127, 127);
            }
        } else if (tunnelAcc > 0) {
            tunnelAcc--;
        }

        // Hebbian-aligned CRAM phaseAmp plasticity when reward != 0
        if (reward != 0) {
            int sign = (newAmpX >= 0) ? 1 : -1;
            phaseAmp = clamp(phaseAmp + sign * (reward << 4), -PHASE_CLAMP, PHASE_CLAMP);
        }

        int flags = FLAG_INITIALIZED | halfStep | (tunneled << 1);
        words[off] = (newAmpX & 0xFF) | ((newAmpY & 0xFF) << 8) | (phaseAmp << 16);
        words[off + 1] = (conf & 0x3FF) | ((tunnelAcc & 0x1F) << 10) | (flags << 15) | metaTop;
        return flags;
    }

    /** Packs the four evolvable neuron genes and resets transient amplitudes/state. */
    public static void setNeuronGenes(int[] words, int off, int phaseAmp, int bias, int fw0, int fw1) {
        int clampedPhase = clamp(phaseAmp, -PHASE_CLAMP, PHASE_CLAMP);
        int clampedBias = clamp(bias, -8, 7);
        int clampedFw0 = clamp(fw0, -4, 3);
        int clampedFw1 = clamp(fw1, -4, 3);
        words[off] = (clampedPhase << 16);
        int w1 = words[off + 1] & 0xF0000000;
        w1 |= 512;
        w1 |= (FLAG_INITIALIZED << 15);
        w1 |= (clampedBias & 0xF) << 18;
        w1 |= (clampedFw0 & 0x7) << 22;
        w1 |= (clampedFw1 & 0x7) << 25;
        words[off + 1] = w1;
    }

    /** Clears transient activation state (ampX, ampY, tunnelAcc) while keeping genes intact. */
    public static void resetNeuronState(int[] words, int off) {
        words[off] &= 0xFFFF0000;
        words[off + 1] = (words[off + 1] & 0xFFFC0000) | 512 | (FLAG_INITIALIZED << 15);
    }

    // -------------------------------------------------------------------------
    // Initialization & Parallel Stepping
    // -------------------------------------------------------------------------

    private void initializeLattice(long seedVal) {
        final int n = neuronCount;
        final int[] words = this.neuronWords;
        EntityList.runParallel(n, (workerIdx, start, end) -> {
            for (int q = start; q < end; q++) {
                long s1 = splitmix64(seedVal ^ ((long) q * GOLDEN64));
                long s2 = splitmix64(s1);

                int initAmpX = (int) ((s2 >>> 32) & 31L) - 16;
                int initAmpY = (int) ((s2 >>> 40) & 31L) - 16;
                int phaseAmp = 0;

                int fw0 = (int) (s1 & 7L) - 3;
                if (fw0 == 0) fw0 = 1;
                int fw1 = (int) ((s1 >>> 4) & 7L) - 3;
                if (fw1 == 0) fw1 = -1;
                int bias = (int) ((s1 >>> 8) & 7L) - 3; // [-3..4]
                int wormholeDir = (int) ((s1 >>> 12) & 0xFL);

                int w0 = (initAmpX & 0xFF) | ((initAmpY & 0xFF) << 8) | (phaseAmp << 16);
                int w1 = 512 // confidence [0..1023] in bits 0..9
                        | (0 << 10) // tunnelAcc [0..31] in bits 10..14
                        | (FLAG_INITIALIZED << 15) // flags in bits 15..17
                        | ((bias & 0xF) << 18) // signed 4-bit bias in bits 18..21
                        | ((fw0 & 0x7) << 22) // signed 3-bit fw0 in bits 22..24
                        | ((fw1 & 0x7) << 25) // signed 3-bit fw1 in bits 25..27
                        | ((wormholeDir & 0xF) << 28);

                int off = q * NEURON_INTS;
                words[off] = w0;
                words[off + 1] = w1;
            }
        });
        totalUpdates = 0;
        totalTunnels = 0;
        lastHalfStepCount = 0;
        lastAvgConfidence = 512;
        lastMeanEnergy = 0;
    }

    /**
     * Returns the direct in-RAM working mirror of the mmap-backed neuron array
     * (2 ints / 8 bytes per neuron). Workers operate directly on this array at
     * full DDR4 speed without triggering OS ext4 dirty-page writeback stalls;
     * call {@link #syncToMmap()} or {@link #flush()} to commit to the
     * {@code MAP_SHARED} file.
     */
    public int[] words() {
        checkOpen();
        return neuronWords;
    }

    /** Loads all neuron words from the {@code MAP_SHARED} mmap file into RAM. */
    public void loadFromMmap() {
        checkOpen();
        IntBuffer ib = neuronRegion.duplicate().order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
        ib.get(neuronWords, 0, neuronWords.length);
    }

    /** Commits all neuron words and header telemetry to the {@code MAP_SHARED} mmap file. */
    public void syncToMmap() {
        checkOpen();
        IntBuffer ib = neuronRegion.duplicate().order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
        ib.put(neuronWords, 0, neuronWords.length);
        writeHeader();
    }

    /**
     * Returns an independent, thread-safe {@link IntBuffer} view of the
     * {@code mmap} neuron array (2 ints / 8 bytes per neuron).
     */
    public IntBuffer neuronIntBuffer() {
        checkOpen();
        return neuronRegion.duplicate().order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
    }

    /**
     * Division-free pure-integer CRAM quantum neuron step in-place on 2 packed
     * ints at {@code words[off..off+1]}.
     *
     * @return flags bitmask: bit 0 = half-step, bit 1 = tunneled, bit 2 = init
     */
    public static int stepNeuronInPlace(
            int[] words, int off,
            int fiberAmpX, int fiberAmpY,
            int sensorX, int sensorY,
            int reward, int temp) {
        int w0 = words[off];
        int w1 = words[off + 1];

        int oldAmpX = (byte) (w0 & 0xFF);
        int oldAmpY = (byte) ((w0 >> 8) & 0xFF);
        int phaseAmp = (short) (w0 >> 16);

        int tunnelAcc = (w1 >>> 10) & 0x1F;
        // Sign-extend packed weights & bias (zero branches!)
        int bias = (w1 << 10) >> 28; // bits 18..21
        int fw0 = (w1 << 7) >> 29;   // bits 22..24
        int fw1 = (w1 << 4) >> 29;   // bits 25..27
        int metaTop = w1 & 0xFFFC0000; // preserve bias, fw0, fw1, wormholeDir

        // Interwoven fiber field + external sensor + learned CRAM phase basin
        int fieldX = sensorX + ((fw0 * fiberAmpX) >> 3) + bias + (phaseAmp >> 9);
        int fieldY = sensorY + ((fw1 * fiberAmpY) >> 3) - (bias >> 1);

        // Division-free pure-integer int_tanh_128 damped relaxation
        int candX = (temp == 64) ? intTanh64Fast(fieldX) : intTanh128(fieldX, temp);
        int candY = (temp == 64) ? intTanh64Fast(fieldY) : intTanh128(fieldY, temp);
        int newAmpX = (oldAmpX * 3 + candX) >> 2;
        int newAmpY = (oldAmpY * 3 + candY) >> 2;

        // Half-step superposition band & division-free confidence [0..1023]
        int mag = (fieldX < 0 ? -fieldX : fieldX) + (fieldY < 0 ? -fieldY : fieldY);
        int halfStep = (mag <= 12) ? 1 : 0;
        int conf;
        if (halfStep != 0) {
            conf = mag * 42; // 0..504
        } else {
            conf = 512 + ((mag - 12) << 2);
            if (conf > 1023) conf = 1023;
        }

        // Quantum tunneling accumulator: tension/half-step builds tunnelAcc -> burst at 16
        int tunneled = 0;
        if (halfStep != 0 || reward < 0) {
            tunnelAcc += (reward < 0) ? 4 : 1;
            if (tunnelAcc >= 16) {
                tunnelAcc = 0;
                tunneled = 1;
                int dirSign = (w1 & 0x10000000) == 0 ? 1 : -1;
                newAmpY = clamp(dirSign * 96 + (newAmpY >> 1), -127, 127);
                newAmpX = clamp(newAmpX + (sensorX >= 0 ? 32 : -32), -127, 127);
            }
        } else if (tunnelAcc > 0) {
            tunnelAcc--;
        }

        // Online CRAM phase_amp plasticity
        if (reward != 0) {
            phaseAmp = clamp(phaseAmp + (reward << 4), -PHASE_CLAMP, PHASE_CLAMP);
        }

        int flags = FLAG_INITIALIZED | halfStep | (tunneled << 1);
        words[off] = (newAmpX & 0xFF) | ((newAmpY & 0xFF) << 8) | (phaseAmp << 16);
        words[off + 1] = (conf & 0x3FF) | ((tunnelAcc & 0x1F) << 10) | (flags << 15) | metaTop;
        return flags;
    }

    /**
     * Convenience single-neuron update directly on the mmap buffer.
     */
    public int stepNeuron(int index, int sensorX, int sensorY, int reward) {
        checkIndex(index);
        int off = index * NEURON_INTS;
        int stride = 17 + ((neuronWords[off + 1] >>> 28) & 0xF);
        int nbrOff = ((index + stride) % neuronCount) * NEURON_INTS;
        int nbrW0 = neuronWords[nbrOff];
        int nbrAmpX = (byte) (nbrW0 & 0xFF);
        int nbrAmpY = (byte) ((nbrW0 >> 8) & 0xFF);

        int flags = stepNeuronInPlace(neuronWords, off, nbrAmpX, nbrAmpY,
                sensorX, sensorY, reward, cramTemp);

        totalUpdates++;
        if ((flags & FLAG_TUNNELED) != 0) {
            totalTunnels++;
        }
        return flags;
    }

    /**
     * Runs a custom parallel {@link SliceUpdater} across all neurons using
     * {@link EntityList#runParallel} and folds per-worker telemetry into the
     * lattice header.
     */
    public void runParallelStep(SliceUpdater updater) {
        runParallelSlice(0, neuronCount, updater);
    }

    /**
     * Runs a custom parallel {@link SliceUpdater} across the sub-range
     * {@code [rangeStart, rangeEnd)} (e.g. for time-sliced 1M-agent AI waves
     * at 60+ FPS) and folds per-worker telemetry into the lattice header.
     */
    public void runParallelSlice(int rangeStart, int rangeEnd, SliceUpdater updater) {
        checkOpen();
        if (updater == null) {
            throw new IllegalArgumentException("updater must not be null");
        }
        if (rangeStart < 0 || rangeEnd > neuronCount || rangeStart > rangeEnd) {
            throw new IndexOutOfBoundsException(
                    "Neuron range [" + rangeStart + ", " + rangeEnd
                            + ") out of bounds for " + neuronCount);
        }
        int span = rangeEnd - rangeStart;
        if (span == 0) {
            return;
        }
        final int workers = Math.min(workerStats.length, span);
        for (int w = 0; w < workers; w++) {
            workerStats[w][0] = 0;
            workerStats[w][1] = 0;
            workerStats[w][2] = 0;
            workerStats[w][3] = 0;
        }
        EntityList.runParallel(span, (workerIdx, localStart, localEnd) -> {
            updater.updateSlice(this, workerIdx,
                    rangeStart + localStart, rangeStart + localEnd,
                    workerStats[workerIdx]);
        });
        long upd = 0;
        long tun = 0;
        long hs = 0;
        long confSum = 0;
        for (int w = 0; w < workers; w++) {
            upd += workerStats[w][0];
            tun += workerStats[w][1];
            hs += workerStats[w][2];
            confSum += workerStats[w][3];
        }
        totalUpdates += upd;
        totalTunnels += tun;
        lastHalfStepCount = (int) hs;
        lastAvgConfidence = upd > 0 ? (int) (confSum / upd) : 512;
        lastMeanEnergy = 1024 - lastAvgConfidence;
    }

    // -------------------------------------------------------------------------
    // Neuron Accessors & Telemetry
    // -------------------------------------------------------------------------

    public int getAmpX(int index) {
        checkIndex(index);
        return (byte) (neuronWords[index * NEURON_INTS] & 0xFF);
    }

    public int getAmpY(int index) {
        checkIndex(index);
        return (byte) ((neuronWords[index * NEURON_INTS] >> 8) & 0xFF);
    }

    /**
     * Reads one of a neuron's two output channels: {@code 0 = ampX},
     * {@code 1 = ampY}. Each is in {@code [-127..127]}.
     */
    public int getAmp(int index, int channel) {
        if (channel == 0) return getAmpX(index);
        if (channel == 1) return getAmpY(index);
        throw new IllegalArgumentException("channel must be 0 or 1 (received " + channel + ")");
    }

    /**
     * Population-code readout for an arbitrary number of outputs (N-output
     * "getAmps"). A group of {@code groupSize} consecutive neurons starting at
     * {@code base} exposes {@code 2 * groupSize} amplitude slots
     * ({@code ampX, ampY} per neuron). Slot {@code s} (neuron {@code s / 2},
     * channel {@code s % 2}) is summed into output {@code s % outputCount},
     * so every output gets a roughly equal share of slots. Slot order is
     * {@code X0, Y0, X1, Y1, ...}.
     *
     * <p>Each output's value lies in {@code [-127 * slotsPerOutput ..
     * 127 * slotsPerOutput]}; use {@link #readOutputsNormalized} for
     * {@code [-1..1]}. For useful variety, {@code 2 * groupSize} should be at
     * least {@code outputCount} (ideally a few times more).</p>
     *
     * @param base        first neuron of the group (e.g. {@code birdIndex * neuronsPerBird})
     * @param groupSize   number of neurons in the group
     * @param outputCount number of outputs wanted (&gt;= 1)
     * @param out         destination array, length &gt;= outputCount; overwritten
     * @return {@code out}
     */
    public int[] readOutputs(int base, int groupSize, int outputCount, int[] out) {
        checkOpen();
        if (outputCount < 1) {
            throw new IllegalArgumentException("outputCount must be >= 1 (received " + outputCount + ")");
        }
        if (out == null || out.length < outputCount) {
            throw new IllegalArgumentException("out must have length >= outputCount");
        }
        if (groupSize < 0 || base < 0 || (long) base + groupSize > neuronCount) {
            throw new IndexOutOfBoundsException("Neuron range [" + base + ", " + ((long) base + groupSize)
                    + ") out of bounds for " + neuronCount);
        }
        for (int o = 0; o < outputCount; o++) out[o] = 0;
        int o = 0;
        for (int k = 0; k < groupSize; k++) {
            int w0 = neuronWords[(base + k) * NEURON_INTS];
            out[o] += (byte) (w0 & 0xFF);
            if (++o == outputCount) o = 0;
            out[o] += (byte) ((w0 >> 8) & 0xFF);
            if (++o == outputCount) o = 0;
        }
        return out;
    }

    /**
     * Like {@link #readOutputs} but scaled to {@code [-1..1]} floats (each
     * output divided by {@code 127 * slotsContributing}).
     */
    public float[] readOutputsNormalized(int base, int groupSize, int outputCount, float[] out) {
        if (out == null || out.length < outputCount) {
            throw new IllegalArgumentException("out must have length >= outputCount");
        }
        int[] raw = readOutputs(base, groupSize, outputCount, new int[outputCount]);
        int slots = 2 * groupSize;
        for (int o = 0; o < outputCount; o++) {
            int n = slots / outputCount + (o < slots % outputCount ? 1 : 0);
            out[o] = n == 0 ? 0f : raw[o] / (127f * n);
        }
        return out;
    }

    public int getPhaseAmp(int index) {
        checkIndex(index);
        return (short) (neuronWords[index * NEURON_INTS] >> 16);
    }

    public int getBias(int index) {
        checkIndex(index);
        return (neuronWords[index * NEURON_INTS + 1] << 10) >> 28;
    }

    public int getFw0(int index) {
        checkIndex(index);
        return (neuronWords[index * NEURON_INTS + 1] << 7) >> 29;
    }

    public int getFw1(int index) {
        checkIndex(index);
        return (neuronWords[index * NEURON_INTS + 1] << 4) >> 29;
    }

    public int getWormholeDir(int index) {
        checkIndex(index);
        return (neuronWords[index * NEURON_INTS + 1] >>> 28) & 0xF;
    }

    /** Writes neuron {@code index}'s evolvable genes and clears transient amplitudes. */
    public void setGenes(int index, int phaseAmp, int bias, int fw0, int fw1) {
        checkIndex(index);
        setNeuronGenes(neuronWords, index * NEURON_INTS, phaseAmp, bias, fw0, fw1);
    }

    /** Resets transient activation state for {@code count} neurons starting at {@code base}. */
    public void resetSliceState(int base, int count) {
        checkOpen();
        if (count < 0 || base < 0 || (long) base + count > neuronCount) {
            throw new IndexOutOfBoundsException("Neuron range [" + base + ", " + ((long) base + count)
                    + ") out of bounds for " + neuronCount);
        }
        for (int k = 0; k < count; k++) {
            resetNeuronState(neuronWords, (base + k) * NEURON_INTS);
        }
    }

    /** Copies genes (phaseAmp, bias, fw0, fw1) from {@code srcBase} to {@code dstBase} and resets state. */
    public void copySliceGenes(int srcBase, int dstBase, int count) {
        checkOpen();
        if (count < 0 || srcBase < 0 || dstBase < 0
                || (long) srcBase + count > neuronCount || (long) dstBase + count > neuronCount) {
            throw new IndexOutOfBoundsException("Slice copy out of bounds for " + neuronCount);
        }
        for (int k = 0; k < count; k++) {
            int sOff = (srcBase + k) * NEURON_INTS;
            int dOff = (dstBase + k) * NEURON_INTS;
            int phase = (short) (neuronWords[sOff] >> 16);
            int w1s = neuronWords[sOff + 1];
            int bias = (w1s << 10) >> 28;
            int fw0 = (w1s << 7) >> 29;
            int fw1 = (w1s << 4) >> 29;
            setNeuronGenes(neuronWords, dOff, phase, bias, fw0, fw1);
        }
    }

    public int getConfidence(int index) {
        checkIndex(index);
        return neuronWords[index * NEURON_INTS + 1] & 0x3FF;
    }

    public int getTunnelAcc(int index) {
        checkIndex(index);
        return (neuronWords[index * NEURON_INTS + 1] >>> 10) & 0x1F;
    }

    public int getFlags(int index) {
        checkIndex(index);
        return (neuronWords[index * NEURON_INTS + 1] >>> 15) & 0x7;
    }

    public boolean isHalfStep(int index) {
        return (getFlags(index) & FLAG_HALF_STEP) != 0;
    }

    public boolean didTunnel(int index) {
        return (getFlags(index) & FLAG_TUNNELED) != 0;
    }

    public int getNeuronCount() { return neuronCount; }
    public long getSeed() { return seed; }
    public long getMappedBytes() { return mappedBytes; }
    public File getFile() { return file; }
    public int getCramTemp() { return cramTemp; }
    public void setCramTemp(int temp) { this.cramTemp = Math.max(1, temp); }
    public int getCramBetaDiv() { return cramBetaDiv; }
    public void setCramBetaDiv(int betaDiv) { this.cramBetaDiv = Math.max(1, betaDiv); }
    public long getTotalUpdates() { return totalUpdates; }
    public long getTotalTunnels() { return totalTunnels; }
    public int getLastHalfStepCount() { return lastHalfStepCount; }
    public int getLastAvgConfidence() { return lastAvgConfidence; }
    public int getLastMeanEnergy() { return lastMeanEnergy; }

    /** Commits working mirror and syncs dirty mmap pages to disk. */
    public void flush() {
        checkOpen();
        syncToMmap();
        mmap.force();
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        try {
            syncToMmap();
        } catch (RuntimeException ignored) {
        }
        closed = true;
        try {
            channel.close();
        } catch (IOException ignored) {
        }
        try {
            raf.close();
        } catch (IOException ignored) {
        }
        if (deleteOnClose && file.exists()) {
            file.delete();
        }
    }

    private void writeHeader() {
        mmap.putLong(HDR_MAGIC, MAGIC);
        mmap.putInt(HDR_VERSION, VERSION);
        mmap.putInt(HDR_NEURON_COUNT, neuronCount);
        mmap.putLong(HDR_SEED, seed);
        mmap.putLong(HDR_UPDATES, totalUpdates);
        mmap.putLong(HDR_TUNNELS, totalTunnels);
        mmap.putInt(HDR_CRAM_TEMP, cramTemp);
        mmap.putInt(HDR_CRAM_BETA_DIV, cramBetaDiv);
        mmap.putInt(HDR_HALF_STEP_COUNT, lastHalfStepCount);
        mmap.putInt(HDR_AVG_CONFIDENCE, lastAvgConfidence);
        mmap.putInt(HDR_MEAN_ENERGY, lastMeanEnergy);
    }

    private void readHeader() {
        totalUpdates = mmap.getLong(HDR_UPDATES);
        totalTunnels = mmap.getLong(HDR_TUNNELS);
        int t = mmap.getInt(HDR_CRAM_TEMP);
        if (t > 0) cramTemp = t;
        int b = mmap.getInt(HDR_CRAM_BETA_DIV);
        if (b > 0) cramBetaDiv = b;
        lastHalfStepCount = mmap.getInt(HDR_HALF_STEP_COUNT);
        lastAvgConfidence = mmap.getInt(HDR_AVG_CONFIDENCE);
        lastMeanEnergy = mmap.getInt(HDR_MEAN_ENERGY);
    }

    private void checkOpen() {
        if (closed) {
            throw new IllegalStateException("QuantumLattice has been closed");
        }
    }

    private void checkIndex(int index) {
        checkOpen();
        if (index < 0 || index >= neuronCount) {
            throw new IndexOutOfBoundsException(
                    "Neuron index " + index + " out of bounds for " + neuronCount);
        }
    }
}
