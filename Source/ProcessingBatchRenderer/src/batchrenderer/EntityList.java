package batchrenderer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicIntegerArray;
import java.util.concurrent.locks.LockSupport;

/**
 * Bevy-inspired, data-oriented entity container for {@link BatchRenderer}.
 *
 * <p>Entities are stored in dense Structure-of-Arrays (SoA) primitive arrays
 * ({@link #x}, {@link #y}, {@link #width}, {@link #height}, {@link #color},
 * {@link #tag}, and optional {@link #vx}/{@link #vy} or custom named component
 * arrays). Removing an entity with {@link #despawn(int)} performs an O(1)
 * swap-remove so iteration stays contiguous with zero per-frame allocations.</p>
 *
 * <p>Systems can be registered via {@link #addSystem(EntitySystem)} or
 * {@link #addParallelSystem(EntitySystem)} and executed collectively with
 * {@link #update(float)}, or invoked ad-hoc via
 * {@link #forEach(EntitySystem, float)} and
 * {@link #forEachParallel(EntitySystem, float)}. Rendering the entire list is
 * a single call to {@link #render(BatchRenderer)} or
 * {@link BatchRenderer#drawEntities(EntityList)}.</p>
 */
public final class EntityList {

    /** Functional interface for generic parallel range tasks. */
    @FunctionalInterface
    public interface ParallelRangeTask {
        /**
         * Executes work for the half-open index range {@code [start, end)}.
         *
         * @param workerIndex zero-based worker index in {@code [0, workerCount)}
         * @param start       inclusive start index
         * @param end         exclusive end index
         */
        void run(int workerIndex, int start, int end);
    }

    private static final int PARALLEL_THRESHOLD = 4096;
    private static final int WORKER_COUNT =
            Math.max(1, Runtime.getRuntime().availableProcessors());

    /**
     * Zero-allocation, low-latency barrier worker pool. Workers spin briefly
     * between consecutive {@link #runParallel} calls within the same frame so
     * multi-phase simulations avoid kernel futex wakeup spikes, then park when
     * idle.
     */
    private static final class FastPool {
        private final int workerCount;
        private final Thread[] workers;
        private final AtomicIntegerArray workerTargetGen;
        private final Object dispatchLock = new Object();

        private int totalCount;
        private int activeWorkers;
        private ParallelRangeTask currentTask;
        private final AtomicInteger remaining = new AtomicInteger();
        private Thread caller;
        private volatile Throwable error;

        FastPool(int workerCount) {
            this.workerCount = workerCount;
            int poolThreads = Math.max(0, workerCount - 1);
            this.workers = new Thread[poolThreads];
            this.workerTargetGen = new AtomicIntegerArray(poolThreads);
            for (int i = 0; i < poolThreads; i++) {
                final int slot = i;
                final int workerIdx = i + 1;
                Thread t = new Thread(() -> workerLoop(slot, workerIdx),
                        "batchrenderer-worker-" + workerIdx);
                t.setDaemon(true);
                t.start();
                this.workers[i] = t;
            }
        }

        private void workerLoop(int slot, int workerIdx) {
            int seenGen = 0;
            while (true) {
                int gen = workerTargetGen.get(slot);
                if (gen == seenGen) {
                    int spins = 0;
                    while ((gen = workerTargetGen.get(slot)) == seenGen) {
                        if (spins < 512) {
                            Thread.onSpinWait();
                            spins++;
                        } else {
                            LockSupport.parkNanos(2_000_000L);
                        }
                    }
                }
                seenGen = gen;
                // Because workerTargetGen.get(slot) establishes happens-before
                // with caller's set(slot, gen), all dispatch fields are safely
                // visible and only explicitly assigned slots ever execute.
                int aw = activeWorkers;
                int n = totalCount;
                ParallelRangeTask task = currentTask;
                Thread waiter = caller;
                int start = (int) (((long) workerIdx * n) / aw);
                int end = (int) (((long) (workerIdx + 1) * n) / aw);
                try {
                    if (start < end) {
                        task.run(workerIdx, start, end);
                    }
                } catch (Throwable t) {
                    error = t;
                } finally {
                    if (remaining.decrementAndGet() == 0) {
                        LockSupport.unpark(waiter);
                    }
                }
            }
        }

        void run(int n, ParallelRangeTask task) {
            int aw = Math.min(workerCount, n);
            if (aw <= 1) {
                task.run(0, 0, n);
                return;
            }
            synchronized (dispatchLock) {
                this.totalCount = n;
                this.activeWorkers = aw;
                this.currentTask = task;
                this.caller = Thread.currentThread();
                this.error = null;
                this.remaining.set(aw - 1);

                // Signal ONLY the exact aw - 1 worker slots participating in this dispatch.
                for (int i = 0; i < aw - 1; i++) {
                    workerTargetGen.lazySet(i, workerTargetGen.get(i) + 1);
                }
                // Full fence via volatile set on last slot + unpark ensures visibility.
                for (int i = 0; i < aw - 1; i++) {
                    workerTargetGen.set(i, workerTargetGen.get(i));
                    LockSupport.unpark(workers[i]);
                }

                // Caller executes slice 0 immediately.
                int end0 = (int) (((long) n) / aw);
                try {
                    if (end0 > 0) {
                        task.run(0, 0, end0);
                    }
                } catch (Throwable t) {
                    error = t;
                }

                int spins = 0;
                while (remaining.get() > 0) {
                    if (spins < 4096) {
                        Thread.onSpinWait();
                        spins++;
                    } else {
                        LockSupport.parkNanos(500_000L);
                    }
                }

                Throwable err = this.error;
                this.currentTask = null;
                if (err != null) {
                    if (err instanceof RuntimeException) {
                        throw (RuntimeException) err;
                    }
                    throw new RuntimeException("Parallel entity task failed", err);
                }
            }
        }
    }

    private static final FastPool POOL = new FastPool(WORKER_COUNT);

    private static final class SystemEntry {
        final EntitySystem system;
        final boolean parallel;

        SystemEntry(EntitySystem system, boolean parallel) {
            this.system = system;
            this.parallel = parallel;
        }
    }

    private final int capacity;
    private int count;
    private boolean opaque;
    private boolean compactPoints;
    private ByteBuffer directPointBytes;

    /** Dense entity X positions (top-left of quad). */
    public final float[] x;
    /** Dense entity Y positions (top-left of quad). */
    public final float[] y;
    /** Dense entity widths. */
    public final float[] width;
    /** Dense entity heights. */
    public final float[] height;
    /** Dense Processing ARGB colours. */
    public final int[] colors;
    /** Dense user-defined integer tags or flags. */
    public final int[] tag;

    /** Optional dense X velocities (allocated via {@link #enableVelocity()}). */
    public float[] vx;
    /** Optional dense Y velocities (allocated via {@link #enableVelocity()}). */
    public float[] vy;

    private final Map<String, float[]> floatComponents = new LinkedHashMap<>();
    private final Map<String, int[]> intComponents = new LinkedHashMap<>();
    private final Map<String, byte[]> byteComponents = new LinkedHashMap<>();
    private final List<SystemEntry> systems = new ArrayList<>();

    /**
     * Creates an entity list with fixed capacity and no velocity arrays.
     *
     * @param capacity maximum number of entities, at least 1
     */
    public EntityList(int capacity) {
        this(capacity, false);
    }

    /**
     * Creates an entity list with fixed capacity.
     *
     * @param capacity     maximum number of entities, at least 1
     * @param withVelocity whether to allocate {@link #vx} and {@link #vy}
     */
    public EntityList(int capacity, boolean withVelocity) {
        if (capacity <= 0) {
            throw new IllegalArgumentException(
                    "EntityList capacity must be at least 1 (received " + capacity + ")");
        }
        this.capacity = capacity;
        this.x = new float[capacity];
        this.y = new float[capacity];
        this.width = new float[capacity];
        this.height = new float[capacity];
        this.colors = new int[capacity];
        this.tag = new int[capacity];
        if (withVelocity) {
            enableVelocity();
        }
    }

    /** Allocates {@link #vx} and {@link #vy} if not already allocated. */
    public void enableVelocity() {
        if (vx == null) {
            vx = new float[capacity];
            vy = new float[capacity];
        }
    }

    /** @return maximum number of entities this list can hold. */
    public int capacity() {
        return capacity;
    }

    /** @return current number of live entities. */
    public int size() {
        return count;
    }

    /** @return {@code true} if there are no live entities. */
    public boolean isEmpty() {
        return count == 0;
    }

    /** @return {@code true} if the list is marked fully opaque (skips alpha blending in point pass). */
    public boolean isOpaque() {
        return opaque;
    }

    /**
     * Marks all entities in this list as opaque (alpha = 255), allowing
     * {@link BatchRenderer#drawPoints(EntityList)} to disable GPU alpha
     * blending for higher fill-rate performance.
     */
    public void setOpaque(boolean opaque) {
        this.opaque = opaque;
    }

    /**
     * @return {@code true} if compact 8-byte integer-coordinate points
     *         ({@code short x, short y, ubyte4 rgba}) are enabled.
     */
    public boolean isCompactPoints() {
        return compactPoints;
    }

    /**
     * Enables compact 8-byte-per-particle GPU upload ({@code short x, short y,
     * rgba}) in {@link BatchRenderer#drawPoints(EntityList)} when coordinates
     * are integer pixels within {@code -32768..32767}. Cuts GPU bandwidth by 33%.
     */
    public void setCompactPoints(boolean compactPoints) {
        this.compactPoints = compactPoints;
    }

    /**
     * Allocates a direct 8-byte-per-entity GPU staging buffer
     * ({@code [int16 x, int16 y, uint8 r,g,b,a]}) owned by this list.
     * Systems can populate it directly via {@link #directPointIntBuffer()} so
     * {@link BatchRenderer#drawPoints(EntityList)} uploads straight to OpenGL
     * with zero CPU repacking copy.
     */
    public void enableDirectPoints() {
        if (directPointBytes == null) {
            directPointBytes = ByteBuffer.allocateDirect(capacity * 8)
                    .order(ByteOrder.nativeOrder());
            compactPoints = true;
        }
    }

    /** @return {@code true} if {@link #enableDirectPoints()} was called. */
    public boolean hasDirectPoints() {
        return directPointBytes != null;
    }

    /**
     * Returns a thread-safe independent {@link IntBuffer} view of the direct
     * point buffer (2 ints per entity: {@code (x & 0xFFFF) | (y << 16)} and
     * little-endian RGBA {@code (c & 0xFF00FF00) | ((c & 0xFF) << 16) | ((c >>> 16) & 0xFF)}).
     */
    public IntBuffer directPointIntBuffer() {
        if (directPointBytes == null) {
            enableDirectPoints();
        }
        return directPointBytes.duplicate().order(ByteOrder.nativeOrder()).asIntBuffer();
    }

    /** Package-private raw buffer for {@link PointPass} zero-copy GPU upload. */
    ByteBuffer directPointBytes() {
        return directPointBytes;
    }

    /**
     * Copies integer {@code (x, y)} coordinates from the direct point buffer
     * back into {@link #x} and {@link #y} (for CPU-side inspection or tests).
     */
    public void syncCoordsFromDirectPoints() {
        if (directPointBytes == null) {
            return;
        }
        IntBuffer ib = directPointIntBuffer();
        int n = count;
        for (int i = 0; i < n; i++) {
            int xy = ib.get(i * 2);
            x[i] = (short) (xy & 0xFFFF);
            y[i] = (short) (xy >>> 16);
        }
    }

    /** @return {@code true} if the list has reached {@link #capacity()}. */
    public boolean isFull() {
        return count >= capacity;
    }

    /** @return number of worker threads used by parallel systems. */
    public static int workerCount() {
        return WORKER_COUNT;
    }

    /**
     * Spawns a new entity at the end of the dense arrays.
     *
     * @return the entity's current dense index, or {@code -1} if full
     */
    public int spawn(float x, float y, float width, float height, int color) {
        return spawn(x, y, width, height, color, 0);
    }

    /**
     * Spawns a new entity with a tag at the end of the dense arrays.
     *
     * @return the entity's current dense index, or {@code -1} if full
     */
    public int spawn(float x, float y, float width, float height, int color, int tag) {
        if (count >= capacity) {
            return -1;
        }
        int idx = count++;
        this.x[idx] = x;
        this.y[idx] = y;
        this.width[idx] = width;
        this.height[idx] = height;
        this.colors[idx] = color;
        this.tag[idx] = tag;
        if (vx != null) {
            vx[idx] = 0f;
            vy[idx] = 0f;
        }
        return idx;
    }

    /**
     * Spawns a new entity with velocity (enabling velocity arrays if needed).
     *
     * @return the entity's current dense index, or {@code -1} if full
     */
    public int spawn(float x, float y, float width, float height,
                     float vx, float vy, int color) {
        return spawn(x, y, width, height, vx, vy, color, 0);
    }

    /**
     * Spawns a new entity with velocity and tag.
     *
     * @return the entity's current dense index, or {@code -1} if full
     */
    public int spawn(float x, float y, float width, float height,
                     float vx, float vy, int color, int tag) {
        if (this.vx == null) {
            enableVelocity();
        }
        if (count >= capacity) {
            return -1;
        }
        int idx = count++;
        this.x[idx] = x;
        this.y[idx] = y;
        this.width[idx] = width;
        this.height[idx] = height;
        this.vx[idx] = vx;
        this.vy[idx] = vy;
        this.colors[idx] = color;
        this.tag[idx] = tag;
        return idx;
    }

    /**
     * Removes the entity at {@code index} in O(1) time by swapping the last
     * live entity into {@code index}. All built-in and custom component arrays
     * are kept in sync.
     *
     * @param index dense index in {@code [0, size())}
     */
    public void despawn(int index) {
        if (index < 0 || index >= count) {
            throw new IndexOutOfBoundsException(
                    "Entity index " + index + " out of bounds for size " + count);
        }
        int last = --count;
        if (index != last) {
            x[index] = x[last];
            y[index] = y[last];
            width[index] = width[last];
            height[index] = height[last];
            colors[index] = colors[last];
            tag[index] = tag[last];
            if (vx != null) {
                vx[index] = vx[last];
                vy[index] = vy[last];
            }
            for (float[] arr : floatComponents.values()) {
                arr[index] = arr[last];
            }
            for (int[] arr : intComponents.values()) {
                arr[index] = arr[last];
            }
            for (byte[] arr : byteComponents.values()) {
                arr[index] = arr[last];
            }
        }
    }

    /** Removes all entities in O(1) time without deallocating storage. */
    public void clear() {
        count = 0;
    }

    /**
     * Sets the active entity count directly (for bulk-populated lists).
     *
     * @param newSize new count in {@code [0, capacity()]}
     */
    public void setSize(int newSize) {
        if (newSize < 0 || newSize > capacity) {
            throw new IllegalArgumentException(
                    "EntityList size " + newSize + " out of range 0.." + capacity);
        }
        count = newSize;
    }

    /**
     * Registers or retrieves a named {@code float[]} component array of length
     * {@link #capacity()}.
     */
    public float[] addFloatComponent(String name) {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("Component name must not be empty");
        }
        return floatComponents.computeIfAbsent(name, k -> new float[capacity]);
    }

    /**
     * Registers or retrieves a named {@code int[]} component array of length
     * {@link #capacity()}.
     */
    public int[] addIntComponent(String name) {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("Component name must not be empty");
        }
        return intComponents.computeIfAbsent(name, k -> new int[capacity]);
    }

    /**
     * Registers or retrieves a named {@code byte[]} component array of length
     * {@link #capacity()}.
     */
    public byte[] addByteComponent(String name) {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("Component name must not be empty");
        }
        return byteComponents.computeIfAbsent(name, k -> new byte[capacity]);
    }

    /** Returns an existing {@code float[]} component array, or {@code null}. */
    public float[] floatComponent(String name) {
        return floatComponents.get(name);
    }

    /** Returns an existing {@code int[]} component array, or {@code null}. */
    public int[] intComponent(String name) {
        return intComponents.get(name);
    }

    /** Returns an existing {@code byte[]} component array, or {@code null}. */
    public byte[] byteComponent(String name) {
        return byteComponents.get(name);
    }

    /**
     * Appends a single-threaded system to the update schedule.
     *
     * @return {@code this} for chaining
     */
    public EntityList addSystem(EntitySystem system) {
        if (system == null) {
            throw new IllegalArgumentException("system must not be null");
        }
        systems.add(new SystemEntry(system, false));
        return this;
    }

    /**
     * Appends a multi-threaded system to the update schedule.
     *
     * @return {@code this} for chaining
     */
    public EntityList addParallelSystem(EntitySystem system) {
        if (system == null) {
            throw new IllegalArgumentException("system must not be null");
        }
        systems.add(new SystemEntry(system, true));
        return this;
    }

    /** Removes all registered systems. */
    public void clearSystems() {
        systems.clear();
    }

    /**
     * Runs all registered systems in registration order for the given delta
     * time {@code dt}.
     */
    public void update(float dt) {
        int n = count;
        if (n == 0) {
            return;
        }
        for (int i = 0; i < systems.size(); i++) {
            SystemEntry entry = systems.get(i);
            if (entry.parallel) {
                forEachParallel(entry.system, dt);
            } else {
                entry.system.update(this, 0, n, dt);
            }
        }
    }

    /** Runs {@code system} single-threaded over all live entities. */
    public void forEach(EntitySystem system, float dt) {
        if (system == null) {
            throw new IllegalArgumentException("system must not be null");
        }
        if (count > 0) {
            system.update(this, 0, count, dt);
        }
    }

    /**
     * Runs {@code system} in parallel across worker threads over disjoint
     * slices of {@code [0, size())}. Falls back to single-threaded execution
     * for small counts.
     */
    public void forEachParallel(EntitySystem system, float dt) {
        if (system == null) {
            throw new IllegalArgumentException("system must not be null");
        }
        int n = count;
        if (n <= 0) {
            return;
        }
        if (n < PARALLEL_THRESHOLD || WORKER_COUNT <= 1) {
            system.update(this, 0, n, dt);
            return;
        }
        runParallel(n, (workerIdx, start, end) -> system.update(this, start, end, dt));
    }

    /**
     * Splits {@code [0, totalCount)} into {@link #workerCount()} balanced
     * ranges and executes {@code task} in parallel, blocking until all slices
     * finish.
     */
    public static void runParallel(int totalCount, ParallelRangeTask task) {
        if (totalCount <= 0 || task == null) {
            return;
        }
        POOL.run(totalCount, task);
    }

    /**
     * Submits all live entities to {@code renderer} as axis-aligned quads.
     * Must be called between {@link BatchRenderer#begin()} and
     * {@link BatchRenderer#end()}.
     */
    public void render(BatchRenderer renderer) {
        if (renderer == null) {
            throw new IllegalArgumentException("renderer must not be null");
        }
        renderer.drawEntities(this);
    }

    /**
     * Submits all live entities as compact 1x1 GPU points via
     * {@link BatchRenderer#drawPoints(EntityList)}.
     */
    public void renderPoints(BatchRenderer renderer) {
        if (renderer == null) {
            throw new IllegalArgumentException("renderer must not be null");
        }
        renderer.drawPoints(this);
    }
}
