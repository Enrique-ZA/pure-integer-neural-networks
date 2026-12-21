package batchrenderer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;

import processing.opengl.PGL;

/**
 * Index buffer for the batch renderer.
 *
 * <p>Rectangles are two triangles each ({@code 0,1,2, 2,3,0} relative to their
 * four-vertex block), so a rectangle-only batch can use one static index
 * pattern that never has to be uploaded again. Ellipses are triangle fans with
 * a variable vertex count, so a batch containing any ellipse gets its indices
 * generated into the dynamic CPU buffer and uploaded with the vertices.</p>
 *
 * <p>Both cases remain a single indexed draw call. The static pattern is
 * re-uploaded only when switching back from a dynamic batch.</p>
 *
 * <p>32-bit indices are used because 100,000 rectangles produce 400,000
 * vertices, which exceeds the 16-bit index range.</p>
 */
public final class IndexBuffer {

    private static final int MODE_UNKNOWN = 0;
    private static final int MODE_QUADS = 1;
    private static final int MODE_DYNAMIC = 2;

    private final int maxQuads;
    private final int maxIndices;
    private final int capacityBytes;
    private final IntBuffer quadIndices;
    private final IntBuffer dynamicIndices;

    private int id;
    private int gpuMode = MODE_UNKNOWN;

    IndexBuffer(int maxQuads) {
        if (maxQuads <= 0) {
            throw new IllegalArgumentException("maxQuads must be positive");
        }
        this.maxQuads = maxQuads;
        this.maxIndices = maxQuads * 6;
        this.capacityBytes = maxIndices * Integer.BYTES;

        quadIndices = allocate(maxIndices);
        dynamicIndices = allocate(maxIndices);
        fillQuadPattern();
    }

    private static IntBuffer allocate(int ints) {
        return ByteBuffer.allocateDirect(ints * Integer.BYTES)
                .order(ByteOrder.nativeOrder())
                .asIntBuffer();
    }

    private void fillQuadPattern() {
        for (int quad = 0; quad < maxQuads; quad++) {
            int base = quad * 4;
            quadIndices.put(base);
            quadIndices.put(base + 1);
            quadIndices.put(base + 2);
            quadIndices.put(base + 2);
            quadIndices.put(base + 3);
            quadIndices.put(base);
        }
        quadIndices.flip();
    }

    /**
     * Creates the GPU index buffer and uploads the static rectangle pattern.
     * Must be called between {@code beginPGL()} and {@code endPGL()}.
     */
    void ensureAllocated(PGL pgl) {
        if (id != 0) {
            return;
        }
        IntBuffer ids = IntBuffer.allocate(1);
        pgl.genBuffers(1, ids);
        id = ids.get(0);
        if (id == 0) {
            throw new IllegalStateException("OpenGL failed to create an index buffer");
        }
        pgl.bindBuffer(PGL.ELEMENT_ARRAY_BUFFER, id);
        quadIndices.position(0);
        quadIndices.limit(maxIndices);
        pgl.bufferData(PGL.ELEMENT_ARRAY_BUFFER, capacityBytes,
                quadIndices, PGL.STATIC_DRAW);
        gpuMode = MODE_QUADS;
    }

    /**
     * Ensures the GPU buffer contains the static rectangle index pattern.
     * Re-uploads it only after a dynamic (ellipse) batch replaced it.
     */
    void ensureQuadPattern(PGL pgl) {
        if (gpuMode == MODE_QUADS) {
            return;
        }
        bind(pgl);
        quadIndices.position(0);
        quadIndices.limit(maxIndices);
        pgl.bufferSubData(PGL.ELEMENT_ARRAY_BUFFER, 0, capacityBytes, quadIndices);
        gpuMode = MODE_QUADS;
    }

    /**
     * Uploads the first {@code indexCount} indices from the dynamic CPU buffer.
     * Used for mixed rectangle/ellipse batches.
     */
    void uploadDynamic(PGL pgl, int indexCount) {
        if (indexCount <= 0) {
            return;
        }
        if (indexCount > maxIndices) {
            throw new IllegalStateException("Index count " + indexCount
                    + " exceeds buffer capacity " + maxIndices);
        }
        bind(pgl);
        dynamicIndices.position(0);
        dynamicIndices.limit(indexCount);
        try {
            pgl.bufferSubData(PGL.ELEMENT_ARRAY_BUFFER, 0,
                    indexCount * Integer.BYTES, dynamicIndices);
        } finally {
            dynamicIndices.limit(maxIndices);
            dynamicIndices.position(indexCount);
        }
        gpuMode = MODE_DYNAMIC;
    }

    /** CPU buffer for indices of a mixed rectangle/ellipse batch. */
    IntBuffer dynamicCpu() {
        return dynamicIndices;
    }

    /** Binds this EBO to {@link PGL#ELEMENT_ARRAY_BUFFER}. */
    void bind(PGL pgl) {
        pgl.bindBuffer(PGL.ELEMENT_ARRAY_BUFFER, id);
    }

    /** Resets the dynamic write position. GPU contents are left untouched. */
    void reset() {
        dynamicIndices.clear();
    }

    /** @return true if the GPU currently holds a dynamic (mixed) index set. */
    boolean hasDynamicIndices() {
        return gpuMode == MODE_DYNAMIC;
    }

    /** Deletes the GPU buffer if it exists. */
    void dispose(PGL pgl) {
        if (id != 0) {
            IntBuffer ids = IntBuffer.allocate(1);
            ids.put(0, id);
            pgl.deleteBuffers(1, ids);
            id = 0;
        }
        gpuMode = MODE_UNKNOWN;
    }

    /** Forgets a GPU id that belongs to a destroyed context. */
    void invalidate() {
        id = 0;
        gpuMode = MODE_UNKNOWN;
    }
}
