package batchrenderer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

import processing.opengl.PGL;

/**
 * Interleaved CPU/GPU vertex buffer used by {@link BatchRenderer}.
 *
 * <p>The CPU side is a direct NIO {@link FloatBuffer} allocated once at
 * construction. The GPU side is a single Vertex Buffer Object (VBO) that is
 * created lazily once a valid OpenGL context is available and then reused for
 * every frame. Geometry is uploaded with {@code glBufferSubData}, so the buffer
 * is never reallocated while the batch renderer is alive.</p>
 *
 * <p>This class is library plumbing; typical sketches only interact with
 * {@link BatchRenderer}.</p>
 */
public final class VertexBuffer {

    private final int maxVertices;
    private final int capacityFloats;
    private final int capacityBytes;
    private final FloatBuffer cpu;

    private int id;

    VertexBuffer(int maxVertices) {
        if (maxVertices <= 0) {
            throw new IllegalArgumentException("maxVertices must be positive");
        }
        this.maxVertices = maxVertices;
        this.capacityFloats = maxVertices * Vertex.FLOATS_PER_VERTEX;
        this.capacityBytes = capacityFloats * Float.BYTES;

        ByteBuffer bytes = ByteBuffer.allocateDirect(capacityBytes)
                .order(ByteOrder.nativeOrder());
        this.cpu = bytes.asFloatBuffer();
    }

    /**
     * Creates the GPU buffer if it does not exist yet.
     *
     * <p>Must be called between {@code beginPGL()} and {@code endPGL()}.</p>
     */
    void ensureAllocated(PGL pgl) {
        if (id != 0) {
            return;
        }
        java.nio.IntBuffer ids = java.nio.IntBuffer.allocate(1);
        pgl.genBuffers(1, ids);
        id = ids.get(0);
        if (id == 0) {
            throw new IllegalStateException("OpenGL failed to create a vertex buffer");
        }
        pgl.bindBuffer(PGL.ARRAY_BUFFER, id);
        // Preallocate the full capacity. DYNAMIC_DRAW because contents change
        // every frame and are uploaded with bufferSubData (see upload()).
        pgl.bufferData(PGL.ARRAY_BUFFER, capacityBytes, null, PGL.DYNAMIC_DRAW);
    }

    /** @return the CPU buffer geometry is written into. */
    FloatBuffer cpu() {
        return cpu;
    }

    /**
     * Uploads the first {@code vertexCount} vertices of the CPU buffer and
     * leaves this VBO bound to {@link PGL#ARRAY_BUFFER}.
     */
    void upload(PGL pgl, int vertexCount) {
        if (vertexCount <= 0) {
            return;
        }
        if (vertexCount > maxVertices) {
            throw new IllegalStateException("Vertex count " + vertexCount
                    + " exceeds buffer capacity " + maxVertices);
        }
        bind(pgl);
        int usedFloats = vertexCount * Vertex.FLOATS_PER_VERTEX;
        cpu.position(0);
        cpu.limit(usedFloats);
        try {
            pgl.bufferSubData(PGL.ARRAY_BUFFER, 0, usedFloats * Float.BYTES, cpu);
        } finally {
            cpu.limit(capacityFloats);
            cpu.position(usedFloats);
        }
    }

    /**
     * Uploads a contiguous slice of vertices with {@code glBufferSubData},
     * leaving the rest of the GPU buffer untouched. This is the path used for
     * partial updates of retained geometry.
     *
     * @param firstVertex index of the first vertex to upload
     * @param vertexCount number of vertices to upload
     */
    void uploadRange(PGL pgl, int firstVertex, int vertexCount) {
        if (vertexCount <= 0) {
            return;
        }
        if (firstVertex < 0 || firstVertex + vertexCount > maxVertices) {
            throw new IllegalStateException("Vertex range " + firstVertex + " + "
                    + vertexCount + " exceeds buffer capacity " + maxVertices);
        }
        bind(pgl);
        int firstFloat = firstVertex * Vertex.FLOATS_PER_VERTEX;
        int floatCount = vertexCount * Vertex.FLOATS_PER_VERTEX;
        cpu.position(firstFloat);
        cpu.limit(firstFloat + floatCount);
        try {
            pgl.bufferSubData(PGL.ARRAY_BUFFER, firstFloat * Float.BYTES,
                    floatCount * Float.BYTES, cpu);
        } finally {
            cpu.limit(capacityFloats);
            cpu.position(firstFloat + floatCount);
        }
    }

    /** Binds this VBO to {@link PGL#ARRAY_BUFFER}. */
    void bind(PGL pgl) {
        pgl.bindBuffer(PGL.ARRAY_BUFFER, id);
    }

    /** Resets the CPU write position. GPU contents are left untouched. */
    void reset() {
        cpu.clear();
    }

    /** Deletes the GPU buffer if it exists. */
    void dispose(PGL pgl) {
        if (id != 0) {
            java.nio.IntBuffer ids = java.nio.IntBuffer.allocate(1);
            ids.put(0, id);
            pgl.deleteBuffers(1, ids);
            id = 0;
        }
        reset();
    }

    /**
     * Forgets a GPU id that belongs to a destroyed context without trying to
     * delete it. The CPU buffer remains usable.
     */
    void invalidate() {
        id = 0;
        reset();
    }
}
