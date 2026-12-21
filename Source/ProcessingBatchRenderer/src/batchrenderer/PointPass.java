package batchrenderer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;

import processing.core.PMatrix3D;
import processing.opengl.PGL;

/**
 * Compact 12-byte-per-particle {@code GL_POINTS} renderer used by
 * {@link BatchRenderer#drawPoints(EntityList)}.
 *
 * <p>Each particle occupies 12 bytes: {@code [float x, float y, uint32 abgr]}
 * (8x-10x smaller than a 4-vertex quad), allowing 1,000,000+ 1x1 particles
 * to be packed in parallel, uploaded, and drawn in a single {@code drawArrays}
 * call at 60+ FPS.</p>
 */
final class PointPass {

    private static final int FLOAT_STRIDE_BYTES = 12;
    private static final int COMPACT_STRIDE_BYTES = 8;
    private static final int POS_ATTR = 0;
    private static final int COLOR_ATTR = 1;

    private final float[] matrixValues = new float[16];
    private final FloatBuffer matrixBuffer = ByteBuffer
            .allocateDirect(16 * Float.BYTES)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer();

    private ByteBuffer cpuBytes;
    private int cpuCapacityBytes;
    private int gpuCapacityBytes;

    private static final int VBO_RING_SIZE = 3;
    private final int[] vbos = new int[VBO_RING_SIZE];
    private int vboIndex;
    private int program;
    private int uProjection = -1;

    int draw(PGL pgl, PMatrix3D projection,
             EntityList entities, int offset, int count,
             boolean identity,
             float m00, float m01, float m02,
             float m10, float m11, float m12) {
        if (count <= 0) {
            return 0;
        }
        final boolean direct = entities.hasDirectPoints() && identity;
        final boolean compact = direct || (entities.isCompactPoints() && identity);
        final int stride = compact ? COMPACT_STRIDE_BYTES : FLOAT_STRIDE_BYTES;
        final int byteCount = count * stride;

        ensureGpuCapacity(pgl, byteCount);
        ensureProgram(pgl);

        final ByteBuffer uploadBuf;
        final int uploadStart;
        if (direct) {
            uploadBuf = entities.directPointBytes();
            uploadStart = offset * COMPACT_STRIDE_BYTES;
        } else {
            ensureCpuCapacity(byteCount);
            if (compact) {
                packCompactPoints(entities, offset, count);
            } else {
                packFloatPoints(entities, offset, count, identity,
                        m00, m01, m02, m10, m11, m12);
            }
            uploadBuf = cpuBytes;
            uploadStart = 0;
        }

        int activeVbo = vbos[vboIndex];
        vboIndex = (vboIndex + 1) % VBO_RING_SIZE;

        pgl.bindBuffer(PGL.ARRAY_BUFFER, activeVbo);
        uploadBuf.position(uploadStart);
        uploadBuf.limit(uploadStart + byteCount);
        try {
            pgl.bufferSubData(PGL.ARRAY_BUFFER, 0, byteCount, uploadBuf);
        } finally {
            uploadBuf.clear();
        }

        pgl.useProgram(program);
        uploadProjection(pgl, projection);

        pgl.enableVertexAttribArray(POS_ATTR);
        pgl.enableVertexAttribArray(COLOR_ATTR);
        if (compact) {
            pgl.vertexAttribPointer(POS_ATTR, 2, PGL.SHORT, false, COMPACT_STRIDE_BYTES, 0);
            pgl.vertexAttribPointer(COLOR_ATTR, 4, PGL.UNSIGNED_BYTE, true, COMPACT_STRIDE_BYTES, 4);
        } else {
            pgl.vertexAttribPointer(POS_ATTR, 2, PGL.FLOAT, false, FLOAT_STRIDE_BYTES, 0);
            pgl.vertexAttribPointer(COLOR_ATTR, 4, PGL.UNSIGNED_BYTE, true, FLOAT_STRIDE_BYTES, 8);
        }

        pgl.drawArrays(PGL.POINTS, 0, count);

        pgl.disableVertexAttribArray(POS_ATTR);
        pgl.disableVertexAttribArray(COLOR_ATTR);
        pgl.bindBuffer(PGL.ARRAY_BUFFER, 0);
        pgl.useProgram(0);
        return byteCount;
    }

    private void packCompactPoints(EntityList entities, int offset, int count) {
        final float[] ex = entities.x;
        final float[] ey = entities.y;
        final int[] ec = entities.colors;
        final ByteBuffer root = cpuBytes;

        if (count < 8192 || EntityList.workerCount() <= 1) {
            ByteBuffer dup = root.duplicate().order(ByteOrder.nativeOrder());
            packCompactSlice(dup, ex, ey, ec, offset, 0, count);
            return;
        }

        EntityList.runParallel(count, (workerIdx, start, end) -> {
            ByteBuffer dup = root.duplicate().order(ByteOrder.nativeOrder());
            packCompactSlice(dup, ex, ey, ec, offset + start, start, end - start);
        });
    }

    private static void packCompactSlice(ByteBuffer buf,
                                         float[] ex, float[] ey, int[] ec,
                                         int srcStart, int dstPointOffset, int count) {
        final int CHUNK = 2048;
        final int[] staging = new int[CHUNK * 2];
        IntBuffer intBuf = buf.asIntBuffer();
        intBuf.position(dstPointOffset * 2);

        int i = 0;
        while (i < count) {
            int batch = Math.min(CHUNK, count - i);
            int p = 0;
            for (int k = 0; k < batch; k++) {
                int idx = srcStart + i + k;
                int ix = (int) ex[idx];
                int iy = (int) ey[idx];
                int c = ec[idx];
                // Little-endian: low 16 bits = short x, high 16 bits = short y.
                staging[p]     = (ix & 0xFFFF) | (iy << 16);
                // Convert ARGB (0xAARRGGBB) to little-endian RGBA bytes (ABGR int).
                staging[p + 1] = (c & 0xFF00FF00) | ((c & 0xFF) << 16) | ((c >>> 16) & 0xFF);
                p += 2;
            }
            intBuf.put(staging, 0, p);
            i += batch;
        }
    }

    private void packFloatPoints(EntityList entities, int offset, int count,
                                 boolean identity,
                                 float m00, float m01, float m02,
                                 float m10, float m11, float m12) {
        final float[] ex = entities.x;
        final float[] ey = entities.y;
        final int[] ec = entities.colors;
        final ByteBuffer root = cpuBytes;

        if (count < 8192 || EntityList.workerCount() <= 1) {
            ByteBuffer dup = root.duplicate().order(ByteOrder.nativeOrder());
            packSlice(dup, ex, ey, ec, offset, 0, count,
                    identity, m00, m01, m02, m10, m11, m12);
            return;
        }

        EntityList.runParallel(count, (workerIdx, start, end) -> {
            ByteBuffer dup = root.duplicate().order(ByteOrder.nativeOrder());
            packSlice(dup, ex, ey, ec, offset + start, start, end - start,
                    identity, m00, m01, m02, m10, m11, m12);
        });
    }

    private static void packSlice(ByteBuffer buf,
                                  float[] ex, float[] ey, int[] ec,
                                  int srcStart, int dstPointOffset, int count,
                                  boolean identity,
                                  float m00, float m01, float m02,
                                  float m10, float m11, float m12) {
        final int CHUNK = 1024;
        final int[] staging = new int[CHUNK * 3];
        IntBuffer intBuf = buf.asIntBuffer();
        intBuf.position(dstPointOffset * 3);

        int i = 0;
        while (i < count) {
            int batch = Math.min(CHUNK, count - i);
            int p = 0;
            for (int k = 0; k < batch; k++) {
                int idx = srcStart + i + k;
                float px = ex[idx];
                float py = ey[idx];
                if (!identity) {
                    float tx = m00 * px + m01 * py + m02;
                    float ty = m10 * px + m11 * py + m12;
                    px = tx;
                    py = ty;
                }
                int c = ec[idx];
                // Convert ARGB (0xAARRGGBB) to little-endian RGBA bytes (ABGR int).
                int rgba = (c & 0xFF00FF00) | ((c & 0xFF) << 16) | ((c >>> 16) & 0xFF);
                staging[p]     = Float.floatToRawIntBits(px);
                staging[p + 1] = Float.floatToRawIntBits(py);
                staging[p + 2] = rgba;
                p += 3;
            }
            intBuf.put(staging, 0, p);
            i += batch;
        }
    }

    private void ensureCpuCapacity(int neededBytes) {
        if (cpuBytes == null || neededBytes > cpuCapacityBytes) {
            int cap = Math.max(neededBytes, Math.max(12288, cpuCapacityBytes * 2));
            cpuBytes = ByteBuffer.allocateDirect(cap)
                    .order(ByteOrder.nativeOrder());
            cpuCapacityBytes = cap;
        }
    }

    private void ensureGpuCapacity(PGL pgl, int neededBytes) {
        if (vbos[0] == 0) {
            IntBuffer ids = IntBuffer.allocate(VBO_RING_SIZE);
            pgl.genBuffers(VBO_RING_SIZE, ids);
            for (int i = 0; i < VBO_RING_SIZE; i++) {
                vbos[i] = ids.get(i);
                if (vbos[i] == 0) {
                    throw new IllegalStateException("OpenGL failed to create point VBOs");
                }
            }
        }
        if (neededBytes > gpuCapacityBytes) {
            int allocBytes = Math.max(neededBytes, Math.max(12288, gpuCapacityBytes * 2));
            for (int i = 0; i < VBO_RING_SIZE; i++) {
                pgl.bindBuffer(PGL.ARRAY_BUFFER, vbos[i]);
                pgl.bufferData(PGL.ARRAY_BUFFER, allocBytes, null, PGL.DYNAMIC_DRAW);
            }
            gpuCapacityBytes = allocBytes;
        }
    }

    private void ensureProgram(PGL pgl) {
        if (program != 0) {
            return;
        }
        String version = pgl.getString(PGL.SHADING_LANGUAGE_VERSION);
        int vs = compile(pgl, PGL.VERTEX_SHADER, vertexSource(version));
        int fs = compile(pgl, PGL.FRAGMENT_SHADER, fragmentSource(version));
        program = pgl.createProgram();
        if (program == 0) {
            throw new IllegalStateException("OpenGL failed to create point shader program");
        }
        pgl.attachShader(program, vs);
        pgl.attachShader(program, fs);
        pgl.bindAttribLocation(program, POS_ATTR, "aPosition");
        pgl.bindAttribLocation(program, COLOR_ATTR, "aColor");
        pgl.linkProgram(program);

        IntBuffer linked = IntBuffer.allocate(1);
        pgl.getProgramiv(program, PGL.LINK_STATUS, linked);
        if (linked.get(0) == 0) {
            String log = pgl.getProgramInfoLog(program);
            pgl.deleteProgram(program);
            program = 0;
            throw new IllegalStateException("Point shader link failed:\n" + log);
        }
        pgl.deleteShader(vs);
        pgl.deleteShader(fs);

        uProjection = pgl.getUniformLocation(program, "uProjection");
        if (uProjection < 0) {
            throw new IllegalStateException("Point shader missing uProjection");
        }
    }

    private void uploadProjection(PGL pgl, PMatrix3D projection) {
        projection.get(matrixValues);
        matrixBuffer.clear();
        matrixBuffer.put(matrixValues[0]).put(matrixValues[4])
                .put(matrixValues[8]).put(matrixValues[12]);
        matrixBuffer.put(matrixValues[1]).put(matrixValues[5])
                .put(matrixValues[9]).put(matrixValues[13]);
        matrixBuffer.put(matrixValues[2]).put(matrixValues[6])
                .put(matrixValues[10]).put(matrixValues[14]);
        matrixBuffer.put(matrixValues[3]).put(matrixValues[7])
                .put(matrixValues[11]).put(matrixValues[15]);
        matrixBuffer.flip();
        pgl.uniformMatrix4fv(uProjection, 1, false, matrixBuffer);
    }

    private int compile(PGL pgl, int type, String source) {
        int shader = pgl.createShader(type);
        pgl.shaderSource(shader, source);
        pgl.compileShader(shader);
        IntBuffer compiled = IntBuffer.allocate(1);
        pgl.getShaderiv(shader, PGL.COMPILE_STATUS, compiled);
        if (compiled.get(0) == 0) {
            String log = pgl.getShaderInfoLog(shader);
            pgl.deleteShader(shader);
            throw new IllegalStateException("Point shader compile failed:\n" + log);
        }
        return shader;
    }

    void dispose(PGL pgl) {
        if (vbos[0] != 0) {
            IntBuffer ids = IntBuffer.allocate(VBO_RING_SIZE);
            for (int i = 0; i < VBO_RING_SIZE; i++) {
                ids.put(i, vbos[i]);
                vbos[i] = 0;
            }
            pgl.deleteBuffers(VBO_RING_SIZE, ids);
        }
        if (program != 0) {
            pgl.deleteProgram(program);
            program = 0;
        }
        gpuCapacityBytes = 0;
        uProjection = -1;
    }

    void invalidate() {
        for (int i = 0; i < VBO_RING_SIZE; i++) {
            vbos[i] = 0;
        }
        program = 0;
        gpuCapacityBytes = 0;
        uProjection = -1;
    }

    private static String vertexSource(String version) {
        if (ShaderProgram.isEs(version)) {
            if (ShaderProgram.esMajor(version) >= 3) {
                return "#version 300 es\n"
                        + "uniform mat4 uProjection;\n"
                        + "in vec2 aPosition;\n"
                        + "in vec4 aColor;\n"
                        + "out vec4 vColor;\n"
                        + "void main() {\n"
                        + "  gl_Position = uProjection * vec4(aPosition + vec2(0.5, 0.5), 0.0, 1.0);\n"
                        + "  gl_PointSize = 1.0;\n"
                        + "  vColor = aColor;\n"
                        + "}\n";
            }
            return "#version 100\n"
                    + "uniform mat4 uProjection;\n"
                    + "attribute vec2 aPosition;\n"
                    + "attribute vec4 aColor;\n"
                    + "varying vec4 vColor;\n"
                    + "void main() {\n"
                    + "  gl_Position = uProjection * vec4(aPosition + vec2(0.5, 0.5), 0.0, 1.0);\n"
                    + "  gl_PointSize = 1.0;\n"
                    + "  vColor = aColor;\n"
                    + "}\n";
        }
        if (ShaderProgram.isModernGlsl(version)) {
            return "#version 150\n"
                    + "uniform mat4 uProjection;\n"
                    + "in vec2 aPosition;\n"
                    + "in vec4 aColor;\n"
                    + "out vec4 vColor;\n"
                    + "void main() {\n"
                    + "  gl_Position = uProjection * vec4(aPosition + vec2(0.5, 0.5), 0.0, 1.0);\n"
                    + "  vColor = aColor;\n"
                    + "}\n";
        }
        return "uniform mat4 uProjection;\n"
                + "attribute vec2 aPosition;\n"
                + "attribute vec4 aColor;\n"
                + "varying vec4 vColor;\n"
                + "void main() {\n"
                + "  gl_Position = uProjection * vec4(aPosition + vec2(0.5, 0.5), 0.0, 1.0);\n"
                + "  vColor = aColor;\n"
                + "}\n";
    }

    private static String fragmentSource(String version) {
        if (ShaderProgram.isEs(version)) {
            if (ShaderProgram.esMajor(version) >= 3) {
                return "#version 300 es\n"
                        + "precision mediump float;\n"
                        + "in vec4 vColor;\n"
                        + "out vec4 fragColor;\n"
                        + "void main() { fragColor = vColor; }\n";
            }
            return "#version 100\n"
                    + "precision mediump float;\n"
                    + "varying vec4 vColor;\n"
                    + "void main() { gl_FragColor = vColor; }\n";
        }
        if (ShaderProgram.isModernGlsl(version)) {
            return "#version 150\n"
                    + "in vec4 vColor;\n"
                    + "out vec4 fragColor;\n"
                    + "void main() { fragColor = vColor; }\n";
        }
        return "varying vec4 vColor;\n"
                + "void main() { gl_FragColor = vColor; }\n";
    }
}
