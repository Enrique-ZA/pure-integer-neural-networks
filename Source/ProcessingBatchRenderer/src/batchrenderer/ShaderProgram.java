package batchrenderer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import processing.core.PMatrix3D;
import processing.opengl.PGL;

/**
 * Minimal shader program used by {@link BatchRenderer}.
 *
 * <p>Shader management is deliberately separate from geometry management: the
 * renderer owns a {@code ShaderProgram}, but a future custom-shader extension
 * can replace this class without rewriting batching or buffer code.</p>
 *
 * <p>The program transforms sketch-space positions with the current Processing
 * projection/model-view matrix, interpolates a per-vertex RGBA colour and
 * samples a texture. Solid geometry is drawn with a 1x1 white texture, so the
 * rasterisation path is identical for coloured primitives and images.</p>
 */
public final class ShaderProgram {

    /** Attribute location bound to the two-float position attribute. */
    static final int POSITION_ATTRIBUTE = 0;

    /** Attribute location bound to the four-float colour attribute. */
    static final int COLOR_ATTRIBUTE = 1;

    /** Attribute location bound to the two-float texture coordinate attribute. */
    static final int UV_ATTRIBUTE = 2;

    private static final Pattern GLSL_VERSION = Pattern.compile("([0-9]+)\\.([0-9]+)");

    private final float[] matrixValues = new float[16];
    private final FloatBuffer matrixBuffer = ByteBuffer
            .allocateDirect(16 * Float.BYTES)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer();

    private int programId;
    private int projectionLocation = -1;
    private int textureLocation = -1;
    private int textureScaleLocation = -1;
    private int textureOffsetLocation = -1;

    /**
     * Compiles and links the program. Must be called between
     * {@code beginPGL()} and {@code endPGL()}.
     */
    void init(PGL pgl) {
        if (programId != 0) {
            return;
        }

        String shadingLanguage = pgl.getString(PGL.SHADING_LANGUAGE_VERSION);
        String vertexSource = vertexSource(shadingLanguage);
        String fragmentSource = fragmentSource(shadingLanguage);

        int vertexShader = compile(pgl, PGL.VERTEX_SHADER, vertexSource);
        int fragmentShader = compile(pgl, PGL.FRAGMENT_SHADER, fragmentSource);

        programId = pgl.createProgram();
        if (programId == 0) {
            throw new IllegalStateException("OpenGL failed to create a shader program");
        }

        pgl.attachShader(programId, vertexShader);
        pgl.attachShader(programId, fragmentShader);
        pgl.bindAttribLocation(programId, POSITION_ATTRIBUTE, "aPosition");
        pgl.bindAttribLocation(programId, COLOR_ATTRIBUTE, "aColor");
        pgl.bindAttribLocation(programId, UV_ATTRIBUTE, "aUV");
        pgl.linkProgram(programId);

        IntBuffer linked = IntBuffer.allocate(1);
        pgl.getProgramiv(programId, PGL.LINK_STATUS, linked);
        if (linked.get(0) == 0) {
            String log = programLog(pgl);
            pgl.deleteProgram(programId);
            programId = 0;
            throw new IllegalStateException("BatchRenderer shader link failed:\n" + log);
        }

        // Shader objects may be released as soon as the program is linked.
        pgl.deleteShader(vertexShader);
        pgl.deleteShader(fragmentShader);

        projectionLocation = pgl.getUniformLocation(programId, "uProjection");
        if (projectionLocation < 0) {
            throw new IllegalStateException(
                    "BatchRenderer shader has no uProjection uniform");
        }
        textureLocation = pgl.getUniformLocation(programId, "uTexture");
        textureScaleLocation = pgl.getUniformLocation(programId, "uTexScale");
        textureOffsetLocation = pgl.getUniformLocation(programId, "uTexOffset");
        if (textureLocation < 0 || textureScaleLocation < 0
                || textureOffsetLocation < 0) {
            throw new IllegalStateException(
                    "BatchRenderer shader is missing a texture uniform");
        }
    }

    private int compile(PGL pgl, int type, String source) {
        int shader = pgl.createShader(type);
        if (shader == 0) {
            throw new IllegalStateException("OpenGL failed to create a shader object");
        }
        pgl.shaderSource(shader, source);
        pgl.compileShader(shader);

        IntBuffer compiled = IntBuffer.allocate(1);
        pgl.getShaderiv(shader, PGL.COMPILE_STATUS, compiled);
        if (compiled.get(0) == 0) {
            String log = shaderLog(pgl, shader);
            pgl.deleteShader(shader);
            throw new IllegalStateException("BatchRenderer shader compile failed:\n" + log);
        }
        return shader;
    }

    private static String shaderLog(PGL pgl, int shader) {
        IntBuffer length = IntBuffer.allocate(1);
        pgl.getShaderiv(shader, PGL.INFO_LOG_LENGTH, length);
        return length.get(0) > 1 ? pgl.getShaderInfoLog(shader) : "(no info log)";
    }

    private String programLog(PGL pgl) {
        IntBuffer length = IntBuffer.allocate(1);
        pgl.getProgramiv(programId, PGL.INFO_LOG_LENGTH, length);
        return length.get(0) > 1 ? pgl.getProgramInfoLog(programId) : "(no info log)";
    }

    /** Makes this program current. */
    void bind(PGL pgl) {
        pgl.useProgram(programId);
    }

    /**
     * Uploads the Processing projection/model-view matrix.
     *
     * <p>{@link PMatrix3D#get(float[])} fills the array in Processing's
     * row-major storage order, while GLSL's {@code uniformMatrix4fv} expects
     * column-major data with {@code transpose = false} (transposition is not
     * allowed in a core profile). The values are therefore transposed while
     * being copied into the direct buffer.</p>
     */
    void setProjection(PGL pgl, PMatrix3D matrix) {
        matrix.get(matrixValues);
        matrixBuffer.clear();
        for (int column = 0; column < 4; column++) {
            for (int row = 0; row < 4; row++) {
                matrixBuffer.put(matrixValues[row * 4 + column]);
            }
        }
        matrixBuffer.flip();
        pgl.uniformMatrix4fv(projectionLocation, 1, false, matrixBuffer);
    }

    /**
     * Binds the sampler to a fixed texture unit. The renderer always uses unit
     * 0, so this is uploaded once per draw group.
     */
    void setTextureUnit(PGL pgl, int unit) {
        pgl.uniform1i(textureLocation, unit);
    }

    /**
     * Applies Processing's texture-coordinate transform: normalized 0..1 UVs
     * are multiplied by the texture's maximum texcoord and offset for textures
     * that were uploaded inverted. Solid geometry passes scale (1,1) and offset
     * (0,0).
     */
    void setTextureTransform(PGL pgl, float scaleU, float scaleV,
                             float offsetU, float offsetV) {
        pgl.uniform2f(textureScaleLocation, scaleU, scaleV);
        pgl.uniform2f(textureOffsetLocation, offsetU, offsetV);
    }

    /** Deletes the GPU program if it exists. */
    void dispose(PGL pgl) {
        if (programId != 0) {
            pgl.deleteProgram(programId);
            programId = 0;
            projectionLocation = -1;
            textureLocation = -1;
            textureScaleLocation = -1;
            textureOffsetLocation = -1;
        }
    }

    /** Forgets a program id that belongs to a destroyed context. */
    void invalidate() {
        programId = 0;
        projectionLocation = -1;
        textureLocation = -1;
        textureScaleLocation = -1;
        textureOffsetLocation = -1;
    }

    private static String vertexSource(String shadingLanguage) {
        if (isEs(shadingLanguage)) {
            if (esMajor(shadingLanguage) >= 3) {
                return "#version 300 es\n"
                        + "uniform mat4 uProjection;\n"
                        + "in vec2 aPosition;\n"
                        + "in vec4 aColor;\n"
                        + "in vec2 aUV;\n"
                        + "out vec4 vColor;\n"
                        + "out vec2 vUV;\n"
                        + "void main() {\n"
                        + "  gl_Position = uProjection * vec4(aPosition, 0.0, 1.0);\n"
                        + "  vColor = aColor;\n"
                        + "  vUV = aUV;\n"
                        + "}\n";
            }
            return "#version 100\n"
                    + "uniform mat4 uProjection;\n"
                    + "attribute vec2 aPosition;\n"
                    + "attribute vec4 aColor;\n"
                    + "attribute vec2 aUV;\n"
                    + "varying vec4 vColor;\n"
                    + "varying vec2 vUV;\n"
                    + "void main() {\n"
                    + "  gl_Position = uProjection * vec4(aPosition, 0.0, 1.0);\n"
                    + "  vColor = aColor;\n"
                    + "  vUV = aUV;\n"
                    + "}\n";
        }
        if (isModernGlsl(shadingLanguage)) {
            return "#version 150\n"
                    + "uniform mat4 uProjection;\n"
                    + "in vec2 aPosition;\n"
                    + "in vec4 aColor;\n"
                    + "in vec2 aUV;\n"
                    + "out vec4 vColor;\n"
                    + "out vec2 vUV;\n"
                    + "void main() {\n"
                    + "  gl_Position = uProjection * vec4(aPosition, 0.0, 1.0);\n"
                    + "  vColor = aColor;\n"
                    + "  vUV = aUV;\n"
                    + "}\n";
        }
        return "uniform mat4 uProjection;\n"
                + "attribute vec2 aPosition;\n"
                + "attribute vec4 aColor;\n"
                + "attribute vec2 aUV;\n"
                + "varying vec4 vColor;\n"
                + "varying vec2 vUV;\n"
                + "void main() {\n"
                + "  gl_Position = uProjection * vec4(aPosition, 0.0, 1.0);\n"
                + "  vColor = aColor;\n"
                + "  vUV = aUV;\n"
                + "}\n";
    }

    private static String fragmentSource(String shadingLanguage) {
        if (isEs(shadingLanguage)) {
            if (esMajor(shadingLanguage) >= 3) {
                return "#version 300 es\n"
                        + "precision mediump float;\n"
                        + "uniform sampler2D uTexture;\n"
                        + "uniform vec2 uTexScale;\n"
                        + "uniform vec2 uTexOffset;\n"
                        + "in vec4 vColor;\n"
                        + "in vec2 vUV;\n"
                        + "out vec4 fragColor;\n"
                        + "void main() {\n"
                        + "  vec2 uv = vUV * uTexScale + uTexOffset;\n"
                        + "  fragColor = texture(uTexture, uv) * vColor;\n"
                        + "}\n";
            }
            return "#version 100\n"
                    + "precision mediump float;\n"
                    + "uniform sampler2D uTexture;\n"
                    + "uniform vec2 uTexScale;\n"
                    + "uniform vec2 uTexOffset;\n"
                    + "varying vec4 vColor;\n"
                    + "varying vec2 vUV;\n"
                    + "void main() {\n"
                    + "  vec2 uv = vUV * uTexScale + uTexOffset;\n"
                    + "  gl_FragColor = texture2D(uTexture, uv) * vColor;\n"
                    + "}\n";
        }
        if (isModernGlsl(shadingLanguage)) {
            return "#version 150\n"
                    + "uniform sampler2D uTexture;\n"
                    + "uniform vec2 uTexScale;\n"
                    + "uniform vec2 uTexOffset;\n"
                    + "in vec4 vColor;\n"
                    + "in vec2 vUV;\n"
                    + "out vec4 fragColor;\n"
                    + "void main() {\n"
                    + "  vec2 uv = vUV * uTexScale + uTexOffset;\n"
                    + "  fragColor = texture(uTexture, uv) * vColor;\n"
                    + "}\n";
        }
        return "uniform sampler2D uTexture;\n"
                + "uniform vec2 uTexScale;\n"
                + "uniform vec2 uTexOffset;\n"
                + "varying vec4 vColor;\n"
                + "varying vec2 vUV;\n"
                + "void main() {\n"
                + "  vec2 uv = vUV * uTexScale + uTexOffset;\n"
                + "  gl_FragColor = texture2D(uTexture, uv) * vColor;\n"
                + "}\n";
    }

    static boolean isEs(String version) {
        return version != null && version.toUpperCase().contains(" ES");
    }

    static int esMajor(String version) {
        Matcher matcher = GLSL_VERSION.matcher(version);
        return matcher.find() ? Integer.parseInt(matcher.group(1)) : 1;
    }

    /**
     * @return true when the context supports GLSL 1.50 syntax
     *         ({@code in}/{@code out} and explicit fragment outputs).
     */
    static boolean isModernGlsl(String version) {
        if (version == null) {
            return false;
        }
        Matcher matcher = GLSL_VERSION.matcher(version);
        if (!matcher.find()) {
            return false;
        }
        int major = Integer.parseInt(matcher.group(1));
        int minor = Integer.parseInt(matcher.group(2));
        return major > 1 || (major == 1 && minor >= 50);
    }
}
