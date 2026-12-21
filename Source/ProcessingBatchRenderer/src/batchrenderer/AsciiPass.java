package batchrenderer;

import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;

import processing.opengl.PGL;
import processing.opengl.PGraphicsOpenGL;

/**
 * Offscreen ASCII post-process for {@link BatchRenderer}.
 *
 * <p>Geometry submitted between {@code asciiBegin()} and {@code asciiEnd()} is
 * rendered into an RGBA framebuffer and then reconstructed as a grid of
 * monospace glyphs, based on the ASCII pass from the walkable-city engine.
 * The result is composited back over the section's screen-space bounding box,
 * so normal rendering outside the section is untouched.</p>
 *
 * <p>This class is internal plumbing; the public API is on BatchRenderer.</p>
 */
final class AsciiPass {

    static final int DEFAULT_CELL_SIZE = 10;
    private static final int SAMPLES_PER_CELL = 8;

    private static final int ATLAS_SIZE = 512;
    private static final int ATLAS_CELL = 64;
    private static final int ATLAS_COLS = 8;

    private static final int GL_DRAW_FRAMEBUFFER_BINDING = 0x8CA6;
    private static final int GL_SCISSOR_BOX = 0x0C10;
    private static final int GL_ACTIVE_TEXTURE = 0x84E0;

    private static final String[] GLYPHS = {
        " ", ".", ":", "-", "=", "+", "*", "#", "%", "@",
        "|", "/", "\\", "_", "~", "^", "o", "O", "0", "8",
        "Q", "&", "M", "W", "N", "b", "d", "p", "q", "w",
        "m", "$"
    };

    private static final String FRAGMENT_BODY =
        "float luma(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }\n" +
        "float hash21(vec2 p){\n" +
        "  p = fract(p * vec2(123.34, 456.21));\n" +
        "  p += dot(p, p + 45.32);\n" +
        "  return fract(p.x * p.y);\n" +
        "}\n" +
        "void main(){\n" +
        "  vec2 localUv = (vUv - uBounds.xy) / uBounds.zw;\n" +
        "  vec2 local = clamp(localUv, 0.0, 1.0);\n" +
        "  vec2 cell = floor(local * uCells);\n" +
        "  vec2 cellLocal = (cell + 0.5) / uCells;\n" +
        "  vec2 cellSize = uSceneRange / uCells;\n" +
        "  vec2 uv = cellLocal * uSceneRange;\n" +
        "  vec2 px = cellSize;\n" +
        "  vec2 cs = cellSize;\n" +
        "  vec4 s00 = __TEX__(uScene, uv + vec2(-0.25, -0.25) * cs);\n" +
        "  vec4 s10 = __TEX__(uScene, uv + vec2( 0.25, -0.25) * cs);\n" +
        "  vec4 s01 = __TEX__(uScene, uv + vec2(-0.25,  0.25) * cs);\n" +
        "  vec4 s11 = __TEX__(uScene, uv + vec2( 0.25,  0.25) * cs);\n" +
        "  vec4 sc  = __TEX__(uScene, uv);\n" +
        "  float wSum = s00.a + s10.a + s01.a + s11.a + sc.a;\n" +
        "  vec3 raw = wSum > 0.001\n" +
        "    ? clamp((s00.rgb + s10.rgb + s01.rgb + s11.rgb + sc.rgb) / max(wSum, 0.25), 0.0, 1.0)\n" +
        "    : vec3(0.0);\n" +
        "  vec3 hi = s00.a > 0.02 ? clamp(s00.rgb / max(s00.a, 0.25), 0.0, 1.0) : vec3(0.0);\n" +
        "  float hl = luma(hi);\n" +
        "  vec3 u10 = s10.a > 0.02 ? clamp(s10.rgb / max(s10.a, 0.25), 0.0, 1.0) : vec3(0.0);\n" +
        "  if (luma(u10) > hl) { hi = u10; hl = luma(hi); }\n" +
        "  vec3 u01 = s01.a > 0.02 ? clamp(s01.rgb / max(s01.a, 0.25), 0.0, 1.0) : vec3(0.0);\n" +
        "  if (luma(u01) > hl) { hi = u01; hl = luma(hi); }\n" +
        "  vec3 u11 = s11.a > 0.02 ? clamp(s11.rgb / max(s11.a, 0.25), 0.0, 1.0) : vec3(0.0);\n" +
        "  if (luma(u11) > hl) { hi = u11; hl = luma(hi); }\n" +
        "  vec3 usc = sc.a > 0.02 ? clamp(sc.rgb / max(sc.a, 0.25), 0.0, 1.0) : vec3(0.0);\n" +
        "  if (luma(usc) > hl) { hi = usc; hl = luma(hi); }\n" +
        "  float avgAlpha = 0.20 * wSum;\n" +
        "  float maxAlpha = max(max(s00.a, s10.a), max(max(s01.a, s11.a), sc.a));\n" +
        "  // Cool sub-cell speculars (water foam, sky highlights) read as white ink.\n" +
        "  float subDelta = hl - luma(raw);\n" +
        "  float sparkle = smoothstep(0.08, 0.22, subDelta) * step(hi.r + 0.06, hi.b) * step(0.45, avgAlpha);\n" +
        "  // Recover vibrant color on small outlined sprites (fish, boat trim) where dark outlines dilute raw.\n" +
        "  float subBoost = smoothstep(0.05, 0.24, subDelta) * (1.0 - sparkle);\n" +
        "  vec3 lifted = mix(raw, hi, subBoost * 0.55);\n" +
        "  float cover = smoothstep(0.05, 0.45, avgAlpha);\n" +
        "  vec3 c = clamp(lifted, 0.0, 8.0);\n" +
        "  float maxc = max(c.r, max(c.g, c.b));\n" +
        "  float l = max(luma(c), maxc * 0.85);\n" +
        "  float lL = luma(clamp(__TEX__(uScene, uv - vec2(px.x, 0.0)).rgb, 0.0, 8.0));\n" +
        "  float lR = luma(clamp(__TEX__(uScene, uv + vec2(px.x, 0.0)).rgb, 0.0, 8.0));\n" +
        "  float lD = luma(clamp(__TEX__(uScene, uv - vec2(0.0, px.y)).rgb, 0.0, 8.0));\n" +
        "  float lU = luma(clamp(__TEX__(uScene, uv + vec2(0.0, px.y)).rgb, 0.0, 8.0));\n" +
        "  float gx = lR - lL;\n" +
        "  float gy = lU - lD;\n" +
        "  float grad = max(abs(gx), abs(gy));\n" +
        "  float edge = smoothstep(0.20, 0.62, grad);\n" +
        "  float dither = (hash21(cell + floor(uTime * 1.5)) - 0.5) * 0.5;\n" +
        "  float tone = pow(clamp(l, 0.0, 1.0), 0.85) + dither * 0.04;\n" +
        "  tone = clamp(tone, 0.0, 1.0);\n" +
        "  float idx = floor(tone * 9.999);\n" +
        "  if (edge > 0.55) {\n" +
        "    if (abs(gx) > abs(gy) * 1.35) {\n" +
        "      idx = 3.0;\n" +
        "    } else if (abs(gy) > abs(gx) * 1.35) {\n" +
        "      idx = 10.0;\n" +
        "    } else {\n" +
        "      idx = (gx * gy > 0.0) ? 11.0 : 12.0;\n" +
        "    }\n" +
        "  }\n" +
        "  if (l > 0.88 && edge < 0.5) idx = 9.0;\n" +
        "  if (l < 0.03) idx = 0.0;\n" +
        "  float tintNoise = hash21(cell + 3.7) * 0.035;\n" +
        "  vec3 fg = clamp(c * 1.40 + vec3(0.035) * step(0.02, maxAlpha) + tintNoise, 0.0, 1.0);\n" +
        "  fg = mix(fg, vec3(1.0), sparkle);\n" +
        "  float fmin = min(fg.r, min(fg.g, fg.b));\n" +
        "  float fmax = max(fg.r, max(fg.g, fg.b));\n" +
        "  float whiteInk = smoothstep(0.60, 0.90, fmin) *\n" +
        "                   (1.0 - smoothstep(0.04, 0.12, fmax - fmin));\n" +
        "  fg = mix(fg, vec3(1.0), whiteInk * 0.50);\n" +
        "  fg = mix(fg, vec3(1.30), whiteInk * whiteInk);\n" +
        "  float row = floor(idx / 8.0);\n" +
        "  float col = mod(idx, 8.0);\n" +
        "  vec2 glyphLocal = fract(local * uCells);\n" +
        "  vec2 auv = vec2((col + glyphLocal.x) / 8.0, 1.0 - (row + 1.0 - glyphLocal.y) / 8.0);\n" +
        "  float mask = __TEX__(uAtlas, auv).a * smoothstep(0.02, 0.25, maxAlpha);\n" +
        "  float scan = 0.97 + 0.03 * sin(local.y * uCells.y * 6.28318);\n" +
        "  vec2 q = local - 0.5;\n" +
        "  float vigStrength = 0.08 * smoothstep(12.0, 48.0, min(uCells.x, uCells.y));\n" +
        "  float vig = 1.0 - dot(q, q) * vigStrength;\n" +
        "  vec3 bg = mix(vec3(0.014, 0.018, 0.026), c * 0.88, 0.96);\n" +
        "  vec3 outCol = mix(bg, fg, mask) * scan * vig;\n" +
        "  outCol = mix(outCol, min(outCol * 1.10, vec3(1.0)), whiteInk);\n" +
        "  float alpha = max(mask, cover * uBackdrop);\n" +
        "  alpha = max(alpha, whiteInk * smoothstep(0.35, 0.65, mask));\n" +
        "  __OUT__ = vec4(outCol, alpha);\n" +
        "}\n";

    private int program;
    private int uScene = -1;
    private int uAtlas = -1;
    private int uCells = -1;
    private int uTime = -1;
    private int uBackdrop = -1;
    private int uBounds = -1;
    private int uSceneRange = -1;

    private int quadVbo;
    private int fbo;
    private int colorTex;
    private int atlasTex;
    private int sceneWidth = -1;
    private int sceneHeight = -1;
    private int sceneCols;
    private int sceneRows;
    private int sectionCols;
    private int sectionRows;
    private float boxX0;
    private float boxY0;
    private float boxX1;
    private float boxY1;
    private float sectionU0;
    private float sectionV0;
    private float sectionDU;
    private float sectionDV;

    private boolean inPass;
    private float pixelScale = 1;

    private int savedFbo;
    private int savedViewportX;
    private int savedViewportY;
    private int savedViewportW;
    private int savedViewportH;
    private int savedScissorX;
    private int savedScissorY;
    private int savedScissorW;
    private int savedScissorH;
    private boolean savedScissor;
    private boolean savedBlend;
    private boolean savedDepth;
    private int savedActiveTex;
    private int savedTex0;
    private int savedTex1;

    private final IntBuffer scratch = IntBuffer.allocate(16);

    /**
     * Saves state and binds the offscreen scene target. The caller renders the
     * batch, then calls {@link #composite} (or {@link #abort} on failure).
     */
    void begin(PGL pgl, PGraphicsOpenGL g,
               float bx0, float by0, float bx1, float by1, int cellSize) {
        if (inPass) {
            throw new IllegalStateException("ASCII pass already active");
        }
        saveState(pgl);
        pixelScale = savedViewportW / (float) Math.max(1, g.width);
        int cs = Math.max(2, cellSize);
        try {
            boxX0 = bx0;
            boxY0 = by0;
            boxX1 = bx1;
            boxY1 = by1;
            sectionU0 = bx0 / g.width;
            sectionV0 = (g.height - by1) / g.height;
            sectionDU = (bx1 - bx0) / g.width;
            sectionDV = (by1 - by0) / g.height;
            sectionCols = Math.max(1, Math.round((bx1 - bx0) / (float) cs));
            sectionRows = Math.max(1, Math.round((by1 - by0) / (float) cs));

            sceneCols = Math.max(1, Math.round(g.width / (float) cs));
            sceneRows = Math.max(1, Math.round(g.height / (float) cs));
            int scenePixelW = Math.max(1, Math.round(sceneCols * SAMPLES_PER_CELL * pixelScale));
            int scenePixelH = Math.max(1, Math.round(sceneRows * SAMPLES_PER_CELL * pixelScale));
            ensureResources(pgl, scenePixelW, scenePixelH);
            pgl.bindFramebuffer(PGL.FRAMEBUFFER, fbo);

            // Crop the full scene to the section bbox, shifted to the FBO origin.
            float shiftX = bx0 * (sceneCols * SAMPLES_PER_CELL) / (float) g.width;
            float shiftY = (g.height - by1) * (sceneRows * SAMPLES_PER_CELL) / (float) g.height;
            pgl.viewport(Math.round(-shiftX), Math.round(-shiftY),
                    sceneCols * SAMPLES_PER_CELL, sceneRows * SAMPLES_PER_CELL);

            pgl.disable(PGL.DEPTH_TEST);
            pgl.clearColor(0f, 0f, 0f, 0f);
            pgl.clear(PGL.COLOR_BUFFER_BIT);
            inPass = true;
        } catch (RuntimeException ex) {
            restoreState(pgl);
            throw ex;
        }
    }

    /**
     * Composites the ASCII reconstruction over the given bounds (in Processing
     * coordinates) and restores all touched GL state.
     */
    void composite(PGL pgl, PGraphicsOpenGL g, float time, float backdrop) {
        if (!inPass) {
            return;
        }
        try {
            pgl.bindFramebuffer(PGL.FRAMEBUFFER, savedFbo);
            restoreViewport(pgl);

            int lx0 = Math.max(0, (int) Math.floor(boxX0));
            int ly0Top = Math.max(0, (int) Math.floor(boxY0));
            int lx1 = Math.min(g.width, (int) Math.ceil(boxX1));
            int ly1Top = Math.min(g.height, (int) Math.ceil(boxY1));
            int lw = lx1 - lx0;
            int lh = ly1Top - ly0Top;

            if (lw > 0 && lh > 0) {
                int glY = g.height - ly1Top;

                pgl.disable(PGL.DEPTH_TEST);
                pgl.enable(PGL.BLEND);
                pgl.enable(PGL.SCISSOR_TEST);
                pgl.scissor(lx0, glY, lw, lh);

                pgl.useProgram(program);
                pgl.activeTexture(PGL.TEXTURE0);
                pgl.bindTexture(PGL.TEXTURE_2D, colorTex);
                pgl.activeTexture(PGL.TEXTURE1);
                pgl.bindTexture(PGL.TEXTURE_2D, atlasTex);
                pgl.uniform1i(uScene, 0);
                pgl.uniform1i(uAtlas, 1);
                pgl.uniform2f(uCells, sectionCols, sectionRows);
                pgl.uniform1f(uTime, time);
                pgl.uniform1f(uBackdrop, backdrop);
                pgl.uniform4f(uBounds, sectionU0, sectionV0, sectionDU, sectionDV);
                pgl.uniform2f(uSceneRange, sectionDU, sectionDV);

                pgl.bindBuffer(PGL.ARRAY_BUFFER, quadVbo);
                pgl.enableVertexAttribArray(0);
                pgl.vertexAttribPointer(0, 2, PGL.FLOAT, false, 0, 0);
                pgl.drawArrays(PGL.TRIANGLE_FAN, 0, 4);
                pgl.disableVertexAttribArray(0);
                pgl.bindBuffer(PGL.ARRAY_BUFFER, 0);
                pgl.useProgram(0);
            }
        } finally {
            restoreState(pgl);
            inPass = false;
        }
    }

    /** Restores state without compositing (used if the batch draw failed). */
    void abort(PGL pgl) {
        if (inPass) {
            restoreState(pgl);
            inPass = false;
        }
    }

    private void ensureResources(PGL pgl, int width, int height) {
        if (program == 0) {
            initProgram(pgl);
        }
        if (quadVbo == 0) {
            initQuad(pgl);
        }
        if (atlasTex == 0) {
            initAtlas(pgl);
        }

        if (colorTex == 0) {
            IntBuffer ids = IntBuffer.allocate(1);
            pgl.genTextures(1, ids);
            colorTex = ids.get(0);
            pgl.activeTexture(PGL.TEXTURE0);
            pgl.bindTexture(PGL.TEXTURE_2D, colorTex);
            pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_MIN_FILTER, PGL.LINEAR);
            pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_MAG_FILTER, PGL.LINEAR);
            pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_WRAP_S, PGL.CLAMP_TO_EDGE);
            pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_WRAP_T, PGL.CLAMP_TO_EDGE);
        }

        if (fbo == 0) {
            IntBuffer ids = IntBuffer.allocate(1);
            pgl.genFramebuffers(1, ids);
            fbo = ids.get(0);
        }

        if (width != sceneWidth || height != sceneHeight) {
            pgl.activeTexture(PGL.TEXTURE0);
            pgl.bindTexture(PGL.TEXTURE_2D, colorTex);
            pgl.texImage2D(PGL.TEXTURE_2D, 0, PGL.RGBA8, width, height, 0,
                    PGL.RGBA, PGL.UNSIGNED_BYTE, null);
            pgl.bindFramebuffer(PGL.FRAMEBUFFER, fbo);
            pgl.framebufferTexture2D(PGL.FRAMEBUFFER, PGL.COLOR_ATTACHMENT0,
                    PGL.TEXTURE_2D, colorTex, 0);
            int status = pgl.checkFramebufferStatus(PGL.FRAMEBUFFER);
            if (status != PGL.FRAMEBUFFER_COMPLETE) {
                throw new IllegalStateException("ASCII framebuffer incomplete: 0x"
                        + Integer.toHexString(status));
            }
            sceneWidth = width;
            sceneHeight = height;
        }
    }

    private void initProgram(PGL pgl) {
        String version = pgl.getString(PGL.SHADING_LANGUAGE_VERSION);
        int kind = glslKind(version);
        int vertex = compile(pgl, PGL.VERTEX_SHADER, vertexSource(kind));
        int fragment = compile(pgl, PGL.FRAGMENT_SHADER, fragmentSource(kind));

        program = pgl.createProgram();
        if (program == 0) {
            throw new IllegalStateException("OpenGL failed to create ASCII program");
        }
        pgl.attachShader(program, vertex);
        pgl.attachShader(program, fragment);
        pgl.bindAttribLocation(program, 0, "aPosition");
        pgl.linkProgram(program);

        IntBuffer linked = IntBuffer.allocate(1);
        pgl.getProgramiv(program, PGL.LINK_STATUS, linked);
        if (linked.get(0) == 0) {
            IntBuffer length = IntBuffer.allocate(1);
            pgl.getProgramiv(program, PGL.INFO_LOG_LENGTH, length);
            String log = length.get(0) > 1 ? pgl.getProgramInfoLog(program) : "(no info log)";
            pgl.deleteProgram(program);
            program = 0;
            throw new IllegalStateException("ASCII shader link failed:\n" + log);
        }
        pgl.deleteShader(vertex);
        pgl.deleteShader(fragment);

        uScene = pgl.getUniformLocation(program, "uScene");
        uAtlas = pgl.getUniformLocation(program, "uAtlas");
        uCells = pgl.getUniformLocation(program, "uCells");
        uTime = pgl.getUniformLocation(program, "uTime");
        uBackdrop = pgl.getUniformLocation(program, "uBackdrop");
        uBounds = pgl.getUniformLocation(program, "uBounds");
        uSceneRange = pgl.getUniformLocation(program, "uSceneRange");
        if (uScene < 0 || uAtlas < 0 || uCells < 0 || uTime < 0
                || uBackdrop < 0 || uBounds < 0 || uSceneRange < 0) {
            throw new IllegalStateException("ASCII shader is missing a uniform");
        }
    }

    private int compile(PGL pgl, int type, String source) {
        int shader = pgl.createShader(type);
        if (shader == 0) {
            throw new IllegalStateException("OpenGL failed to create ASCII shader");
        }
        pgl.shaderSource(shader, source);
        pgl.compileShader(shader);
        IntBuffer compiled = IntBuffer.allocate(1);
        pgl.getShaderiv(shader, PGL.COMPILE_STATUS, compiled);
        if (compiled.get(0) == 0) {
            IntBuffer length = IntBuffer.allocate(1);
            pgl.getShaderiv(shader, PGL.INFO_LOG_LENGTH, length);
            String log = length.get(0) > 1 ? pgl.getShaderInfoLog(shader) : "(no info log)";
            pgl.deleteShader(shader);
            throw new IllegalStateException("ASCII shader compile failed:\n" + log);
        }
        return shader;
    }

    private void initQuad(PGL pgl) {
        FloatBuffer quad = ByteBuffer.allocateDirect(4 * 2 * Float.BYTES)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer();
        quad.put(-1).put(-1);
        quad.put(1).put(-1);
        quad.put(1).put(1);
        quad.put(-1).put(1);
        quad.flip();

        IntBuffer ids = IntBuffer.allocate(1);
        pgl.genBuffers(1, ids);
        quadVbo = ids.get(0);
        pgl.bindBuffer(PGL.ARRAY_BUFFER, quadVbo);
        pgl.bufferData(PGL.ARRAY_BUFFER, 4 * 2 * Float.BYTES, quad, PGL.STATIC_DRAW);
    }

    private void initAtlas(PGL pgl) {
        BufferedImage image = new BufferedImage(ATLAS_SIZE, ATLAS_SIZE,
                BufferedImage.TYPE_INT_ARGB);
        Graphics2D graphics = image.createGraphics();
        try {
            graphics.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                    RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
            graphics.setRenderingHint(RenderingHints.KEY_ANTIALIASING,
                    RenderingHints.VALUE_ANTIALIAS_ON);
            graphics.setColor(Color.WHITE);
            Font font = new Font("DejaVu Sans Mono", Font.BOLD, 58);
            if (!font.canDisplay('M')) {
                font = new Font("Monospaced", Font.BOLD, 58);
            }
            graphics.setFont(font);
            FontMetrics metrics = graphics.getFontMetrics();
            for (int i = 0; i < GLYPHS.length; i++) {
                int col = i % ATLAS_COLS;
                int row = i / ATLAS_COLS;
                String glyph = GLYPHS[i];
                int tw = metrics.stringWidth(glyph);
                int x = col * ATLAS_CELL + (ATLAS_CELL - tw) / 2;
                int y = row * ATLAS_CELL + (ATLAS_CELL - metrics.getHeight()) / 2
                        + metrics.getAscent();
                graphics.drawString(glyph, x, y);
            }
        } finally {
            graphics.dispose();
        }

        ByteBuffer pixels = ByteBuffer.allocateDirect(ATLAS_SIZE * ATLAS_SIZE * 4)
                .order(ByteOrder.nativeOrder());
        for (int y = ATLAS_SIZE - 1; y >= 0; y--) {
            for (int x = 0; x < ATLAS_SIZE; x++) {
                int argb = image.getRGB(x, y);
                pixels.put((byte) ((argb >> 16) & 0xFF));
                pixels.put((byte) ((argb >> 8) & 0xFF));
                pixels.put((byte) (argb & 0xFF));
                pixels.put((byte) ((argb >>> 24) & 0xFF));
            }
        }
        pixels.flip();

        IntBuffer ids = IntBuffer.allocate(1);
        pgl.genTextures(1, ids);
        atlasTex = ids.get(0);
        pgl.activeTexture(PGL.TEXTURE1);
        pgl.bindTexture(PGL.TEXTURE_2D, atlasTex);
        pgl.texImage2D(PGL.TEXTURE_2D, 0, PGL.RGBA8, ATLAS_SIZE, ATLAS_SIZE, 0,
                PGL.RGBA, PGL.UNSIGNED_BYTE, pixels);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_MIN_FILTER, PGL.LINEAR_MIPMAP_LINEAR);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_MAG_FILTER, PGL.LINEAR);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_WRAP_S, PGL.CLAMP_TO_EDGE);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_WRAP_T, PGL.CLAMP_TO_EDGE);
        pgl.generateMipmap(PGL.TEXTURE_2D);
    }

    private void saveState(PGL pgl) {
        savedFbo = getInt(pgl, GL_DRAW_FRAMEBUFFER_BINDING);

        pgl.getIntegerv(PGL.VIEWPORT, scratch.clear());
        savedViewportX = scratch.get(0);
        savedViewportY = scratch.get(1);
        savedViewportW = scratch.get(2);
        savedViewportH = scratch.get(3);

        pgl.getIntegerv(GL_SCISSOR_BOX, scratch.clear());
        savedScissorX = scratch.get(0);
        savedScissorY = scratch.get(1);
        savedScissorW = scratch.get(2);
        savedScissorH = scratch.get(3);
        savedScissor = pgl.isEnabled(PGL.SCISSOR_TEST);
        savedBlend = pgl.isEnabled(PGL.BLEND);
        savedDepth = pgl.isEnabled(PGL.DEPTH_TEST);

        savedActiveTex = getInt(pgl, GL_ACTIVE_TEXTURE);
        pgl.activeTexture(PGL.TEXTURE0);
        savedTex0 = getInt(pgl, PGL.TEXTURE_BINDING_2D);
        pgl.activeTexture(PGL.TEXTURE1);
        savedTex1 = getInt(pgl, PGL.TEXTURE_BINDING_2D);
        pgl.activeTexture(savedActiveTex);
    }

    private void restoreState(PGL pgl) {
        pgl.bindFramebuffer(PGL.FRAMEBUFFER, savedFbo);
        restoreViewport(pgl);

        if (savedScissor) {
            pgl.enable(PGL.SCISSOR_TEST);
            pgl.scissor(scale(savedScissorX), scale(savedScissorY),
                    scale(savedScissorW), scale(savedScissorH));
        } else {
            pgl.disable(PGL.SCISSOR_TEST);
        }

        if (savedBlend) {
            pgl.enable(PGL.BLEND);
        } else {
            pgl.disable(PGL.BLEND);
        }
        if (savedDepth) {
            pgl.enable(PGL.DEPTH_TEST);
        } else {
            pgl.disable(PGL.DEPTH_TEST);
        }

        pgl.activeTexture(PGL.TEXTURE0);
        pgl.bindTexture(PGL.TEXTURE_2D, savedTex0);
        pgl.activeTexture(PGL.TEXTURE1);
        pgl.bindTexture(PGL.TEXTURE_2D, savedTex1);
        pgl.activeTexture(savedActiveTex);
        pgl.useProgram(0);
    }

    private void restoreViewport(PGL pgl) {
        pgl.viewport(scale(savedViewportX), scale(savedViewportY),
                scale(savedViewportW), scale(savedViewportH));
    }

    private int scale(int physical) {
        float ps = pixelScale > 0 ? pixelScale : 1f;
        return Math.round(physical / ps);
    }

    private int getInt(PGL pgl, int pname) {
        pgl.getIntegerv(pname, scratch.clear());
        return scratch.get(0);
    }

    private static int glslKind(String version) {
        if (ShaderProgram.isEs(version)) {
            return ShaderProgram.esMajor(version) >= 3 ? 3 : 2;
        }
        return ShaderProgram.isModernGlsl(version) ? 1 : 0;
    }

    private static String vertexSource(int kind) {
        if (kind == 1) {
            return "#version 150\n"
                    + "in vec2 aPosition;\n"
                    + "out vec2 vUv;\n"
                    + "void main(){ vUv = aPosition * 0.5 + 0.5; gl_Position = vec4(aPosition, 0.0, 1.0); }\n";
        }
        if (kind == 3) {
            return "#version 300 es\n"
                    + "in vec2 aPosition;\n"
                    + "out vec2 vUv;\n"
                    + "void main(){ vUv = aPosition * 0.5 + 0.5; gl_Position = vec4(aPosition, 0.0, 1.0); }\n";
        }
        if (kind == 2) {
            return "#version 100\n"
                    + "attribute vec2 aPosition;\n"
                    + "varying vec2 vUv;\n"
                    + "void main(){ vUv = aPosition * 0.5 + 0.5; gl_Position = vec4(aPosition, 0.0, 1.0); }\n";
        }
        return "attribute vec2 aPosition;\n"
                + "varying vec2 vUv;\n"
                + "void main(){ vUv = aPosition * 0.5 + 0.5; gl_Position = vec4(aPosition, 0.0, 1.0); }\n";
    }

    private static String fragmentSource(int kind) {
        String tex;
        String out;
        String header;
        if (kind == 1) {
            tex = "texture";
            out = "fragColor";
            header = "#version 150\n"
                    + "uniform sampler2D uScene;\n"
                    + "uniform sampler2D uAtlas;\n"
                    + "uniform vec2 uCells;\n"
                    + "uniform float uTime;\n"
                    + "uniform float uBackdrop;\n"
                    + "uniform vec4 uBounds;\n"
                    + "uniform vec2 uSceneRange;\n"
                    + "in vec2 vUv;\n"
                    + "out vec4 fragColor;\n";
        } else if (kind == 3) {
            tex = "texture";
            out = "fragColor";
            header = "#version 300 es\n"
                    + "precision mediump float;\n"
                    + "uniform sampler2D uScene;\n"
                    + "uniform sampler2D uAtlas;\n"
                    + "uniform vec2 uCells;\n"
                    + "uniform float uTime;\n"
                    + "uniform float uBackdrop;\n"
                    + "uniform vec4 uBounds;\n"
                    + "uniform vec2 uSceneRange;\n"
                    + "in vec2 vUv;\n"
                    + "out vec4 fragColor;\n";
        } else if (kind == 2) {
            tex = "texture2D";
            out = "gl_FragColor";
            header = "#version 100\n"
                    + "precision mediump float;\n"
                    + "uniform sampler2D uScene;\n"
                    + "uniform sampler2D uAtlas;\n"
                    + "uniform vec2 uCells;\n"
                    + "uniform float uTime;\n"
                    + "uniform float uBackdrop;\n"
                    + "uniform vec4 uBounds;\n"
                    + "uniform vec2 uSceneRange;\n"
                    + "varying vec2 vUv;\n";
        } else {
            tex = "texture2D";
            out = "gl_FragColor";
            header = "uniform sampler2D uScene;\n"
                    + "uniform sampler2D uAtlas;\n"
                    + "uniform vec2 uCells;\n"
                    + "uniform float uTime;\n"
                    + "uniform float uBackdrop;\n"
                    + "uniform vec4 uBounds;\n"
                    + "uniform vec2 uSceneRange;\n"
                    + "varying vec2 vUv;\n";
        }
        return header
                + FRAGMENT_BODY.replace("__TEX__", tex).replace("__OUT__", out);
    }

    void dispose(PGL pgl) {
        if (program != 0) {
            pgl.deleteProgram(program);
        }
        if (quadVbo != 0) {
            IntBuffer ids = IntBuffer.allocate(1);
            ids.put(0, quadVbo);
            pgl.deleteBuffers(1, ids);
        }
        if (atlasTex != 0 || colorTex != 0) {
            IntBuffer ids = IntBuffer.allocate(2);
            ids.put(0, atlasTex);
            ids.put(1, colorTex);
            pgl.deleteTextures(2, ids);
        }
        if (fbo != 0) {
            IntBuffer ids = IntBuffer.allocate(1);
            ids.put(0, fbo);
            pgl.deleteFramebuffers(1, ids);
        }
        invalidate();
    }

    void invalidate() {
        program = 0;
        quadVbo = 0;
        fbo = 0;
        colorTex = 0;
        atlasTex = 0;
        sceneWidth = -1;
        sceneHeight = -1;
        inPass = false;
    }
}
