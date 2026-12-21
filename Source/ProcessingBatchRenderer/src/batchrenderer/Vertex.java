package batchrenderer;

import java.nio.FloatBuffer;

/**
 * CPU-side representation of a single vertex in the batch renderer.
 *
 * <p>The vertex layout is interleaved as eight floats:</p>
 *
 * <pre>
 * [ x, y, r, g, b, a, u, v ]
 * </pre>
 *
 * <p>Colours are supplied as Processing ARGB integers and stored expanded to
 * normalized floats in the GPU buffer, so the fragment shader receives straight
 * interpolated colour values. Texture coordinates are normalized 0..1 and are
 * multiplied by the bound texture's maximum texcoord in the shader. Solid
 * geometry samples a 1x1 white texture, so the same shader serves both textured
 * images and coloured primitives without changing the batch format.</p>
 *
 * <p>The renderer itself writes vertices straight into its NIO buffer to avoid
 * allocating one object per vertex in the rendering loop; this class is the
 * documented representation for users and tests.</p>
 */
public final class Vertex {

    /** Number of floats per vertex in the interleaved GPU buffer. */
    public static final int FLOATS_PER_VERTEX = 8;

    /** Float offset of the x,y position inside one vertex. */
    public static final int POSITION_OFFSET_FLOATS = 0;

    /** Float offset of the normalized rgba colour inside one vertex. */
    public static final int COLOR_OFFSET_FLOATS = 2;

    /** Float offset of the normalized texture coordinates inside one vertex. */
    public static final int UV_OFFSET_FLOATS = 6;

    /** Byte size of one interleaved vertex. */
    public static final int STRIDE_BYTES = FLOATS_PER_VERTEX * Float.BYTES;

    /** Position on the x axis, in sketch coordinates. */
    public float x;

    /** Position on the y axis, in sketch coordinates. */
    public float y;

    /** Processing ARGB colour (0xAARRGGBB). */
    public int color;

    /** Horizontal texture coordinate, normalized 0..1. */
    public float u;

    /** Vertical texture coordinate, normalized 0..1. */
    public float v;

    /** Creates a vertex at the origin with an opaque white colour. */
    public Vertex() {
        this(0, 0, 0xFFFFFFFF);
    }

    /**
     * @param x     x position in sketch coordinates
     * @param y     y position in sketch coordinates
     * @param color Processing ARGB colour
     */
    public Vertex(float x, float y, int color) {
        set(x, y, color);
    }

    /**
     * Replaces all attributes of this vertex.
     *
     * @param x     x position in sketch coordinates
     * @param y     y position in sketch coordinates
     * @param color Processing ARGB colour
     */
    public void set(float x, float y, int color) {
        this.x = x;
        this.y = y;
        this.color = color;
        this.u = 0;
        this.v = 0;
    }

    /**
     * Replaces all attributes of this vertex, including texture coordinates.
     *
     * @param x     x position in sketch coordinates
     * @param y     y position in sketch coordinates
     * @param color Processing ARGB colour
     * @param u     horizontal texture coordinate, 0..1
     * @param v     vertical texture coordinate, 0..1
     */
    public void set(float x, float y, int color, float u, float v) {
        this.x = x;
        this.y = y;
        this.color = color;
        this.u = u;
        this.v = v;
    }

    /** @return the red component of an ARGB colour, in the range 0..1. */
    public static float red(int argb) {
        return ((argb >> 16) & 0xFF) / 255.0f;
    }

    /** @return the green component of an ARGB colour, in the range 0..1. */
    public static float green(int argb) {
        return ((argb >> 8) & 0xFF) / 255.0f;
    }

    /** @return the blue component of an ARGB colour, in the range 0..1. */
    public static float blue(int argb) {
        return (argb & 0xFF) / 255.0f;
    }

    /** @return the alpha component of an ARGB colour, in the range 0..1. */
    public static float alpha(int argb) {
        return ((argb >> 24) & 0xFF) / 255.0f;
    }

    /**
     * Writes this vertex into an array using the interleaved layout described
     * by {@link #FLOATS_PER_VERTEX}.
     *
     * @param target      destination array, must have room for eight floats
     * @param floatOffset index of the first float to write
     */
    public void writeTo(float[] target, int floatOffset) {
        target[floatOffset] = x;
        target[floatOffset + 1] = y;
        target[floatOffset + 2] = red(color);
        target[floatOffset + 3] = green(color);
        target[floatOffset + 4] = blue(color);
        target[floatOffset + 5] = alpha(color);
        target[floatOffset + 6] = u;
        target[floatOffset + 7] = v;
    }

    /**
     * Writes this vertex into a float buffer using the interleaved layout
     * described by {@link #FLOATS_PER_VERTEX}.
     *
     * @param target destination buffer, advanced by eight floats
     */
    public void writeTo(FloatBuffer target) {
        target.put(x);
        target.put(y);
        target.put(red(color));
        target.put(green(color));
        target.put(blue(color));
        target.put(alpha(color));
        target.put(u);
        target.put(v);
    }

    @Override
    public String toString() {
        return "Vertex(" + x + ", " + y + ", #" + Integer.toHexString(color) + ")";
    }
}
