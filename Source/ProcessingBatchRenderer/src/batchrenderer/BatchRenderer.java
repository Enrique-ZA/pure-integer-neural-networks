package batchrenderer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;

import processing.core.PApplet;
import processing.core.PGraphics;
import processing.core.PImage;
import processing.opengl.PGL;
import processing.opengl.PGraphicsOpenGL;
import processing.opengl.Texture;

/**
 * Explicit GPU geometry batcher for Processing 4.
 *
 * <p>{@code BatchRenderer} accumulates coloured rectangles, ellipses,
 * stroked lines and textured images in CPU-side buffers, uploads them to a
 * vertex buffer object (VBO) and an index buffer object (EBO) when a flush
 * happens, and submits the whole batch with indexed draw calls. It talks to
 * Processing's OpenGL renderer through
 * {@link PGraphicsOpenGL#beginPGL()}/{@link PGraphicsOpenGL#endPGL()} and
 * {@link PGL}; Processing itself is never modified or forked.</p>
 *
 * <p>Rectangles, ellipses, stroked quads and images share the same shader,
 * vertex format and draw call, so their submission order is preserved inside
 * one batch. {@link #zlevel(int)} reorders primitives by painter's-order layer
 * before submission. A small 2D transform stack ({@link #pushMatrix()},
 * {@link #translate}, {@link #scale}, {@link #popMatrix()}) is baked into the
 * vertices as they are added, allowing mirrored characters and images without
 * extra draw calls.</p>
 *
 * <pre>
 * BatchRenderer renderer;
 *
 * void setup() {
 *   size(1280, 720, P2D);
 *   renderer = new BatchRenderer(this, 30000);
 * }
 *
 * void draw() {
 *   background(30);
 *   renderer.begin();
 *   renderer.rect(x, y, 16, 16, c);
 *   renderer.ellipse(x, y, 16, 16, c);
 *   renderer.end();
 * }
 * </pre>
 *
 * <p>All pending Processing geometry is flushed by {@code beginPGL()} before
 * this renderer touches the context, so ordering with ordinary Processing
 * drawing calls is preserved.</p>
 */
public final class BatchRenderer {

    /** Library version, useful for checking which jar a sketch loaded. */
    public static final String VERSION = "1.6.0";

    private static boolean versionPrinted;

    /** Smallest number of segments used by the automatic ellipse tessellation. */
    public static final int MIN_ELLIPSE_SEGMENTS = 12;

    /** Largest number of segments used by the automatic ellipse tessellation. */
    public static final int MAX_ELLIPSE_SEGMENTS = 64;

    /** Maximum depth of the renderer's 2D matrix stack. */
    public static final int MAX_MATRIX_STACK = 64;

    private final PApplet parent;
    private final int maxQuads;
    private final int maxVertices;
    private final int maxIndices;

    private final VertexBuffer vertexBuffer;
    private final IndexBuffer indexBuffer;
    private final ShaderProgram shader;
    private final AsciiPass asciiPass = new AsciiPass();
    private final PointPass pointPass = new PointPass();
    private final RenderStats stats = new RenderStats();

    private PGraphicsOpenGL graphics;
    private PGL gpuContext;
    private boolean gpuReady;
    private boolean active;
    private boolean disposed;

    // Pending geometry for the current batch.
    private int pendingVertices;
    private int pendingIndices;
    private int pendingRects;
    private int pendingEllipses;
    private int pendingLines;
    private int pendingImages;
    private boolean dynamicIndices;

    // Per-primitive metadata used to sort geometry by zlevel and to split
    // textured draws. Grown lazily up to maxQuads so EntityList/PointPass
    // batches do not waste heap or GC scan time on unused slots.
    private int[] primitiveZ;
    private int[] primitiveVertexStart;
    private int[] primitiveVertexCount;
    private int[] primitiveIndexStart;
    private int[] primitiveIndexCount;
    private PImage[] primitiveImage;
    private int primitiveCount;
    private int currentZLevel;

    // Reusable scratch data for z-sorting a submitted batch.
    private long[] primitiveSortKeys;
    private int[] primitiveOrder;
    private int[] sortedVertexMap;
    private boolean[] sortedVertexVisited;
    private int[] sortedIndices;

    // Contiguous texture groups prepared for the current submit.
    private PImage[] drawGroupImage;
    private int[] drawGroupFirstIndex;
    private int[] drawGroupIndexCount;
    private int drawGroupCount;

    private int whiteTexture;

    // Retained-mode state for the most recently submitted batch.
    private int retainedQuadCount;
    private int retainedVertexCount;
    private int retainedIndexCount;
    private int retainedEllipses;
    private int retainedLines;
    private int retainedImages;
    private boolean retainedDynamic;

    // Inclusive range of rectangles changed by updateRect().
    private int dirtyFirstQuad = Integer.MAX_VALUE;
    private int dirtyLastQuad = -1;

    // 2D affine matrix applied to vertices as they are written:
    //   x' = m00*x + m01*y + m02
    //   y' = m10*x + m11*y + m12
    // Identity until translate()/scale() is called inside a batch.
    private final float[] matrixStack = new float[MAX_MATRIX_STACK * 6];
    private int matrixDepth;
    private float m00 = 1;
    private float m01;
    private float m02;
    private float m10;
    private float m11 = 1;
    private float m12;
    private boolean matrixIdentity = true;

    // Optional screen-space frustum culling (disabled by default for full backwards compatibility).
    private boolean cullEnabled;
    private float cullMinX;
    private float cullMinY;
    private float cullMaxX;
    private float cullMaxY;
    private int culledCount;

    // ASCII section state.
    private boolean asciiMode;
    private boolean asciiClosedByEnd;
    private float asciiBackdropAlpha = 0.95f;
    private int asciiCellSize = AsciiPass.DEFAULT_CELL_SIZE;
    private int asciiSectionCellSize = AsciiPass.DEFAULT_CELL_SIZE;
    private boolean asciiHasGeometry;
    private float asciiMinX;
    private float asciiMinY;
    private float asciiMaxX;
    private float asciiMaxY;

    /**
     * Context fingerprint (Processing's {@code PGL.glContext}) of the context
     * the GPU objects belong to. {@code PGL} exposes this only as a protected
     * field, so it is read reflectively; if that is unavailable the renderer
     * still detects renderer replacement and window resizes via the other
     * cached fields.
     */
    private int gpuGlContext = Integer.MIN_VALUE;
    private int gpuWidth = -1;
    private int gpuHeight = -1;

    /**
     * Creates a renderer whose buffers hold the equivalent of
     * {@code maxQuads} rectangles. The vertex capacity is {@code maxQuads * 4}
     * vertices and the index capacity is {@code maxQuads * 6} indices; an
     * ellipse consumes {@code segments + 1} vertices and {@code segments * 3}
     * indices, so fewer ellipses than rectangles fit in the same batch.
     *
     * <p>GPU resources are not created here; they are allocated lazily on the
     * first flush, when a valid OpenGL context is current. Must be called after
     * {@code size()} (normally in {@code setup()}).</p>
     *
     * @param parent  the sketch that owns the P2D/P3D surface
     * @param maxQuads rectangle-equivalent batch capacity, at least 1
     * @throws IllegalArgumentException if {@code maxQuads} is invalid or the
     *                                  sketch does not use an OpenGL renderer
     * @throws IllegalStateException    if the sketch has no graphics context yet
     */
    public BatchRenderer(PApplet parent, int maxQuads) {
        if (parent == null) {
            throw new IllegalArgumentException("parent sketch must not be null");
        }
        if (maxQuads <= 0) {
            throw new IllegalArgumentException(
                    "maxQuads must be at least 1 (received " + maxQuads + ")");
        }
        // One quad costs 4 vertices * 6 floats * 4 bytes = 96 bytes of vertex
        // data and 24 bytes of index data; both must fit a Java int when passed
        // to bufferData.
        if (maxQuads > Integer.MAX_VALUE / (4 * Vertex.FLOATS_PER_VERTEX * Float.BYTES)) {
            throw new IllegalArgumentException(
                    "maxQuads is too large for a single GPU buffer: " + maxQuads);
        }

        PGraphics surface = parent.getGraphics();
        if (surface == null) {
            throw new IllegalStateException(
                    "Processing has not created a graphics context yet; "
                            + "construct BatchRenderer after size(...)");
        }
        if (!(surface instanceof PGraphicsOpenGL)) {
            throw new IllegalArgumentException(
                    "BatchRenderer requires the P2D or P3D renderer, but this sketch uses "
                            + surface.getClass().getSimpleName()
                            + ". Call size(width, height, P2D) first.");
        }

        this.parent = parent;
        this.graphics = (PGraphicsOpenGL) surface;
        this.maxQuads = maxQuads;
        this.maxVertices = maxQuads * 4;
        this.maxIndices = maxQuads * 6;
        this.vertexBuffer = new VertexBuffer(maxVertices);
        this.indexBuffer = new IndexBuffer(maxQuads);
        this.shader = new ShaderProgram();

        int initialPrimitives = Math.min(maxQuads, 4096);
        this.primitiveZ = new int[initialPrimitives];
        this.primitiveVertexStart = new int[initialPrimitives];
        this.primitiveVertexCount = new int[initialPrimitives];
        this.primitiveIndexStart = new int[initialPrimitives];
        this.primitiveIndexCount = new int[initialPrimitives];
        this.primitiveImage = new PImage[initialPrimitives];

        int groupCapacity = Math.min(maxQuads, 1024);
        this.drawGroupImage = new PImage[groupCapacity];
        this.drawGroupFirstIndex = new int[groupCapacity];
        this.drawGroupIndexCount = new int[groupCapacity];

        if (!versionPrinted) {
            versionPrinted = true;
            System.out.println("[ProcessingBatchRenderer] v" + VERSION);
        }

        // Release GPU objects when the sketch shuts down, even if the user
        // never calls dispose() explicitly.
        parent.registerMethod("dispose", this);
    }

    /**
     * Starts a batch session and resets all statistics and pending geometry.
     *
     * @throws IllegalStateException if called twice without {@link #end()}, or
     *                               after {@link #dispose()}
     */
    public void begin() {
        checkNotDisposed();
        if (active) {
            throw new IllegalStateException(
                    "begin() called while a batch is already active; call end() first");
        }
        requireOpenGL();
        asciiClosedByEnd = false;
        resetAsciiBounds();
        culledCount = 0;
        stats.reset();
        resetMatrix();
        currentZLevel = 0;
        resetPending();
        retainedQuadCount = 0;
        retainedVertexCount = 0;
        retainedIndexCount = 0;
        retainedEllipses = 0;
        retainedLines = 0;
        retainedImages = 0;
        retainedDynamic = false;
        active = true;
    }

    /**
     * Sets the z-level used by geometry submitted afterwards. Higher levels are
     * drawn in front of lower levels; geometry in the same level keeps its
     * submission order. The default level is {@code 0}, so existing sketches
     * that never call this method behave exactly as before.
     *
     * <p>Levels are resolved when the batch is submitted. Within one batch the
     * renderer reorders primitives by level, which means a high-level shape can
     * be submitted before a low-level shape and still appear in front. The
     * value is not a depth coordinate: level 1 is in front of 0, level 2 in
     * front of 1, and negative levels are behind 0.</p>
     *
     * @param level the z-level for subsequent primitives
     * @throws IllegalStateException if no batch is active
     */
    public void zlevel(int level) {
        checkActive("zlevel()");
        currentZLevel = level;
    }

    /** @return the z-level applied to subsequent primitives (default 0). */
    public int zlevel() {
        return currentZLevel;
    }

    /**
     * Adds an image at its natural size.
     *
     * <p>{@code (x, y)} is the top-left corner, matching Processing's
     * {@code image(img, x, y)}. The current 2D transform stack applies to the
     * quad exactly as it does to rectangles and lines, so an image can be
     * mirrored in place with {@code translate}/{@code scale}. Images share the
     * batch with other geometry and are drawn according to their z-level.</p>
     *
     * @param image the image to display
     * @param x     left edge in sketch coordinates
     * @param y     top edge in sketch coordinates
     * @throws IllegalArgumentException if {@code image} is null
     * @throws IllegalStateException    if no batch is active or the renderer was disposed
     */
    public void image(PImage image, float x, float y) {
        if (image == null) {
            throw new IllegalArgumentException("image must not be null");
        }
        image(image, x, y, image.width, image.height);
    }

    /**
     * Adds a scaled image. {@code (x, y)} is the top-left corner and
     * {@code width}/{@code height} are the displayed size, matching
     * Processing's {@code image(img, x, y, width, height)}.
     *
     * @param image  the image to display
     * @param x      left edge in sketch coordinates
     * @param y      top edge in sketch coordinates
     * @param width  displayed width (negative values mirror the image)
     * @param height displayed height (negative values mirror the image)
     * @throws IllegalArgumentException if {@code image} is null
     * @throws IllegalStateException    if no batch is active or the renderer was disposed
     */
    public void image(PImage image, float x, float y, float width, float height) {
        checkActive("image()");
        if (image == null) {
            throw new IllegalArgumentException("image must not be null");
        }
        if (width == 0 || height == 0 || image.width <= 0 || image.height <= 0) {
            return;
        }
        if (width < 0) {
            x += width;
            width = -width;
        }
        if (height < 0) {
            y += height;
            height = -height;
        }
        if (pendingVertices + 4 > maxVertices || pendingIndices + 6 > maxIndices) {
            if (asciiMode) {
                submitAsciiBatch();
            } else {
                submitBatch();
            }
        }

        int vertex = pendingVertices;
        int indexStart = dynamicIndices ? pendingIndices : -1;
        float right = x + width;
        float bottom = y + height;
        putVertex(vertex, x, y, 1, 1, 1, 1, 0, 0);
        putVertex(vertex + 1, right, y, 1, 1, 1, 1, 1, 0);
        putVertex(vertex + 2, right, bottom, 1, 1, 1, 1, 1, 1);
        putVertex(vertex + 3, x, bottom, 1, 1, 1, 1, 0, 1);
        if (dynamicIndices) {
            appendQuadIndices(vertex);
        }
        pendingVertices += 4;
        pendingIndices += 6;
        pendingImages++;
        recordPrimitive(vertex, 4, indexStart, 6, image);
    }

    /**
     * Adds an axis-aligned rectangle to the current batch.
     *
     * <p>If the batch is full, the accumulated geometry is submitted
     * automatically and accumulation continues; no geometry is discarded.</p>
     *
     * @param x      left edge in sketch coordinates
     * @param y      top edge in sketch coordinates
     * @param width  rectangle width (negative values mirror the rectangle)
     * @param height rectangle height (negative values mirror the rectangle)
     * @param color  Processing ARGB colour
     * @throws IllegalStateException if no batch is active or the renderer was disposed
     */
    public void rect(float x, float y, float width, float height, int color) {
        checkActive("rect()");
        if (cullEnabled && isRectOutsideCull(x, y, x + width, y + height)) {
            culledCount++;
            return;
        }
        if (pendingVertices + 4 > maxVertices || pendingIndices + 6 > maxIndices) {
            if (asciiMode) {
                submitAsciiBatch();
            } else {
                submitBatch();
            }
        }

        int vertex = pendingVertices;
        int indexStart = dynamicIndices ? pendingIndices : -1;
        writeQuad(vertex, x, y, width, height, color);
        if (dynamicIndices) {
            appendQuadIndices(vertex);
        }
        pendingVertices += 4;
        pendingIndices += 6;
        pendingRects++;
        recordPrimitive(vertex, 4, indexStart, 6, null);
    }

    /**
     * Adds an arbitrary 4-corner filled quad (clockwise or counter-clockwise)
     * into the active batch. Ideal for 2.5D dimetric/isometric rooftops,
     * angled walls, cast shadows, roads, and skybridges.
     */
    public void quad(float x0, float y0, float x1, float y1,
                     float x2, float y2, float x3, float y3, int color) {
        checkActive("quad()");
        if (cullEnabled && isQuadOutsideCull(x0, y0, x1, y1, x2, y2, x3, y3)) {
            culledCount++;
            return;
        }
        if (pendingVertices + 4 > maxVertices || pendingIndices + 6 > maxIndices) {
            if (asciiMode) {
                submitAsciiBatch();
            } else {
                submitBatch();
            }
        }

        int vertex = pendingVertices;
        int indexStart = dynamicIndices ? pendingIndices : -1;
        float r = Vertex.red(color);
        float g = Vertex.green(color);
        float b = Vertex.blue(color);
        float a = Vertex.alpha(color);
        putVertex(vertex,     x0, y0, r, g, b, a);
        putVertex(vertex + 1, x1, y1, r, g, b, a);
        putVertex(vertex + 2, x2, y2, r, g, b, a);
        putVertex(vertex + 3, x3, y3, r, g, b, a);
        if (dynamicIndices) {
            appendQuadIndices(vertex);
        }
        pendingVertices += 4;
        pendingIndices += 6;
        pendingRects++;
        recordPrimitive(vertex, 4, indexStart, 6, null);
    }

    /**
     * Enables screen-space frustum culling against {@code [minX..maxX, minY..maxY]}.
     * Primitives whose transformed bounding box falls completely outside this
     * rectangle are skipped before writing vertices.
     */
    public void setCullBounds(float minX, float minY, float maxX, float maxY) {
        this.cullMinX = Math.min(minX, maxX);
        this.cullMaxX = Math.max(minX, maxX);
        this.cullMinY = Math.min(minY, maxY);
        this.cullMaxY = Math.max(minY, maxY);
        this.cullEnabled = true;
    }

    /**
     * Enables frustum culling against the current Processing surface dimensions
     * expanded by {@code margin} pixels on all sides.
     */
    public void enableScreenFrustumCulling(float margin) {
        setCullBounds(-margin, -margin, parent.width + margin, parent.height + margin);
    }

    /** Disables screen-space frustum culling. */
    public void clearCullBounds() {
        this.cullEnabled = false;
    }

    /** @return number of primitives skipped by frustum culling since {@link #begin()}. */
    public int getCulledCount() {
        return culledCount;
    }

    /**
     * Creates an L1-cache-resident {@link OcclusionGrid} sized to the current
     * Processing viewport for 2.5D front-to-back occlusion culling.
     *
     * @param tileSize power-of-two tile size in pixels (e.g. 16)
     */
    public OcclusionGrid createOcclusionGrid(int tileSize) {
        return new OcclusionGrid(parent.width, parent.height, tileSize);
    }

    private boolean isRectOutsideCull(float x0, float y0, float x1, float y1) {
        if (!matrixIdentity) {
            float tx0 = m00 * x0 + m01 * y0 + m02;
            float ty0 = m10 * x0 + m11 * y0 + m12;
            float tx1 = m00 * x1 + m01 * y0 + m02;
            float ty1 = m10 * x1 + m11 * y0 + m12;
            float tx2 = m00 * x1 + m01 * y1 + m02;
            float ty2 = m10 * x1 + m11 * y1 + m12;
            float tx3 = m00 * x0 + m01 * y1 + m02;
            float ty3 = m10 * x0 + m11 * y1 + m12;
            return isQuadOutsideCullRaw(tx0, ty0, tx1, ty1, tx2, ty2, tx3, ty3);
        }
        float minX = x0 < x1 ? x0 : x1;
        float maxX = x0 > x1 ? x0 : x1;
        float minY = y0 < y1 ? y0 : y1;
        float maxY = y0 > y1 ? y0 : y1;
        return maxX < cullMinX || minX > cullMaxX || maxY < cullMinY || minY > cullMaxY;
    }

    private boolean isQuadOutsideCull(float x0, float y0, float x1, float y1,
                                      float x2, float y2, float x3, float y3) {
        if (!matrixIdentity) {
            float tx0 = m00 * x0 + m01 * y0 + m02;
            float ty0 = m10 * x0 + m11 * y0 + m12;
            float tx1 = m00 * x1 + m01 * y1 + m02;
            float ty1 = m10 * x1 + m11 * y1 + m12;
            float tx2 = m00 * x2 + m01 * y2 + m02;
            float ty2 = m10 * x2 + m11 * y2 + m12;
            float tx3 = m00 * x3 + m01 * y3 + m02;
            float ty3 = m10 * x3 + m11 * y3 + m12;
            return isQuadOutsideCullRaw(tx0, ty0, tx1, ty1, tx2, ty2, tx3, ty3);
        }
        return isQuadOutsideCullRaw(x0, y0, x1, y1, x2, y2, x3, y3);
    }

    private boolean isQuadOutsideCullRaw(float x0, float y0, float x1, float y1,
                                         float x2, float y2, float x3, float y3) {
        float minX = Math.min(Math.min(x0, x1), Math.min(x2, x3));
        float maxX = Math.max(Math.max(x0, x1), Math.max(x2, x3));
        if (maxX < cullMinX || minX > cullMaxX) return true;
        float minY = Math.min(Math.min(y0, y1), Math.min(y2, y3));
        float maxY = Math.max(Math.max(y0, y1), Math.max(y2, y3));
        return maxY < cullMinY || minY > cullMaxY;
    }

    /**
     * Creates a Bevy-style {@link EntityList} with the given capacity.
     *
     * @param capacity maximum number of entities
     * @return a new entity list
     */
    public EntityList createEntityList(int capacity) {
        return new EntityList(capacity);
    }

    /**
     * Creates a Bevy-style {@link EntityList} with the given capacity and
     * optional velocity arrays.
     *
     * @param capacity     maximum number of entities
     * @param withVelocity whether to allocate {@code vx} and {@code vy}
     * @return a new entity list
     */
    public EntityList createEntityList(int capacity, boolean withVelocity) {
        return new EntityList(capacity, withVelocity);
    }

    /**
     * Creates a temporary {@code mmap}-backed {@link QuantumLattice} AI pool.
     *
     * @param neuronCount number of quantum neurons (e.g. 1,000,000)
     * @param seed        deterministic SplitMix64 initialization seed
     * @return a new mmap-backed quantum lattice
     */
    public QuantumLattice createQuantumLattice(int neuronCount, long seed) {
        return QuantumLattice.createTemp(neuronCount, seed);
    }

    /**
     * Opens or creates a persistent {@code MAP_SHARED} {@link QuantumLattice}
     * AI pool at {@code path}.
     *
     * @param path        file path for the memory-mapped lattice
     * @param neuronCount number of quantum neurons
     * @param seed        deterministic initialization seed if newly created
     * @return an open mmap-backed quantum lattice
     */
    public QuantumLattice openQuantumLattice(String path, int neuronCount, long seed) {
        return QuantumLattice.open(path, neuronCount, seed);
    }

    /**
     * Submits all live entities in {@code entities} as axis-aligned quads in
     * the current batch. Large entity lists are written into the vertex buffer
     * in parallel across CPU cores and recorded as a single batch primitive.
     *
     * @param entities entity list to draw
     */
    public void drawEntities(EntityList entities) {
        if (entities == null) {
            throw new IllegalArgumentException("entities must not be null");
        }
        drawEntities(entities, 0, entities.size(), null);
    }

    /**
     * Submits all live entities in {@code entities} as textured quads using
     * {@code texture} (for example, a procedural circular water droplet or soft
     * particle sprite), tinted by each entity's ARGB colour in a single batched
     * GPU draw call.
     *
     * @param entities entity list to draw
     * @param texture  sprite texture (or {@code null} for solid rectangles)
     */
    public void drawEntities(EntityList entities, PImage texture) {
        if (entities == null) {
            throw new IllegalArgumentException("entities must not be null");
        }
        drawEntities(entities, 0, entities.size(), texture);
    }

    /**
     * Submits all live entities in {@code entities} as compact 1x1 GPU points
     * ({@code GL_POINTS}, 12 bytes/particle). Ideal for 1,000,000+ particle
     * simulations targeting 60+ FPS.
     *
     * @param entities entity list to draw
     */
    public void drawPoints(EntityList entities) {
        if (entities == null) {
            throw new IllegalArgumentException("entities must not be null");
        }
        drawPoints(entities, 0, entities.size());
    }

    /**
     * Submits {@code count} entities starting at {@code offset} as compact 1x1
     * GPU points ({@code GL_POINTS}, 12 bytes/particle).
     *
     * @param entities entity list to draw
     * @param offset   inclusive start index
     * @param count    number of entities to draw
     */
    public void drawPoints(EntityList entities, int offset, int count) {
        checkActive("drawPoints()");
        if (entities == null) {
            throw new IllegalArgumentException("entities must not be null");
        }
        if (offset < 0 || count < 0 || offset + count > entities.size()) {
            throw new IndexOutOfBoundsException(
                    "Entity slice [" + offset + ", " + (offset + count)
                            + ") out of bounds for size " + entities.size());
        }
        if (count == 0) {
            return;
        }
        if (pendingVertices > 0) {
            if (asciiMode) {
                submitAsciiBatch();
            } else {
                submitBatch();
            }
        }
        PGraphicsOpenGL g = graphics;
        PGL pgl = g.beginPGL();
        boolean drawn = false;
        int uploadedBytes = 0;
        try {
            ensureGpuResources(pgl, g);
            drainGlErrors(pgl);
            pgl.disable(PGL.DEPTH_TEST);
            if (entities.isOpaque()) {
                pgl.disable(PGL.BLEND);
            } else {
                pgl.enable(PGL.BLEND);
            }
            uploadedBytes = pointPass.draw(pgl, g.projmodelview, entities, offset, count,
                    matrixIdentity, m00, m01, m02, m10, m11, m12);
            drawn = true;
        } finally {
            restoreState(pgl);
            g.endPGL();
            if (drawn) {
                g.setLoaded(false);
                stats.rectCount += count;
                stats.vertexCount += count;
                stats.drawCallCount++;
                stats.batchCount++;
                stats.recordUpload(uploadedBytes);
            }
        }
    }

    /**
     * Submits {@code count} entities starting at {@code offset} from
     * {@code entities} as axis-aligned quads in the current batch.
     *
     * @param entities entity list to draw
     * @param offset   inclusive start index
     * @param count    number of entities to draw
     */
    public void drawEntities(EntityList entities, int offset, int count) {
        drawEntities(entities, offset, count, null);
    }

    /**
     * Submits a slice {@code [offset, offset + count)} of {@code entities},
     * optionally textured with {@code texture} (when non-null, each quad samples
     * full UVs {@code [0..1]} tinted by the entity's ARGB colour).
     */
    public void drawEntities(EntityList entities, int offset, int count, PImage texture) {
        checkActive("drawEntities()");
        if (entities == null) {
            throw new IllegalArgumentException("entities must not be null");
        }
        if (offset < 0 || count < 0 || offset + count > entities.size()) {
            throw new IndexOutOfBoundsException(
                    "Entity slice [" + offset + ", " + (offset + count)
                            + ") out of bounds for size " + entities.size());
        }
        if (count == 0) {
            return;
        }
        if (texture != null && (texture.width <= 0 || texture.height <= 0)) {
            throw new IllegalArgumentException("texture must have positive dimensions");
        }

        int remaining = count;
        int cursor = offset;
        while (remaining > 0) {
            int availableQuads = Math.min(
                    (maxVertices - pendingVertices) / 4,
                    (maxIndices - pendingIndices) / 6);
            if (availableQuads <= 0) {
                if (asciiMode) {
                    submitAsciiBatch();
                } else {
                    submitBatch();
                }
                availableQuads = maxQuads;
            }
            int chunk = Math.min(remaining, availableQuads);
            int baseVertex = pendingVertices;
            int indexStart = dynamicIndices ? pendingIndices : -1;

            writeEntityQuads(entities, cursor, chunk, baseVertex);
            if (dynamicIndices) {
                for (int i = 0; i < chunk; i++) {
                    appendQuadIndices(baseVertex + i * 4);
                }
            }

            pendingVertices += chunk * 4;
            pendingIndices += chunk * 6;
            if (texture != null) {
                pendingImages += chunk;
            } else {
                pendingRects += chunk;
            }
            recordPrimitive(baseVertex, chunk * 4, indexStart, chunk * 6, texture);

            cursor += chunk;
            remaining -= chunk;
        }
    }

    private void writeEntityQuads(EntityList entities, int srcOffset,
                                  int count, int baseVertex) {
        final FloatBuffer rootBuf = vertexBuffer.cpu();
        final float[] ex = entities.x;
        final float[] ey = entities.y;
        final float[] ew = entities.width;
        final float[] eh = entities.height;
        final int[] ec = entities.colors;
        final boolean identity = matrixIdentity;
        final float lm00 = m00, lm01 = m01, lm02 = m02;
        final float lm10 = m10, lm11 = m11, lm12 = m12;
        final boolean trackAscii = asciiMode;

        if (count < 8192 || EntityList.workerCount() <= 1) {
            float[] bounds = trackAscii ? new float[] {
                Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY,
                Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY
            } : null;
            writeEntityQuadSlice(rootBuf, ex, ey, ew, eh, ec,
                    srcOffset, 0, count, baseVertex,
                    identity, lm00, lm01, lm02, lm10, lm11, lm12, bounds);
            if (trackAscii) {
                if (bounds[0] < asciiMinX) asciiMinX = bounds[0];
                if (bounds[1] < asciiMinY) asciiMinY = bounds[1];
                if (bounds[2] > asciiMaxX) asciiMaxX = bounds[2];
                if (bounds[3] > asciiMaxY) asciiMaxY = bounds[3];
                asciiHasGeometry = true;
            }
            return;
        }

        final int workers = Math.min(EntityList.workerCount(), count);
        final float[][] workerBounds = trackAscii ? new float[workers][4] : null;
        if (trackAscii) {
            for (int w = 0; w < workers; w++) {
                workerBounds[w][0] = Float.POSITIVE_INFINITY;
                workerBounds[w][1] = Float.POSITIVE_INFINITY;
                workerBounds[w][2] = Float.NEGATIVE_INFINITY;
                workerBounds[w][3] = Float.NEGATIVE_INFINITY;
            }
        }

        EntityList.runParallel(count, (workerIdx, start, end) -> {
            FloatBuffer dup = rootBuf.duplicate();
            writeEntityQuadSlice(dup, ex, ey, ew, eh, ec,
                    srcOffset + start, start, end - start, baseVertex,
                    identity, lm00, lm01, lm02, lm10, lm11, lm12,
                    trackAscii ? workerBounds[workerIdx] : null);
        });

        if (trackAscii) {
            for (int w = 0; w < workers; w++) {
                if (workerBounds[w][0] < asciiMinX) asciiMinX = workerBounds[w][0];
                if (workerBounds[w][1] < asciiMinY) asciiMinY = workerBounds[w][1];
                if (workerBounds[w][2] > asciiMaxX) asciiMaxX = workerBounds[w][2];
                if (workerBounds[w][3] > asciiMaxY) asciiMaxY = workerBounds[w][3];
            }
            asciiHasGeometry = true;
        }
    }

    private static void writeEntityQuadSlice(
            FloatBuffer buf,
            float[] ex, float[] ey, float[] ew, float[] eh, int[] ec,
            int srcStart, int dstQuadOffset, int quadCount, int baseVertex,
            boolean identity,
            float m00, float m01, float m02, float m10, float m11, float m12,
            float[] bounds) {
        final int STAGING_QUADS = 256;
        final float[] staging = new float[STAGING_QUADS * 32];
        final float inv255 = 1.0f / 255.0f;

        int dstFloatPos = (baseVertex + dstQuadOffset * 4) * Vertex.FLOATS_PER_VERTEX;
        buf.position(dstFloatPos);

        float minX = bounds != null ? bounds[0] : 0f;
        float minY = bounds != null ? bounds[1] : 0f;
        float maxX = bounds != null ? bounds[2] : 0f;
        float maxY = bounds != null ? bounds[3] : 0f;

        int i = 0;
        while (i < quadCount) {
            int batch = Math.min(STAGING_QUADS, quadCount - i);
            int p = 0;
            for (int k = 0; k < batch; k++) {
                int idx = srcStart + i + k;
                float x0 = ex[idx];
                float y0 = ey[idx];
                float w = ew[idx];
                float h = eh[idx];
                if (w < 0f) { x0 += w; w = -w; }
                if (h < 0f) { y0 += h; h = -h; }
                float x1 = x0 + w;
                float y1 = y0 + h;

                int c = ec[idx];
                float a = ((c >>> 24) & 0xFF) * inv255;
                float r = ((c >>> 16) & 0xFF) * inv255;
                float g = ((c >>> 8) & 0xFF) * inv255;
                float b = (c & 0xFF) * inv255;

                if (identity) {
                    if (bounds != null) {
                        if (x0 < minX) minX = x0;
                        if (y0 < minY) minY = y0;
                        if (x1 > maxX) maxX = x1;
                        if (y1 > maxY) maxY = y1;
                    }
                    // v0 (x0, y0)
                    staging[p]      = x0; staging[p + 1]  = y0;
                    staging[p + 2]  = r;  staging[p + 3]  = g;
                    staging[p + 4]  = b;  staging[p + 5]  = a;
                    staging[p + 6]  = 0f; staging[p + 7]  = 0f;
                    // v1 (x1, y0)
                    staging[p + 8]  = x1; staging[p + 9]  = y0;
                    staging[p + 10] = r;  staging[p + 11] = g;
                    staging[p + 12] = b;  staging[p + 13] = a;
                    staging[p + 14] = 1f; staging[p + 15] = 0f;
                    // v2 (x1, y1)
                    staging[p + 16] = x1; staging[p + 17] = y1;
                    staging[p + 18] = r;  staging[p + 19] = g;
                    staging[p + 20] = b;  staging[p + 21] = a;
                    staging[p + 22] = 1f; staging[p + 23] = 1f;
                    // v3 (x0, y1)
                    staging[p + 24] = x0; staging[p + 25] = y1;
                    staging[p + 26] = r;  staging[p + 27] = g;
                    staging[p + 28] = b;  staging[p + 29] = a;
                    staging[p + 30] = 0f; staging[p + 31] = 1f;
                } else {
                    float px0 = m00 * x0 + m01 * y0 + m02;
                    float py0 = m10 * x0 + m11 * y0 + m12;
                    float px1 = m00 * x1 + m01 * y0 + m02;
                    float py1 = m10 * x1 + m11 * y0 + m12;
                    float px2 = m00 * x1 + m01 * y1 + m02;
                    float py2 = m10 * x1 + m11 * y1 + m12;
                    float px3 = m00 * x0 + m01 * y1 + m02;
                    float py3 = m10 * x0 + m11 * y1 + m12;
                    if (bounds != null) {
                        minX = Math.min(minX, Math.min(Math.min(px0, px1), Math.min(px2, px3)));
                        minY = Math.min(minY, Math.min(Math.min(py0, py1), Math.min(py2, py3)));
                        maxX = Math.max(maxX, Math.max(Math.max(px0, px1), Math.max(px2, px3)));
                        maxY = Math.max(maxY, Math.max(Math.max(py0, py1), Math.max(py2, py3)));
                    }
                    staging[p]      = px0; staging[p + 1]  = py0;
                    staging[p + 2]  = r;   staging[p + 3]  = g;
                    staging[p + 4]  = b;   staging[p + 5]  = a;
                    staging[p + 6]  = 0f;  staging[p + 7]  = 0f;

                    staging[p + 8]  = px1; staging[p + 9]  = py1;
                    staging[p + 10] = r;   staging[p + 11] = g;
                    staging[p + 12] = b;   staging[p + 13] = a;
                    staging[p + 14] = 1f;  staging[p + 15] = 0f;

                    staging[p + 16] = px2; staging[p + 17] = py2;
                    staging[p + 18] = r;   staging[p + 19] = g;
                    staging[p + 20] = b;   staging[p + 21] = a;
                    staging[p + 22] = 1f;  staging[p + 23] = 1f;

                    staging[p + 24] = px3; staging[p + 25] = py3;
                    staging[p + 26] = r;   staging[p + 27] = g;
                    staging[p + 28] = b;   staging[p + 29] = a;
                    staging[p + 30] = 0f;  staging[p + 31] = 1f;
                }
                p += 32;
            }
            buf.put(staging, 0, p);
            i += batch;
        }

        if (bounds != null) {
            bounds[0] = minX;
            bounds[1] = minY;
            bounds[2] = maxX;
            bounds[3] = maxY;
        }
    }

    /**
     * Adds a filled ellipse using the same corner semantics as
     * {@link #rect(float, float, float, float, int)}: {@code (x, y)} is the
     * top-left corner of the bounding box and {@code width}/{@code height} are
     * its size. The ellipse is tessellated as a triangle fan with a segment
     * count chosen from its size (12..64).
     *
     * <p>Rectangles and ellipses added in the same batch are drawn in
     * submission order by one indexed draw call.</p>
     *
     * @param x      left edge of the bounding box
     * @param y      top edge of the bounding box
     * @param width  bounding-box width (negative values are normalised)
     * @param height bounding-box height (negative values are normalised)
     * @param color  Processing ARGB colour
     */
    public void ellipse(float x, float y, float width, float height, int color) {
        addEllipse(x, y, width, height, color, 0, true);
    }

    /**
     * Adds a filled ellipse with an explicit triangle-fan segment count.
     *
     * <p>Corner semantics are the same as {@link #ellipse(float, float, float,
     * float, int)}.</p>
     *
     * @param segments number of perimeter segments (at least 3); more segments
     *                 make a smoother ellipse but consume more vertices/indices
     * @throws IllegalArgumentException if {@code segments} cannot fit in this
     *                                  renderer's buffers
     */
    public void ellipse(float x, float y, float width, float height, int color, int segments) {
        if (segments < 3) {
            throw new IllegalArgumentException(
                    "ellipse segments must be at least 3 (received " + segments + ")");
        }
        addEllipse(x, y, width, height, color, segments, false);
    }

    private void addEllipse(float x, float y, float width, float height,
                            int color, int segments, boolean automaticSegments) {
        checkActive("ellipse()");

        if (width < 0) {
            x += width;
            width = -width;
        }
        if (height < 0) {
            y += height;
            height = -height;
        }
        if (width == 0 || height == 0) {
            return;
        }

        int segmentLimit = Math.min(maxVertices - 1, maxIndices / 3);
        if (segmentLimit < 3) {
            throw new IllegalArgumentException(
                    "This BatchRenderer is too small for ellipses: maxQuads="
                            + maxQuads + " allows at most " + segmentLimit
                            + " segments, but an ellipse needs at least 3");
        }
        if (automaticSegments) {
            segments = Math.min(autoSegments(width, height), segmentLimit);
        } else if (segments > segmentLimit) {
            throw new IllegalArgumentException(
                    "ellipse with " + segments + " segments needs "
                            + (segments + 1) + " vertices and " + (segments * 3)
                            + " indices, but this renderer holds " + maxVertices
                            + " vertices and " + maxIndices + " indices");
        }

        int neededVertices = segments + 1;
        int neededIndices = segments * 3;
        if (pendingVertices + neededVertices > maxVertices
                || pendingIndices + neededIndices > maxIndices) {
            if (asciiMode) {
                submitAsciiBatch();
            } else {
                submitBatch();
            }
        }

        if (!dynamicIndices) {
            // First ellipse in this batch: rect/line-only fast path ends here.
            // Generate indices for every quad already accumulated (rectangles
            // and stroked-line quads alike).
            IntBuffer indices = indexBuffer.dynamicCpu();
            indices.clear();
            int quads = pendingVertices / 4;
            for (int r = 0; r < quads; r++) {
                int base = r * 4;
                indices.put(base);
                indices.put(base + 1);
                indices.put(base + 2);
                indices.put(base + 2);
                indices.put(base + 3);
                indices.put(base);
            }
            dynamicIndices = true;
        }

        float cx = x + width * 0.5f;
        float cy = y + height * 0.5f;
        float rx = width * 0.5f;
        float ry = height * 0.5f;
        float r = Vertex.red(color);
        float g = Vertex.green(color);
        float b = Vertex.blue(color);
        float a = Vertex.alpha(color);

        int center = pendingVertices;
        putVertex(center, cx, cy, r, g, b, a);
        for (int i = 0; i < segments; i++) {
            float angle = (float) (Math.PI * 2.0 * i / segments);
            putVertex(center + 1 + i,
                    cx + (float) Math.cos(angle) * rx,
                    cy + (float) Math.sin(angle) * ry,
                    r, g, b, a);
        }

        IntBuffer indices = indexBuffer.dynamicCpu();
        int indexStart = pendingIndices;
        int ring = center + 1;
        for (int i = 0; i < segments; i++) {
            indices.put(center);
            indices.put(ring + i);
            indices.put(ring + ((i + 1) % segments));
        }

        pendingVertices += neededVertices;
        pendingIndices += neededIndices;
        pendingEllipses++;
        recordPrimitive(center, neededVertices, indexStart, neededIndices, null);
    }

    /**
     * Adds a straight stroked line segment to the current batch.
     *
     * <p>The segment is expanded into a single quad of {@code weight} pixels,
     * perpendicular to the line direction, with butt caps. It shares the batch
     * with rectangles and ellipses, so adding lines never costs an extra draw
     * call. Lines work with the same 2D transform stack.</p>
     *
     * @param x1     start x in sketch coordinates
     * @param y1     start y in sketch coordinates
     * @param x2     end x in sketch coordinates
     * @param y2     end y in sketch coordinates
     * @param weight stroke width in pixels, greater than zero
     * @param color  Processing ARGB colour
     * @throws IllegalArgumentException if {@code weight} is not positive
     * @throws IllegalStateException    if no batch is active or the renderer was disposed
     */
    public void line(float x1, float y1, float x2, float y2, float weight, int color) {
        checkActive("line()");
        checkStrokeWeight(weight);
        addStrokeQuad(x1, y1, x2, y2, weight * 0.5f, 0.0f, color);
    }

    /**
     * Adds an open stroked polyline with miter joins.
     *
     * <p>{@code coordinates} holds {@code pointCount} interleaved x/y pairs.
     * Consecutive segments share a miter joint, so a translucent path never
     * double-blends at its corners. The polyline is emitted as quad geometry
     * into the current batch and costs no extra draw call.</p>
     *
     * @param coordinates interleaved x0, y0, x1, y1, ... values
     * @param pointCount  number of points to read from {@code coordinates}
     * @param weight      stroke width in pixels, greater than zero
     * @param color       Processing ARGB colour
     * @throws IllegalArgumentException if {@code pointCount} is invalid or the
     *                                  array is too short
     */
    public void polyline(float[] coordinates, int pointCount,
                         float weight, int color) {
        checkActive("polyline()");
        checkStrokeWeight(weight);
        if (pointCount < 0) {
            throw new IllegalArgumentException(
                    "polyline pointCount must not be negative (received "
                            + pointCount + ")");
        }
        if (coordinates == null || coordinates.length < pointCount * 2) {
            throw new IllegalArgumentException(
                    "polyline coordinates must hold pointCount*2 values");
        }
        if (pointCount < 2) {
            return;
        }
        float[] xs = new float[pointCount];
        float[] ys = new float[pointCount];
        for (int i = 0; i < pointCount; i++) {
            xs[i] = coordinates[i * 2];
            ys[i] = coordinates[i * 2 + 1];
        }
        addStrokeBand(xs, ys, pointCount, false, weight * 0.5f, color);
    }

    /**
     * Adds a stroked, axis-aligned rectangle outline made of four line quads.
     *
     * <p>{@code (x, y)} is the top-left corner of the outline's centre line and
     * {@code width}/{@code height} are its size, matching
     * {@link #rect(float, float, float, float, int)}.</p>
     *
     * @param x      left edge
     * @param y      top edge
     * @param width  outline width (negative values are normalised)
     * @param height outline height (negative values are normalised)
     * @param weight stroke width in pixels, greater than zero
     * @param color  Processing ARGB colour
     */
    public void rectOutline(float x, float y, float width, float height,
                            float weight, int color) {
        checkActive("rectOutline()");
        checkStrokeWeight(weight);
        if (width < 0) {
            x += width;
            width = -width;
        }
        if (height < 0) {
            y += height;
            height = -height;
        }
        if (width == 0 || height == 0) {
            return;
        }
        float right = x + width;
        float bottom = y + height;
        line(x, y, right, y, weight, color);
        line(right, y, right, bottom, weight, color);
        line(right, bottom, x, bottom, weight, color);
        line(x, bottom, x, y, weight, color);
    }

    /**
     * Adds a stroked ellipse outline (a ring) with an automatic segment count
     * between 16 and 128, based on the perimeter.
     *
     * <p>Corner semantics are the same as
     * {@link #ellipse(float, float, float, float, int)}: {@code (x, y)} is the
     * top-left corner of the bounding box and the stroke is centred on that
     * ellipse.</p>
     *
     * @param x      left edge of the bounding box
     * @param y      top edge of the bounding box
     * @param width  bounding-box width (negative values are normalised)
     * @param height bounding-box height (negative values are normalised)
     * @param weight stroke width in pixels, greater than zero
     * @param color  Processing ARGB colour
     */
    public void ellipseOutline(float x, float y, float width, float height,
                               float weight, int color) {
        checkActive("ellipseOutline()");
        checkStrokeWeight(weight);
        if (width < 0) {
            x += width;
            width = -width;
        }
        if (height < 0) {
            y += height;
            height = -height;
        }
        if (width == 0 || height == 0) {
            return;
        }
        int segments = (int) Math.ceil(Math.PI * (width + height) * 0.5 / 3.0);
        segments = Math.max(16, Math.min(128, segments));
        addEllipseOutline(x, y, width, height, weight, color, segments);
    }

    /**
     * Adds a stroked ellipse outline with an explicit segment count.
     *
     * @param segments number of perimeter segments (at least 3)
     * @throws IllegalArgumentException if {@code segments} is below 3
     */
    public void ellipseOutline(float x, float y, float width, float height,
                               float weight, int color, int segments) {
        checkActive("ellipseOutline()");
        checkStrokeWeight(weight);
        if (segments < 3) {
            throw new IllegalArgumentException(
                    "ellipseOutline segments must be at least 3 (received "
                            + segments + ")");
        }
        if (width < 0) {
            x += width;
            width = -width;
        }
        if (height < 0) {
            y += height;
            height = -height;
        }
        if (width == 0 || height == 0) {
            return;
        }
        addEllipseOutline(x, y, width, height, weight, color, segments);
    }

    /**
     * Adds a stroked rounded-rectangle outline. Straight edges and quarter-circle
     * corners are emitted as stroked segments, so the whole outline remains
     * part of the current batch and costs no extra draw call.
     *
     * <p>Corner semantics match
     * {@link #rect(float, float, float, float, int)}: {@code (x, y)} is the
     * top-left corner of the outline's centre line. {@code radius} is clamped
     * to half of the smaller side, exactly like Processing's rounded rect.</p>
     *
     * @param x      left edge
     * @param y      top edge
     * @param width  outline width
     * @param height outline height
     * @param radius corner radius in pixels, at least zero
     * @param weight stroke width in pixels, greater than zero
     * @param color  Processing ARGB colour
     * @throws IllegalArgumentException if {@code radius} is negative or
     *                                  {@code weight} is not positive
     */
    public void roundedRectOutline(float x, float y, float width, float height,
                                   float radius, float weight, int color) {
        checkActive("roundedRectOutline()");
        checkStrokeWeight(weight);
        if (radius < 0) {
            throw new IllegalArgumentException(
                    "roundedRectOutline radius must not be negative (received "
                            + radius + ")");
        }
        if (width < 0) {
            x += width;
            width = -width;
        }
        if (height < 0) {
            y += height;
            height = -height;
        }
        if (width == 0 || height == 0) {
            return;
        }
        float r = Math.min(radius, Math.min(width, height) * 0.5f);
        if (r == 0) {
            rectOutline(x, y, width, height, weight, color);
            return;
        }

        int arcSegments = (int) Math.ceil(r * 1.5f);
        arcSegments = Math.max(3, Math.min(24, arcSegments));
        addRoundedRectOutline(x, y, width, height, r, weight, color, arcSegments);
    }

    /**
     * Adds a stroked rounded-rectangle outline with an explicit number of
     * segments per quarter-circle corner.
     *
     * @param cornerSegments segments per corner (at least 1)
     * @throws IllegalArgumentException if {@code cornerSegments} is below 1
     */
    public void roundedRectOutline(float x, float y, float width, float height,
                                   float radius, float weight, int color,
                                   int cornerSegments) {
        checkActive("roundedRectOutline()");
        checkStrokeWeight(weight);
        if (radius < 0) {
            throw new IllegalArgumentException(
                    "roundedRectOutline radius must not be negative (received "
                            + radius + ")");
        }
        if (cornerSegments < 1) {
            throw new IllegalArgumentException(
                    "roundedRectOutline cornerSegments must be at least 1 (received "
                            + cornerSegments + ")");
        }
        if (width < 0) {
            x += width;
            width = -width;
        }
        if (height < 0) {
            y += height;
            height = -height;
        }
        if (width == 0 || height == 0) {
            return;
        }
        float r = Math.min(radius, Math.min(width, height) * 0.5f);
        if (r == 0) {
            rectOutline(x, y, width, height, weight, color);
            return;
        }
        addRoundedRectOutline(x, y, width, height, r, weight, color, cornerSegments);
    }

    private void addEllipseOutline(float x, float y, float width, float height,
                                   float weight, int color, int segments) {
        float cx = x + width * 0.5f;
        float cy = y + height * 0.5f;
        float rx = width * 0.5f;
        float ry = height * 0.5f;
        float[] xs = new float[segments];
        float[] ys = new float[segments];
        for (int i = 0; i < segments; i++) {
            float angle = (float) (Math.PI * 2.0 * i / segments);
            xs[i] = cx + (float) Math.cos(angle) * rx;
            ys[i] = cy + (float) Math.sin(angle) * ry;
        }
        addStrokeBand(xs, ys, segments, true, weight * 0.5f, color);
    }

    private void addRoundedRectOutline(float x, float y, float width, float height,
                                       float radius, float weight, int color,
                                       int cornerSegments) {
        float right = x + width;
        float bottom = y + height;
        float quarter = (float) (Math.PI * 0.5);
        int maxPoints = 4 + 4 * cornerSegments;
        float[] xs = new float[maxPoints];
        float[] ys = new float[maxPoints];
        int n = 0;

        // Clockwise closed path: top edge, TR/BR/BL/TL corner arcs.
        xs[n] = x + radius;
        ys[n] = y;
        n++;
        xs[n] = right - radius;
        ys[n] = y;
        n++;
        float[] centersX = {right - radius, right - radius, x + radius, x + radius};
        float[] centersY = {y + radius, bottom - radius, bottom - radius, y + radius};
        float[] starts = {-quarter, 0, quarter, quarter * 2};
        for (int corner = 0; corner < 4; corner++) {
            for (int i = 1; i <= cornerSegments; i++) {
                float angle = starts[corner]
                        + quarter * i / cornerSegments;
                xs[n] = centersX[corner] + (float) Math.cos(angle) * radius;
                ys[n] = centersY[corner] + (float) Math.sin(angle) * radius;
                n++;
            }
        }
        // The last TL arc point coincides with the first top-edge point.
        if (n > 1 && Math.abs(xs[n - 1] - xs[0]) < 1e-4f
                && Math.abs(ys[n - 1] - ys[0]) < 1e-4f) {
            n--;
        }
        addStrokeBand(xs, ys, n, true, weight * 0.5f, color);
    }

    /**
     * Emits a connected stroke band along a point list with miter joins. The
     * band is a strip of quads whose outer and inner edges are offset by half
     * the stroke width; consecutive quads share an edge instead of overlapping,
     * so translucent strokes keep a uniform colour.
     */
    private void addStrokeBand(float[] xs, float[] ys, int count, boolean closed,
                               float half, int color) {
        if (count < 2) {
            return;
        }
        float[] ox = new float[count];
        float[] oy = new float[count];
        for (int i = 0; i < count; i++) {
            int prev = i == 0 ? (closed ? count - 1 : -1) : i - 1;
            int next = i == count - 1 ? (closed ? 0 : -1) : i + 1;
            float n1x = 0, n1y = 0, n2x = 0, n2y = 0;
            boolean hasFirst = false, hasSecond = false;
            if (prev >= 0) {
                float dx = xs[i] - xs[prev];
                float dy = ys[i] - ys[prev];
                float len = (float) Math.sqrt(dx * dx + dy * dy);
                if (len > 1e-6f) {
                    n1x = -dy / len;
                    n1y = dx / len;
                    hasFirst = true;
                }
            }
            if (next >= 0) {
                float dx = xs[next] - xs[i];
                float dy = ys[next] - ys[i];
                float len = (float) Math.sqrt(dx * dx + dy * dy);
                if (len > 1e-6f) {
                    n2x = -dy / len;
                    n2y = dx / len;
                    hasSecond = true;
                }
            }
            float nx;
            float ny;
            float scale = half;
            if (hasFirst && hasSecond) {
                float bx = n1x + n2x;
                float by = n1y + n2y;
                float blen = (float) Math.sqrt(bx * bx + by * by);
                if (blen < 1e-5f) {
                    nx = n1x;
                    ny = n1y;
                } else {
                    bx /= blen;
                    by /= blen;
                    float denom = bx * n1x + by * n1y;
                    if (Math.abs(denom) < 0.25f) {
                        denom = denom < 0 ? -0.25f : 0.25f;
                    }
                    scale = half / denom;
                    nx = bx;
                    ny = by;
                }
            } else if (hasFirst) {
                nx = n1x;
                ny = n1y;
            } else if (hasSecond) {
                nx = n2x;
                ny = n2y;
            } else {
                nx = 0;
                ny = -1;
            }
            ox[i] = nx * scale;
            oy[i] = ny * scale;
        }

        int last = count - 1;
        if (!closed) {
            last = count - 2;
        }
        for (int i = 0; i <= last; i++) {
            int j = (i == count - 1) ? 0 : i + 1;
            addQuad(xs[i] + ox[i], ys[i] + oy[i],
                    xs[j] + ox[j], ys[j] + oy[j],
                    xs[j] - ox[j], ys[j] - oy[j],
                    xs[i] - ox[i], ys[i] - oy[i], color);
        }
    }

    /**
     * Writes one stroked segment as a quad. {@code half} is half the stroke
     * width; {@code extend} lengthens the quad past both endpoints (used for
     * closed outlines so consecutive segments overlap at their joints).
     */
    private void addStrokeQuad(float x1, float y1, float x2, float y2,
                               float half, float extend, int color) {
        float dx = x2 - x1;
        float dy = y2 - y1;
        float length = (float) Math.sqrt(dx * dx + dy * dy);
        if (!(length > 1e-5f)) {
            // Degenerate segment: Processing draws a dot; keep a filled square
            // so round outlines do not lose a joint at tiny radii.
            float size = (half + extend) * 2.0f;
            addQuad(x1 - size * 0.5f, y1 - size * 0.5f,
                    x1 + size * 0.5f, y1 - size * 0.5f,
                    x1 + size * 0.5f, y1 + size * 0.5f,
                    x1 - size * 0.5f, y1 + size * 0.5f, color);
            return;
        }
        float ux = dx / length;
        float uy = dy / length;
        float px = -uy * half;
        float py = ux * half;
        float sx = x1 - ux * extend;
        float sy = y1 - uy * extend;
        float ex = x2 + ux * extend;
        float ey = y2 + uy * extend;
        addQuad(sx + px, sy + py,
                ex + px, ey + py,
                ex - px, ey - py,
                sx - px, sy - py, color);
    }

    /** Adds an arbitrary quad (four corners, in order) as two triangles. */
    private void addQuad(float x0, float y0, float x1, float y1,
                         float x2, float y2, float x3, float y3, int color) {
        checkActive("line()");
        if (pendingVertices + 4 > maxVertices || pendingIndices + 6 > maxIndices) {
            if (asciiMode) {
                submitAsciiBatch();
            } else {
                submitBatch();
            }
        }

        int vertex = pendingVertices;
        int indexStart = dynamicIndices ? pendingIndices : -1;
        float r = Vertex.red(color);
        float g = Vertex.green(color);
        float b = Vertex.blue(color);
        float a = Vertex.alpha(color);
        putVertex(vertex, x0, y0, r, g, b, a);
        putVertex(vertex + 1, x1, y1, r, g, b, a);
        putVertex(vertex + 2, x2, y2, r, g, b, a);
        putVertex(vertex + 3, x3, y3, r, g, b, a);
        if (dynamicIndices) {
            appendQuadIndices(vertex);
        }
        pendingVertices += 4;
        pendingIndices += 6;
        pendingLines++;
        recordPrimitive(vertex, 4, indexStart, 6, null);
    }

    private static void checkStrokeWeight(float weight) {
        if (!(weight > 0) || Float.isNaN(weight) || Float.isInfinite(weight)) {
            throw new IllegalArgumentException(
                    "stroke weight must be a positive finite number (received "
                            + weight + ")");
        }
    }

    /**
     * Rewrites one rectangle of the most recently submitted batch and marks it
     * for upload. The change is sent to the GPU by the next
     * {@link #drawRetained()} call, which uploads only the affected contiguous
     * vertex range instead of the whole buffer.
     *
     * <p>This partial-update path is available when the retained batch contains
     * only rectangles; ellipse indices depend on their own vertex layout and
     * are not rewritten in place.</p>
     *
     * @param quadIndex index of the rectangle in the most recently submitted batch
     * @param x         new left edge
     * @param y         new top edge
     * @param width     new width
     * @param height    new height
     * @param color     new Processing ARGB colour
     * @throws IllegalStateException    if a batch is active, nothing has been
     *                                  submitted, or the retained batch contains
     *                                  ellipses
     * @throws IllegalArgumentException if {@code quadIndex} is out of range
     */
    public void updateRect(int quadIndex, float x, float y, float width, float height, int color) {
        checkNotDisposed();
        if (active) {
            throw new IllegalStateException(
                    "updateRect() cannot be used while a batch is active; "
                            + "update retained geometry between frames");
        }
        if (retainedEllipses > 0 || retainedLines > 0 || retainedImages > 0) {
            throw new IllegalStateException(
                    "updateRect() requires a retained batch containing only rectangles");
        }
        if (quadIndex < 0 || quadIndex >= retainedQuadCount) {
            throw new IllegalArgumentException("quadIndex " + quadIndex
                    + " is outside the retained range 0.." + (retainedQuadCount - 1));
        }
        writeQuad(quadIndex * 4, x, y, width, height, color);
        if (quadIndex < dirtyFirstQuad) {
            dirtyFirstQuad = quadIndex;
        }
        if (quadIndex > dirtyLastQuad) {
            dirtyLastQuad = quadIndex;
        }
    }

    /**
     * Draws the most recently submitted batch again, without rebuilding or
     * re-uploading the whole CPU buffer. If {@link #updateRect} changed quads,
     * only the smallest contiguous vertex range covering those changes is
     * uploaded before the draw.
     *
     * <p>This is what makes a static batch cost zero upload bandwidth per
     * frame, and a partially dynamic batch cost only the changed slice. Batches
     * containing ellipses keep their indices from the original submit.</p>
     *
     * @throws IllegalStateException if a batch is active or nothing has been
     *                               submitted yet
     */
    public void drawRetained() {
        checkNotDisposed();
        if (active) {
            throw new IllegalStateException(
                    "drawRetained() cannot be used while a batch is active");
        }
        if (retainedVertexCount == 0) {
            throw new IllegalStateException(
                    "drawRetained() called before any geometry was submitted");
        }

        PGraphicsOpenGL g = requireOpenGL();
        PGL pgl = g.beginPGL();
        try {
            boolean recreated = ensureGpuResources(pgl, g);

            if (recreated) {
                // Context changed: the VBO/EBO were recreated empty, so all
                // retained geometry has to be uploaded again.
                vertexBuffer.upload(pgl, retainedVertexCount);
                stats.recordUpload(retainedVertexCount * Vertex.STRIDE_BYTES);
                if (retainedDynamic) {
                    indexBuffer.uploadDynamic(pgl, retainedIndexCount);
                } else {
                    indexBuffer.ensureQuadPattern(pgl);
                }
                dirtyFirstQuad = Integer.MAX_VALUE;
                dirtyLastQuad = -1;
            } else if (dirtyLastQuad >= dirtyFirstQuad) {
                int firstVertex = dirtyFirstQuad * 4;
                int changedVertices = (dirtyLastQuad - dirtyFirstQuad + 1) * 4;
                vertexBuffer.uploadRange(pgl, firstVertex, changedVertices);
                stats.recordUpload(changedVertices * Vertex.STRIDE_BYTES);
                dirtyFirstQuad = Integer.MAX_VALUE;
                dirtyLastQuad = -1;
            }

            drawGeometry(pgl, g, retainedIndexCount);
        } finally {
            restoreState(pgl);
            g.endPGL();
            g.setLoaded(false);
        }
    }

    /** @return quads (rectangles and stroked segments) resident for retained drawing. */
    public int getRetainedQuadCount() {
        return retainedQuadCount;
    }

    /**
     * Submits any remaining geometry and ends the batch session.
     *
     * @throws IllegalStateException if no batch is active
     */
    public void end() {
        checkNotDisposed();
        if (!active) {
            throw new IllegalStateException(
                    "end() called without an active batch; call begin() first");
        }
        boolean closedAscii = false;
        try {
            if (asciiMode) {
                if (pendingVertices > 0) {
                    submitAsciiBatch();
                }
                asciiMode = false;
                resetAsciiBounds();
                closedAscii = true;
            } else if (pendingVertices > 0) {
                submitBatch();
            }
        } finally {
            active = false;
            asciiClosedByEnd = closedAscii;
            resetMatrix();
            currentZLevel = 0;
        }
    }

    /**
     * Submits geometry accumulated so far without ending the batch session.
     * Accumulation can continue afterwards.
     *
     * @throws IllegalStateException if no batch is active
     */
    public void flush() {
        checkNotDisposed();
        if (!active) {
            throw new IllegalStateException(
                    "flush() called without an active batch; call begin() first");
        }
        if (pendingVertices > 0) {
            if (asciiMode) {
                submitAsciiBatch();
            } else {
                submitBatch();
            }
        }
    }

    /**
     * Draws text at the current point in submission order.
     *
     * <p>Batched geometry is deferred until {@link #flush()} or {@link #end()},
     * so calling {@code parent.text()} directly between {@code begin()} and
     * {@code end()} would draw the text first and the batch would cover it.
     * This method flushes any pending geometry before delegating to
     * {@code PApplet.text()}, so text submitted after rectangles/ellipses
     * appears in front of them without requiring an ASCII section.</p>
     *
     * <p>The caller is responsible for the Processing text style
     * ({@code fill()}, {@code textFont()}, {@code textAlign()}). Geometry
     * submitted after the text will still cover it, preserving draw order.</p>
     */
    public void text(String value, float x, float y) {
        drawOverlay();
        parent.text(value, x, y);
    }

    /** Text overload that flushes pending batch geometry first. */
    public void text(char value, float x, float y) {
        drawOverlay();
        parent.text(value, x, y);
    }

    /** Text overload that flushes pending batch geometry first. */
    public void text(int value, float x, float y) {
        drawOverlay();
        parent.text(value, x, y);
    }

    /** Text overload that flushes pending batch geometry first. */
    public void text(float value, float x, float y) {
        drawOverlay();
        parent.text(value, x, y);
    }

    /** Wrapped text overload that flushes pending batch geometry first. */
    public void text(String value, float x, float y, float width, float height) {
        drawOverlay();
        parent.text(value, x, y, width, height);
    }

    private void drawOverlay() {
        checkNotDisposed();
        if (active && pendingVertices > 0) {
            flush();
        }
    }

    /**
     * Discards geometry accumulated since the last flush. The batch session
     * stays active. Geometry that was already submitted cannot be undone.
     *
     * @throws IllegalStateException if no batch is active
     */
    public void clear() {
        checkNotDisposed();
        if (!active) {
            throw new IllegalStateException(
                    "clear() called without an active batch; call begin() first");
        }
        resetPending();
        resetMatrix();
        if (asciiMode) {
            resetAsciiBounds();
        }
    }

    /**
     * Starts an ASCII-rendered section. Geometry submitted after this call
     * (rectangles, ellipses, transformed geometry) is rendered offscreen and
     * reconstructed as monospace glyphs; {@link #asciiEnd()} composites it
     * back over the section's screen-space bounds.
     *
     * <p>Sections live inside a batch: call {@code begin()} first. Calling
     * {@code asciiBegin()} flushes any normal pending geometry so that draw
     * order is preserved. Multiple ASCII sections can be used in one batch.</p>
     *
     * @throws IllegalStateException if no batch is active, or a section is
     *                               already open
     */
    public void asciiBegin() {
        asciiBegin(asciiCellSize);
    }

    /**
     * Begins an ASCII section with a per-section cell size override (in
     * pixels, 2..64). Useful for small sprites like fish (e.g.
     * {@code asciiBegin(5)} or {@code asciiBegin(6)}) without changing the
     * default cell size for subsequent sections.
     *
     * @param cellSize screen-space cell size in pixels (2..64)
     */
    public void asciiBegin(int cellSize) {
        checkNotDisposed();
        if (cellSize < 2 || cellSize > 64) {
            throw new IllegalArgumentException(
                    "asciiCellSize must be in 2..64 (received " + cellSize + ")");
        }
        if (asciiMode) {
            throw new IllegalStateException(
                    "asciiBegin() called while an ASCII section is already active");
        }
        if (active && pendingVertices > 0) {
            submitBatch();
        }
        asciiSectionCellSize = cellSize;
        asciiClosedByEnd = false;
        asciiMode = true;
        resetAsciiBounds();
    }

    /**
     * Sets the opacity of the per-cell ASCII backing (0 = pure glyph cutout,
     * 1 = solid cell backgrounds). Glyph ink itself is always opaque.
     *
     * @param alpha value in the range 0..1
     */
    public void asciiBackdrop(float alpha) {
        if (alpha < 0 || alpha > 1) {
            throw new IllegalArgumentException(
                    "asciiBackdrop alpha must be in 0..1 (received " + alpha + ")");
        }
        asciiBackdropAlpha = alpha;
    }

    /**
     * Sets the screen-space ASCII cell size in pixels (default 10).
     * Smaller values (e.g. 6) preserve finer detail for small sprites like fish.
     */
    public void asciiCellSize(int cellSize) {
        if (cellSize < 2 || cellSize > 64) {
            throw new IllegalArgumentException(
                    "asciiCellSize must be in 2..64 (received " + cellSize + ")");
        }
        asciiCellSize = cellSize;
    }

    /**
     * Ends the current ASCII section, applies the ASCII shader to the geometry
     * submitted since {@link #asciiBegin()}, and composites it over that
     * geometry's bounding box.
     *
     * @throws IllegalStateException if no batch is active or no ASCII section
     *                               is open
     */
    public void asciiEnd() {
        checkNotDisposed();
        if (!active) {
            if (asciiMode) {
                // Section opened before begin(), or never drew anything.
                asciiMode = false;
                asciiClosedByEnd = false;
                resetAsciiBounds();
                return;
            }
            if (asciiClosedByEnd) {
                asciiClosedByEnd = false;
                return;
            }
            throw new IllegalStateException(
                    "asciiEnd() called without an active batch or ASCII section");
        }
        if (!asciiMode) {
            throw new IllegalStateException(
                    "asciiEnd() called without a matching asciiBegin()");
        }
        try {
            if (pendingVertices > 0) {
                submitAsciiBatch();
            }
        } finally {
            asciiMode = false;
            asciiClosedByEnd = false;
            resetAsciiBounds();
        }
    }

    /**
     * Pushes a copy of the current 2D transform onto the renderer's matrix
     * stack.
     *
     * <p>Transforms affect vertices as they are added to the current batch, so
     * they are baked into the shared VBO and never add a draw call. Must be
     * called between {@code begin()} and {@code end()}.</p>
     *
     * @throws IllegalStateException if no batch is active or the stack is full
     */
    public void pushMatrix() {
        checkActive("pushMatrix()");
        if (matrixDepth >= MAX_MATRIX_STACK) {
            throw new IllegalStateException(
                    "matrix stack overflow (max depth " + MAX_MATRIX_STACK + ")");
        }
        int base = matrixDepth * 6;
        matrixStack[base] = m00;
        matrixStack[base + 1] = m01;
        matrixStack[base + 2] = m02;
        matrixStack[base + 3] = m10;
        matrixStack[base + 4] = m11;
        matrixStack[base + 5] = m12;
        matrixDepth++;
    }

    /**
     * Restores the transform saved by the matching {@link #pushMatrix()}.
     *
     * @throws IllegalStateException if no batch is active or the stack is empty
     */
    public void popMatrix() {
        checkActive("popMatrix()");
        if (matrixDepth == 0) {
            throw new IllegalStateException(
                    "popMatrix() called without a matching pushMatrix()");
        }
        matrixDepth--;
        int base = matrixDepth * 6;
        m00 = matrixStack[base];
        m01 = matrixStack[base + 1];
        m02 = matrixStack[base + 2];
        m10 = matrixStack[base + 3];
        m11 = matrixStack[base + 4];
        m12 = matrixStack[base + 5];
        updateIdentityFlag();
    }

    /**
     * Translates subsequent geometry by {@code (tx, ty)} in the current local
     * coordinate system.
     *
     * <p>Translation is not one of the three originally requested methods, but
     * a flip around an object's own centre needs it: {@code translate(x, y)}
     * followed by {@code scale(-1, 1)} mirrors the object in place rather than
     * mirroring it around the world origin.</p>
     *
     * @throws IllegalStateException if no batch is active
     */
    public void translate(float tx, float ty) {
        checkActive("translate()");
        m02 += m00 * tx + m01 * ty;
        m12 += m10 * tx + m11 * ty;
        if (tx != 0 || ty != 0) {
            matrixIdentity = false;
        }
    }

    /**
     * Scales subsequent geometry uniformly. {@code scale(-1, 1)} mirrors it
     * horizontally; {@code scale(1, -1)} mirrors it vertically.
     *
     * @throws IllegalStateException if no batch is active
     */
    public void scale(float value) {
        scale(value, value);
    }

    /**
     * Scales subsequent geometry by {@code (sx, sy)}. Negative values mirror
     * that axis. Scaling is about the current local origin; combine with
     * {@link #translate(float, float)} to flip an object around its own anchor.
     *
     * @throws IllegalStateException if no batch is active
     */
    public void scale(float sx, float sy) {
        checkActive("scale()");
        m00 *= sx;
        m01 *= sy;
        m10 *= sx;
        m11 *= sy;
        if (sx != 1 || sy != 1) {
            matrixIdentity = false;
        }
    }

    /** @return rectangles accumulated or submitted since the last begin(). */
    public int getRectCount() {
        return (int) stats.getRectCount();
    }

    /** @return ellipses accumulated or submitted since the last begin(). */
    public int getEllipseCount() {
        return (int) stats.getEllipseCount();
    }

    /** @return stroked line quads (lines and outline segments) since the last begin(). */
    public int getLineCount() {
        return (int) stats.getLineCount();
    }

    /** @return images submitted since the last begin(). */
    public int getImageCount() {
        return (int) stats.getImageCount();
    }

    /** @return rectangles plus ellipses since the last begin(). */
    public int getShapeCount() {
        return (int) stats.getShapeCount();
    }

    /** @return vertices submitted since the last begin(). */
    public int getVertexCount() {
        return (int) stats.getVertexCount();
    }

    /** @return indices submitted since the last begin(). */
    public int getIndexCount() {
        return (int) stats.getIndexCount();
    }

    /** @return actual indexed draw calls submitted since the last begin(). */
    public int getDrawCallCount() {
        return (int) stats.getDrawCallCount();
    }

    /** @return number of flushes (batches) submitted since the last begin(). */
    public int getBatchCount() {
        return (int) stats.getBatchCount();
    }

    /** @return rectangle-equivalent capacity given to the constructor. */
    public int getMaxQuads() {
        return maxQuads;
    }

    /** @return the live statistics object for this renderer. */
    public RenderStats getStats() {
        return stats;
    }

    /** @return true while between {@link #begin()} and {@link #end()}. */
    public boolean isActive() {
        return active;
    }

    /** @return true once {@link #dispose()} has run. */
    public boolean isDisposed() {
        return disposed;
    }

    /**
     * Releases the GPU buffers and shader program.
     *
     * <p>Safe to call more than once. If the OpenGL context is already gone
     * (for example during sketch shutdown) the GPU objects are simply
     * forgotten; identifiers from a destroyed context are never reused.</p>
     */
    public void dispose() {
        if (disposed) {
            return;
        }
        disposed = true;
        active = false;
        currentZLevel = 0;
        resetPending();
        drawGroupCount = 0;
        resetMatrix();
        retainedQuadCount = 0;
        retainedVertexCount = 0;
        retainedIndexCount = 0;
        retainedEllipses = 0;
        retainedLines = 0;
        retainedImages = 0;
        retainedDynamic = false;

        if (gpuReady) {
            try {
                PGraphicsOpenGL g = currentGraphicsOrNull();
                if (g != null && g.initialized) {
                    PGL pgl = g.beginPGL();
                    try {
                        vertexBuffer.dispose(pgl);
                        indexBuffer.dispose(pgl);
                        shader.dispose(pgl);
                        asciiPass.dispose(pgl);
                        pointPass.dispose(pgl);
                        if (whiteTexture != 0) {
                            IntBuffer ids = IntBuffer.allocate(1);
                            ids.put(0, whiteTexture);
                            pgl.deleteTextures(1, ids);
                            whiteTexture = 0;
                        }
                        restoreState(pgl);
                    } finally {
                        g.endPGL();
                    }
                }
            } catch (RuntimeException ex) {
                // The context can disappear before the registered "dispose"
                // callback runs. Nothing can be deleted in that case, so the
                // ids are dropped below to avoid ever touching them again.
                System.err.println("BatchRenderer: GPU resources were not released "
                        + "because the OpenGL context is no longer available: "
                        + ex.getMessage());
            }
        }

        vertexBuffer.invalidate();
        indexBuffer.invalidate();
        shader.invalidate();
        asciiPass.invalidate();
        pointPass.invalidate();
        whiteTexture = 0;
        gpuReady = false;
        gpuContext = null;
        gpuGlContext = Integer.MIN_VALUE;
        gpuWidth = -1;
        gpuHeight = -1;
        stats.reset();
    }

    // ------------------------------------------------------------------
    // Internals
    // ------------------------------------------------------------------

    private void checkActive(String method) {
        if (disposed) {
            throw new IllegalStateException("BatchRenderer has been disposed");
        }
        if (!active) {
            throw new IllegalStateException(
                    method + " called before begin(); call begin() first");
        }
    }

    private void resetMatrix() {
        matrixDepth = 0;
        m00 = 1;
        m01 = 0;
        m02 = 0;
        m10 = 0;
        m11 = 1;
        m12 = 0;
        matrixIdentity = true;
    }

    private void updateIdentityFlag() {
        matrixIdentity = m00 == 1 && m01 == 0 && m02 == 0
                && m10 == 0 && m11 == 1 && m12 == 0;
    }

    private void resetAsciiBounds() {
        asciiHasGeometry = false;
        asciiMinX = Float.POSITIVE_INFINITY;
        asciiMinY = Float.POSITIVE_INFINITY;
        asciiMaxX = Float.NEGATIVE_INFINITY;
        asciiMaxY = Float.NEGATIVE_INFINITY;
    }

    private void resetPending() {
        pendingVertices = 0;
        pendingIndices = 0;
        pendingRects = 0;
        pendingEllipses = 0;
        pendingLines = 0;
        pendingImages = 0;
        primitiveCount = 0;
        dynamicIndices = false;
        vertexBuffer.reset();
        indexBuffer.reset();
    }

    private int autoSegments(float width, float height) {
        float size = Math.max(Math.abs(width), Math.abs(height));
        int segments = (int) Math.ceil(size * 0.35f);
        return Math.max(MIN_ELLIPSE_SEGMENTS,
                Math.min(MAX_ELLIPSE_SEGMENTS, segments));
    }

    private void appendQuadIndices(int baseVertex) {
        IntBuffer indices = indexBuffer.dynamicCpu();
        indices.put(baseVertex);
        indices.put(baseVertex + 1);
        indices.put(baseVertex + 2);
        indices.put(baseVertex + 2);
        indices.put(baseVertex + 3);
        indices.put(baseVertex);
    }

    /**
     * @return an order array when primitives are not already in ascending
     *         z-level order, or null when the natural submission order is
     *         already correct
     */
    private int[] preparePrimitiveOrder() {
        boolean sorted = true;
        for (int i = 1; i < primitiveCount; i++) {
            if (primitiveZ[i] < primitiveZ[i - 1]) {
                sorted = false;
                break;
            }
        }
        if (sorted) {
            return null;
        }
        if (primitiveSortKeys == null || primitiveSortKeys.length < primitiveCount) {
            primitiveSortKeys = new long[maxQuads];
        }
        if (primitiveOrder == null || primitiveOrder.length < primitiveCount) {
            primitiveOrder = new int[maxQuads];
        }
        // Key = z in the high word, insertion sequence in the low word.
        // Signed long ordering therefore matches signed z ordering, and the
        // unique low word makes the result a stable sort by z.
        for (int i = 0; i < primitiveCount; i++) {
            long key = ((long) primitiveZ[i] << 32) | (i & 0xffffffffL);
            primitiveSortKeys[i] = key;
        }
        java.util.Arrays.sort(primitiveSortKeys, 0, primitiveCount);
        for (int i = 0; i < primitiveCount; i++) {
            primitiveOrder[i] = (int) primitiveSortKeys[i];
        }
        return primitiveOrder;
    }

    /**
     * Reorders vertices (and dynamic indices) into the given primitive order.
     * Uses an in-place permutation so a large batch does not need a full
     * duplicate vertex buffer.
     */
    private void applyPrimitiveOrder(int[] order) {
        if (sortedVertexMap == null || sortedVertexMap.length < pendingVertices) {
            sortedVertexMap = new int[maxVertices];
            sortedVertexVisited = new boolean[maxVertices];
        } else {
            java.util.Arrays.fill(sortedVertexVisited, 0, pendingVertices, false);
        }

        int cursor = 0;
        for (int i = 0; i < primitiveCount; i++) {
            int primitive = order[i];
            int start = primitiveVertexStart[primitive];
            int count = primitiveVertexCount[primitive];
            for (int k = 0; k < count; k++) {
                sortedVertexMap[start + k] = cursor + k;
            }
            cursor += count;
        }

        FloatBuffer vertices = vertexBuffer.cpu();
        float[] currentValue = new float[Vertex.FLOATS_PER_VERTEX];
        float[] nextValue = new float[Vertex.FLOATS_PER_VERTEX];
        for (int i = 0; i < pendingVertices; i++) {
            if (sortedVertexVisited[i] || sortedVertexMap[i] == i) {
                continue;
            }
            int j = i;
            int base = j * Vertex.FLOATS_PER_VERTEX;
            for (int f = 0; f < Vertex.FLOATS_PER_VERTEX; f++) {
                currentValue[f] = vertices.get(base + f);
            }
            sortedVertexVisited[j] = true;
            while (sortedVertexMap[j] != i) {
                int next = sortedVertexMap[j];
                int nextBase = next * Vertex.FLOATS_PER_VERTEX;
                for (int f = 0; f < Vertex.FLOATS_PER_VERTEX; f++) {
                    nextValue[f] = vertices.get(nextBase + f);
                }
                int target = next * Vertex.FLOATS_PER_VERTEX;
                for (int f = 0; f < Vertex.FLOATS_PER_VERTEX; f++) {
                    vertices.put(target + f, currentValue[f]);
                }
                float[] swap = currentValue;
                currentValue = nextValue;
                nextValue = swap;
                j = next;
                sortedVertexVisited[j] = true;
            }
            int target = i * Vertex.FLOATS_PER_VERTEX;
            for (int f = 0; f < Vertex.FLOATS_PER_VERTEX; f++) {
                vertices.put(target + f, currentValue[f]);
            }
        }

        if (!dynamicIndices) {
            return;
        }
        if (sortedIndices == null || sortedIndices.length < pendingIndices) {
            sortedIndices = new int[maxIndices];
        }
        IntBuffer oldIndices = indexBuffer.dynamicCpu();
        int indexCursor = 0;
        for (int i = 0; i < primitiveCount; i++) {
            int primitive = order[i];
            int start = primitiveIndexStart[primitive];
            if (start < 0) {
                start = (primitiveVertexStart[primitive] / 4) * 6;
            }
            int count = primitiveIndexCount[primitive];
            for (int k = 0; k < count; k++) {
                sortedIndices[indexCursor++] =
                        sortedVertexMap[oldIndices.get(start + k)];
            }
        }
        for (int i = 0; i < pendingIndices; i++) {
            oldIndices.put(i, sortedIndices[i]);
        }
    }

    /**
     * Builds contiguous draw groups that share a texture. With no images, this
     * is one group and the batch still costs one draw call. Image primitives
     * split the batch only where the bound texture changes or where a later
     * z-level reorders geometry between two images.
     */
    private void buildDrawGroups(int[] order) {
        drawGroupCount = 0;
        int vertexCursor = 0;
        int indexCursor = 0;
        for (int i = 0; i < primitiveCount; i++) {
            int primitive = order == null ? i : order[i];
            PImage image = primitiveImage[primitive];
            int firstIndex;
            if (dynamicIndices) {
                firstIndex = indexCursor;
                indexCursor += primitiveIndexCount[primitive];
            } else {
                firstIndex = (vertexCursor / 4) * 6;
            }
            if (drawGroupCount == 0
                    || drawGroupImage[drawGroupCount - 1] != image) {
                if (drawGroupCount >= drawGroupImage.length) {
                    int next = Math.min(maxQuads, drawGroupImage.length * 2);
                    drawGroupImage = java.util.Arrays.copyOf(drawGroupImage, next);
                    drawGroupFirstIndex = java.util.Arrays.copyOf(drawGroupFirstIndex, next);
                    drawGroupIndexCount = java.util.Arrays.copyOf(drawGroupIndexCount, next);
                }
                drawGroupImage[drawGroupCount] = image;
                drawGroupFirstIndex[drawGroupCount] = firstIndex;
                drawGroupIndexCount[drawGroupCount] =
                        primitiveIndexCount[primitive];
                drawGroupCount++;
            } else {
                drawGroupIndexCount[drawGroupCount - 1] +=
                        primitiveIndexCount[primitive];
            }
            vertexCursor += primitiveVertexCount[primitive];
        }
    }

    private void ensureWhiteTexture(PGL pgl) {
        if (whiteTexture != 0) {
            return;
        }
        IntBuffer ids = IntBuffer.allocate(1);
        pgl.genTextures(1, ids);
        whiteTexture = ids.get(0);
        if (whiteTexture == 0) {
            throw new IllegalStateException(
                    "OpenGL failed to create the white texture");
        }
        ByteBuffer pixel = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder());
        pixel.put((byte) 255).put((byte) 255).put((byte) 255).put((byte) 255);
        pixel.flip();
        pgl.activeTexture(PGL.TEXTURE0);
        pgl.bindTexture(PGL.TEXTURE_2D, whiteTexture);
        pgl.texImage2D(PGL.TEXTURE_2D, 0, PGL.RGBA8, 1, 1, 0,
                PGL.RGBA, PGL.UNSIGNED_BYTE, pixel);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_MIN_FILTER, PGL.NEAREST);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_MAG_FILTER, PGL.NEAREST);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_WRAP_S, PGL.CLAMP_TO_EDGE);
        pgl.texParameteri(PGL.TEXTURE_2D, PGL.TEXTURE_WRAP_T, PGL.CLAMP_TO_EDGE);
    }

    /**
     * Uploads the accumulated geometry into the offscreen ASCII target, draws
     * it, then runs the ASCII post-process over the section's bounds.
     */
    private void submitAsciiBatch() {
        if (pendingVertices == 0) {
            return;
        }
        PGraphicsOpenGL g = requireOpenGL();
        int vertices = pendingVertices;
        int indices = pendingIndices;

        // Screen-space bounds of the section, padded by one ASCII cell.
        float sx0 = Math.min(Math.min(g.screenX(asciiMinX, asciiMinY), g.screenX(asciiMaxX, asciiMinY)),
                Math.min(g.screenX(asciiMinX, asciiMaxY), g.screenX(asciiMaxX, asciiMaxY)));
        float sx1 = Math.max(Math.max(g.screenX(asciiMinX, asciiMinY), g.screenX(asciiMaxX, asciiMinY)),
                Math.max(g.screenX(asciiMinX, asciiMaxY), g.screenX(asciiMaxX, asciiMaxY)));
        float sy0 = Math.min(Math.min(g.screenY(asciiMinX, asciiMinY), g.screenY(asciiMaxX, asciiMinY)),
                Math.min(g.screenY(asciiMinX, asciiMaxY), g.screenY(asciiMaxX, asciiMaxY)));
        float sy1 = Math.max(Math.max(g.screenY(asciiMinX, asciiMinY), g.screenY(asciiMaxX, asciiMinY)),
                Math.max(g.screenY(asciiMinX, asciiMaxY), g.screenY(asciiMaxX, asciiMaxY)));
        int pad = asciiSectionCellSize;
        float bx0 = Math.max(0, (int) Math.floor(sx0) - pad);
        float by0 = Math.max(0, (int) Math.floor(sy0) - pad);
        float bx1 = Math.min(g.width, (int) Math.ceil(sx1) + pad);
        float by1 = Math.min(g.height, (int) Math.ceil(sy1) + pad);
        if (bx1 <= bx0 || by1 <= by0) {
            submitBatch();
            return;
        }

        PGL pgl = g.beginPGL();
        boolean composited = false;
        boolean submitted = false;
        try {
            ensureGpuResources(pgl, g);
            drainGlErrors(pgl);

            int[] order = preparePrimitiveOrder();
            if (order != null) {
                applyPrimitiveOrder(order);
            }
            buildDrawGroups(order);

            asciiPass.begin(pgl, g, bx0, by0, bx1, by1, asciiSectionCellSize);
            vertexBuffer.upload(pgl, vertices);
            stats.recordUpload(vertices * Vertex.STRIDE_BYTES);
            if (dynamicIndices) {
                indexBuffer.uploadDynamic(pgl, indices);
            } else {
                indexBuffer.ensureQuadPattern(pgl);
            }
            drawGeometry(pgl, g, indices);
            asciiPass.composite(pgl, g,
                    parent.millis() * 0.001f, asciiBackdropAlpha);
            composited = true;
            submitted = true;

            retainedQuadCount = 0;
            retainedVertexCount = 0;
            retainedIndexCount = 0;
            retainedEllipses = 0;
            retainedLines = 0;
            retainedImages = 0;
            retainedDynamic = false;
        } finally {
            if (!composited) {
                asciiPass.abort(pgl);
            }
            restoreState(pgl);
            g.endPGL();
            if (submitted) {
                // The draw happened through PGL, so Processing's pixel cache
                // must be invalidated or a later loadPixels() would return the
                // pre-batch framebuffer contents.
                g.setLoaded(false);
            }

            if (submitted) {
                stats.rectCount += pendingRects;
                stats.ellipseCount += pendingEllipses;
                stats.lineCount += pendingLines;
                stats.imageCount += pendingImages;
                stats.vertexCount += vertices;
                stats.indexCount += indices;
                stats.batchCount++;
            }
            resetPending();
            resetAsciiBounds();
        }
    }

    /**
     * Uploads the accumulated geometry and issues exactly one indexed draw
     * call. The caller must have checked that at least one vertex is pending.
     */
    private void submitBatch() {
        PGraphicsOpenGL g = requireOpenGL();
        int vertices = pendingVertices;
        int indices = pendingIndices;

        // beginPGL() first flushes any geometry Processing has buffered, so
        // our draw lands after everything the sketch drew before this batch.
        PGL pgl = g.beginPGL();
        boolean submitted = false;
        try {
            ensureGpuResources(pgl, g);
            drainGlErrors(pgl);

            int[] order = preparePrimitiveOrder();
            if (order != null) {
                applyPrimitiveOrder(order);
            }
            buildDrawGroups(order);

            vertexBuffer.upload(pgl, vertices);
            stats.recordUpload(vertices * Vertex.STRIDE_BYTES);

            if (dynamicIndices) {
                indexBuffer.uploadDynamic(pgl, indices);
            } else {
                // Rectangle/image-only fast path: reuse the static index pattern.
                indexBuffer.ensureQuadPattern(pgl);
            }

            drawGeometry(pgl, g, indices);

            retainedQuadCount = pendingRects + pendingLines;
            retainedVertexCount = vertices;
            retainedIndexCount = indices;
            retainedEllipses = pendingEllipses;
            retainedLines = pendingLines;
            retainedImages = pendingImages;
            retainedDynamic = dynamicIndices;
            submitted = true;
        } finally {
            restoreState(pgl);
            g.endPGL();
            if (submitted) {
                // See submitAsciiBatch(): direct PGL draws must invalidate the
                // pixels that Processing may have cached from loadPixels().
                g.setLoaded(false);
            }

            if (submitted) {
                stats.rectCount += pendingRects;
                stats.ellipseCount += pendingEllipses;
                stats.lineCount += pendingLines;
                stats.imageCount += pendingImages;
                stats.vertexCount += vertices;
                stats.indexCount += indices;
                stats.batchCount++;
            }
            resetPending();
        }
    }

    /**
     * @return true if the cached GPU objects were discarded and recreated,
     *         meaning any retained GPU data must be uploaded again
     */
    private boolean ensureGpuResources(PGL pgl, PGraphicsOpenGL g) {
        int glContext = readGlContext(pgl);
        boolean contextChanged = gpuContext != pgl
                || gpuGlContext != glContext
                || gpuWidth != g.width
                || gpuHeight != g.height;
        if (contextChanged) {
            // A different context (or a new PGL after a resize/reinit) means
            // old object ids are invalid. They must not be deleted in the new
            // context.
            vertexBuffer.invalidate();
            indexBuffer.invalidate();
            shader.invalidate();
            asciiPass.invalidate();
            pointPass.invalidate();
            whiteTexture = 0;
            gpuContext = pgl;
            gpuGlContext = glContext;
            gpuWidth = g.width;
            gpuHeight = g.height;
            gpuReady = false;
        }
        if (!gpuReady) {
            graphics = g;
            vertexBuffer.ensureAllocated(pgl);
            indexBuffer.ensureAllocated(pgl);
            shader.init(pgl);
            checkGlError(pgl, "initialising GPU resources");
            gpuReady = true;
        }
        return contextChanged;
    }

    /**
     * Binds the retained VBO/EBO and shader, uploads the projection matrix and
     * issues one indexed draw for {@code indexCount} indices. The caller owns
     * the PGL begin/end pair and state restoration.
     */
    private void drawGeometry(PGL pgl, PGraphicsOpenGL g, int indexCount) {
        if (indexCount <= 0) {
            return;
        }
        vertexBuffer.bind(pgl);
        shader.bind(pgl);
        // Guarantee the matrix reflects the current window size and
        // transformation stack, even if flush() had nothing else to do.
        g.updateProjmodelview();
        shader.setProjection(pgl, g.projmodelview);
        shader.setTextureUnit(pgl, 0);

        int groups = Math.max(1, drawGroupCount);
        for (int group = 0; group < groups; group++) {
            PImage image = drawGroupCount == 0 ? null : drawGroupImage[group];
            Texture texture = null;
            if (image != null) {
                texture = g.getTexture(image);
            }
            pgl.activeTexture(PGL.TEXTURE0);
            if (texture != null) {
                float maxU = texture.maxTexcoordU();
                float maxV = texture.maxTexcoordV();
                texture.bind();
                if (texture.invertedX()) {
                    shader.setTextureTransform(pgl, -maxU, maxV, maxU, 0);
                } else {
                    shader.setTextureTransform(pgl, maxU, maxV, 0, 0);
                }
                if (texture.invertedY()) {
                    float scaleU = texture.invertedX() ? -maxU : maxU;
                    float offsetU = texture.invertedX() ? maxU : 0;
                    shader.setTextureTransform(pgl, scaleU, -maxV, offsetU, maxV);
                }
            } else {
                ensureWhiteTexture(pgl);
                pgl.bindTexture(PGL.TEXTURE_2D, whiteTexture);
                shader.setTextureTransform(pgl, 1, 1, 0, 0);
            }

            // Texture uploads may touch GL binding state, so bind the geometry
            // buffers and attributes again for every group.
            vertexBuffer.bind(pgl);
            indexBuffer.bind(pgl);
            shader.bind(pgl);
            pgl.enableVertexAttribArray(ShaderProgram.POSITION_ATTRIBUTE);
            pgl.vertexAttribPointer(ShaderProgram.POSITION_ATTRIBUTE, 2, PGL.FLOAT,
                    false, Vertex.STRIDE_BYTES,
                    Vertex.POSITION_OFFSET_FLOATS * Float.BYTES);
            pgl.enableVertexAttribArray(ShaderProgram.COLOR_ATTRIBUTE);
            pgl.vertexAttribPointer(ShaderProgram.COLOR_ATTRIBUTE, 4, PGL.FLOAT,
                    false, Vertex.STRIDE_BYTES,
                    Vertex.COLOR_OFFSET_FLOATS * Float.BYTES);
            pgl.enableVertexAttribArray(ShaderProgram.UV_ATTRIBUTE);
            pgl.vertexAttribPointer(ShaderProgram.UV_ATTRIBUTE, 2, PGL.FLOAT,
                    false, Vertex.STRIDE_BYTES,
                    Vertex.UV_OFFSET_FLOATS * Float.BYTES);

            int first = drawGroupCount == 0 ? 0 : drawGroupFirstIndex[group];
            int count = drawGroupCount == 0 ? indexCount : drawGroupIndexCount[group];
            pgl.drawElements(PGL.TRIANGLES, count, PGL.UNSIGNED_INT,
                    first * Integer.BYTES);
            stats.drawCallCount++;
            stats.totalDrawCalls++;
        }

        checkGlError(pgl, "drawing batch");
    }

    /**
     * Writes one quad into the CPU vertex buffer at {@code vertexIndex}, so
     * rectangles and ellipse fans can be appended in any order.
     */
    private void writeQuad(int vertexIndex, float x, float y,
                           float width, float height, int color) {
        float r = Vertex.red(color);
        float g = Vertex.green(color);
        float b = Vertex.blue(color);
        float a = Vertex.alpha(color);
        float right = x + width;
        float bottom = y + height;

        putVertex(vertexIndex, x, y, r, g, b, a);
        putVertex(vertexIndex + 1, right, y, r, g, b, a);
        putVertex(vertexIndex + 2, right, bottom, r, g, b, a);
        putVertex(vertexIndex + 3, x, bottom, r, g, b, a);
    }

    private void putVertex(int vertexIndex, float x, float y,
                           float r, float g, float b, float a) {
        putVertex(vertexIndex, x, y, r, g, b, a, 0, 0);
    }

    private void putVertex(int vertexIndex, float x, float y,
                           float r, float g, float b, float a,
                           float u, float v) {
        float px = x;
        float py = y;
        if (!matrixIdentity) {
            px = m00 * x + m01 * y + m02;
            py = m10 * x + m11 * y + m12;
        }
        if (asciiMode) {
            if (px < asciiMinX) asciiMinX = px;
            if (px > asciiMaxX) asciiMaxX = px;
            if (py < asciiMinY) asciiMinY = py;
            if (py > asciiMaxY) asciiMaxY = py;
            asciiHasGeometry = true;
        }
        int base = vertexIndex * Vertex.FLOATS_PER_VERTEX;
        FloatBuffer buffer = vertexBuffer.cpu();
        buffer.put(base, px);
        buffer.put(base + 1, py);
        buffer.put(base + 2, r);
        buffer.put(base + 3, g);
        buffer.put(base + 4, b);
        buffer.put(base + 5, a);
        buffer.put(base + 6, u);
        buffer.put(base + 7, v);
    }

    /**
     * Records the screen-space bounds and metadata of one primitive. Must be
     * called exactly once after its vertices (and indices, when the batch uses
     * dynamic indices) have been written.
     */
    private void recordPrimitive(int vertexStart, int vertexCount,
                                 int indexStart, int indexCount, PImage image) {
        if (primitiveCount >= primitiveZ.length) {
            if (primitiveZ.length >= maxQuads) {
                throw new IllegalStateException(
                        "too many primitives in one batch (capacity "
                                + maxQuads + ")");
            }
            int next = Math.min(maxQuads, primitiveZ.length * 2);
            primitiveZ = java.util.Arrays.copyOf(primitiveZ, next);
            primitiveVertexStart = java.util.Arrays.copyOf(primitiveVertexStart, next);
            primitiveVertexCount = java.util.Arrays.copyOf(primitiveVertexCount, next);
            primitiveIndexStart = java.util.Arrays.copyOf(primitiveIndexStart, next);
            primitiveIndexCount = java.util.Arrays.copyOf(primitiveIndexCount, next);
            primitiveImage = java.util.Arrays.copyOf(primitiveImage, next);
        }
        primitiveZ[primitiveCount] = currentZLevel;
        primitiveVertexStart[primitiveCount] = vertexStart;
        primitiveVertexCount[primitiveCount] = vertexCount;
        primitiveIndexStart[primitiveCount] = indexStart;
        primitiveIndexCount[primitiveCount] = indexCount;
        primitiveImage[primitiveCount] = image;
        primitiveCount++;
    }

    /**
     * Reads Processing's context generation counter. {@code PGL.glContext} is
     * protected and has no public accessor in Processing 4.4, but it is the
     * only reliable cross-version signal that the underlying OpenGL context
     * was recreated. The lookup is cached; failure is not fatal because the
     * PGL identity and surface size checks still work.
     */
    private static final java.lang.reflect.Field GL_CONTEXT_FIELD = findGlContextField();

    private static java.lang.reflect.Field findGlContextField() {
        try {
            java.lang.reflect.Field field = PGL.class.getDeclaredField("glContext");
            field.setAccessible(true);
            return field;
        } catch (ReflectiveOperationException | RuntimeException ex) {
            return null;
        }
    }

    private static int readGlContext(PGL pgl) {
        java.lang.reflect.Field field = GL_CONTEXT_FIELD;
        if (field == null) {
            return Integer.MIN_VALUE;
        }
        try {
            return field.getInt(pgl);
        } catch (IllegalAccessException | RuntimeException ex) {
            return Integer.MIN_VALUE;
        }
    }

    /**
     * Restores the pieces of OpenGL state this renderer touches. Processing
     * re-binds its own shader, buffers and vertex attributes on its next
     * flush, so handing the context back with zero bindings is safe.
     */
    private static void restoreState(PGL pgl) {
        pgl.disableVertexAttribArray(ShaderProgram.POSITION_ATTRIBUTE);
        pgl.disableVertexAttribArray(ShaderProgram.COLOR_ATTRIBUTE);
        pgl.disableVertexAttribArray(ShaderProgram.UV_ATTRIBUTE);
        pgl.bindBuffer(PGL.ARRAY_BUFFER, 0);
        pgl.bindBuffer(PGL.ELEMENT_ARRAY_BUFFER, 0);
        pgl.activeTexture(PGL.TEXTURE0);
        pgl.bindTexture(PGL.TEXTURE_2D, 0);
        pgl.useProgram(0);
    }

    private static void drainGlErrors(PGL pgl) {
        // GL_NO_ERROR is 0; PGL does not expose the constant.
        int error;
        do {
            error = pgl.getError();
        } while (error != 0);
    }

    private static void checkGlError(PGL pgl, String stage) {
        int error = pgl.getError();
        if (error != 0) {
            throw new IllegalStateException(
                    "OpenGL error 0x" + Integer.toHexString(error)
                            + " while " + stage);
        }
    }

    private PGraphicsOpenGL requireOpenGL() {
        PGraphics surface = parent.getGraphics();
        if (!(surface instanceof PGraphicsOpenGL)) {
            throw new IllegalArgumentException(
                    "BatchRenderer requires the P2D or P3D renderer, but this sketch uses "
                            + (surface == null ? "no graphics context"
                            : surface.getClass().getSimpleName()));
        }
        PGraphicsOpenGL g = (PGraphicsOpenGL) surface;
        if (g != graphics) {
            // The sketch replaced its renderer; cached GPU objects belong to
            // the old context and must be forgotten.
            graphics = g;
            vertexBuffer.invalidate();
            indexBuffer.invalidate();
            shader.invalidate();
            asciiPass.invalidate();
            pointPass.invalidate();
            whiteTexture = 0;
            gpuReady = false;
            gpuContext = null;
            gpuGlContext = Integer.MIN_VALUE;
            gpuWidth = -1;
            gpuHeight = -1;
        }
        return g;
    }

    private PGraphicsOpenGL currentGraphicsOrNull() {
        PGraphics surface = parent.getGraphics();
        return surface instanceof PGraphicsOpenGL ? (PGraphicsOpenGL) surface : null;
    }

    private void checkNotDisposed() {
        if (disposed) {
            throw new IllegalStateException("BatchRenderer has been disposed");
        }
    }
}
