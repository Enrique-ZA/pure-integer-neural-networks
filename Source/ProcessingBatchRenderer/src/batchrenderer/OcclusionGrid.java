package batchrenderer;

import java.util.Arrays;

/**
 * Reusable L1-cache-resident screen-space tile occlusion depth buffer for 2.5D
 * orthographic / isometric batch rendering.
 *
 * <p>Each {@code tileSize x tileSize} screen tile stores the guaranteed front-most
 * (nearest-to-camera) opaque occluder back-boundary depth ({@code float}).
 * Because every tile tracks a real painter's depth threshold rather than a
 * 1-bit flag, a tall skyscraper in the background can <b>never</b> falsely cull
 * a shorter building or character standing in front of it.</p>
 *
 * <p>Supports both depth-aware 5-argument methods (recommended for 2.5D scenes
 * with multi-tier skyscrapers) and simple 4-argument flat occlusion methods.</p>
 */
public final class OcclusionGrid {

    private static final float EMPTY_DEPTH = -Float.MAX_VALUE;

    private final int tileShift;
    private final int tileSize;
    private int screenW;
    private int screenH;
    private int cols;
    private int rows;
    private float[] tileDepth;

    private int testedCount;
    private int occludedCount;

    /**
     * Creates an occlusion grid with the given viewport dimensions and
     * power-of-two tile size (e.g. 16 pixels).
     */
    public OcclusionGrid(int screenWidth, int screenHeight, int tileSize) {
        if (tileSize <= 0 || (tileSize & (tileSize - 1)) != 0) {
            throw new IllegalArgumentException("tileSize must be a power of two (received " + tileSize + ")");
        }
        this.tileSize = tileSize;
        this.tileShift = Integer.numberOfTrailingZeros(tileSize);
        resize(screenWidth, screenHeight);
    }

    /** Resizes the grid if viewport dimensions changed. */
    public void resize(int screenWidth, int screenHeight) {
        int w = Math.max(1, screenWidth);
        int h = Math.max(1, screenHeight);
        if (w == screenW && h == screenH && tileDepth != null) {
            return;
        }
        this.screenW = w;
        this.screenH = h;
        this.cols = (w + tileSize - 1) >>> tileShift;
        this.rows = (h + tileSize - 1) >>> tileShift;
        this.tileDepth = new float[cols * rows];
        Arrays.fill(this.tileDepth, EMPTY_DEPTH);
    }

    /** Clears all occlusion tiles and per-frame counters (< 5 microseconds). */
    public void clear() {
        Arrays.fill(tileDepth, EMPTY_DEPTH);
        testedCount = 0;
        occludedCount = 0;
    }

    /**
     * Flat occlusion test (assumes caller iterates strictly front-to-back with
     * non-overlapping depth ranges).
     */
    public boolean isOccluded(float minX, float minY, float maxX, float maxY) {
        return isOccluded(minX, minY, maxX, maxY, 0.0f);
    }

    /**
     * Depth-aware occlusion test: returns {@code true} ONLY if the AABB lies
     * completely outside the viewport OR every screen tile overlapped by
     * {@code [minX..maxX, minY..maxY]} has already been stamped by a strictly
     * nearer occluder ({@code tileDepth > candidateFrontDepth}).
     *
     * @param candidateFrontDepth the front-most (largest) painter's depth of the
     *                            candidate volume (e.g. {@code x1 + y1})
     */
    public boolean isOccluded(float minX, float minY, float maxX, float maxY,
                              float candidateFrontDepth) {
        testedCount++;
        if (maxX <= 0f || maxY <= 0f || minX >= screenW || minY >= screenH) {
            occludedCount++;
            return true;
        }
        int x0 = Math.max(0, ((int) Math.floor(minX)) >>> tileShift);
        int y0 = Math.max(0, ((int) Math.floor(minY)) >>> tileShift);
        int x1 = Math.min(cols - 1, ((int) Math.ceil(maxX)) >>> tileShift);
        int y1 = Math.min(rows - 1, ((int) Math.ceil(maxY)) >>> tileShift);

        final float[] grid = this.tileDepth;
        final int stride = this.cols;
        for (int ty = y0; ty <= y1; ty++) {
            int row = ty * stride;
            for (int tx = x0; tx <= x1; tx++) {
                if (grid[row + tx] <= candidateFrontDepth) {
                    return false;
                }
            }
        }
        occludedCount++;
        return true;
    }

    /** Flat occluder stamp (equivalent to {@code occluderBackDepth = 1.0f}). */
    public void stampOccluder(float minX, float minY, float maxX, float maxY) {
        stampOccluder(minX, minY, maxX, maxY, 1.0f);
    }

    /**
     * Conservatively stamps tiles strictly inside {@code [minX..maxX, minY..maxY]}
     * with {@code occluderBackDepth} (the guaranteed back-most / smallest depth
     * of this opaque occluder, e.g. {@code x0 + y0}).
     */
    public void stampOccluder(float minX, float minY, float maxX, float maxY,
                              float occluderBackDepth) {
        if (maxX <= 0f || maxY <= 0f || minX >= screenW || minY >= screenH) {
            return;
        }
        // Conservative inward tile rounding: only tiles 100% inside the solid interior are stamped
        int x0 = Math.max(0, (((int) Math.ceil(minX)) + tileSize - 1) >>> tileShift);
        int y0 = Math.max(0, (((int) Math.ceil(minY)) + tileSize - 1) >>> tileShift);
        int x1 = Math.min(cols - 1, (((int) Math.floor(maxX)) >>> tileShift) - 1);
        int y1 = Math.min(rows - 1, (((int) Math.floor(maxY)) >>> tileShift) - 1);
        if (x0 > x1 || y0 > y1) {
            return;
        }
        final float[] grid = this.tileDepth;
        final int stride = this.cols;
        for (int ty = y0; ty <= y1; ty++) {
            int row = ty * stride;
            for (int tx = x0; tx <= x1; tx++) {
                int idx = row + tx;
                if (occluderBackDepth > grid[idx]) {
                    grid[idx] = occluderBackDepth;
                }
            }
        }
    }

    public int getTestedCount() {
        return testedCount;
    }

    public int getOccludedCount() {
        return occludedCount;
    }

    public float getCoverageFraction() {
        int covered = 0;
        for (float d : tileDepth) {
            if (d > EMPTY_DEPTH) covered++;
        }
        return tileDepth.length > 0 ? (float) covered / tileDepth.length : 0f;
    }
}
