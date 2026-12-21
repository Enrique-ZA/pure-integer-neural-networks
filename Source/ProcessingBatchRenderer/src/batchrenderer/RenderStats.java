package batchrenderer;

/**
 * Counters describing the work submitted by a {@link BatchRenderer}.
 *
 * <p>Counters are reset by {@link BatchRenderer#begin()}, so after
 * {@link BatchRenderer#end()} they describe exactly one batch session (usually
 * one frame). Drawing 10,000 rectangles with enough capacity therefore reports
 * 40,000 vertices, 60,000 indices and one draw call.</p>
 *
 * <p>A "batch" is one flush of accumulated geometry. A draw call is counted at
 * the moment {@code glDrawElements} is submitted, never inferred from the
 * number of rectangles.</p>
 */
public final class RenderStats {

    long rectCount;
    long ellipseCount;
    long lineCount;
    long imageCount;
    long vertexCount;
    long indexCount;
    long drawCallCount;
    long batchCount;

    // Cumulative counters: never reset by begin(), so retained-mode drawing
    // and buffer-transfer behaviour can be measured across frames.
    long totalDrawCalls;
    long totalUploadedBytes;
    long uploadCallCount;
    long lastUploadedBytes;

    /** Clears every counter. */
    public void reset() {
        rectCount = 0;
        ellipseCount = 0;
        lineCount = 0;
        imageCount = 0;
        vertexCount = 0;
        indexCount = 0;
        drawCallCount = 0;
        batchCount = 0;
    }

    /** @return rectangles accumulated since the last {@code begin()}. */
    public long getRectCount() {
        return rectCount;
    }

    /** @return ellipses accumulated since the last {@code begin()}. */
    public long getEllipseCount() {
        return ellipseCount;
    }

    /** @return stroked line quads since the last {@code begin()}. */
    public long getLineCount() {
        return lineCount;
    }

    /** @return images since the last {@code begin()}. */
    public long getImageCount() {
        return imageCount;
    }

    /** @return rectangles plus ellipses since the last {@code begin()}. */
    public long getShapeCount() {
        return rectCount + ellipseCount;
    }

    /** @return vertices submitted since the last {@code begin()}. */
    public long getVertexCount() {
        return vertexCount;
    }

    /** @return indices submitted since the last {@code begin()}. */
    public long getIndexCount() {
        return indexCount;
    }

    /** @return actual indexed draw calls issued since the last {@code begin()}. */
    public long getDrawCallCount() {
        return drawCallCount;
    }

    /** @return flushes (batches) submitted since the last {@code begin()}. */
    public long getBatchCount() {
        return batchCount;
    }

    /** @return every indexed draw call issued since construction. */
    public long getTotalDrawCalls() {
        return totalDrawCalls;
    }

    /** @return vertex bytes uploaded to the GPU since construction. */
    public long getTotalUploadedBytes() {
        return totalUploadedBytes;
    }

    /** @return number of bufferSubData uploads since construction. */
    public long getUploadCallCount() {
        return uploadCallCount;
    }

    /** @return byte count of the most recent vertex upload (0 if none). */
    public long getLastUploadedBytes() {
        return lastUploadedBytes;
    }

    void recordUpload(int bytes) {
        totalUploadedBytes += bytes;
        lastUploadedBytes = bytes;
        uploadCallCount++;
    }

    @Override
    public String toString() {
        return "RenderStats[rects=" + rectCount
                + ", ellipses=" + ellipseCount
                + ", lines=" + lineCount
                + ", images=" + imageCount
                + ", vertices=" + vertexCount
                + ", indices=" + indexCount
                + ", drawCalls=" + drawCallCount
                + ", batches=" + batchCount + "]";
    }
}
