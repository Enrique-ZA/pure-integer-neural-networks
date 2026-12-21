package batchrenderer;

/**
 * Functional interface for a Bevy-style system that updates a contiguous slice
 * {@code [start, end)} of an {@link EntityList}.
 *
 * <p>Systems receive a half-open range {@code [start, end)} so the same
 * implementation can run either single-threaded over {@code [0, size)} or
 * multi-threaded across disjoint slices of the entity arrays.</p>
 */
@FunctionalInterface
public interface EntitySystem {

    /**
     * Updates entities in the index range {@code [start, end)}.
     *
     * @param entities the entity list being updated
     * @param start    inclusive start index
     * @param end      exclusive end index
     * @param dt       frame delta time in seconds
     */
    void update(EntityList entities, int start, int end, float dt);
}
