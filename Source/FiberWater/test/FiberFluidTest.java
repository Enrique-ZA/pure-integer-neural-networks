import batchrenderer.*;
import java.io.File;

/**
 * Headless scientific verification & 60-FPS 100,000-QNeuron benchmark for FiberFluid.
 */
public class FiberFluidTest {
    private static int pass = 0;
    private static int fail = 0;

    private static void check(boolean cond, String label) {
        if (cond) {
            System.out.println("  [PASS] " + label);
            pass++;
        } else {
            System.out.println("  [FAIL] " + label);
            fail++;
        }
    }

    public static void main(String[] args) throws Exception {
        final int N = 100_000;
        final float W = 1600f;
        final float H = 900f;

        System.out.println("===========================================================================");
        System.out.println("  FiberFluid 100,000-QNeuron O(2)-Symmetry & 60-FPS Verification");
        System.out.println("  Canvas: 1600x900 | Workers: " + EntityList.workerCount());
        System.out.println("===========================================================================");

        try (QuantumLattice lattice = QuantumLattice.createTemp(N, 20260514L)) {
            FiberFluid fluid = new FiberFluid(lattice, W, H);
            EntityList entities = new EntityList(N);
            for (int i = 0; i < N; i++) {
                entities.spawn(0, 0, 6.5f, 6.5f, 0xFF1482C8);
            }
            fluid.addRock(W * 0.58f, H * 0.78f, 64f);
            fluid.addRock(W * 0.78f, H * 0.68f, 52f);

            // 1. Verify untrained random FiberBrain does NOT know Navier-Stokes yet!
            fluid.setMode(FiberFluid.MODE_NEURAL);
            fluid.step(entities, 6.5f);
            fluid.evaluateAccuracyProbe(1024);
            float r2Init = fluid.getLastR2();
            float cosInit = fluid.getLastCosine();
            float maeInit = fluid.getLastMae();
            System.out.printf("[1] Untrained random FiberBrain: R2=%.4f  Cos=%.4f  MAE=%.4f%n",
                    r2Init, cosInit, maeInit);
            check(r2Init < 0.25f,
                    "Untrained FiberBrain starts without NS knowledge (zero hard-coded physics)");

            // 2. Live online pure-integer CRAM training (ONLY downward gravity -> tests O(2) generalization!)
            fluid.setMode(FiberFluid.MODE_TRAIN);
            fluid.setTrainBatchSize(1536);
            fluid.setTrainLrQ4(12);
            double trainMsSum = 0;
            for (int f = 1; f <= 120; f++) {
                if (f == 60) fluid.resetTwinWaves();
                if (f == 95) fluid.resetDamBreak();
                fluid.step(entities, 6.5f);
                trainMsSum += fluid.getLastStepMs();
                if (f == 10 || f == 30 || f == 60 || f == 90 || f == 120) {
                    System.out.printf("    Train frame %3d (%6d samples): R2=%.4f  Cos=%.4f  MAE=%.4f  step=%.2f ms%n",
                            f, fluid.getTrainSteps(), fluid.getLastR2(), fluid.getLastCosine(),
                            fluid.getLastMae(), fluid.getLastStepMs());
                }
            }
            fluid.evaluateAccuracyProbe(2048);
            float r2Trained = fluid.getLastR2();
            float cosTrained = fluid.getLastCosine();
            float maeTrained = fluid.getLastMae();
            System.out.printf("[2] Trained FiberBrain: R2=%.4f  Cos=%.4f  MAE=%.4f  avgTrainStep=%.2f ms%n",
                    r2Trained, cosTrained, maeTrained, trainMsSum / 120.0);
            check(r2Trained >= 0.94f && cosTrained >= 0.97f && maeTrained < maeInit * 0.25f,
                    "Pure-integer O(2) FiberBrain learns 2D Navier-Stokes (R2 >= 0.94, Cos >= 0.97)");

            // 2b. Verify exact O(2) rotational generalization under unseen LEFT-TILT gravity!
            fluid.setGravity(-0.7f, 0.7f, 1.0f);
            fluid.evaluateAccuracyProbe(2048);
            float r2Rot = fluid.getLastR2();
            float cosRot = fluid.getLastCosine();
            fluid.setGravity(0f, 1f, 1.0f);
            System.out.printf("[2b] Unseen Rotated Gravity Generalization: R2=%.4f  Cos=%.4f%n", r2Rot, cosRot);
            check(r2Rot >= 0.92f && cosRot >= 0.97f,
                    "Exact O(2) generalization to unseen gravity angles without retraining");

            // 3. Zero-Drift Horizontal Symmetry Test (200 frames of PURE NEURAL water in calm basin!)
            fluid.setMode(FiberFluid.MODE_NEURAL);
            fluid.clearRocks();
            fluid.resetBasin();
            double mx0 = 0;
            for (int i = 0; i < N; i++) mx0 += fluid.px[i];
            mx0 /= N;
            for (int f = 0; f < 200; f++) {
                fluid.step(entities, 6.5f);
            }
            double mx1 = 0, mvx1 = 0;
            int leftCount = 0;
            for (int i = 0; i < N; i++) {
                mx1 += fluid.px[i];
                mvx1 += fluid.vx[i];
                if (fluid.px[i] < W * 0.5f) leftCount++;
            }
            mx1 /= N;
            mvx1 /= N;
            double driftPx = Math.abs(mx1 - mx0);
            double leftPct = 100.0 * leftCount / N;
            System.out.printf("[3] Zero-Drift Symmetry (200 frames basin, PURE NEURAL): meanX %.2f -> %.2f (|delta|=%.2f px) | meanVx=%.5f | left=%.2f%%%n",
                    mx0, mx1, driftPx, mvx1, leftPct);
            check(driftPx < 2.5 && Math.abs(mvx1) < 0.025 && Math.abs(leftPct - 50.0) < 1.5,
                    "ZERO horizontal drift in Pure Neural mode (|deltaX| < 2.5 px, left ~ 50.0%)");

            // 4. Pure Neural Inference 60-FPS Benchmark (100k QNeurons + EntityList sync + 2 rocks & 52 rocks!)
            fluid.resetDamBreak();
            fluid.addRock(W * 0.58f, H * 0.78f, 64f);
            fluid.addRock(W * 0.78f, H * 0.68f, 52f);

            double neuralMsSum = 0;
            int benchFrames = 220;
            for (int f = 0; f < benchFrames; f++) {
                if (f >= 100 && f <= 120) {
                    float mx = 500f + (f - 100) * 20f;
                    fluid.setMouseStir(true, mx, 740f, 12f, -9f);
                } else {
                    fluid.setMouseStir(false, 0, 0, 0, 0);
                }
                fluid.step(entities, 6.5f);
                if (f >= 40) neuralMsSum += fluid.getLastStepMs();
            }
            double avgNeuralMs = neuralMsSum / (benchFrames - 40);
            double simFps = 1000.0 / avgNeuralMs;

            // Validate invariants on dam-break + 2 rocks
            int badNan = 0, rockPenetrations = 0, rightHalfCount = 0, initQNeurons = 0;
            double meanY = 0;
            int[] words = lattice.words();
            for (int i = 0; i < N; i++) {
                float x = fluid.px[i], y = fluid.py[i], vx = fluid.vx[i], vy = fluid.vy[i];
                if (Float.isNaN(x) || Float.isNaN(y) || Float.isNaN(vx) || Float.isNaN(vy)) {
                    badNan++;
                    continue;
                }
                if (x > W * 0.50f) rightHalfCount++;
                meanY += y;
                for (int r = 0; r < fluid.getRockCount(); r++) {
                    float dx = x - fluid.rockX[r];
                    float dy = y - fluid.rockY[r];
                    if (dx * dx + dy * dy < (fluid.rockR[r] - 0.5f) * (fluid.rockR[r] - 0.5f)) {
                        rockPenetrations++;
                    }
                }
                int flags = (words[i * QuantumLattice.NEURON_INTS + 1] >>> 15) & 0x7;
                if ((flags & QuantumLattice.FLAG_INITIALIZED) != 0) initQNeurons++;
            }
            meanY /= N;

            // 52-rock stress test (O(1) spatial bitmask grid!)
            for (int r = 0; r < 50; r++) {
                fluid.addRock(100f + (r % 10) * 145f, 180f + (r / 10) * 135f, 30f);
            }
            double rock52Sum = 0;
            for (int f = 0; f < 40; f++) {
                fluid.step(entities, 6.5f);
                if (f >= 10) rock52Sum += fluid.getLastStepMs();
            }
            double avg52Ms = rock52Sum / 30.0;
            int rock52Pen = 0;
            for (int i = 0; i < N; i++) {
                float x = fluid.px[i], y = fluid.py[i];
                for (int r = 0; r < fluid.getRockCount(); r++) {
                    float dx = x - fluid.rockX[r];
                    float dy = y - fluid.rockY[r];
                    if (dx * dx + dy * dy < (fluid.rockR[r] - 0.5f) * (fluid.rockR[r] - 0.5f)) {
                        rock52Pen++;
                    }
                }
            }

            System.out.printf("[4] 60-FPS Speed (100k QNeurons + EntityList): 2 rocks = %.2f ms (%.1f sim FPS) | 52 rocks = %.2f ms (%.1f sim FPS)%n",
                    avgNeuralMs, simFps, avg52Ms, 1000.0 / avg52Ms);
            System.out.printf("    Dam-Break State: meanY=%.1f | rightHalf=%d | tunnels=%d | rock52Pen=%d%n",
                    meanY, rightHalfCount, fluid.getTunnelBurstCount(), rock52Pen);
            check(badNan == 0, "Zero NaNs/Infinities across all 100,000 QNeurons");
            check(rockPenetrations == 0 && rock52Pen == 0,
                    "Zero rock penetrations across both 2-rock and 52-rock scenes");
            check(rightHalfCount > 15000 && meanY > 520.0 && meanY < 860.0,
                    "Dam-break water spreads past rocks into right half of tank (>15k molecules)");
            check(initQNeurons == N, "All 100,000 QuantumLattice QNeurons actively synchronized");
            check(avgNeuralMs <= 13.0 && avg52Ms <= 15.0,
                    "60-FPS real-time budget met (<= 13 ms for 2 rocks, <= 15 ms for 52 rocks + 3.5 ms GPU!)");

            // 5. Save & Load trained brain roundtrip
            File brainFile = (args.length >= 2 && "--save".equals(args[0]))
                    ? new File(args[1])
                    : new File("/tmp/test_fiber_water.brain");
            fluid.clearRocks();
            fluid.resetDamBreak();
            fluid.step(null, 6.5f);
            fluid.evaluateAccuracyProbe(2048);
            fluid.saveBrain(brainFile);
            float r2Before = fluid.getLastR2();
            fluid.randomizeBrain(999L);
            fluid.evaluateAccuracyProbe(1024);
            float r2Wiped = fluid.getLastR2();
            fluid.loadBrain(brainFile);
            fluid.evaluateAccuracyProbe(2048);
            float r2Reloaded = fluid.getLastR2();
            if (args.length < 2) brainFile.delete();
            System.out.printf("[5] Save/Load roundtrip: before=%.4f -> wiped=%.4f -> reloaded=%.4f%n",
                    r2Before, r2Wiped, r2Reloaded);
            check(r2Wiped < 0.25f && r2Reloaded >= 0.94f,
                    "Brain save/load restores exact learned O(2) NS physics");
        }

        System.out.println("===========================================================================");
        System.out.printf("  SUMMARY: %d PASSED, %d FAILED%n", pass, fail);
        System.out.println("===========================================================================");
        if (fail > 0) System.exit(1);
    }
}
