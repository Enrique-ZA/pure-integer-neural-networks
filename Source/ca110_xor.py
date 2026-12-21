"""
XOR with a 64-cell Rule 110 cellular automaton + a perceptron readout.

The idea (a tiny version of "reservoir computing"):
  1. Write the two input bits (A, B) into a 64-cell row.
  2. Let Rule 110 run for a few steps. This scrambles/mixes A and B nonlinearly.
  3. Train a plain perceptron on the final row.
A lone perceptron can't do XOR on raw inputs, but after the CA has mixed them
the answer becomes linearly separable, so the perceptron can learn it.
"""

import random

WIDTH = 64   # number of cells in the CA
STEPS = 16   # how many CA generations to run

# ---------------------------------------------------------------- Rule 110
# Rule 110 in binary is 01101110. Each (left, centre, right) triple is a
# 3-bit number 0..7, and that bit position of 110 gives the new cell value.
RULE = 110
def rule110_table():
    return {(l, c, r): (RULE >> (l * 4 + c * 2 + r)) & 1
            for l in (0, 1) for c in (0, 1) for r in (0, 1)}
TABLE = rule110_table()

def ca_step(cells):
    """One generation. Edges wrap around (cell 0's left neighbour is cell 63)."""
    n = len(cells)
    return [TABLE[(cells[(i - 1) % n], cells[i], cells[(i + 1) % n])]
            for i in range(n)]

# ---------------------------------------------------------------- Encoding
# A fixed random "background" fills the row. Same every time, so it acts like
# a constant that gives Rule 110 something to chew on. Inputs overwrite a few
# cells: A goes in cells 30-33, B goes in cells 36-39, side by side so they interact (each bit repeated 4x
# so the signal is strong enough to spread).
random.seed(1)
BACKGROUND = [random.randint(0, 1) for _ in range(WIDTH)]

def encode(a, b):
    cells = BACKGROUND[:]
    for i in range(4):
        cells[30 + i] = a
        cells[36 + i] = b
    return cells

def ca_features(a, b):
    """Run the CA and return the final row as the feature vector."""
    cells = encode(a, b)
    for _ in range(STEPS):
        cells = ca_step(cells)
    return cells

# ---------------------------------------------------------------- Perceptron
class Perceptron:
    def __init__(self, n_inputs):
        self.w = [0.0] * n_inputs
        self.bias = 0.0

    def predict(self, x):
        total = self.bias + sum(w * xi for w, xi in zip(self.w, x))
        return 1 if total > 0 else 0

    def train(self, data, epochs=100):
        """Classic perceptron rule: nudge weights only when we get it wrong."""
        for epoch in range(epochs):
            errors = 0
            for x, target in data:
                error = target - self.predict(x)   # -1, 0 or +1
                if error != 0:
                    errors += 1
                    for i in range(len(self.w)):
                        self.w[i] += error * x[i]
                    self.bias += error
            if errors == 0:
                return epoch + 1   # converged
        return None

# ---------------------------------------------------------------- Run it
if __name__ == "__main__":
    xor_truth = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]

    # Control: perceptron on the RAW inputs. This should fail.
    raw = Perceptron(2)
    raw_data = [(list(inp), out) for inp, out in xor_truth]
    raw.train(raw_data)
    raw_correct = sum(raw.predict(list(i)) == o for i, o in xor_truth)
    print(f"Raw perceptron (no CA): {raw_correct}/4 correct  <- can't solve XOR")

    # Real thing: perceptron on the CA's output row.
    data = [(ca_features(a, b), out) for (a, b), out in xor_truth]
    p = Perceptron(WIDTH)
    epochs = p.train(data)
    print(f"\nCA(rule {RULE}, {WIDTH} cells, {STEPS} steps) + perceptron:")
    print(f"  converged after {epochs} epochs")
    for (a, b), expected in xor_truth:
        got = p.predict(ca_features(a, b))
        print(f"  {a} XOR {b} = {got}  (expected {expected})  "
              f"{'OK' if got == expected else 'WRONG'}")

    # Show what the CA actually did with one input
    print("\nRule 110 evolution for A=1, B=0 (# = 1):")
    cells = encode(1, 0)
    for _ in range(STEPS + 1):
        print("  " + "".join("#" if c else "." for c in cells))
        cells = ca_step(cells)
