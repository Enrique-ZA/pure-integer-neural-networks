#!/usr/bin/env python3
"""Quantum Cellular Automaton Perceptron (simulated quantum Rule 110).

`ca110_perceptron.py` lives on a classical 1-D lattice: every integer address
`lattice[i]` holds a definite 0 or 1.  This file moves the same perceptron onto
a *quantum* lattice:

    integer address  lattice[i]      -> a qubit, measured as a definite 0/1
    half-step address lattice[i+0.5] -> a qubit that may be BOTH 0 and 1
                                        (a genuine coherent superposition)

The lattice is one row of cells plus the edges between them.  In the complex
reference backend a QCA step is

    1. HALF STEP -- a 3-mode discrete Fourier beam splitter couples every
       site to its left and right half-step edges.  Amplitudes spread onto
       the edges, so an edge qubit is generally neither |0> nor |1>.
    2. RULE 110 -- each site is rotated by the multilinear Rule 110 update
       computed from its two neighbours.  On definite bits this is exactly
       the classical Rule 110 truth table; on superposed bits the threshold
       outcome is used, so the map stays norm preserving.
    3. MEASUREMENT (optional) -- sampling an integer site collapses it to a
       definite 0/1.  Edges are consumed/reset when the site is collapsed,
       which is the "falls into a definitive array slot" event.

The integer strand backend keeps the same lattice but implements the half
step with integer Hadamards on edge slots, and adds pointer-like strands that
join two arbitrary addresses into one joint pair state.

The perceptron readout is pure integer: the quantum state is converted to
0/1 feature bits (site outcome bias, edge outcome bias, edge coherence,
strand parity, non-local pair XORs) and scored with int16 mistake-driven
perceptron weights, exactly like `ca110_perceptron.py`.

Three simulation backends:

  * `fiber` (default) -- full-length 1-D fibres woven through the flat
    lattice.  State is a stabilizer tableau: all amplitudes are GF(2)
    bitmasks, so the whole lattice is O(N^2) bits, never 2^N.  Edges are
    Hadamard slots ("both 0 and 1"); a 1 at an address is a plucked-string
    excitation.  Fibres are stride threads q = f, f+F, f+2F, ... and are
    entangled end-to-end with CNOTs.
  * `strand` -- exact integer amplitudes with non-local pair strands, each
    carrying a joint 4-amplitude state.
  * `complex` -- the earlier local-qubit reference with complex amplitudes.

Run:
    python3 qca_perceptron.py                 # demo + train + save checkpoint
    python3 qca_perceptron.py --ask "Who is Hamlet?"
    python3 -m unittest -v test_qca_perceptron.py
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from random import Random
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parent
CKPT_PATH = ROOT / "qca_perceptron.npz"
REPORT_PATH = ROOT / "qca_perceptron_eval.json"

# ---------------------------------------------------------------------------
# Rule 110 truth table (pure integer, identical to ca110_xor.py / ca110_perceptron.py)
# ---------------------------------------------------------------------------
RULE = 110
RULE110_TABLE: dict[tuple[int, int, int], int] = {
    (l, c, r): (RULE >> (l * 4 + c * 2 + r)) & 1
    for l in (0, 1)
    for c in (0, 1)
    for r in (0, 1)
}


def rule110(l: int, c: int, r: int) -> int:
    """Classical Rule 110 on three definite bits."""
    return RULE110_TABLE[(l & 1, c & 1, r & 1)]


def rule110_expectation(pl: float, pc: float, pr: float) -> float:
    """Multilinear extension of Rule 110 to superposed (probabilistic) bits.

    For definite inputs (0.0/1.0) this returns exactly 0 or 1.  For a qubit
    with P(1)=p it is the Born-rule expectation of the Rule 110 output, which
    lets the quantum update act smoothly on superpositions.
    """
    value = 0.0
    for (l, c, r), out in RULE110_TABLE.items():
        value += out * (pl if l else 1.0 - pl) * (pc if c else 1.0 - pc) * (pr if r else 1.0 - pr)
    return value


def classical_rule110_step(bits: list[int]) -> list[int]:
    """Reference scalar Rule 110 step with periodic boundaries."""
    n = len(bits)
    return [rule110(bits[(i - 1) % n], bits[i], bits[(i + 1) % n]) for i in range(n)]


# ---------------------------------------------------------------------------
# Quantum lattice
# ---------------------------------------------------------------------------
# 3-mode discrete Fourier transform: a unitary beam splitter that moves a
# site amplitude into a coherent superposition of left edge, site, right edge.
_W3 = np.exp(2j * np.pi / 3.0)
DFT3 = np.asarray(
    [
        [1.0, 1.0, 1.0],
        [1.0, _W3, _W3 * _W3],
        [1.0, _W3 * _W3, _W3],
    ],
    dtype=np.complex128,
) / np.sqrt(3.0)

_SQRT2 = 1.0 / np.sqrt(2.0)


class QuantumLattice:
    """1-D quantum lattice: N integer sites and N half-step edge qubits.

    Address convention:
        site i     -> integer address i        (definite slot after measurement)
        edge i     -> half-step address i+0.5  (between site i and site i+1)

    `sites[i]` and `edges[i]` are 2-component complex amplitude vectors
    [a0, a1] for the |0> and |1> basis states.  The global state is the
    product of these local qubits; the beam-splitter and Rule 110 gates are
    local unitaries, so total norm is conserved exactly.
    """

    def __init__(self, n_cells: int = 32, seed: int = 0):
        if n_cells < 3:
            raise ValueError("n_cells must be >= 3")
        self.n_cells = int(n_cells)
        self._rng = np.random.default_rng(seed)
        self.sites = np.zeros((self.n_cells, 2), dtype=np.complex128)
        self.edges = np.zeros((self.n_cells, 2), dtype=np.complex128)
        self.sites[:, 0] = 1.0
        self.edges[:, 0] = 1.0

    # ---------------------------------------------------------------- loading
    def load_bits(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> None:
        """Write definite classical bits into the integer sites, clear edges."""
        arr = np.asarray(bits, dtype=np.int64)
        if arr.shape != (self.n_cells,):
            raise ValueError(f"expected {self.n_cells} bits, got shape {arr.shape}")
        if np.any((arr != 0) & (arr != 1)):
            raise ValueError("bits must be 0 or 1")
        self.sites[:] = 0.0
        self.sites[np.arange(self.n_cells), arr] = 1.0 + 0.0j
        self.reset_edges()

    def set_site(self, index: int, a0: complex, a1: complex, normalize: bool = True) -> None:
        """Install an arbitrary single-site qubit (for experiments/tests)."""
        vec = np.asarray([a0, a1], dtype=np.complex128)
        if normalize:
            n = np.linalg.norm(vec)
            if n == 0:
                raise ValueError("cannot install the zero vector")
            vec = vec / n
        self.sites[index % self.n_cells] = vec

    def set_edge(self, index: int, a0: complex, a1: complex, normalize: bool = True) -> None:
        """Install an arbitrary edge qubit at half-step address index+0.5."""
        vec = np.asarray([a0, a1], dtype=np.complex128)
        if normalize:
            n = np.linalg.norm(vec)
            if n == 0:
                raise ValueError("cannot install the zero vector")
            vec = vec / n
        self.edges[index % self.n_cells] = vec

    def reset_edges(self) -> None:
        self.edges[:] = 0.0
        self.edges[:, 0] = 1.0

    # ---------------------------------------------------------------- readout
    def site_probabilities(self) -> np.ndarray:
        """P(1) for every integer site."""
        return np.clip(np.abs(self.sites[:, 1]) ** 2, 0.0, 1.0)

    def edge_probabilities(self) -> np.ndarray:
        """P(1) for every half-step edge."""
        return np.clip(np.abs(self.edges[:, 1]) ** 2, 0.0, 1.0)

    def site_coherence(self) -> np.ndarray:
        """|rho_01| for every site: 0 = definite, 0.5 = maximal superposition."""
        return np.abs(self.sites[:, 0] * np.conj(self.sites[:, 1]))

    def edge_coherence(self) -> np.ndarray:
        """|rho_01| for every edge: 0 = definite, 0.5 = maximal superposition."""
        return np.abs(self.edges[:, 0] * np.conj(self.edges[:, 1]))

    def norm(self) -> float:
        """Total squared norm (should stay N_sites + N_edges = 2N)."""
        return float(np.sum(np.abs(self.sites) ** 2) + np.sum(np.abs(self.edges) ** 2))

    def at(self, address: float) -> float:
        """P(1) at a lattice address, including half-step addresses.

        lattice[3]   -> site 3 P(1)
        lattice[3.5] -> edge between sites 3 and 4 P(1)
        """
        pos = float(address) % self.n_cells
        frac = pos - np.floor(pos)
        idx = int(np.floor(pos))
        if np.isclose(frac, 0.0):
            return float(self.site_probabilities()[idx])
        if np.isclose(frac, 0.5):
            return float(self.edge_probabilities()[idx])
        raise ValueError(f"address {address!r} is not an integer or half-step lattice slot")

    def amplitude_at(self, address: float) -> np.ndarray:
        """Complex [a0, a1] amplitudes at an integer or half-step address."""
        pos = float(address) % self.n_cells
        frac = pos - np.floor(pos)
        idx = int(np.floor(pos))
        if np.isclose(frac, 0.0):
            return self.sites[idx].copy()
        if np.isclose(frac, 0.5):
            return self.edges[idx].copy()
        raise ValueError(f"address {address!r} is not an integer or half-step lattice slot")

    def is_superposed(self, address: float, eps: float = 0.05) -> bool:
        """True when the slot is genuinely between 0 and 1."""
        p = float(np.abs(self.amplitude_at(address)[1]) ** 2)
        return eps < p < 1.0 - eps

    def superposed_addresses(self, eps: float = 0.05) -> list[float]:
        """All half-step addresses that are currently both 0 and 1 (red slots)."""
        return [
            i + 0.5
            for i, p in enumerate(self.edge_probabilities())
            if eps < float(p) < 1.0 - eps
        ]

    def bits(self) -> list[int]:
        """Thresholded (unmeasured) integer-site bits, for diagnostics."""
        return [int(p >= 0.5) for p in self.site_probabilities()]

    # ---------------------------------------------------------------- gates
    def hadamard(self, index: int) -> None:
        """H on one site: creates (|0> + |1>)/sqrt(2) from |0>."""
        i = index % self.n_cells
        a0, a1 = self.sites[i]
        self.sites[i] = np.asarray([(a0 + a1) * _SQRT2, (a0 - a1) * _SQRT2])

    def pauli_x(self, index: int) -> None:
        self.sites[index % self.n_cells] = self.sites[index % self.n_cells][::-1]

    def phase_site(self, index: int, phi: float) -> None:
        """Diagonal phase gate diag(1, exp(i*phi)) on one site."""
        self.sites[index % self.n_cells, 1] *= np.exp(1j * phi)

    def phase_edge(self, index: int, phi: float) -> None:
        self.edges[index % self.n_cells, 1] *= np.exp(1j * phi)

    def _dft3_gate(self, i: int) -> None:
        """Unitary 3-mode beam splitter on (edge i-1, site i, edge i)."""
        n = self.n_cells
        left = (i - 1) % n
        for spin in (0, 1):
            vec = np.asarray(
                [self.edges[left, spin], self.sites[i, spin], self.edges[i, spin]],
                dtype=np.complex128,
            )
            new = DFT3 @ vec
            self.edges[left, spin] = new[0]
            self.sites[i, spin] = new[1]
            self.edges[i, spin] = new[2]

    def half_step(self) -> None:
        """Move amplitudes onto the half-step edges as superpositions.

        Each site is coupled to both adjacent edge qubits by a unitary DFT3
        beam splitter.  After this call an edge generally has 0 < P(1) < 1:
        it is genuinely both 0 and 1 until a site measurement collapses it.
        """
        for i in range(self.n_cells):
            self._dft3_gate(i)

    def rule110_step(self) -> None:
        """Quantum Rule 110: flip a site when its thresholded neighbourhood
        disagrees with the multilinear Rule 110 output.

        For a definite bit string this is byte-for-byte the classical Rule 110
        map (a control-X whose control is the local 3-bit pattern).  For
        superposed amplitudes the threshold bias is used, so the gate remains
        a norm-preserving unitary.
        """
        n = self.n_cells
        p = self.site_probabilities()
        targets = [
            rule110_expectation(p[(i - 1) % n], p[i], p[(i + 1) % n])
            for i in range(n)
        ]
        for i in range(n):
            current = 1 if p[i] >= 0.5 else 0
            wanted = 1 if targets[i] >= 0.5 else 0
            if current != wanted:
                self.pauli_x(i)

    def step(self, steps: int = 1, collapse: bool = False) -> list[int] | None:
        """One full QCA generation: half-step edge excursion + Rule 110.

        If `collapse` is true the integer slots are measured after every
        generation (the half-step superpositions are consumed).
        """
        bits: list[int] | None = None
        for _ in range(steps):
            self.half_step()
            self.rule110_step()
            if collapse:
                bits = self.measure_sites()
        return bits

    def classical_step(self, collapse: bool = True) -> list[int] | None:
        """Rule 110 without the half-step beam splitter.

        With `collapse=True` this is exactly the classical Rule 110 CA.
        """
        self.rule110_step()
        return self.measure_sites() if collapse else None

    # ---------------------------------------------------------------- measurement
    def measure_sites(self) -> list[int]:
        """Collapse every integer site to a definite 0/1 and consume edges."""
        p = self.site_probabilities()
        bits = (self._rng.random(self.n_cells) < p).astype(np.int64)
        self.sites[:] = 0.0
        self.sites[np.arange(self.n_cells), bits] = 1.0 + 0.0j
        self.reset_edges()
        return [int(b) for b in bits]

    def measure_edges(self) -> list[int]:
        """Collapse every half-step edge to a definite 0/1."""
        p = self.edge_probabilities()
        bits = (self._rng.random(self.n_cells) < p).astype(np.int64)
        self.edges[:] = 0.0
        self.edges[np.arange(self.n_cells), bits] = 1.0 + 0.0j
        return [int(b) for b in bits]

    def measure_all(self) -> tuple[list[int], list[int]]:
        return self.measure_sites(), self.measure_edges()

    # ---------------------------------------------------------------- rendering
    def render(self) -> str:
        """Two-row 2-D ASCII view: integer sites on top, edges underneath.

        '0'/'1' = definite slot, '+' = superposition (both 0 and 1),
        '?' = site with an uncertain threshold.
        """
        sp = self.site_probabilities()
        ep = self.edge_probabilities()
        top = []
        bottom = []
        for i in range(self.n_cells):
            p = sp[i]
            top.append(" 0 " if p <= 0.05 else (" 1 " if p >= 0.95 else " ? "))
            e = ep[i]
            bottom.append("   " if e <= 0.05 else ("   " if e >= 0.95 else " + "))
        return "sites: " + "".join(top) + "\n" + "edges: " + "".join(bottom)

    def render_strip(self) -> str:
        """Unrolled strip view matching the hand-drawn lattice picture.

        Cells are `[ 0 ]` / `[ 1 ]`; the slot *between* two cells is the
        half-step address i+0.5.  It is shown as `R` when it is both 0 and 1
        (the red positions in the sketch), or as `0`/`1` when definite.

            [ 1 ]R[ 0 ]0[ 1 ]R[ 0 ]
        """
        sp = self.site_probabilities()
        ep = self.edge_probabilities()

        def site_glyph(p: float) -> str:
            return "1" if p >= 0.95 else ("0" if p <= 0.05 else "?")

        def edge_glyph(p: float) -> str:
            return "R" if 0.05 < p < 0.95 else ("1" if p >= 0.95 else "0")

        parts: list[str] = []
        for i in range(self.n_cells):
            parts.append(f"[ {site_glyph(sp[i])} ]")
            if i < self.n_cells - 1:
                parts.append(edge_glyph(ep[i]))
        return "".join(parts)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"QuantumLattice(n_cells={self.n_cells}, "
            f"site_bits={''.join(map(str, self.bits()))})"
        )


# ---------------------------------------------------------------------------
# Quantum reservoir -> integer features
# ---------------------------------------------------------------------------
class QuantumReservoir:
    """Run a bit string through the QCA and expose 0/1 perceptron features.

    Feature layout (length 3*N):
        [0:N]      site outcome bias        (P(1) >= 1/2)
        [N:2N]     edge outcome bias        (P(1) >= 1/2)
        [2N:3N]    edge coherence present   (|rho_01| >= 1/4)

    No measurement is performed: the features are deterministic Born-rule
    summaries of the coherent quantum state.
    """

    def __init__(self, n_cells: int = 24, steps: int = 4, seed: int = 0):
        self.n_cells = int(n_cells)
        self.steps = int(steps)
        self.seed = int(seed)

    @property
    def feature_dim(self) -> int:
        return 3 * self.n_cells

    def evolve(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> QuantumLattice:
        lattice = QuantumLattice(self.n_cells, seed=self.seed)
        lattice.load_bits(list(bits))
        for _ in range(self.steps):
            lattice.half_step()
            lattice.rule110_step()
        return lattice

    def features(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        lattice = self.evolve(bits)
        site = (lattice.site_probabilities() >= 0.5).astype(np.int8)
        edge = (lattice.edge_probabilities() >= 0.5).astype(np.int8)
        coherence = (lattice.edge_coherence() >= 0.25).astype(np.int8)
        return np.concatenate([site, edge, coherence])

    def active_features(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        return np.flatnonzero(self.features(bits)).astype(np.intp)


# ---------------------------------------------------------------------------
# Integer strand lattice: non-local pair entanglement, zero floats
# ---------------------------------------------------------------------------
# A strand is a muscle-fibre-like pointer between two lattice addresses.  It
# holds the joint 2-qubit state as four signed integers plus a scale (the
# number of sqrt(2) factors).  Amplitudes are exact integers:
#
#     physical amplitude = integer / (sqrt(2) ** scale)
#
# so H, X, CZ, CNOT and measurement are all exact integer operations.  Each
# address belongs to at most one strand, so the global state is a product of
# single-qubit states and pair states: O(N) memory, never 2**N.

def _site_key(i: int) -> int:
    return 2 * i


def _edge_key(i: int) -> int:
    return 2 * i + 1


def _key_index(key: int) -> int:
    return key >> 1


def _key_is_edge(key: int) -> bool:
    return bool(key & 1)


def _key_address(key: int) -> float:
    i = _key_index(key)
    return float(i) if not _key_is_edge(key) else i + 0.5


class Strand:
    """Joint state of two non-locally entangled addresses."""

    __slots__ = ("a", "b", "amps", "scale")

    def __init__(self, a: int, b: int, amps: list[int], scale: int):
        self.a = int(a)
        self.b = int(b)
        self.amps = [int(x) for x in amps]  # 00, 01, 10, 11 (a is high bit)
        self.scale = int(scale)

    @property
    def total_sq(self) -> int:
        return sum(x * x for x in self.amps)


class StrandLattice:
    """1-D lattice with integer amplitudes and non-local pair strands.

    Addresses:
        site i      -> integer address i
        edge i      -> half-step address i+0.5

    Single addresses hold [a0, a1] signed integers.  A strand replaces two
    single addresses with four integers [a00, a01, a10, a11].  In both cases
    `scale` counts sqrt(2) factors, so probabilities are exact rationals.

    `weave()` lays down the default fibre pattern:
        i % 4 == 0 : local CNOT strand site i <-> edge i (copies a bit)
        i % 4 == 1 : non-local Bell strand edge i <-> edge i+N/2
        otherwise  : free edge, Hadamard -> strict 0/1 superposition
    Every address is used at most once, so memory stays linear.
    """

    def __init__(self, n_cells: int = 32, seed: int = 0):
        if n_cells < 3:
            raise ValueError("n_cells must be >= 3")
        self.n_cells = int(n_cells)
        self._rng = Random(seed)
        self.site_amps: list[list[int]] = [[1, 0] for _ in range(self.n_cells)]
        self.site_scale: list[int] = [0] * self.n_cells
        self.edge_amps: list[list[int]] = [[1, 0] for _ in range(self.n_cells)]
        self.edge_scale: list[int] = [0] * self.n_cells
        self.strands: dict[int, Strand] = {}
        self.key_to_sid: dict[int, int] = {}
        self._next_sid = 0

    # ---------------------------------------------------------------- basics
    def _get_single(self, key: int) -> tuple[list[int], int]:
        i = _key_index(key)
        if _key_is_edge(key):
            return self.edge_amps[i], self.edge_scale[i]
        return self.site_amps[i], self.site_scale[i]

    def _set_single(self, key: int, amps: tuple[int, int], scale: int = 0) -> None:
        i = _key_index(key)
        pair = [int(amps[0]), int(amps[1])]
        if _key_is_edge(key):
            self.edge_amps[i] = pair
            self.edge_scale[i] = int(scale)
        else:
            self.site_amps[i] = pair
            self.site_scale[i] = int(scale)

    def _reduce_single(self, key: int) -> None:
        amps, scale = self._get_single(key)
        while scale >= 2 and amps[0] % 2 == 0 and amps[1] % 2 == 0:
            amps[0] //= 2
            amps[1] //= 2
            scale -= 2
        i = _key_index(key)
        if _key_is_edge(key):
            self.edge_scale[i] = scale
        else:
            self.site_scale[i] = scale

    def _reduce_strand(self, st: Strand) -> None:
        while st.scale >= 2 and all(x % 2 == 0 for x in st.amps):
            st.amps = [x // 2 for x in st.amps]
            st.scale -= 2

    def load_bits(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> None:
        arr = np.asarray(bits, dtype=np.int64)
        if arr.shape != (self.n_cells,):
            raise ValueError(f"expected {self.n_cells} bits, got shape {arr.shape}")
        if np.any((arr != 0) & (arr != 1)):
            raise ValueError("bits must be 0 or 1")
        self.site_amps = [[1, 0] for _ in range(self.n_cells)]
        self.site_scale = [0] * self.n_cells
        self.edge_amps = [[1, 0] for _ in range(self.n_cells)]
        self.edge_scale = [0] * self.n_cells
        for i, bit in enumerate(arr.tolist()):
            self.site_amps[i] = [1, 0] if bit == 0 else [0, 1]
        self.strands.clear()
        self.key_to_sid.clear()
        self._next_sid = 0

    def reset_edges(self) -> None:
        for i in range(self.n_cells):
            if _edge_key(i) not in self.key_to_sid:
                self.edge_amps[i] = [1, 0]
                self.edge_scale[i] = 0

    # ---------------------------------------------------------------- readout
    def _marginal_counts(self, key: int) -> tuple[int, int]:
        """(numerator for outcome 1, total) as exact integers."""
        sid = self.key_to_sid.get(key)
        if sid is None:
            amps, _ = self._get_single(key)
            return amps[1] * amps[1], amps[0] * amps[0] + amps[1] * amps[1]
        st = self.strands[sid]
        if key == st.a:
            num1 = st.amps[2] * st.amps[2] + st.amps[3] * st.amps[3]
        else:
            num1 = st.amps[1] * st.amps[1] + st.amps[3] * st.amps[3]
        return num1, st.total_sq

    def probability(self, address: float) -> Fraction:
        """Exact P(1) at an integer or half-step address (no float)."""
        return Fraction(*self._marginal_counts(_key_from_address(address, self.n_cells)))

    def prob1_permille(self, key: int, denom: int = 1000) -> int:
        num1, total = self._marginal_counts(key)
        return (num1 * denom) // total

    def bit(self, key: int) -> int:
        """Thresholded 0/1 readout using only integer comparisons."""
        num1, total = self._marginal_counts(key)
        return 1 if 2 * num1 > total else 0

    def is_superposed(self, key: int) -> bool:
        """True when both outcomes have non-zero integer amplitude."""
        num1, total = self._marginal_counts(key)
        return 0 < num1 < total

    def superposed_addresses(self) -> list[float]:
        return [
            i + 0.5
            for i in range(self.n_cells)
            if self.is_superposed(_edge_key(i))
        ]

    def strand_parity_bit(self, sid: int) -> int:
        """1 when the two endpoints are more likely equal than different."""
        st = self.strands[sid]
        same = st.amps[0] * st.amps[0] + st.amps[3] * st.amps[3]
        return 1 if 2 * same > st.total_sq else 0

    def strand_parity_permille(self, sid: int, denom: int = 1000) -> int:
        st = self.strands[sid]
        same = st.amps[0] * st.amps[0] + st.amps[3] * st.amps[3]
        return (same * denom) // st.total_sq

    def norm2_exact(self) -> Fraction:
        """Exact total norm squared (expected 2*N)."""
        total = Fraction(0)
        for i in range(self.n_cells):
            for key in (_site_key(i), _edge_key(i)):
                if key in self.key_to_sid:
                    continue
                amps, scale = self._get_single(key)
                total += Fraction(amps[0] * amps[0] + amps[1] * amps[1], 2 ** scale)
        for st in self.strands.values():
            total += Fraction(st.total_sq, 2 ** st.scale)
        return total

    def state_size(self) -> int:
        """Number of stored integer amplitudes: linear, never 2**N."""
        return 4 * self.n_cells + 4 * len(self.strands)

    def full_statevector_size(self) -> int:
        """Size of the naive 2-qubit-per-cell statevector, for comparison."""
        return 2 ** (2 * self.n_cells)

    # ---------------------------------------------------------------- gates
    def hadamard(self, key: int) -> None:
        """Integer H = [[1,1],[1,-1]] with one extra sqrt(2) scale."""
        sid = self.key_to_sid.get(key)
        if sid is None:
            amps, scale = self._get_single(key)
            a0, a1 = amps
            self._set_single(key, (a0 + a1, a0 - a1), scale + 1)
            self._reduce_single(key)
            return
        st = self.strands[sid]
        a0, a1, a2, a3 = st.amps
        if key == st.a:
            st.amps = [a0 + a2, a1 + a3, a0 - a2, a1 - a3]
        else:
            st.amps = [a0 + a1, a0 - a1, a2 + a3, a2 - a3]
        st.scale += 1
        self._reduce_strand(st)

    def pauli_x(self, key: int) -> None:
        sid = self.key_to_sid.get(key)
        if sid is None:
            amps, scale = self._get_single(key)
            self._set_single(key, (amps[1], amps[0]), scale)
            return
        st = self.strands[sid]
        a0, a1, a2, a3 = st.amps
        if key == st.a:
            st.amps = [a2, a3, a0, a1]
        else:
            st.amps = [a1, a0, a3, a2]

    def entangle_keys(self, a: int, b: int, gate: str = "cnot") -> int:
        """Merge two free addresses into one non-local strand.

        `gate="cnot"` is an integer permutation (a=control, b=target).
        `gate="cz"` flips the sign of the |11> amplitude.
        """
        if a == b:
            raise ValueError("a strand needs two distinct addresses")
        if a in self.key_to_sid or b in self.key_to_sid:
            raise ValueError("address already belongs to a strand")
        if gate not in ("cnot", "cz"):
            raise ValueError("gate must be 'cnot' or 'cz'")
        a_amps, a_scale = self._get_single(a)
        b_amps, b_scale = self._get_single(b)
        a0, a1 = a_amps
        b0, b1 = b_amps
        amps = [a0 * b0, a0 * b1, a1 * b0, a1 * b1]
        if gate == "cnot":
            amps = [amps[0], amps[1], amps[3], amps[2]]
        else:
            amps[3] = -amps[3]
        st = Strand(a, b, amps, a_scale + b_scale)
        sid = self._next_sid
        self._next_sid += 1
        self.strands[sid] = st
        self.key_to_sid[a] = sid
        self.key_to_sid[b] = sid
        self._set_single(a, (1, 0), 0)
        self._set_single(b, (1, 0), 0)
        self._reduce_strand(st)
        return sid

    def entangle(self, address_a: float, address_b: float, gate: str = "cnot") -> int:
        return self.entangle_keys(
            _key_from_address(address_a, self.n_cells),
            _key_from_address(address_b, self.n_cells),
            gate,
        )

    def weave(self) -> None:
        """Lay down the default non-local fibre pattern."""
        n = self.n_cells
        for i in range(n):
            if i % 4 == 0:
                sk, ek = _site_key(i), _edge_key(i)
                if sk not in self.key_to_sid and ek not in self.key_to_sid:
                    self.entangle_keys(sk, ek, "cnot")
            elif i % 4 == 1:
                j = (i + n // 2) % n
                if j == i:
                    continue
                ki, kj = _edge_key(i), _edge_key(j)
                if ki not in self.key_to_sid and kj not in self.key_to_sid:
                    # H only on the control -> CNOT makes a Bell pair.
                    self.hadamard(ki)
                    self.entangle_keys(ki, kj, "cnot")

    # ---------------------------------------------------------------- CA step
    def _rule110_layer(self, kind: int) -> None:
        keys = [_site_key(i) if kind == 0 else _edge_key(i) for i in range(self.n_cells)]
        bits = [self.bit(k) for k in keys]
        n = self.n_cells
        targets = [
            rule110(bits[(i - 1) % n], bits[i], bits[(i + 1) % n])
            for i in range(n)
        ]
        for i, target in enumerate(targets):
            if target != bits[i]:
                self.pauli_x(keys[i])

    def half_step(self) -> None:
        """Move free edges into strict 0/1 superpositions, then run Rule 110."""
        for i in range(self.n_cells):
            ek = _edge_key(i)
            if ek not in self.key_to_sid and not self.is_superposed(ek):
                self.hadamard(ek)
        self._rule110_layer(0)
        self._rule110_layer(1)

    def step(self, steps: int = 1) -> None:
        for _ in range(steps):
            self.half_step()

    def classical_step(self) -> list[int]:
        """Integer Rule 110 on the sites, then collapse the integer slots."""
        self._rule110_layer(0)
        return self.measure_sites()

    def weave_and_evolve(self, steps: int = 3) -> None:
        self.weave()
        for _ in range(steps):
            self.half_step()

    # ---------------------------------------------------------------- measurement
    def measure(self, key: int) -> int:
        """Collapse one address; if stranded, its distant partner collapses too."""
        sid = self.key_to_sid.get(key)
        if sid is not None:
            st = self.strands[sid]
            total = st.total_sq
            r = self._rng.randrange(total)
            cumulative = 0
            outcome = 0
            for idx, amp in enumerate(st.amps):
                cumulative += amp * amp
                if r < cumulative:
                    outcome = idx
                    break
            ba, bb = outcome >> 1, outcome & 1
            result = ba if key == st.a else bb
            del self.strands[sid]
            del self.key_to_sid[st.a]
            del self.key_to_sid[st.b]
            self._set_single(st.a, (1, 0) if ba == 0 else (0, 1), 0)
            self._set_single(st.b, (1, 0) if bb == 0 else (0, 1), 0)
            return result
        amps, _ = self._get_single(key)
        total = amps[0] * amps[0] + amps[1] * amps[1]
        r = self._rng.randrange(total)
        result = 0 if r < amps[0] * amps[0] else 1
        self._set_single(key, (1, 0) if result == 0 else (0, 1), 0)
        return result

    def measure_sites(self) -> list[int]:
        bits: list[int] = []
        for i in range(self.n_cells):
            key = _site_key(i)
            bits.append(self.measure(key))
        return bits

    def measure_edges(self) -> list[int]:
        return [self.measure(_edge_key(i)) for i in range(self.n_cells)]

    def measure_all(self) -> tuple[list[int], list[int]]:
        return self.measure_sites(), self.measure_edges()

    # ---------------------------------------------------------------- reporting
    def strand_info(self) -> list[dict[str, object]]:
        info: list[dict[str, object]] = []
        for sid in sorted(self.strands):
            st = self.strands[sid]
            aa = _key_address(st.a)
            ab = _key_address(st.b)
            info.append(
                {
                    "id": sid,
                    "a": aa,
                    "b": ab,
                    "distance": abs(aa - ab),
                    "amps": list(st.amps),
                    "scale": st.scale,
                    "parity_permille": self.strand_parity_permille(sid),
                }
            )
        return info

    def render(self) -> str:
        top = []
        bottom = []
        for i in range(self.n_cells):
            p = self.prob1_permille(_site_key(i))
            top.append(" 0 " if p <= 50 else (" 1 " if p >= 950 else " ? "))
            e = self.prob1_permille(_edge_key(i))
            bottom.append(" + " if self.is_superposed(_edge_key(i)) else (" 0 " if e <= 500 else " 1 "))
        return "sites: " + "".join(top) + "\n" + "edges: " + "".join(bottom)

    def render_strip(self) -> str:
        parts: list[str] = []
        for i in range(self.n_cells):
            sk, ek = _site_key(i), _edge_key(i)
            site = "?" if self.is_superposed(sk) else str(self.bit(sk))
            if i < self.n_cells - 1:
                edge = "R" if self.is_superposed(ek) else str(self.bit(ek))
                parts.append(f"[ {site} ]{edge}")
            else:
                parts.append(f"[ {site} ]")
        return "".join(parts)


def _key_from_address(address: float, n_cells: int) -> int:
    pos = float(address) % n_cells
    frac = pos - np.floor(pos)
    idx = int(np.floor(pos))
    if np.isclose(frac, 0.0):
        return _site_key(idx)
    if np.isclose(frac, 0.5):
        return _edge_key(idx)
    raise ValueError(f"address {address!r} is not an integer or half-step lattice slot")


class StrandReservoir:
    """Quantum reservoir using integer amplitudes and non-local strands.

    Feature layout (length 5*N):
        [0:N]        site outcome bits
        [N:2N]       edge outcome bits
        [2N:3N]      edge "both 0 and 1" bits
        [3N:4N]      strand parity bits (endpoints more likely equal)
        [4N:5N]      non-local pair XORs: site_i ^ site_i+N/2 and
                     edge_i ^ edge_i+N/2 (N/2 of each)
    """

    def __init__(self, n_cells: int = 24, steps: int = 3, seed: int = 0):
        self.n_cells = int(n_cells)
        self.steps = int(steps)
        self.seed = int(seed)

    @property
    def feature_dim(self) -> int:
        return 5 * self.n_cells

    def evolve(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> StrandLattice:
        lattice = StrandLattice(self.n_cells, seed=self.seed)
        lattice.load_bits(list(bits))
        lattice.weave_and_evolve(self.steps)
        return lattice

    def features(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        lattice = self.evolve(bits)
        n = self.n_cells
        site = np.asarray([lattice.bit(_site_key(i)) for i in range(n)], dtype=np.int8)
        edge = np.asarray([lattice.bit(_edge_key(i)) for i in range(n)], dtype=np.int8)
        both = np.asarray(
            [1 if lattice.is_superposed(_edge_key(i)) else 0 for i in range(n)],
            dtype=np.int8,
        )
        parity = np.zeros(n, dtype=np.int8)
        for sid, st in sorted(lattice.strands.items()):
            idx = min(_key_index(st.a), _key_index(st.b)) % n
            if lattice.strand_parity_bit(sid):
                parity[idx] = 1
        half = n // 2
        site_xor = np.asarray(
            [site[i] ^ site[(i + half) % n] for i in range(half)], dtype=np.int8
        )
        edge_xor = np.asarray(
            [edge[i] ^ edge[(i + half) % n] for i in range(half)], dtype=np.int8
        )
        return np.concatenate([site, edge, both, parity, site_xor, edge_xor])

    def active_features(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        return np.flatnonzero(self.features(bits)).astype(np.intp)


# ---------------------------------------------------------------------------
# Integer stabilizer core: full-length fibres, all GF(2) arithmetic
# ---------------------------------------------------------------------------
class StabilizerTableau:
    """Aaronson-Gottesman stabilizer tableau with a Z-then-X convention.

    Row i represents the Pauli Z^z X^x with sign r (r=1 -> -1).  All state is
    two bitmask arrays plus a phase bit array: O(Q^2) bits for Q qubits, not
    2^Q amplitudes.  Only integer XOR/AND/popcount operations are used.
    """

    def __init__(self, n_qubits: int):
        self.n = int(n_qubits)
        self.x = [0] * (2 * self.n)
        self.z = [0] * (2 * self.n)
        self.r = [0] * (2 * self.n)
        for i in range(self.n):
            self.x[i] = 1 << i
            self.z[self.n + i] = 1 << i

    def clone(self) -> "StabilizerTableau":
        out = StabilizerTableau(self.n)
        out.x = self.x[:]
        out.z = self.z[:]
        out.r = self.r[:]
        return out

    def _rowsum(self, i: int, j: int) -> None:
        """Row i *= Row j (Z-then-X multiplication phase)."""
        xi, zi, ri = self.x[i], self.z[i], self.r[i]
        xj, zj, rj = self.x[j], self.z[j], self.r[j]
        self.r[i] = ri ^ rj ^ ((xi & zj).bit_count() & 1)
        self.x[i] = xi ^ xj
        self.z[i] = zi ^ zj

    def h(self, q: int) -> None:
        b = 1 << q
        for i in range(2 * self.n):
            xi = (self.x[i] >> q) & 1
            zi = (self.z[i] >> q) & 1
            if xi and zi:
                self.r[i] ^= 1
            if xi != zi:
                self.x[i] ^= b
                self.z[i] ^= b

    def xgate(self, q: int) -> None:
        for i in range(2 * self.n):
            if (self.z[i] >> q) & 1:
                self.r[i] ^= 1

    def zgate(self, q: int) -> None:
        for i in range(2 * self.n):
            if (self.x[i] >> q) & 1:
                self.r[i] ^= 1

    def cnot(self, c: int, t: int) -> None:
        if c == t:
            return
        bc = 1 << c
        bt = 1 << t
        for i in range(2 * self.n):
            xc = (self.x[i] >> c) & 1
            zt = (self.z[i] >> t) & 1
            if xc:
                self.x[i] ^= bt
            if zt:
                self.z[i] ^= bc

    def is_deterministic(self, q: int) -> bool:
        for i in range(self.n, 2 * self.n):
            if (self.x[i] >> q) & 1:
                return False
        return True

    def deterministic_bit(self, q: int) -> int | None:
        """Exact Z outcome when deterministic, else None."""
        rows = range(self.n, 2 * self.n)
        for i in rows:
            if (self.x[i] >> q) & 1:
                return None
        # Solve sum c_i * row_i = Z_q over GF(2).
        eqs: list[tuple[int, int]] = []
        row_list = list(rows)
        for b in range(self.n):
            mx = 0
            mz = 0
            for j, i in enumerate(row_list):
                if (self.x[i] >> b) & 1:
                    mx |= 1 << j
                if (self.z[i] >> b) & 1:
                    mz |= 1 << j
            eqs.append((mx, 0))
            eqs.append((mz, 1 if b == q else 0))
        basis: dict[int, tuple[int, int]] = {}
        for mask, rhs in eqs:
            while mask:
                p = (mask & -mask).bit_length() - 1
                if p in basis:
                    bm, br = basis[p]
                    mask ^= bm
                    rhs ^= br
                else:
                    basis[p] = (mask, rhs)
                    break
            if mask == 0 and rhs:
                return None
        c = 0
        for p in sorted(basis, reverse=True):
            mask, rhs = basis[p]
            val = rhs ^ ((mask & ~(1 << p) & c).bit_count() & 1)
            if val:
                c |= 1 << p
        phase = 0
        xacc = 0
        zacc = 0
        for j, i in enumerate(row_list):
            if (c >> j) & 1:
                phase ^= self.r[i] ^ ((xacc & self.z[i]).bit_count() & 1)
                xacc ^= self.x[i]
                zacc ^= self.z[i]
        if xacc != 0 or zacc != (1 << q):
            return None
        return phase

    def measure(self, q: int, rng: Random) -> int:
        p = -1
        for i in range(self.n, 2 * self.n):
            if (self.x[i] >> q) & 1:
                p = i
                break
        if p == -1:
            bit = self.deterministic_bit(q)
            if bit is None:  # pragma: no cover - defensive
                raise RuntimeError("stabilizer inconsistency while measuring")
            return bit
        out = rng.randrange(2)
        for i in range(2 * self.n):
            if i != p and ((self.x[i] >> q) & 1):
                self._rowsum(i, p)
        b = 1 << q
        self.x[p] = 0
        self.z[p] = b
        self.r[p] = out
        for i in range(self.n, 2 * self.n):
            if i != p and ((self.x[i] >> q) & 1):
                self._rowsum(i, p)
        return out


# ---------------------------------------------------------------------------
# Full-length fibre lattice
# ---------------------------------------------------------------------------
class FiberLattice:
    """Flat 1-D lattice woven by full-length entangled fibres.

    Flat index q runs over 2*N qubits:
        q even -> integer site   q/2
        q odd  -> half-step edge (q-1)/2

    A fibre f is the stride-F thread q = f, f+F, f+2F, ... through the whole
    lattice.  H on every edge slot creates 0/1 superpositions; CNOT along each
    thread entangles the full length.  A 1 at an address is a plucked string
    excitation, a 0 is at rest.

    All state is a stabilizer tableau: O(N^2) bits, never 2^(2N) amplitudes.
    Index conversions (`address_of`, `fiber_positions`, `flat_2d`) let the flat
    array be viewed as any 2-D shape without copying.
    """

    def __init__(self, n_cells: int = 32, n_fibers: int = 5, seed: int = 0):
        if n_cells < 2:
            raise ValueError("n_cells must be >= 2")
        self.n_cells = int(n_cells)
        self.n_qubits = 2 * self.n_cells
        self.n_fibers = max(1, min(int(n_fibers), self.n_qubits))
        self.tableau = StabilizerTableau(self.n_qubits)
        self._rng = Random(seed)

    # ---------------------------------------------------------------- indexing
    def address_of(self, q: int) -> float:
        """Flat index -> lattice address (integer site or half-step edge)."""
        q %= self.n_qubits
        return float(q // 2) if q % 2 == 0 else q // 2 + 0.5

    def key_of(self, address: float) -> int:
        """Lattice address -> flat index."""
        return _key_from_address(address, self.n_cells)

    def fiber_of(self, q: int) -> int:
        return q % self.n_fibers

    def fiber_position(self, q: int) -> int:
        return q // self.n_fibers

    def fiber_qubits(self, fiber: int) -> list[int]:
        return list(range(fiber % self.n_fibers, self.n_qubits, self.n_fibers))

    def flat_2d(self, q: int, columns: int) -> tuple[int, int]:
        """Index math to view the flat 1-D array as a 2-D grid."""
        return divmod(q % self.n_qubits, columns)

    def fiber_layout(self) -> list[list[float]]:
        return [[self.address_of(q) for q in self.fiber_qubits(f)] for f in range(self.n_fibers)]

    # ---------------------------------------------------------------- state
    def load_bits(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> None:
        arr = np.asarray(bits, dtype=np.int64)
        if arr.shape != (self.n_cells,):
            raise ValueError(f"expected {self.n_cells} bits, got shape {arr.shape}")
        if np.any((arr != 0) & (arr != 1)):
            raise ValueError("bits must be 0 or 1")
        self.tableau = StabilizerTableau(self.n_qubits)
        for i, bit in enumerate(arr.tolist()):
            if bit:
                self.tableau.xgate(2 * i)

    def pluck(self, address: float) -> None:
        """Flip an excitation at an address (X gate)."""
        self.tableau.xgate(self.key_of(address))

    def weave(self) -> None:
        """Lay the full-length fibres and entangle each thread."""
        # Half-step edges become both 0 and 1.
        for q in range(1, self.n_qubits, 2):
            self.tableau.h(q)
        # Entangle the whole length of every fibre with a common anchor.
        anchors: list[int] = []
        for f in range(self.n_fibers):
            qs = self.fiber_qubits(f)
            if len(qs) < 2:
                continue
            edge_anchor = next((q for q in qs if q % 2 == 1), None)
            anchor = edge_anchor if edge_anchor is not None else qs[0]
            anchors.append(anchor)
            for q in qs:
                if q != anchor:
                    self.tableau.cnot(anchor, q)
            # Neighbouring weave gives the fibre local tension as well.
            for a, b in zip(qs, qs[1:]):
                self.tableau.cnot(a, b)
        # Cross-weave the fibres into one cloth.
        if len(anchors) > 1:
            for a, b in zip(anchors, anchors[1:]):
                self.tableau.cnot(a, b)

    def _rule90_mix(self) -> None:
        """Clifford XOR mixing: neighbour excitations scatter into each slot."""
        n = self.n_qubits
        for q in range(n):
            self.tableau.cnot((q - 1) % n, q)
            self.tableau.cnot((q + 1) % n, q)

    def _rule110_excitations(self) -> None:
        """Rule 110 on thresholded excitation bits along the flat lattice."""
        n = self.n_qubits
        bits = [0] * n
        for q in range(n):
            bit = self.tableau.deterministic_bit(q)
            bits[q] = 0 if bit is None else bit
        for q in range(n):
            target = rule110(bits[(q - 1) % n], bits[q], bits[(q + 1) % n])
            if target != bits[q]:
                self.tableau.xgate(q)

    def step(self, steps: int = 1, rule110_mode: bool = False) -> None:
        for _ in range(steps):
            for q in range(1, self.n_qubits, 2):
                self.tableau.h(q)
            for f in range(self.n_fibers):
                qs = self.fiber_qubits(f)
                for a, b in zip(qs, qs[1:]):
                    self.tableau.cnot(a, b)
            if rule110_mode:
                self._rule110_excitations()
            else:
                self._rule90_mix()

    def weave_and_evolve(self, steps: int = 2, rule110_mode: bool = False) -> None:
        self.weave()
        self.step(steps, rule110_mode=rule110_mode)

    # ---------------------------------------------------------------- readout
    def deterministic_bit(self, q: int) -> int | None:
        return self.tableau.deterministic_bit(q)

    def p1_code(self, q: int) -> int:
        """0 -> definite 0, 1 -> definite 1, 2 -> both (P=1/2)."""
        bit = self.tableau.deterministic_bit(q)
        return 2 if bit is None else bit

    def is_superposed(self, q: int) -> bool:
        return not self.tableau.is_deterministic(q)

    def sample(self, rng: Random | None = None) -> list[int]:
        """Collapse every address to a plucked (1) / rest (0) bit."""
        r = rng if rng is not None else self._rng
        return [self.tableau.measure(q, r) for q in range(self.n_qubits)]

    def sample_sites(self, rng: Random | None = None) -> list[int]:
        r = rng if rng is not None else self._rng
        return [self.tableau.measure(2 * i, r) for i in range(self.n_cells)]

    def sample_edges(self, rng: Random | None = None) -> list[int]:
        r = rng if rng is not None else self._rng
        return [self.tableau.measure(2 * i + 1, r) for i in range(self.n_cells)]

    def fiber_parities(self, bits: list[int]) -> list[int]:
        out = []
        for f in range(self.n_fibers):
            parity = 0
            for q in self.fiber_qubits(f):
                parity ^= bits[q]
            out.append(parity)
        return out

    def state_size(self) -> int:
        return 6 * self.n_qubits

    def full_statevector_size(self) -> int:
        return 2 ** self.n_qubits

    def render_strip(self) -> str:
        parts: list[str] = []
        for i in range(self.n_cells):
            sq, eq = 2 * i, 2 * i + 1
            site = "?" if self.is_superposed(sq) else str(self.deterministic_bit(sq))
            if i < self.n_cells - 1:
                edge = "R" if self.is_superposed(eq) else str(self.deterministic_bit(eq))
                parts.append(f"[ {site} ]{edge}")
            else:
                parts.append(f"[ {site} ]")
        return "".join(parts)

    def render_2d(self, columns: int = 8) -> str:
        """View the flat array as a 2-D grid using pure index math."""
        rows: list[str] = []
        for start in range(0, self.n_qubits, columns):
            cells = []
            for q in range(start, min(start + columns, self.n_qubits)):
                code = self.p1_code(q)
                glyph = "R" if code == 2 else str(code)
                cells.append(f"{q}:{glyph}")
            rows.append(" ".join(cells))
        return "\n".join(rows)


class FiberReservoir:
    """Full-length fibre reservoir -> integer perceptron features.

    Feature layout (length 4*N + F):
        [0:N]                  sampled site excitations
        [N:2N]                 sampled edge excitations
        [2N:3N]                edge "both" flags (non-deterministic half-step slots)
        [3N:3N+N/2]            non-local site XORs site_i ^ site_i+N/2
        [3N+N/2:4N]            non-local edge XORs edge_i ^ edge_i+N/2
        [4N:4N+F]              full-length fibre parities
    """

    def __init__(
        self,
        n_cells: int = 24,
        step_count: int = 2,
        seed: int = 0,
        n_fibers: int = 5,
        rule110: bool = False,
    ):
        self.n_cells = int(n_cells)
        self.steps = int(step_count)
        self.seed = int(seed)
        self.n_fibers = max(1, min(int(n_fibers), 2 * self.n_cells))
        self.rule110 = bool(rule110)

    @property
    def feature_dim(self) -> int:
        return 4 * self.n_cells + self.n_fibers

    def evolve(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> FiberLattice:
        lattice = FiberLattice(self.n_cells, self.n_fibers, seed=self.seed)
        lattice.load_bits(list(bits))
        lattice.weave_and_evolve(self.steps, rule110_mode=self.rule110)
        return lattice

    def features(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        lattice = self.evolve(bits)
        n = self.n_cells
        edge_both = [1 if lattice.is_superposed(2 * i + 1) else 0 for i in range(n)]
        # Deterministic sample seed: same input -> same excitation pattern.
        h = 1469598103934665603
        for b in bits:
            h = ((h ^ int(b)) * 1099511628211) & _MASK64
        rng = Random(self.seed ^ h)
        sampled = lattice.sample(rng)
        site = np.asarray([sampled[2 * i] for i in range(n)], dtype=np.int8)
        edge = np.asarray([sampled[2 * i + 1] for i in range(n)], dtype=np.int8)
        half = n // 2
        site_xor = np.asarray(
            [site[i] ^ site[(i + half) % n] for i in range(half)], dtype=np.int8
        )
        edge_xor = np.asarray(
            [edge[i] ^ edge[(i + half) % n] for i in range(half)], dtype=np.int8
        )
        fiber = np.asarray(lattice.fiber_parities(sampled), dtype=np.int8)
        return np.concatenate(
            [site, edge, np.asarray(edge_both, dtype=np.int8), site_xor, edge_xor, fiber]
        )

    def active_features(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        return np.flatnonzero(self.features(bits)).astype(np.intp)


# ---------------------------------------------------------------------------
# Binary integer perceptron (the ca110_xor.py experiment, quantum version)
# ---------------------------------------------------------------------------
class IntegerPerceptron:
    """Classic mistake-driven integer perceptron with clipped int weights."""

    def __init__(self, n_features: int, limit: int = 4096):
        self.w = np.zeros(n_features, dtype=np.int32)
        self.bias = 0
        self.limit = int(limit)

    def score(self, active: np.ndarray) -> int:
        return int(self.bias + (int(np.sum(self.w[active])) if len(active) else 0))

    def predict(self, active: np.ndarray) -> int:
        return 1 if self.score(active) > 0 else 0

    def train_step(self, active: np.ndarray, target: int, step: int = 1) -> bool:
        pred = self.predict(active)
        if pred == target:
            return False
        sign = step if target == 1 else -step
        if len(active):
            self.w[active] = np.clip(self.w[active] + sign, -self.limit, self.limit)
        self.bias = int(np.clip(self.bias + sign, -self.limit, self.limit))
        return True

    def train(self, data: list[tuple[np.ndarray, int]], epochs: int = 100) -> int | None:
        for epoch in range(1, epochs + 1):
            errors = 0
            for active, target in data:
                errors += int(self.train_step(active, target))
            if errors == 0:
                return epoch
        return None


# ---------------------------------------------------------------------------
# Byte-level quantum CA perceptron language model
# ---------------------------------------------------------------------------
NUM_CLASSES = 97  # 0 = <eos>, 1 = '\n', 2..96 = printable ASCII 32..126
EOS_BYTE = 3
W_LIMIT = 4096

BYTE_TO_CLS = [-1] * 256
CLS_TO_BYTE = [0] * NUM_CLASSES
BYTE_TO_CLS[EOS_BYTE] = 0
CLS_TO_BYTE[0] = EOS_BYTE
BYTE_TO_CLS[10] = 1
CLS_TO_BYTE[1] = 10
for _b in range(32, 127):
    _c = 2 + (_b - 32)
    BYTE_TO_CLS[_b] = _c
    CLS_TO_BYTE[_c] = _b

_MASK64 = (1 << 64) - 1


def _fnv1a(data: bytes) -> int:
    h = 1469598103934665603
    for byte in data:
        h ^= byte
        h = (h * 1099511628211) & _MASK64
    return h


class QCAPerceptronLM:
    """Byte LM whose cortical columns read a simulated quantum Rule 110 CA.

    Each byte position builds several QCA rows from different suffix windows,
    routes each row to a sparse column by hashing its active quantum features,
    and scores all 97 byte classes with int16 perceptrons.  Learning is the
    exact `ca110_perceptron.py` / `ca110_xor.py` mistake-driven integer rule:
    `if pred != gold: w[gold] += x; w[pred] -= x`.
    """

    def __init__(
        self,
        n_cells: int = 32,
        num_cols: int = 512,
        num_scales: int = 4,
        qca_steps: int = 3,
        seed: int = 0,
        backend: str = "fiber",
        n_fibers: int = 5,
        fiber_rule110: bool = False,
    ):
        if n_cells < 3:
            raise ValueError("n_cells must be >= 3")
        if backend not in ("fiber", "strand", "complex"):
            raise ValueError("backend must be 'fiber', 'strand' or 'complex'")
        self.n_cells = int(n_cells)
        self.num_cols = int(num_cols)
        self.num_scales = int(num_scales)
        self.qca_steps = int(qca_steps)
        self.seed = int(seed)
        self.backend = backend
        self.n_fibers = max(1, min(int(n_fibers), 2 * self.n_cells))
        self.fiber_rule110 = bool(fiber_rule110)
        if backend == "fiber":
            self.reservoir = FiberReservoir(
                self.n_cells, self.qca_steps, self.seed, self.n_fibers, self.fiber_rule110
            )
        elif backend == "strand":
            self.reservoir = StrandReservoir(self.n_cells, self.qca_steps, self.seed)
        else:
            self.reservoir = QuantumReservoir(self.n_cells, self.qca_steps, self.seed)
        self.feature_dim = self.reservoir.feature_dim
        self.w = np.zeros(
            (self.num_scales, self.num_cols, NUM_CLASSES, self.feature_dim),
            dtype=np.int16,
        )
        self.b = np.zeros((self.num_scales, self.num_cols, NUM_CLASSES), dtype=np.int16)
        self._active_cols: list[set[int]] = [set() for _ in range(self.num_scales)]
        self._feature_cache: dict[tuple[int, bytes], np.ndarray] = {}
        self.scale_gains = (1, 2, 3, 4)

    @property
    def nbytes(self) -> int:
        return int(self.w.nbytes + self.b.nbytes)

    # ---------------------------------------------------------------- hashing
    def _seed_bits(self, data: bytes, salt: int) -> list[int]:
        """Deterministic N-cell bit pattern from a byte window + scale salt."""
        h = _fnv1a(data + bytes([salt & 0xFF, (salt >> 8) & 0xFF]))
        x = h or 0x9E3779B97F4A7C15
        bits: list[int] = []
        raw: list[int] = []
        for byte in data:
            raw.extend((byte >> k) & 1 for k in range(8))
        for i in range(self.n_cells):
            x ^= (x << 13) & _MASK64
            x ^= x >> 7
            x ^= (x << 17) & _MASK64
            bit = x & 1
            if i < len(raw):
                bit ^= raw[i]
            bits.append(bit)
        return bits

    def _route(self, scale: int, active: np.ndarray) -> int:
        h = 1469598103934665603 ^ (scale * 0x9E3779B97F4A7C15)
        for idx in active:
            h ^= int(idx) + 0x9E3779B97F4A7C15 + ((h << 6) & _MASK64) + (h >> 2)
            h &= _MASK64
        return h % self.num_cols

    # ---------------------------------------------------------------- rows
    def _scale_payload(
        self,
        buf: bytearray,
        scale: int,
        prev1_ca: int,
        cur_ca: int,
        prompt_bytes: bytes,
    ) -> tuple[bytes, int]:
        if scale == 0:
            return bytes(buf[-2:]), scale
        if scale == 1:
            return bytes(buf[-5:]), scale
        if scale == 2:
            return bytes(buf[-8:]), scale
        # Scale 3: prompt identity + previous word hash + current word prefix hash.
        # (Scale 0-2 only see the suffix, so without the prompt every question
        # would route to the same columns at the start of the answer.)
        return (
            prompt_bytes[-12:]
            + int(prev1_ca & _MASK64).to_bytes(8, "little")
            + int(cur_ca & _MASK64).to_bytes(8, "little")
        ), scale

    def _rows(
        self,
        buf: bytearray,
        prev1_ca: int,
        cur_ca: int,
        prompt_bytes: bytes = b"",
    ) -> list[tuple[int, np.ndarray]]:
        rows: list[tuple[int, np.ndarray]] = []
        for scale in range(self.num_scales):
            payload, salt = self._scale_payload(buf, scale, prev1_ca, cur_ca, prompt_bytes)
            cache_key = (scale, payload)
            active = self._feature_cache.get(cache_key)
            if active is None:
                bits = self._seed_bits(payload, salt)
                active = self.reservoir.active_features(bits)
                self._feature_cache[cache_key] = active
            rows.append((self._route(scale, active), active))
        return rows

    # ---------------------------------------------------------------- scoring
    def score_all_bytes(self, rows: list[tuple[int, np.ndarray]]) -> np.ndarray:
        scores = np.zeros(NUM_CLASSES, dtype=np.int32)
        for scale, (col, active) in enumerate(rows):
            g = self.scale_gains[scale] if scale < len(self.scale_gains) else 1
            if not g or col not in self._active_cols[scale] or not len(active):
                continue
            col_scores = self.b[scale, col].astype(np.int32)
            col_scores += self.w[scale, col][:, active].sum(axis=1, dtype=np.int32)
            scores += g * col_scores
        return scores

    def perceptron_update(
        self,
        rows: list[tuple[int, np.ndarray]],
        gold_cls: int,
        pred_cls: int,
        step: int = 1,
    ) -> None:
        """Exact integer perceptron update, clipped to int16 range."""
        for scale, (col, active) in enumerate(rows):
            self._active_cols[scale].add(col)
            gb = int(self.b[scale, col, gold_cls]) + step
            self.b[scale, col, gold_cls] = int(np.clip(gb, -W_LIMIT, W_LIMIT))
            if len(active):
                wg = self.w[scale, col, gold_cls, active].astype(np.int32) + step
                self.w[scale, col, gold_cls, active] = np.clip(wg, -W_LIMIT, W_LIMIT)
            if pred_cls != gold_cls and 0 <= pred_cls < NUM_CLASSES:
                pb = int(self.b[scale, col, pred_cls]) - step
                self.b[scale, col, pred_cls] = int(np.clip(pb, -W_LIMIT, W_LIMIT))
                if len(active):
                    wp = self.w[scale, col, pred_cls, active].astype(np.int32) - step
                    self.w[scale, col, pred_cls, active] = np.clip(wp, -W_LIMIT, W_LIMIT)

    # ---------------------------------------------------------------- training
    def train_pair(self, prompt: str, response: str, step: int = 1) -> tuple[int, int]:
        context = f"Human: {prompt}\nAssistant: ".encode("ascii", errors="ignore")
        prompt_bytes = prompt.encode("ascii", errors="ignore")
        target_bytes = response.encode("ascii", errors="ignore") + bytes([EOS_BYTE])
        buf = bytearray(context)
        cur_word = bytearray()
        prev1_ca = _fnv1a(b"assistant")
        hits = total = 0
        for target_b in target_bytes:
            gold_cls = BYTE_TO_CLS[target_b]
            if gold_cls < 0:
                continue
            cur_ca = _fnv1a(bytes(cur_word).lower()) if cur_word else 0
            rows = self._rows(buf, prev1_ca, cur_ca, prompt_bytes)
            scores = self.score_all_bytes(rows)
            pred_cls = int(np.argmax(scores))
            total += 1
            if pred_cls == gold_cls:
                hits += 1
                gold_score = int(scores[gold_cls])
                scores[gold_cls] = -10_000_000
                runner_up = int(np.argmax(scores))
                if gold_score - int(scores[runner_up]) < 16:
                    self.perceptron_update(rows, gold_cls, runner_up, step=step)
            else:
                self.perceptron_update(rows, gold_cls, pred_cls, step=step)
            buf.append(target_b)
            if 65 <= target_b <= 90 or 97 <= target_b <= 122 or 48 <= target_b <= 57:
                cur_word.append(target_b)
            elif cur_word:
                prev1_ca = _fnv1a(bytes(cur_word).lower())
                cur_word.clear()
        return hits, total

    def train(self, corpus: list[tuple[str, str]], epochs: int = 1) -> list[dict[str, int]]:
        logs: list[dict[str, int]] = []
        for epoch in range(1, epochs + 1):
            ok = total = 0
            for prompt, response in corpus:
                h, t = self.train_pair(prompt, response, step=1)
                ok += h
                total += t
            pct = (ok * 100) // max(1, total)
            logs.append({"epoch": epoch, "byte_hits": ok, "byte_total": total, "byte_acc_pct": pct})
        return logs

    # ---------------------------------------------------------------- generation
    def generate(self, prompt: str, max_bytes: int = 160, seed_text: str = "") -> tuple[str, bool]:
        context = f"Human: {prompt}\nAssistant: ".encode("ascii", errors="ignore")
        prompt_bytes = prompt.encode("ascii", errors="ignore")
        buf = bytearray(context)
        out = bytearray(seed_text.encode("ascii", errors="ignore"))
        buf.extend(out)
        cur_word = bytearray(out)
        prev1_ca = _fnv1a(b"assistant")
        stopped_eos = False
        for step_i in range(max_bytes):
            cur_ca = _fnv1a(bytes(cur_word).lower()) if cur_word else 0
            rows = self._rows(buf, prev1_ca, cur_ca, prompt_bytes)
            scores = self.score_all_bytes(rows)
            if step_i < 5:
                scores[0] = -10_000_000
            pred_cls = int(np.argmax(scores))
            next_b = CLS_TO_BYTE[pred_cls]
            if next_b == EOS_BYTE:
                stopped_eos = True
                break
            out.append(next_b)
            buf.append(next_b)
            if 65 <= next_b <= 90 or 97 <= next_b <= 122 or 48 <= next_b <= 57:
                cur_word.append(next_b)
            elif cur_word:
                prev1_ca = _fnv1a(bytes(cur_word).lower())
                cur_word.clear()
        return out.decode("ascii", errors="ignore").strip(), stopped_eos

    # ---------------------------------------------------------------- checkpoint
    def save_sparse(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {
            "meta": np.asarray(
                [
                    self.num_scales,
                    self.num_cols,
                    NUM_CLASSES,
                    self.n_cells,
                    self.qca_steps,
                    self.seed,
                    {"complex": 0, "strand": 1, "fiber": 2}[self.backend],
                    self.n_fibers,
                    1 if getattr(self, "fiber_rule110", False) else 0,
                ],
                dtype=np.int64,
            )
        }
        for s in range(self.num_scales):
            cols = sorted(self._active_cols[s])
            arrays[f"s{s}_cols"] = np.asarray(cols, dtype=np.int32)
            arrays[f"s{s}_w"] = (
                self.w[s, cols] if cols else np.zeros((0, NUM_CLASSES, self.feature_dim), dtype=np.int16)
            )
            arrays[f"s{s}_b"] = self.b[s, cols] if cols else np.zeros((0, NUM_CLASSES), dtype=np.int16)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)

    @classmethod
    def load_sparse(cls, path: Path) -> "QCAPerceptronLM":
        with np.load(path, allow_pickle=False) as arc:
            meta = arc["meta"]
            code = int(meta[6]) if len(meta) > 6 else 0
            backend = {0: "complex", 1: "strand", 2: "fiber"}.get(code, "fiber")
            n_fibers = int(meta[7]) if len(meta) > 7 else 4
            fiber_rule110 = bool(int(meta[8])) if len(meta) > 8 else False
            lm = cls(
                n_cells=int(meta[3]),
                num_cols=int(meta[1]),
                num_scales=int(meta[0]),
                qca_steps=int(meta[4]),
                seed=int(meta[5]),
                backend=backend,
                n_fibers=n_fibers,
                fiber_rule110=fiber_rule110,
            )
            for s in range(lm.num_scales):
                cols = arc[f"s{s}_cols"]
                if len(cols):
                    lm.w[s, cols] = arc[f"s{s}_w"]
                    lm.b[s, cols] = arc[f"s{s}_b"]
                    lm._active_cols[s].update(int(c) for c in cols)
            return lm


# ---------------------------------------------------------------------------
# Upgraded Simulated Quantum Pure-Integer CA Neuron & Half-Step Fiber Lattice
# ---------------------------------------------------------------------------
# Pure-integer (zero-float) quantum neuron and interwoven fiber CA supporting:
#   1. Native uncertainty & confidence scoring [0..1024] via half-step edges
#   2. Parallel multi-fiber feature-combination search (constructive/destructive
#      integer interference across interwoven fiber strands)
#   3. Tri-state missing-data placement (0, 1, MISSING=-1) onto half-step edges
#      and entanglement-based retrieval/imputation
#   4. Half-step edge tunneling to escape local minima during integer training

HALF_STEP = 2
MISSING_BIT = -1


def _splitmix64_int(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


class HalfStepFiberLattice:
    """Pure-integer 1-D interwoven fiber QCA with exact half-step superposition.

    Every integer site `i` and half-step edge `i+0.5` carries exact integer
    amplitudes `(a0, a1)` representing `|0>` and `|1>` without floats.
    Probabilities, coherence, and confidence are exact integer ratios on
    [0..1024]:
        p1_1024    = (1024 * a1*a1) // (a0*a0 + a1*a1)
        coh_1024   = (2048 * abs(a0*a1)) // (a0*a0 + a1*a1)
        conf_1024  = 1024 - coh_1024  (0 = maximal half-step superposition,
                                       1024 = definite collapsed 0 or 1)

    Missing/ambiguous inputs (`-1`) are placed directly onto the half-step
    superposition state `(16, 16)` (conf=0) and resolved via interwoven fiber
    interference from known neighbours and non-local entangled partners.
    """

    STRIDES = (1, 3, 7, 13, 29)

    def __init__(self, n_cells: int = 64, n_fibers: int = 5, seed: int = 0):
        if n_cells < 4:
            raise ValueError("n_cells must be >= 4")
        self.n_cells = int(n_cells)
        self.n_fibers = max(1, min(int(n_fibers), len(self.STRIDES)))
        self.seed = int(seed)
        self.site_a0: list[int] = [16] * self.n_cells
        self.site_a1: list[int] = [0] * self.n_cells
        self.edge_a0: list[int] = [16] * self.n_cells
        self.edge_a1: list[int] = [0] * self.n_cells
        self.missing_mask: list[bool] = [False] * self.n_cells

    @staticmethod
    def _norm_reduce(a0: int, a1: int) -> tuple[int, int]:
        """Keep exact integer amplitude scale bounded without floats."""
        m = max(abs(a0), abs(a1))
        while m > 256:
            a0 = (a0 + (1 if a0 > 0 else -1 if a0 < 0 else 0)) >> 1
            a1 = (a1 + (1 if a1 > 0 else -1 if a1 < 0 else 0)) >> 1
            m = max(abs(a0), abs(a1))
        if a0 == 0 and a1 == 0:
            return 16, 16
        return a0, a1

    @staticmethod
    def _metrics(a0: int, a1: int) -> tuple[int, int, int]:
        """Return exact integer (p1_1024, coh_1024, conf_1024)."""
        n0 = a0 * a0
        n1 = a1 * a1
        tot = n0 + n1
        if tot == 0:
            return 512, 1024, 0
        p1 = (1024 * n1) // tot
        coh = (2048 * abs(a0 * a1)) // tot
        conf = max(0, min(1024, 1024 - coh))
        return p1, coh, conf

    def load_tristate(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> None:
        """Load 0 (definite 0), 1 (definite 1), or -1 (missing -> half-step)."""
        if len(bits) != self.n_cells:
            raise ValueError(f"expected {self.n_cells} entries, got {len(bits)}")
        for i, b in enumerate(bits):
            v = int(b)
            if v == 0:
                self.site_a0[i], self.site_a1[i] = 16, 0
                self.edge_a0[i], self.edge_a1[i] = 16, 0
                self.missing_mask[i] = False
            elif v == 1:
                self.site_a0[i], self.site_a1[i] = 0, 16
                self.edge_a0[i], self.edge_a1[i] = 0, 16
                self.missing_mask[i] = False
            elif v == MISSING_BIT or v == HALF_STEP:
                # Place missing/ambiguous input directly onto the half-step edge
                self.site_a0[i], self.site_a1[i] = 16, 16
                self.edge_a0[i], self.edge_a1[i] = 16, 16
                self.missing_mask[i] = True
            else:
                raise ValueError(f"tristate value must be 0, 1, or -1; got {v}")

    def load_bits(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> None:
        self.load_tristate(bits)

    def half_step_weave(self) -> None:
        """Spread site amplitudes onto half-step edges via interwoven fibers."""
        n = self.n_cells
        confs = [self._metrics(self.site_a0[k], self.site_a1[k])[2] for k in range(n)]
        new_e0 = [0] * n
        new_e1 = [0] * n
        for i in range(n):
            j = (i + 1) % n
            # Local half-step beam-splitter coupling sites i and i+1 (confidence-weighted)
            wi = 1 + (confs[i] >> 7)
            wj = 1 + (confs[j] >> 7)
            e0 = wi * self.site_a0[i] + wj * self.site_a0[j] + (self.edge_a0[i] >> 1)
            e1 = wi * self.site_a1[i] + wj * self.site_a1[j] + (self.edge_a1[i] >> 1)
            # Interwoven non-local fiber coupling across multiple coprime strides
            for f in range(self.n_fibers):
                stride = self.STRIDES[f]
                src = (i - stride) % n
                dst = (i + stride) % n
                w_sd = (confs[src] + confs[dst]) >> 9  # 0..4, higher for definite partners
                if self.missing_mask[i] or self.missing_mask[j]:
                    # Missing-data half-step edges pull constructively from nearer confident fibers
                    scale_shift = 2 + f
                    e0 += (w_sd * (self.site_a0[src] + self.site_a0[dst])) >> scale_shift
                    e1 += (w_sd * (self.site_a1[src] + self.site_a1[dst])) >> scale_shift
                elif (f + i) & 1:
                    e0 += (self.site_a0[src] + self.site_a0[dst]) >> 2
                    e1 += (self.site_a1[src] + self.site_a1[dst]) >> 2
                else:
                    # Entangled parity coupling (XOR-like interference)
                    same = (self.site_a0[src] * self.site_a0[dst]
                            + self.site_a1[src] * self.site_a1[dst]) >> 5
                    diff = (self.site_a0[src] * self.site_a1[dst]
                            + self.site_a1[src] * self.site_a0[dst]) >> 5
                    e0 += same
                    e1 += diff
            new_e0[i], new_e1[i] = self._norm_reduce(e0, e1)
        self.edge_a0 = new_e0
        self.edge_a1 = new_e1

    def rule110_interference_step(self) -> None:
        """Pure-integer quantum Rule-110 update preserving half-step uncertainty."""
        n = self.n_cells
        next_s0 = [0] * n
        next_s1 = [0] * n
        for i in range(n):
            l = (i - 1) % n
            r = (i + 1) % n
            pl, _, cl = self._metrics(self.site_a0[l], self.site_a1[l])
            pc, _, cc = self._metrics(self.site_a0[i], self.site_a1[i])
            pr, _, cr = self._metrics(self.site_a0[r], self.site_a1[r])
            # Exact integer multilinear Rule 110 expectation on [0..1024]:
            # R110(l,c,r) = c + r - c*r - l*c*r  (on {0,1})
            # Let's compute exact scaled sum over all 8 truth-table rows in int64:
            p1_num = 0
            for (bl, bc, br), out in RULE110_TABLE.items():
                if not out:
                    continue
                wl = pl if bl else (1024 - pl)
                wc = pc if bc else (1024 - pc)
                wr = pr if br else (1024 - pr)
                p1_num += (wl * wc * wr) >> 20  # exact in [0..1024]
            # Blend with half-step edge amplitude to retain coherent superposition
            e_p1, _, _ = self._metrics(self.edge_a0[i], self.edge_a1[i])
            if self.missing_mask[i]:
                # Missing sites evolve from surrounding half-step fiber edges
                # while keeping a half-step uncertainty floor so imputed bits
                # honestly report lower confidence than observed definite bits.
                a0 = ((self.edge_a0[i] + self.edge_a0[l]) >> 1) + 8
                a1 = ((self.edge_a1[i] + self.edge_a1[l]) >> 1) + 8
            else:
                # Definite sites follow Rule 110 + weak edge back-action
                mix1 = (3 * p1_num + e_p1) >> 2
                mix0 = 1024 - mix1
                a0 = max(0, mix0 >> 3)
                a1 = max(0, mix1 >> 3)
            next_s0[i], next_s1[i] = self._norm_reduce(a0, a1)
        self.site_a0 = next_s0
        self.site_a1 = next_s1

    def evolve(self, steps: int = 2) -> None:
        for _ in range(steps):
            self.half_step_weave()
            self.rule110_interference_step()

    def site_state(self, i: int) -> tuple[int, int, int]:
        """Return (state in {0, 1, HALF_STEP}, confidence_1024, p1_1024)."""
        p1, _, conf = self._metrics(self.site_a0[i], self.site_a1[i])
        if conf < 256:
            return HALF_STEP, conf, p1
        return (1 if p1 >= 512 else 0), conf, p1

    def edge_state(self, i: int) -> tuple[int, int, int]:
        """Return (state in {0, 1, HALF_STEP}, confidence_1024, p1_1024)."""
        p1, _, conf = self._metrics(self.edge_a0[i], self.edge_a1[i])
        if conf < 512:
            return HALF_STEP, conf, p1
        return (1 if p1 >= 512 else 0), conf, p1

    def retrieve_missing(self, i: int) -> tuple[int, int, int]:
        """Retrieve a missing site from its surrounding half-step edges.

        Returns `(predicted_bit, confidence_1024, p1_1024)`.
        """
        l = (i - 1) % self.n_cells
        a0 = self.edge_a0[i] + self.edge_a0[l] + self.site_a0[i]
        a1 = self.edge_a1[i] + self.edge_a1[l] + self.site_a1[i]
        p1, _, conf = self._metrics(a0, a1)
        return (1 if p1 >= 512 else 0), conf, p1


class UpgradedFiberReservoir:
    """Pure-integer QCA reservoir exposing site, half-step edge, uncertainty,
    and interwoven multi-fiber parity features (length 4*N) + mean confidence."""

    def __init__(self, n_cells: int = 64, steps: int = 2, n_fibers: int = 5, seed: int = 0):
        self.n_cells = int(n_cells)
        self.steps = int(steps)
        self.n_fibers = int(n_fibers)
        self.seed = int(seed)

    @property
    def feature_dim(self) -> int:
        return 4 * self.n_cells

    def evolve(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> HalfStepFiberLattice:
        lat = HalfStepFiberLattice(self.n_cells, self.n_fibers, self.seed)
        lat.load_tristate(bits)
        lat.evolve(self.steps)
        return lat

    def features_with_confidence(
        self, bits: list[int] | tuple[int, ...] | np.ndarray
    ) -> tuple[np.ndarray, int, int]:
        """Return (feature_bits[4*N], mean_confidence_1024, half_step_count)."""
        lat = self.evolve(bits)
        n = self.n_cells
        site = np.zeros(n, dtype=np.int8)
        edge = np.zeros(n, dtype=np.int8)
        uncert = np.zeros(n, dtype=np.int8)
        fiber_xor = np.zeros(n, dtype=np.int8)
        conf_sum = 0
        hs_count = 0
        half = n // 2
        for i in range(n):
            st, sc, sp1 = lat.site_state(i)
            et, ec, ep1 = lat.edge_state(i)
            site[i] = 1 if sp1 >= 512 else 0
            edge[i] = 1 if ep1 >= 512 else 0
            if et == HALF_STEP or st == HALF_STEP:
                uncert[i] = 1
                hs_count += 1
            conf_sum += (sc + ec) >> 1
        for i in range(n):
            stride = lat.STRIDES[i % lat.n_fibers]
            fiber_xor[i] = int(site[i] ^ edge[(i + stride) % n] ^ site[(i + half) % n])
        feats = np.concatenate([site, edge, uncert, fiber_xor])
        return feats, conf_sum // max(1, n), hs_count

    def features(self, bits: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        feats, _, _ = self.features_with_confidence(bits)
        return feats


class QuantumFiberNeuron:
    """Upgraded simulated quantum pure-integer CA neuron.

    Improvements over the v4 binary threshold neuron:
      1. Native uncertainty & confidence scoring (`confidence` in 0..1024,
         `state` in {0, 1, HALF_STEP}) — ambiguous/conflicting inputs sit on
         the half-step edge instead of collapsing noisily to 0 or 1.
      2. Parallel feature-combination search across `n_fibers` interwoven
         strands (linear + pairwise interference per strand evaluated together).
      3. Missing-data handling (`MISSING_BIT = -1`): missing inputs are routed
         onto half-step edges and reconstructed from correlated fiber partners.
      4. Half-step edge escape from local minima during training: smooth
         edge-band updates + stagnation-triggered half-step quantum tunneling
         (flips fiber phase masks & perturbs uncertain weights across barriers).
    """

    def __init__(
        self,
        n_inputs: int = 16,
        n_fibers: int = 4,
        seed: int = 0,
        weight_limit: int = 4096,
        edge_band: int = 6,
        tunnel_threshold: int = 4,
    ):
        self.n_inputs = int(n_inputs)
        self.n_fibers = max(2, min(int(n_fibers), self.n_inputs))
        self.seed = int(seed)
        self.weight_limit = int(weight_limit)
        self.edge_bias = max(1, int(edge_band))
        self.tunnel_threshold = max(2, int(tunnel_threshold))

        # Pure-integer weights for inputs + per-fiber interaction weights
        self.w = [0] * self.n_inputs
        self.fiber_pair_w = [0] * self.n_fibers
        self.bias = 0
        # GF(2) fiber phase mask (controls constructive/destructive combination)
        self.fiber_mask = 0
        # Missing-data correlation table (pure-integer co-activation counts)
        self.coact = [0] * self.n_inputs
        # Training state for half-step local-minima escape
        self.tunnel_acc = 0
        self.tunnels_performed = 0
        self.last_error = 0
        self._step_counter = 0

        # Deterministic integer initialization
        st = _splitmix64_int(self.seed ^ 0x51C0_CAFE)
        for i in range(self.n_inputs):
            st = _splitmix64_int(st)
            self.w[i] = int((st & 7) - 3)
        for f in range(self.n_fibers):
            st = _splitmix64_int(st)
            self.fiber_pair_w[f] = int((st & 3) - 1)
        self.fiber_mask = int(st & ((1 << self.n_fibers) - 1))

    def _fiber_indices(self, f: int) -> list[int]:
        return list(range(f, self.n_inputs, self.n_fibers))

    def impute_missing(self, x: list[int] | tuple[int, ...]) -> tuple[list[int], list[int], int]:
        """Place missing inputs (-1) on half-step edges and retrieve via fibers.

        Returns `(resolved_bipolar_128, is_missing_flags, missing_count)` where
        definite 0 -> -128, definite 1 -> +128, and missing inputs receive an
        exact integer half-step amplitude in `[-127, +127]` inferred from their
        entangled fiber partners.
        """
        n = self.n_inputs
        bipolar = [0] * n
        miss = [0] * n
        mcount = 0
        for i, v in enumerate(x):
            iv = int(v)
            if iv == MISSING_BIT or iv == HALF_STEP:
                miss[i] = 1
                mcount += 1
            else:
                bipolar[i] = 128 if iv > 0 else -128
        if mcount:
            for i in range(n):
                if not miss[i]:
                    continue
                f = i % self.n_fibers
                # Gather entangled known fiber partners + learned co-activation polarity
                acc = 0
                cnt = 0
                for j in self._fiber_indices(f):
                    if not miss[j]:
                        # Partner polarity aligned by weight-sign correlation
                        sign_align = 1 if (self.w[i] * self.w[j] >= 0) else -1
                        acc += bipolar[j] * sign_align
                        cnt += 1
                # Also incorporate stored co-activation sign
                acc += max(-64, min(64, self.coact[i]))
                if cnt > 0:
                    est = acc // (cnt + 1)
                else:
                    est = 0
                # Stay strictly inside (-128, +128) -> genuine half-step edge!
                bipolar[i] = max(-96, min(96, est))
        return bipolar, miss, mcount

    def forward(self, x: list[int] | tuple[int, ...]) -> dict[str, int | list[int]]:
        """Evaluate all fibers in parallel; return site/edge state & confidence."""
        if len(x) != self.n_inputs:
            raise ValueError(f"expected {self.n_inputs} inputs, got {len(x)}")
        bipolar, miss, mcount = self.impute_missing(x)
        fiber_scores: list[int] = []
        for f in range(self.n_fibers):
            idxs = self._fiber_indices(f)
            lin = 0
            parity = 128
            for idx in idxs:
                lin += (self.w[idx] * bipolar[idx]) >> 7
                # Integer interference parity along fiber strand
                parity = (parity * bipolar[idx]) >> 7
            # GF(2) fiber phase sign flips constructive/destructive interference
            phase = -1 if ((self.fiber_mask >> f) & 1) else 1
            inter = (self.fiber_pair_w[f] * parity * phase) >> 7
            fiber_scores.append(lin + inter)

        z_sum = self.bias + sum(fiber_scores)
        spread = max(fiber_scores) - min(fiber_scores)
        winner_fiber = max(range(self.n_fibers), key=lambda f: abs(fiber_scores[f]))

        # Effective half-step uncertainty band grows with fiber disagreement & missing inputs
        missing_energy = (mcount * 64) // max(1, self.n_inputs)
        band = max(1, self.edge_bias + (spread >> 2) + (missing_energy >> 2))

        if abs(z_sum) <= band:
            state = HALF_STEP
            amp = max(-127, min(127, (z_sum * 127) // band))
            conf = (abs(z_sum) * 512) // band
        else:
            state = 1 if z_sum > 0 else 0
            amp = 128 if z_sum > 0 else -128
            conf = min(1024, 512 + ((abs(z_sum) - band) * 512) // max(1, abs(z_sum)))

        pred_bit = 1 if z_sum > 0 else 0
        return {
            "state": state,
            "pred": pred_bit,
            "amp": int(amp),
            "z": int(z_sum),
            "confidence": int(conf),
            "on_half_step": int(state == HALF_STEP),
            "winner_fiber": int(winner_fiber),
            "fiber_scores": fiber_scores,
            "spread": int(spread),
            "missing_count": int(mcount),
            "imputed": bipolar,
        }

    def train_step(self, x: list[int] | tuple[int, ...], target: int, step: int = 2) -> int:
        """Pure-integer update with half-step edge sensitivity & local-minima tunneling."""
        self._step_counter += 1
        out = self.forward(x)
        target_amp = 128 if int(target) > 0 else -128
        err = target_amp - int(out["amp"])
        pred_wrong = (int(out["pred"]) != (1 if int(target) > 0 else 0))

        # Update missing-data co-activation memory on definite inputs
        bipolar: list[int] = out["imputed"]  # type: ignore[assignment]
        for i, v in enumerate(x):
            if int(v) in (0, 1):
                delta_c = 1 if int(v) == 1 else -1
                self.coact[i] = max(-128, min(128, self.coact[i] + delta_c))

        # Uncertainty-modulated integer step: neurons on half-step edges learn faster
        conf = int(out["confidence"])
        if pred_wrong or int(out["on_half_step"]) or abs(err) > 16:
            sign = 1 if err > 0 else -1
            # Larger step when uncertain (half-step), smaller when confident
            gain = step + (1 if conf < 512 else 0)
            for i in range(self.n_inputs):
                inp_sign = 1 if bipolar[i] > 0 else (-1 if bipolar[i] < 0 else 0)
                if inp_sign:
                    self.w[i] = max(-self.weight_limit, min(self.weight_limit,
                                                            self.w[i] + sign * inp_sign * gain))
            # Update parallel fiber interaction weights
            for f in range(self.n_fibers):
                idxs = self._fiber_indices(f)
                parity = 128
                for idx in idxs:
                    parity = (parity * bipolar[idx]) >> 7
                phase = -1 if ((self.fiber_mask >> f) & 1) else 1
                p_sign = 1 if (parity * phase) > 0 else (-1 if (parity * phase) < 0 else 0)
                if p_sign:
                    self.fiber_pair_w[f] = max(
                        -self.weight_limit,
                        min(self.weight_limit, self.fiber_pair_w[f] + sign * p_sign * gain),
                    )
            self.bias = max(-self.weight_limit, min(self.weight_limit, self.bias + sign * gain))

        # Half-step edge tunneling: escape local minima when error stagnates
        abs_err = abs(err)
        if pred_wrong and abs_err >= self.last_error:
            self.tunnel_acc += 1
        elif not pred_wrong:
            self.tunnel_acc = max(0, self.tunnel_acc - 1)
        self.last_error = abs_err

        if self.tunnel_acc >= self.tunnel_threshold:
            self.tunnel_acc = 0
            self.tunnels_performed += 1
            h = _splitmix64_int(self.seed ^ (self._step_counter * 0x9E3779B97F4A7C15))
            # Flip one fiber's phase mask bit to explore complementary combination
            flip_f = int(h % self.n_fibers)
            self.fiber_mask ^= (1 << flip_f)
            # Push the weakest-confidence fiber weights onto a half-step impulse
            for idx in self._fiber_indices(flip_f):
                h = _splitmix64_int(h)
                kick = int((h & 7) - 3)
                if kick == 0:
                    kick = 1 if err > 0 else -1
                self.w[idx] = max(-self.weight_limit, min(self.weight_limit, self.w[idx] + kick))
            # Temporarily widen half-step edge band so neuron re-enters superposition
            self.edge_bias = min(32, self.edge_bias + 2)
        elif not pred_wrong and self.edge_bias > 4:
            # Gradually sharpen once out of the local minimum
            self.edge_bias -= 1

        return int(abs_err)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
TINY_CORPUS: list[tuple[str, str]] = [
    ("Who is Hamlet?", "Hamlet is the Prince of Denmark."),
    ("Where is Hamlet set?", "Hamlet is set in Denmark."),
    ("Who is Claudius?", "Claudius is the King of Denmark."),
    ("Who is Prospero?", "Prospero is the Duke of Milan."),
    ("Where is The Tempest set?", "The Tempest is set on an island."),
    ("Who is Miranda?", "Miranda is the daughter of Prospero."),
    ("Who is Romeo?", "Romeo is a young man of Verona."),
    ("Where is Romeo and Juliet set?", "Romeo and Juliet is set in Verona."),
    ("Who is Juliet?", "Juliet is the daughter of Capulet."),
    ("What is the plot of Hamlet?", "A prince avenges his father in Denmark."),
]


def _xor_demo(
    n_cells: int = 24,
    steps: int = 2,
    seed: int = 0,
    backend: str = "fiber",
    n_fibers: int = 5,
) -> dict[str, object]:
    """Show that QCA edge superpositions make XOR linearly separable."""
    if backend == "fiber":
        reservoir: QuantumReservoir | StrandReservoir | FiberReservoir = FiberReservoir(
            n_cells=n_cells, step_count=steps, seed=seed, n_fibers=n_fibers
        )
    elif backend == "strand":
        reservoir = StrandReservoir(n_cells=n_cells, steps=steps, seed=seed)
    else:
        reservoir = QuantumReservoir(n_cells=n_cells, steps=steps, seed=seed)

    def encode(a: int, b: int) -> np.ndarray:
        bits = [0] * n_cells
        for k in range(4):
            bits[6 + k] = a
            bits[14 + k] = b
        return reservoir.active_features(bits)

    truth = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
    data = [(encode(a, b), y) for (a, b), y in truth]

    raw = IntegerPerceptron(2)
    raw_data = [(np.asarray([a, b], dtype=np.intp), y) for (a, b), y in truth]
    raw_epochs = raw.train(raw_data, epochs=50)
    raw_ok = sum(raw.predict(x) == y for x, y in raw_data)

    quantum = IntegerPerceptron(reservoir.feature_dim)
    q_epochs = quantum.train(data, epochs=200)
    q_ok = sum(quantum.predict(x) == y for x, y in data)
    return {
        "backend": backend,
        "n_fibers": n_fibers if backend == "fiber" else 0,
        "raw_correct": raw_ok,
        "raw_converged": raw_epochs,
        "quantum_correct": q_ok,
        "quantum_converged": q_epochs,
        "feature_dim": reservoir.feature_dim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", type=str, help="Query a saved QCA perceptron checkpoint")
    parser.add_argument("--max-bytes", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--cells", type=int, default=32)
    parser.add_argument("--qca-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=("fiber", "strand", "complex"), default="fiber")
    parser.add_argument("--fibers", type=int, default=5)
    parser.add_argument("--fiber-rule110", action="store_true")
    args = parser.parse_args()

    if args.ask:
        t0 = perf_counter_ns()
        lm = QCAPerceptronLM.load_sparse(CKPT_PATH)
        load_ms = (perf_counter_ns() - t0) // 1_000_000
        t1 = perf_counter_ns()
        reply, eos = lm.generate(args.ask, max_bytes=args.max_bytes)
        gen_ms = (perf_counter_ns() - t1) // 1_000_000
        print(f"QCA Perceptron LM (load {load_ms} ms | gen {gen_ms} ms | eos={eos})")
        print(f"Human: {args.ask}")
        print(f"Assistant: {reply}")
        return

    t_start = perf_counter_ns()
    print("=" * 78)
    print("SIMULATED QUANTUM RULE 110 CELLULAR AUTOMATON")
    print("=" * 78)

    # 1) Lattice + half-step superposition demo.
    lattice = QuantumLattice(n_cells=32, seed=args.seed)
    pattern = [1, 0] * 16
    lattice.load_bits(pattern)
    print(f"\nInitial definite lattice: {''.join(map(str, pattern))}")
    print(lattice.render())
    print("strip: " + lattice.render_strip())
    lattice.half_step()
    ep = lattice.edge_probabilities()
    superposed = int(np.sum((ep > 0.05) & (ep < 0.95)))
    print("\nAfter one half-step (amplitudes now live on the edges):")
    print(lattice.render())
    print("strip: " + lattice.render_strip())
    print(f"  half-step edges in strict superposition: {superposed}/{lattice.n_cells}")
    sample_edges = ", ".join(
        f"lattice[{i + 0.5:g}]={ep[i]:.3f}" for i in range(min(6, lattice.n_cells))
    )
    print(f"  {sample_edges}")
    print(f"  total norm = {lattice.norm():.6f} (expected {2 * lattice.n_cells})")
    measured = lattice.measure_sites()
    print(f"  collapsed integer slots -> {''.join(map(str, measured))}")

    # 2) Integer non-local strand demo (no floats, no 2**N statevector).
    print("\nNon-local integer strands (pair-entanglement fibres):")
    strand_lattice = StrandLattice(n_cells=16, seed=args.seed)
    strand_lattice.load_bits([0] * 16)
    strand_lattice.hadamard(_site_key(0))
    strand_lattice.entangle(0, 15, "cnot")
    info = strand_lattice.strand_info()[0]
    print(
        f"  strand {info['a']:g} <-> {info['b']:g}  distance={info['distance']:g}  "
        f"amps={info['amps']}  scale={info['scale']}  parity={info['parity_permille']}/1000"
    )
    print(
        f"  integer amplitudes stored: {strand_lattice.state_size()} "
        f"vs naive statevector {strand_lattice.full_statevector_size():,} "
        f"(2**{2 * strand_lattice.n_cells})"
    )
    print(f"  exact norm^2: {strand_lattice.norm2_exact()} (one strand = one normalized pair)")
    pairs = []
    for s in range(6):
        sl = StrandLattice(n_cells=16, seed=s)
        sl.load_bits([0] * 16)
        sl.hadamard(_site_key(0))
        sl.entangle(0, 15, "cnot")
        left = sl.measure(_site_key(0))
        right = sl.measure(_site_key(15))
        pairs.append((left, right))
    print(f"  Bell collapse samples (site 0, site 15): {pairs}")

    # 3) Classical Rule 110 reduction check.
    ref = [1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0]
    lat = QuantumLattice(n_cells=len(ref), seed=args.seed)
    lat.load_bits(ref)
    quantum = []
    for _ in range(8):
        quantum.append(lat.classical_step(collapse=True))
    ref_lat = StrandLattice(n_cells=len(ref), seed=args.seed)
    ref_lat.load_bits(ref)
    integer_reduction = []
    for _ in range(8):
        integer_reduction.append(ref_lat.classical_step())
    print(
        f"\nRule 110 exact reduction: {''.join(map(str, ref))} -> "
        f"{''.join(map(str, quantum[-1]))} (complex) / "
        f"{''.join(map(str, integer_reduction[-1]))} (integer strand)"
    )

    # 4) Full-length fibre demo: flat 1-D array, 2-D index math, GHZ thread.
    fiber_lat = FiberLattice(n_cells=16, n_fibers=args.fibers, seed=args.seed)
    fiber_lat.load_bits([1, 0] * 8)
    print("\nFull-length fibres woven through a flat 1-D lattice:")
    print(f"  flat qubits: {fiber_lat.n_qubits} | fibres: {fiber_lat.n_fibers}")
    print(f"  fibre 0 layout: {fiber_lat.fiber_layout()[0]}")
    print(f"  2-D index view (q=row*cols+col):\n{fiber_lat.render_2d(8)}")
    fiber_lat.weave()
    print(f"  after weave: {fiber_lat.render_strip()}")
    print(
        f"  stored integer/bitmask words: {fiber_lat.state_size()} "
        f"vs naive statevector 2**{fiber_lat.n_qubits} = {fiber_lat.full_statevector_size():,}"
    )
    # GHZ-style thread: all fibre parities deterministic after a sampled shot.
    shot = fiber_lat.sample()
    print(f"  excitation sample: {''.join(map(str, shot))}")
    print(f"  fibre parities: {fiber_lat.fiber_parities(shot)}")

    # 5) QCA reservoir + integer perceptron on XOR.
    xor = _xor_demo(
        seed=args.seed,
        backend=args.backend,
        n_fibers=args.fibers,
    )
    print(f"\nQCA reservoir XOR experiment ({args.backend} features):")
    print(
        f"  raw 2-bit perceptron: {xor['raw_correct']}/4 correct "
        f"(converged={xor['raw_converged']})  <- cannot solve XOR"
    )
    print(
        f"  QCA features ({xor['feature_dim']}): {xor['quantum_correct']}/4 correct "
        f"(converged={xor['quantum_converged']} epochs)  <- superposition/fibre mixing works"
    )

    # 6) Train the byte-level quantum CA perceptron.
    print(
        f"\nTraining QCA byte perceptron: backend={args.backend}, cells={args.cells}, "
        f"cols={args.cols}, qca_steps={args.qca_steps}, fibres={args.fibers}, scales=4"
    )
    lm = QCAPerceptronLM(
        n_cells=args.cells,
        num_cols=args.cols,
        num_scales=4,
        qca_steps=args.qca_steps,
        seed=args.seed,
        backend=args.backend,
        n_fibers=args.fibers,
        fiber_rule110=args.fiber_rule110,
    )
    print(
        f"  features/row: {lm.feature_dim} | int16 perceptron tensor: "
        f"{lm.nbytes:,} B ({lm.nbytes // (1024 * 1024)} MiB)"
    )

    before_hits = before_total = 0
    for prompt, response in TINY_CORPUS:
        h, t = lm.train_pair(prompt, response, step=0)
        before_hits += h
        before_total += t
    print(f"  BEFORE: {before_hits}/{before_total} next-byte hits")

    t0 = perf_counter_ns()
    logs = lm.train(TINY_CORPUS, epochs=args.epochs)
    train_ms = (perf_counter_ns() - t0) // 1_000_000
    for row in logs:
        print(f"  epoch {row['epoch']}: {row['byte_hits']}/{row['byte_total']} ({row['byte_acc_pct']}%)")
    print(f"  training time: {train_ms} ms")

    lm.save_sparse(CKPT_PATH)
    print(f"  saved checkpoint: {CKPT_PATH.name} ({CKPT_PATH.stat().st_size:,} bytes)")

    reloaded = QCAPerceptronLM.load_sparse(CKPT_PATH)
    print("\nSample generations (cold reload):")
    samples = []
    for prompt in ("Who is Hamlet?", "Who is Prospero?", "Where is The Tempest set?"):
        reply, eos = reloaded.generate(prompt, max_bytes=120)
        samples.append({"prompt": prompt, "reply": reply, "eos": eos})
        print(f"  Q: {prompt}\n  A: {reply}\n")

    report = {
        "architecture": "QCAPerceptronLM (simulated quantum Rule 110 lattice + integer perceptrons)",
        "backend": args.backend,
        "n_cells": args.cells,
        "n_fibers": args.fibers,
        "fiber_rule110": bool(args.fiber_rule110),
        "num_cols": args.cols,
        "num_scales": 4,
        "qca_steps": args.qca_steps,
        "feature_dim": lm.feature_dim,
        "perceptron_ram_bytes": lm.nbytes,
        "ckpt_disk_bytes": CKPT_PATH.stat().st_size,
        "before_byte_hits": before_hits,
        "before_byte_total": before_total,
        "epoch_logs": logs,
        "xor_experiment": xor,
        "samples": samples,
        "total_ms": (perf_counter_ns() - t_start) // 1_000_000,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {REPORT_PATH.name} ({report['total_ms']:,} ms total)")


if __name__ == "__main__":
    main()
