import proofs.Core
/-!
# QCA Rule 110 core

Formalizes Section 1 of `Latex/QCA.md`: the Rule 110 truth table, its closed
algebraic form on definite bits, the multilinear Born-rule expectation, and
the periodic classical step on `N` cells.
-/

namespace QCA

/-- Rule 110 local transition `T(ℓ,c,r)`. -/
def T (l c r : Bool) : Bool := (c ^^ r) || (!l && c)

/-- Truth table: `T` is bit `4ℓ + 2c + r` of the rule number `110`. -/
theorem T_truth (l c r : Bool) :
    T l c r = (110 : Nat).testBit (4 * l.toNat + 2 * c.toNat + r.toNat) := by
  cases l <;> cases c <;> cases r <;> rfl

/-- Closed form on definite bits: `T = c + r - c r - ℓ c r`. -/
theorem T_closed (l c r : Bool) :
    (T l c r).toNat =
      c.toNat + r.toNat - c.toNat * r.toNat - l.toNat * c.toNat * r.toNat := by
  cases l <;> cases c <;> cases r <;> rfl

/-- One neighbourhood of the multilinear extension. -/
structure Neighborhood where
  l : Bool
  c : Bool
  r : Bool

/-- All eight neighbourhoods. -/
def neighborhoods : List Neighborhood :=
  [⟨false, false, false⟩, ⟨false, false, true⟩,
   ⟨false, true, false⟩, ⟨false, true, true⟩,
   ⟨true, false, false⟩, ⟨true, false, true⟩,
   ⟨true, true, false⟩, ⟨true, true, true⟩]

/-- `q(p,b)`: probability of `b` when `P(1) = p`, kept as an integer polynomial. -/
def q (p : Int) (b : Bool) : Int := if b then p else 1 - p

/-- Multilinear extension `E(pℓ,pc,pr)` of the Rule 110 table. -/
def expectation (pl pc pr : Int) : Int :=
  (neighborhoods.map
    (fun n => (T n.l n.c n.r).toNat * q pl n.l * q pc n.c * q pr n.r)).foldl
    (fun a b => a + b) 0

/-- On definite bits the multilinear extension is exactly the truth table. -/
theorem expectation_on_bits (l c r : Bool) :
    expectation l.toNat c.toNat r.toNat = (T l c r).toNat := by
  cases l <;> cases c <;> cases r <;> decide

/-- Cyclic left neighbour index. -/
def leftIdx (N : Nat) (hN : 0 < N) (i : Fin N) : Fin N :=
  ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩

/-- Cyclic right neighbour index. -/
def rightIdx (N : Nat) (hN : 0 < N) (i : Fin N) : Fin N :=
  ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩

/-- One classical Rule 110 generation on `N` periodic cells. -/
def classicalStep (N : Nat) (hN : 0 < N) (x : Fin N → Bool) (i : Fin N) : Bool :=
  T (x (leftIdx N hN i)) (x i) (x (rightIdx N hN i))

theorem leftIdx_val (N : Nat) (hN : 0 < N) (i : Fin N) :
    (leftIdx N hN i).val = (i.val + N - 1) % N := rfl

theorem rightIdx_val (N : Nat) (hN : 0 < N) (i : Fin N) :
    (rightIdx N hN i).val = (i.val + 1) % N := rfl

theorem leftIdx_lt (N : Nat) (hN : 0 < N) (i : Fin N) :
    (leftIdx N hN i).val < N := (leftIdx N hN i).isLt

theorem rightIdx_lt (N : Nat) (hN : 0 < N) (i : Fin N) :
    (rightIdx N hN i).val < N := (rightIdx N hN i).isLt

end QCA
