import proofs.Prims
/-!
# QLAT mask helpers

Concrete bit masks written as powers of two minus one, so that
`Nat.and_two_pow_sub_one_eq_mod` applies.
-/

namespace Fiber

theorem and_4294967295 (x : Nat) : x &&& 0xFFFFFFFF = x % 4294967296 := by
  rw [show (0xFFFFFFFF : Nat) = 2 ^ 32 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_65535 (x : Nat) : x &&& 0xFFFF = x % 65536 := by
  rw [show (0xFFFF : Nat) = 2 ^ 16 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_1023 (x : Nat) : x &&& 0x3FF = x % 1024 := by
  rw [show (0x3FF : Nat) = 2 ^ 10 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_255 (x : Nat) : x &&& 0xFF = x % 256 := by
  rw [show (0xFF : Nat) = 2 ^ 8 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_31 (x : Nat) : x &&& 0x1F = x % 32 := by
  rw [show (0x1F : Nat) = 2 ^ 5 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_15 (x : Nat) : x &&& 0xF = x % 16 := by
  rw [show (0xF : Nat) = 2 ^ 4 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_7 (x : Nat) : x &&& 0x7 = x % 8 := by
  rw [show (0x7 : Nat) = 2 ^ 3 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

theorem and_3 (x : Nat) : x &&& 0x3 = x % 4 := by
  rw [show (0x3 : Nat) = 2 ^ 2 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

end Fiber
