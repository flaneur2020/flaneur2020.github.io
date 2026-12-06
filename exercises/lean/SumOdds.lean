def sumOdds : Nat → Nat
  | 0 => 0
  | n + 1 => sumOdds n + (2 * n + 1)

theorem squareSucc (n : Nat) :
    n * n + (2 * n + 1) = (n + 1) * (n + 1) := by
  rw [Nat.mul_succ (n + 1) n, Nat.succ_mul n n, Nat.two_mul n]
  rw [Nat.add_assoc, Nat.add_assoc]

theorem sumOddsIsSquare : ∀ n : Nat, sumOdds n = n * n
  | 0 => rfl
  | n + 1 => by
    rw [sumOdds, sumOddsIsSquare n, squareSucc n]
