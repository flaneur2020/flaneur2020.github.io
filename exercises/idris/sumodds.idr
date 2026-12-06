import Data.Nat

sumOdds : Nat -> Nat
sumOdds Z = Z
sumOdds (S k) = sumOdds k + (2 * k + 1)

-- Small bridge lemma: `S k` and `k + 1` are equal, though not definitionally.
succEqPlusOne : (k : Nat) -> S k = k + 1
succEqPlusOne k = sym (plusCommutative k 1)

-- (k + 1)² = k² + 2k + 1
squarePlus1 : (k : Nat) -> k * k + (2 * k + 1) = (k + 1) * (k + 1)
squarePlus1 k = ?holeSquarePlus1

sumOddsIsSquare : (n : Nat) -> sumOdds n = n * n
sumOddsIsSquare Z = Refl
sumOddsIsSquare (S k) =
  let ih = sumOddsIsSquare k
  in rewrite ih in
     rewrite squarePlus1 k in
     rewrite sym (succEqPlusOne k) in
     Refl

