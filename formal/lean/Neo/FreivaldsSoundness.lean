namespace Neo.FreivaldsSoundness

/-- Integer dot product of two vectors of length `n`. -/
def dotInt {n : Nat} (a b : Fin n → Int) : Int :=
  (List.finRange n).foldl (fun acc i => acc + a i * b i) 0

/-- Flip the sign of vector `r` at a single coordinate `idx`. -/
def flipAt {n : Nat} (r : Fin n → Int) (idx : Fin n) : Fin n → Int :=
  fun i => if i = idx then -r i else r i

private theorem foldl_add_shift {α : Type} (l : List α) (f : α → Int) (init : Int) :
    l.foldl (fun acc x => acc + f x) init =
      init + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing init with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [ih (init + f hd), ih (0 + f hd)]
    omega

private theorem foldl_sub_eq_sum_diff {α : Type} (l : List α) (f g : α → Int) :
    l.foldl (fun acc x => acc + f x) 0 - l.foldl (fun acc x => acc + g x) 0 =
      l.foldl (fun acc x => acc + (f x - g x)) 0 := by
  induction l with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift tl f (0 + f hd), foldl_add_shift tl g (0 + g hd),
        foldl_add_shift tl (fun x => f x - g x) (0 + (f hd - g hd))]
    omega

private theorem foldl_zero_if_all_zero {α : Type} (l : List α) (f : α → Int)
    (h : ∀ x ∈ l, f x = 0) :
    l.foldl (fun acc x => acc + f x) 0 = 0 := by
  induction l with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    have hhd : f hd = 0 := h hd (by simp)
    have htl : ∀ x ∈ tl, f x = 0 := fun x hx => h x (by simp [hx])
    rw [hhd, Int.add_zero]
    exact ih htl

private theorem foldl_single_nonzero {α : Type} [DecidableEq α]
    (l : List α) (hnodup : l.Nodup) (idx : α) (hmem : idx ∈ l) (f : α → Int)
    (hother : ∀ x ∈ l, x ≠ idx → f x = 0) :
    l.foldl (fun acc x => acc + f x) 0 = f idx := by
  induction l with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift tl f (0 + f hd)]
    rw [List.nodup_cons] at hnodup
    rcases List.mem_cons.mp hmem with rfl | htl_mem
    · have hrest : tl.foldl (fun acc x => acc + f x) 0 = 0 :=
        foldl_zero_if_all_zero tl f (fun x hx => hother x (by simp [hx]) (fun h => hnodup.1 (h ▸ hx)))
      omega
    · have hne : hd ≠ idx := fun h => hnodup.1 (h ▸ htl_mem)
      have hhd : f hd = 0 := hother hd (by simp) hne
      have hrec := ih hnodup.2 htl_mem (fun x hx hne' => hother x (by simp [hx]) hne')
      omega

/-- Exact completeness: if the orthogonal leak column `v = (DeltaW * Q)_j` is identically zero,
    then every challenge vector `r` yields `r^T * v = 0`. -/
theorem freivalds_zero_error_passes {n : Nat} (r v : Fin n → Int)
    (hzero : ∀ i, v i = 0) :
    dotInt r v = 0 := by
  unfold dotInt
  exact foldl_zero_if_all_zero (List.finRange n) (fun i => r i * v i)
    (fun i _ => by simp [hzero i])

private theorem nodup_finRange_core (n : Nat) : (List.finRange n).Nodup := by
  unfold List.Nodup
  rw [List.pairwise_iff_getElem]
  intro i j hi hj hlt hEq
  have hget := congrArg Fin.val hEq
  simp only [List.getElem_finRange, Fin.val_cast] at hget
  omega

/-- Exact difference identity under single-coordinate Rademacher sign flip:
    `dot(r, v) - dot(flipAt r idx, v) = 2 * r(idx) * v(idx)`. -/
theorem dotInt_sub_flipAt {n : Nat} (r v : Fin n → Int) (idx : Fin n) :
    dotInt r v - dotInt (flipAt r idx) v = 2 * r idx * v idx := by
  unfold dotInt
  rw [foldl_sub_eq_sum_diff]
  have hsingle := foldl_single_nonzero (List.finRange n) (nodup_finRange_core n) idx
    (List.mem_finRange idx) (fun i => r i * v i - flipAt r idx i * v i)
    (fun i _ hne => by simp [flipAt, hne])
  rw [hsingle]
  simp only [flipAt, ↓reduceIte]
  rw [Int.neg_mul, Int.sub_neg, Int.mul_assoc]
  have htwo : 2 * (r idx * v idx) = r idx * v idx + r idx * v idx := by omega
  rw [htwo]

/-- Sketch-evasion impossibility theorem (Rademacher pairing lemma):
    If an adversary hides ANY non-zero orthogonal leak `v(idx) != 0` at ANY coordinate `idx`
    (including far outside any fixed prefix sketch `idx.val >= sketchRows`), then for EVERY
    Rademacher challenge `r` (`r(idx) = 1` or `r(idx) = -1`), at least one of the paired
    challenges `r` and `flipAt r idx` MUST detect it (`dot != 0`).
    Hence at least 1/2 of all Rademacher challenges catch any hidden poison entry,
    and `M` independent Fiat-Shamir projections bound evasion probability by `<= 2^{-M}`. -/
theorem sketch_evasion_impossible_rademacher {n : Nat}
    (r v : Fin n → Int) (idx : Fin n)
    (hr_sign : r idx = 1 ∨ r idx = -1)
    (hpoison : v idx ≠ 0) :
    dotInt r v ≠ 0 ∨ dotInt (flipAt r idx) v ≠ 0 := by
  cases Decidable.em (dotInt r v = 0) with
  | inr hne => exact Or.inl hne
  | inl h1 =>
    refine Or.inr ?_
    intro h2
    have hdiff := dotInt_sub_flipAt r v idx
    rw [h1, h2] at hdiff
    rcases hr_sign with hpos | hneg
    · rw [hpos] at hdiff
      omega
    · rw [hneg] at hdiff
      omega

end Neo.FreivaldsSoundness
