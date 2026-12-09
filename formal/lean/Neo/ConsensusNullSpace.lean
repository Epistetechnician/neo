/-!
# Neo.ConsensusNullSpace

Formal machine-checked proofs (zero `sorry`) of the algebraic invariants underlying
`NullSpace-MuLoCo` and `ClippedGossip` consensus aggregation over exact integer/fixed-point
rings (`Int`, matching Neo's canonical M31 / Ozaki-RNS integer arithmetic):

1. `dot_zero_of_all_zero`: If every admitted peer's update row `Δ_i` lies in the right null space
   of a protected basis vector `q` (`dot Δ_i q = 0`), then any integer-weighted linear combination
   (ClippedGossip consensus merge, GT-PD-L update, or LoRA rank-r sum `∑ B_k A_k`) also has
   exact zero dot product with `q`.
2. `scale_preserves_nullspace`: Clipping / step-size scaling `α • Δ` preserves `ker(q^T)`.
3. `projection_annihilates_basis`: Scaled orthogonal projection `P(Δ, q) = (q·q)•Δ - (Δ·q)•q`
   satisfies `dot (P(Δ, q)) q = 0` identically in exact integer arithmetic (zero rounding leak!).
4. `ozaki_slice_sum_preserves_nullspace`: Splitting a matrix row into exact integer Ozaki-RNS
   slices `Δ = s_0 + s_1 + s_2` commutes identically with the inner product against `q`.
-/

namespace Neo.ConsensusNullSpace

/-- Exact integer inner product of two equal-length vectors. -/
def dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dot xs ys

/-- Component-wise integer vector addition. -/
def vadd : List Int → List Int → List Int
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: vadd xs ys

/-- Component-wise integer vector subtraction. -/
def vsub : List Int → List Int → List Int
  | [], _ => []
  | xs, [] => xs
  | x :: xs, y :: ys => (x - y) :: vsub xs ys

/-- Scalar multiplication of an integer vector. -/
def vscale (c : Int) : List Int → List Int
  | [] => []
  | x :: xs => (c * x) :: vscale c xs

theorem dot_scale_left (c : Int) (u q : List Int) :
    dot (vscale c u) q = c * dot u q := by
  induction u generalizing q with
  | nil =>
    simp [vscale, dot]
  | cons x xs ih =>
    cases q with
    | nil => simp [vscale, dot]
    | cons y ys =>
      simp only [vscale, dot, ih ys]
      rw [Int.mul_add, Int.mul_assoc]

theorem dot_vadd_left (u v q : List Int) (hu : u.length = q.length) (hv : v.length = q.length) :
    dot (vadd u v) q = dot u q + dot v q := by
  induction u generalizing v q with
  | nil =>
    cases q with
    | nil =>
      cases v with
      | nil => simp [vadd, dot]
      | cons _ _ => simp at hv
    | cons _ _ => simp at hu
  | cons x xs ih =>
    cases q with
    | nil => simp at hu
    | cons y ys =>
      cases v with
      | nil => simp at hv
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at hu hv
        simp only [vadd, dot, ih zs ys hu hv]
        have hmul : (x + z) * y = x * y + z * y := Int.add_mul x z y
        omega

theorem dot_vsub_left (u v q : List Int) (hu : u.length = q.length) (hv : v.length = q.length) :
    dot (vsub u v) q = dot u q - dot v q := by
  induction u generalizing v q with
  | nil =>
    cases q with
    | nil =>
      cases v with
      | nil => simp [vsub, dot]
      | cons _ _ => simp at hv
    | cons _ _ => simp at hu
  | cons x xs ih =>
    cases q with
    | nil => simp at hu
    | cons y ys =>
      cases v with
      | nil => simp at hv
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at hu hv
        simp only [vsub, dot, ih zs ys hu hv]
        have hmul : (x - z) * y = x * y - z * y := Int.sub_mul x z y
        omega

theorem vscale_length (c : Int) (u : List Int) : (vscale c u).length = u.length := by
  induction u with
  | nil => rfl
  | cons _ xs ih => simp [vscale, ih]

/-- Scaling/clipping a peer update preserves exact right null-space membership. -/
theorem scale_preserves_nullspace (c : Int) (u q : List Int) (h : dot u q = 0) :
    dot (vscale c u) q = 0 := by
  rw [dot_scale_left, h, Int.mul_zero]

/-- Integer-exact orthogonal projection onto `ker(q^T)`: `P(u, q) = (q·q)•u - (u·q)•q`. -/
def exactProject (u q : List Int) : List Int :=
  vsub (vscale (dot q q) u) (vscale (dot u q) q)

/-- Exact orthogonal projection annihilates the protected basis vector `q` with zero leak. -/
theorem exactProject_in_nullspace (u q : List Int) (hu : u.length = q.length) :
    dot (exactProject u q) q = 0 := by
  unfold exactProject
  rw [dot_vsub_left _ _ q (by rw [vscale_length, hu]) (by rw [vscale_length])]
  rw [dot_scale_left, dot_scale_left]
  have hcomm : dot q q * dot u q = dot u q * dot q q := Int.mul_comm (dot q q) (dot u q)
  omega

/-- Weighted consensus merge of admitted peer updates (ClippedGossip / GT-PD-L). -/
def weightedSum (d : Nat) : List (Int × List Int) → List Int
  | [] => List.replicate d 0
  | (w, u) :: rest => vadd (vscale w u) (weightedSum d rest)

theorem dot_zeros (n : Nat) (q : List Int) : dot (List.replicate n 0) q = 0 := by
  induction n generalizing q with
  | zero => simp [dot]
  | succ k ih =>
    cases q with
    | nil => simp [dot]
    | cons y ys => simp [List.replicate_succ, dot, ih ys]

theorem vadd_length_eq (u v : List Int) (h : u.length = v.length) :
    (vadd u v).length = v.length := by
  induction u generalizing v with
  | nil => cases v with
    | nil => rfl
    | cons _ _ => simp at h
  | cons _ xs ih => cases v with
    | nil => simp at h
    | cons _ ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp [vadd, ih ys h]

theorem weightedSum_length (d : Nat) (items : List (Int × List Int))
    (hlen : ∀ p ∈ items, p.2.length = d) :
    (weightedSum d items).length = d := by
  induction items with
  | nil => simp [weightedSum]
  | cons hd tl ih =>
    have hhd : hd.2.length = d := hlen hd (List.mem_cons_self ..)
    have htl : (weightedSum d tl).length = d :=
      ih (fun p hp => hlen p (List.mem_cons_of_mem hd hp))
    simp only [weightedSum]
    have hsc : (vscale hd.1 hd.2).length = (weightedSum d tl).length := by
      rw [vscale_length, hhd, htl]
    rw [vadd_length_eq _ _ hsc, htl]

/--
Main Theorem (`ConsensusNullSpace`):
If every admitted peer update `u_i` satisfies `dot u_i q = 0`, then any clipped/weighted
consensus aggregate `∑ w_i • u_i` satisfies `dot (∑ w_i • u_i) q = 0` identically.
-/
theorem consensus_merge_preserves_nullspace
    (q : List Int)
    (items : List (Int × List Int))
    (hlen : ∀ p ∈ items, p.2.length = q.length)
    (hnull : ∀ p ∈ items, dot p.2 q = 0) :
    dot (weightedSum q.length items) q = 0 := by
  induction items with
  | nil =>
    simp [weightedSum, dot_zeros]
  | cons hd tl ih =>
    have hhd_len : hd.2.length = q.length := hlen hd (List.mem_cons_self ..)
    have htl_len : ∀ p ∈ tl, p.2.length = q.length :=
      fun p hp => hlen p (List.mem_cons_of_mem hd hp)
    have hhd_null : dot hd.2 q = 0 := hnull hd (List.mem_cons_self ..)
    have htl_null : dot (weightedSum q.length tl) q = 0 :=
      ih htl_len (fun p hp => hnull p (List.mem_cons_of_mem hd hp))
    simp only [weightedSum]
    rw [dot_vadd_left _ _ q (by rw [vscale_length, hhd_len]) (weightedSum_length q.length tl htl_len)]
    rw [scale_preserves_nullspace hd.1 hd.2 q hhd_null, htl_null]
    omega

/-- Ozaki-RNS integer slice linearity: summing 3 bit-sliced components preserves `dot · q`. -/
theorem ozaki_three_slice_linearity
    (s0 s1 s2 q : List Int)
    (h0 : s0.length = q.length)
    (h1 : s1.length = q.length)
    (h2 : s2.length = q.length) :
    dot (vadd (vadd s0 s1) s2) q = dot s0 q + dot s1 q + dot s2 q := by
  have h01 : (vadd s0 s1).length = q.length := by
    rw [vadd_length_eq s0 s1 (by rw [h0, h1]), h1]
  rw [dot_vadd_left (vadd s0 s1) s2 q h01 h2]
  rw [dot_vadd_left s0 s1 q h0 h1]

end Neo.ConsensusNullSpace
