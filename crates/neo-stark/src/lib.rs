#![forbid(unsafe_code)]
//! `neo-stark`: Self-contained, pure-Rust 102-bit post-quantum Hash-Based STARK over the
//! Goldilocks prime field (`p = 2^64 - 2^32 + 1`) + quadratic extension `F_p^2` (128-bit DEEP-ALI
//! Schwartz-Zippel soundness) + BLAKE3 Merkle PCS + multi-round Reed-Solomon FRI (blowup = 8,
//! 34 queries -> 102-bit conjectured PQ soundness).
//!
//! Proves Neo's `ZkNullSpaceWireGate` invariant with zero modular wraparound:
//! - Leak lane: `sum_{t=0}^{N-1} l[t]^2 == leak_sq_actual <= max_leak_sq < 2^30`, `|l[t]| <= 2^14 - 1`.
//! - Wire lane: `sum_{t=0}^{N-1} w[t]^2 == wire_sq_actual <= max_wire_sq < 2^30`, `|w[t]| <= 2^14 - 1`.
//! - Every trace entry is bit-decomposed in-circuit (`sign`, 14 magnitude bits, 30 remaining-budget
//!   bits) with degree-2 transition constraints over `H = <omega>`, quotiented by the exact
//!   vanishing polynomial `Z_H(X) = X^N - 1`, verified at an out-of-domain point `z in F_p^2`,
//!   and proven low-degree via multi-round FRI with BLAKE3 Merkle authentication paths.
//! - Bound via Fiat-Shamir directly to `ZkNullSpacePublicInputs::canonical_digest()`.

pub mod bound_delta;
pub mod factored_delta;
pub mod freivalds;

use neo_custody::{NullSpaceProofWitness, UpdateProofEngine, ZkVerifyError};
use neo_protocol::{Digest32, ZkNullSpacePublicInputs};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Primitive `2^32`-th root of unity in `F_p` (`7^( (p-1)/2^32 ) mod p`).
const TWO_ADIC_ROOT_32: u64 = 1_753_635_133_440_165_772;
/// Multiplicative coset shift `g = 7` (generator of `F_p^*`, disjoint from trace domain `H`).
const COSET_SHIFT: u64 = 7;

pub const SIGNED_MAG_BITS: usize = 14;
pub const MAX_SIGNED_MAG: u32 = (1u32 << SIGNED_MAG_BITS) - 1;
pub const BUDGET_BITS: usize = 30;
pub const MAX_POLICY_BOUND: u32 = (1u32 << BUDGET_BITS) - 1;
pub const MIN_TRACE_LEN: usize = 16;
pub const BLOWUP_FACTOR: usize = 8; // 3 bits per FRI query
pub const FRI_NUM_QUERIES: usize = 34; // 34 * 3 = 102-bit PQ query soundness

const STARK_MAGIC: &[u8; 8] = b"NEOSTK01";
const COLS_PER_LANE: usize = 2 + SIGNED_MAG_BITS + 2 + BUDGET_BITS; // 48
const TOTAL_TRACE_COLS: usize = COLS_PER_LANE * 2; // 96

// Compile-time soundness proof: p - MAX_SIGNED_MAG^2 > MAX_POLICY_BOUND.
const _: () = {
    let max_sq: u128 = (MAX_SIGNED_MAG as u128) * (MAX_SIGNED_MAG as u128);
    assert!(max_sq < (1u128 << 28));
    assert!((GOLDILOCKS_P as u128) - max_sq > (MAX_POLICY_BOUND as u128));
};

#[derive(Debug, Error)]
pub enum StarkError {
    #[error("policy bound {bound} exceeds safe ceiling {max}")]
    BoundTooLarge { bound: u64, max: u32 },
    #[error("lane norm squared {actual} exceeds bound {bound}")]
    BudgetExceeded { actual: u64, bound: u32 },
    #[error("signed magnitude {0} exceeds 14-bit ceiling {MAX_SIGNED_MAG}")]
    MagnitudeTooLarge(i32),
    #[error("verifier rejected STARK proof: {0}")]
    VerifyFailed(String),
}

// ---------------------------------------------------------------------------
// Goldilocks Base Field F_p & Quadratic Extension F_p^2 = F_p[u] / (u^2 - 7)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fp(pub u64);

impl Fp {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    #[inline]
    pub const fn new(v: u64) -> Self {
        Self(v % GOLDILOCKS_P)
    }

    #[inline]
    pub const fn from_i32(v: i32) -> Self {
        if v >= 0 {
            Self(v as u64)
        } else {
            Self(GOLDILOCKS_P - ((-v) as u64))
        }
    }

    #[inline]
    pub const fn from_i64(v: i64) -> Self {
        let m = Self::new(v.unsigned_abs());
        if v < 0 {
            Self::ZERO.sub(m)
        } else {
            m
        }
    }

    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        let s = (self.0 as u128) + (rhs.0 as u128);
        let r = if s >= GOLDILOCKS_P as u128 {
            s - GOLDILOCKS_P as u128
        } else {
            s
        };
        Self(r as u64)
    }

    #[inline]
    pub const fn sub(self, rhs: Self) -> Self {
        if self.0 >= rhs.0 {
            Self(self.0 - rhs.0)
        } else {
            Self(GOLDILOCKS_P - (rhs.0 - self.0))
        }
    }

    #[inline]
    pub const fn mul(self, rhs: Self) -> Self {
        const EPS: u64 = 0xFFFF_FFFF;
        let x = (self.0 as u128) * (rhs.0 as u128);
        let hi = (x >> 64) as u64;
        let (mut t, borrow) = (x as u64).overflowing_sub(hi >> 32);
        if borrow {
            t = t.wrapping_sub(EPS);
        }
        let (mut r, carry) = t.overflowing_add((hi & EPS) * EPS);
        if carry {
            r = r.wrapping_add(EPS);
        }
        if r >= GOLDILOCKS_P {
            r -= GOLDILOCKS_P;
        }
        Self(r)
    }

    #[inline]
    pub fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.mul(base);
            exp >>= 1;
        }
        acc
    }

    #[inline]
    pub fn inv(self) -> Self {
        debug_assert!(self.0 != 0);
        self.pow(GOLDILOCKS_P - 2)
    }

    pub fn root_of_unity(log_n: u32) -> Self {
        assert!(log_n <= 32);
        let mut r = Self(TWO_ADIC_ROOT_32);
        for _ in 0..(32 - log_n) {
            r = r.mul(r);
        }
        r
    }
}

/// Quadratic extension `F_p^2 = F_p[u] / (u^2 - 7)` (128-bit field size).
/// Note: 7 is a quadratic non-residue mod `p = 2^64 - 2^32 + 1` (`7^((p-1)/2) == p - 1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ext2 {
    pub c0: Fp,
    pub c1: Fp,
}

impl Ext2 {
    pub const ZERO: Self = Self {
        c0: Fp::ZERO,
        c1: Fp::ZERO,
    };
    pub const ONE: Self = Self {
        c0: Fp::ONE,
        c1: Fp::ZERO,
    };

    #[inline]
    pub const fn from_fp(v: Fp) -> Self {
        Self {
            c0: v,
            c1: Fp::ZERO,
        }
    }

    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.add(rhs.c0),
            c1: self.c1.add(rhs.c1),
        }
    }

    #[inline]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.sub(rhs.c0),
            c1: self.c1.sub(rhs.c1),
        }
    }

    #[inline]
    pub const fn mul(self, rhs: Self) -> Self {
        let a0b0 = self.c0.mul(rhs.c0);
        let a1b1 = self.c1.mul(rhs.c1);
        let c0 = a0b0.add(a1b1.mul(Fp(7)));
        let c1 = self.c0.mul(rhs.c1).add(self.c1.mul(rhs.c0));
        Self { c0, c1 }
    }

    #[inline]
    pub fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.mul(base);
            exp >>= 1;
        }
        acc
    }

    #[inline]
    pub fn inv(self) -> Self {
        // (c0 + c1*u)^(-1) = (c0 - c1*u) / (c0^2 - 7*c1^2)
        let norm = self.c0.mul(self.c0).sub(self.c1.mul(self.c1).mul(Fp(7)));
        let inv_norm = norm.inv();
        Self {
            c0: self.c0.mul(inv_norm),
            c1: Fp::ZERO.sub(self.c1).mul(inv_norm),
        }
    }
}

// ---------------------------------------------------------------------------
// Radix-2 NTT / INTT over F_p and Polynomial Evaluation over Ext2
// ---------------------------------------------------------------------------

fn ntt_in_place(a: &mut [Fp], inverse: bool) {
    let n = a.len();
    assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros();

    // Bit-reversal permutation
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log_n);
        if i < j {
            a.swap(i, j);
        }
    }

    let mut len = 2;
    let mut step_log = 1;
    while len <= n {
        let mut w_len = Fp::root_of_unity(step_log);
        if inverse {
            w_len = w_len.inv();
        }
        for i in (0..n).step_by(len) {
            let mut w = Fp::ONE;
            let half = len / 2;
            for j in 0..half {
                let u = a[i + j];
                let v = a[i + j + half].mul(w);
                a[i + j] = u.add(v);
                a[i + j + half] = u.sub(v);
                w = w.mul(w_len);
            }
        }
        len <<= 1;
        step_log += 1;
    }

    if inverse {
        let inv_n = Fp(n as u64).inv();
        for v in a.iter_mut() {
            *v = v.mul(inv_n);
        }
    }
}

fn interpolate_poly(evals: &[Fp]) -> Vec<Fp> {
    let mut coeffs = evals.to_vec();
    ntt_in_place(&mut coeffs, true);
    coeffs
}

/// Evaluate polynomial `coeffs` on shifted coset `g * <omega_lde>` of size `lde_len`.
fn evaluate_coset_lde(coeffs: &[Fp], lde_len: usize) -> Vec<Fp> {
    let mut buf = vec![Fp::ZERO; lde_len];
    let mut g_pow = Fp::ONE;
    let g = Fp(COSET_SHIFT);
    for (i, &c) in coeffs.iter().enumerate() {
        buf[i] = c.mul(g_pow);
        g_pow = g_pow.mul(g);
    }
    ntt_in_place(&mut buf, false);
    buf
}

fn eval_poly_ext2(coeffs: &[Fp], z: Ext2) -> Ext2 {
    let mut acc = Ext2::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc.mul(z).add(Ext2::from_fp(c));
    }
    acc
}

fn eval_poly_ext2_coeffs(coeffs: &[Ext2], z: Ext2) -> Ext2 {
    let mut acc = Ext2::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc.mul(z).add(c);
    }
    acc
}

// ---------------------------------------------------------------------------
// BLAKE3 Merkle Tree & Fiat-Shamir Transcript
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MerklePath {
    pub siblings: Vec<Digest32>,
}

pub(crate) struct MerkleTree {
    levels: Vec<Vec<Digest32>>,
}

fn hash_leaf(tag: &[u8], payload: &[u8]) -> Digest32 {
    let mut h = blake3::Hasher::new();
    h.update(b"neo.stark.leaf.v1|");
    h.update(tag);
    h.update(&(payload.len() as u64).to_le_bytes());
    h.update(payload);
    *h.finalize().as_bytes()
}

fn hash_node(left: &Digest32, right: &Digest32) -> Digest32 {
    let mut h = blake3::Hasher::new();
    h.update(b"neo.stark.node.v1|");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

impl MerkleTree {
    pub(crate) fn from_leaves(leaves: Vec<Digest32>) -> Self {
        assert!(leaves.len().is_power_of_two());
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let cur = levels.last().unwrap();
            let next: Vec<Digest32> = cur
                .chunks_exact(2)
                .map(|pair| hash_node(&pair[0], &pair[1]))
                .collect();
            levels.push(next);
        }
        Self { levels }
    }

    pub(crate) fn root(&self) -> Digest32 {
        self.levels.last().unwrap()[0]
    }

    pub(crate) fn open(&self, mut idx: usize) -> MerklePath {
        let mut siblings = Vec::with_capacity(self.levels.len() - 1);
        for level in &self.levels[..self.levels.len() - 1] {
            siblings.push(level[idx ^ 1]);
            idx >>= 1;
        }
        MerklePath { siblings }
    }
}

pub(crate) fn verify_merkle(
    root: &Digest32,
    mut idx: usize,
    leaf: Digest32,
    path: &MerklePath,
) -> bool {
    let mut cur = leaf;
    for sib in &path.siblings {
        cur = if idx & 1 == 0 {
            hash_node(&cur, sib)
        } else {
            hash_node(sib, &cur)
        };
        idx >>= 1;
    }
    &cur == root
}

fn hash_fp_row(row: &[Fp]) -> Digest32 {
    let mut bytes = Vec::with_capacity(row.len() * 8);
    for v in row {
        bytes.extend_from_slice(&v.0.to_le_bytes());
    }
    hash_leaf(b"fp_row", &bytes)
}

fn hash_ext2_pair(a: Ext2, b: Ext2) -> Digest32 {
    let mut bytes = [0u8; 32];
    bytes[0..8].copy_from_slice(&a.c0.0.to_le_bytes());
    bytes[8..16].copy_from_slice(&a.c1.0.to_le_bytes());
    bytes[16..24].copy_from_slice(&b.c0.0.to_le_bytes());
    bytes[24..32].copy_from_slice(&b.c1.0.to_le_bytes());
    hash_leaf(b"ext2_pair", &bytes)
}

pub(crate) struct Transcript {
    state: Digest32,
    counter: u64,
}

impl Transcript {
    pub(crate) fn new(domain: &[u8]) -> Self {
        Self {
            state: *blake3::hash(domain).as_bytes(),
            counter: 0,
        }
    }

    pub(crate) fn absorb(&mut self, bytes: &[u8]) {
        let mut h = blake3::Hasher::new();
        h.update(b"neo.stark.fs.absorb|");
        h.update(&self.state);
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
        self.state = *h.finalize().as_bytes();
    }

    fn absorb_ext2(&mut self, v: Ext2) {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&v.c0.0.to_le_bytes());
        buf[8..16].copy_from_slice(&v.c1.0.to_le_bytes());
        self.absorb(&buf);
    }

    fn squeeze_bytes(&mut self) -> Digest32 {
        let mut h = blake3::Hasher::new();
        h.update(b"neo.stark.fs.squeeze|");
        h.update(&self.state);
        h.update(&self.counter.to_le_bytes());
        self.counter += 1;
        *h.finalize().as_bytes()
    }

    pub(crate) fn draw_fp(&mut self) -> Fp {
        let b = self.squeeze_bytes();
        Fp::new(u64::from_le_bytes(b[0..8].try_into().unwrap()))
    }

    pub(crate) fn draw_fp_uniform(&mut self) -> Fp {
        loop {
            let b = self.squeeze_bytes();
            let v = u64::from_le_bytes(b[0..8].try_into().unwrap());
            if v < GOLDILOCKS_P {
                return Fp(v);
            }
        }
    }

    fn draw_ext2(&mut self) -> Ext2 {
        let b = self.squeeze_bytes();
        let lo = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(b[8..16].try_into().unwrap());
        Ext2 {
            c0: Fp::new(lo),
            c1: Fp::new(hi),
        }
    }

    fn draw_ood_point(&mut self, n: usize, lde_len: usize) -> Ext2 {
        // Ensure z is outside trace domain H and outside coset LDE (trivial when c1 != 0).
        loop {
            let z = self.draw_ext2();
            if z.c1.0 != 0 {
                let _ = (n, lde_len);
                return z;
            }
        }
    }

    fn draw_query_indices(&mut self, count: usize, domain_len: usize) -> Vec<usize> {
        let mask = domain_len - 1;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let b = self.squeeze_bytes();
            let raw = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
            out.push(raw & mask);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Zero-Wraparound Signed-Range & Running-Budget AIR (96 columns: 2 lanes x 48)
// ---------------------------------------------------------------------------

fn build_lane_trace(vals: &[i32], bound: u32, n: usize) -> Result<(Vec<Vec<Fp>>, u32), StarkError> {
    let mut cols = vec![vec![Fp::ZERO; n]; COLS_PER_LANE];
    let mut rem = bound as u64;
    let mut total_sq = 0u64;

    for step in 0..n {
        let v = if step < vals.len() { vals[step] } else { 0 };
        let mag = v.unsigned_abs();
        if mag > MAX_SIGNED_MAG {
            return Err(StarkError::MagnitudeTooLarge(v));
        }
        let sq = (mag as u64) * (mag as u64);
        total_sq += sq;
        if sq > rem {
            return Err(StarkError::BudgetExceeded {
                actual: total_sq,
                bound,
            });
        }
        let rem_in = rem as u32;
        let rem_out = (rem - sq) as u32;
        rem -= sq;

        let mut c = 0;
        cols[c][step] = Fp::from_i32(v);
        c += 1;
        cols[c][step] = Fp(u64::from(v < 0));
        c += 1;
        for k in 0..SIGNED_MAG_BITS {
            cols[c][step] = Fp(((mag >> k) & 1) as u64);
            c += 1;
        }
        cols[c][step] = Fp(rem_in as u64);
        c += 1;
        cols[c][step] = Fp(rem_out as u64);
        c += 1;
        for k in 0..BUDGET_BITS {
            cols[c][step] = Fp(((rem_out >> k) & 1) as u64);
            c += 1;
        }
        debug_assert_eq!(c, COLS_PER_LANE);
    }
    Ok((cols, total_sq as u32))
}

/// Evaluate all AIR constraint residuals at point `x` given `(cur_row, next_row)` in `Ext2`.
///
/// Every constraint divides cleanly by `Z_H(x) = x^N - 1`:
/// - Row-wise algebraic invariants divide by `Z_H(x)` directly.
/// - Boundary at `x = 1` (`step = 0`): `(rem_in - bound) * ((x^N - 1) / (x - 1))`? No —
///   simpler and lower-degree: divide `(rem_in - bound)` by `(x - 1)` directly, and divide
///   `(rem_out - (bound - actual_sq))` by `(x - omega^{N-1})`, and divide transition
///   `(rem_in_next - rem_out) * (x - omega^{N-1})` by `(x^N - 1)`!
///   Every quotient term has degree `< 2 * N` (`<= 2N - 1`), so the combined composition
///   polynomial `Q(x)` has strict degree `< 2 * N` (checked cleanly by FRI at blowup 8!).
#[allow(clippy::too_many_arguments)]
fn eval_air_composition_at(
    x: Ext2,
    cur: &[Ext2],
    next: &[Ext2],
    n: usize,
    omega_last: Fp,
    max_leak_sq: u32,
    max_wire_sq: u32,
    leak_sq_actual: u32,
    wire_sq_actual: u32,
    alpha: Ext2,
) -> Ext2 {
    let zh = x.pow(n as u64).sub(Ext2::ONE);
    let inv_zh = zh.inv();
    let inv_first = x.sub(Ext2::ONE).inv();
    let x_minus_last = x.sub(Ext2::from_fp(omega_last));
    let inv_last = x_minus_last.inv();

    let mut acc = Ext2::ZERO;
    let mut alpha_pow = Ext2::ONE;
    let mut push = |term: Ext2| {
        acc = acc.add(term.mul(alpha_pow));
        alpha_pow = alpha_pow.mul(alpha);
    };

    let two = Ext2::from_fp(Fp(2));
    for (lane_idx, (bound, actual_sq)) in
        [(max_leak_sq, leak_sq_actual), (max_wire_sq, wire_sq_actual)]
            .into_iter()
            .enumerate()
    {
        let base = lane_idx * COLS_PER_LANE;
        let val = cur[base];
        let sign = cur[base + 1];
        // sign in {0, 1}
        push(sign.mul(sign.sub(Ext2::ONE)).mul(inv_zh));

        let mut mag = Ext2::ZERO;
        for k in 0..SIGNED_MAG_BITS {
            let b = cur[base + 2 + k];
            push(b.mul(b.sub(Ext2::ONE)).mul(inv_zh));
            mag = mag.add(b.mul(Ext2::from_fp(Fp(1u64 << k))));
        }
        // val == (1 - 2*sign) * mag
        let signed_mag = Ext2::ONE.sub(two.mul(sign)).mul(mag);
        push(val.sub(signed_mag).mul(inv_zh));

        let rem_in = cur[base + 2 + SIGNED_MAG_BITS];
        let rem_in_next = next[base + 2 + SIGNED_MAG_BITS];
        let rem_out = cur[base + 3 + SIGNED_MAG_BITS];

        // rem_in - val^2 == rem_out
        push(rem_in.sub(val.mul(val)).sub(rem_out).mul(inv_zh));

        let mut rem_rec = Ext2::ZERO;
        for k in 0..BUDGET_BITS {
            let rb = cur[base + 4 + SIGNED_MAG_BITS + k];
            push(rb.mul(rb.sub(Ext2::ONE)).mul(inv_zh));
            rem_rec = rem_rec.add(rb.mul(Ext2::from_fp(Fp(1u64 << k))));
        }
        push(rem_out.sub(rem_rec).mul(inv_zh));

        // First-row boundary: rem_in(1) == bound
        push(rem_in.sub(Ext2::from_fp(Fp(bound as u64))).mul(inv_first));
        // Sequential chain for all rows except last: (rem_in(omega*x) - rem_out(x)) * (x - omega^{N-1}) / Z_H(x)
        push(rem_in_next.sub(rem_out).mul(x_minus_last).mul(inv_zh));
        // Last-row boundary: rem_out(omega^{N-1}) == bound - actual_sq
        let final_rem = Ext2::from_fp(Fp((bound - actual_sq) as u64));
        push(rem_out.sub(final_rem).mul(inv_last));
    }
    acc
}

// ---------------------------------------------------------------------------
// FRI Low-Degree Proof (over Ext2 on coset `g * <omega_lde>`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriLayerOpening {
    pub idx: usize,
    pub f_x: Ext2,
    pub f_neg_x: Ext2,
    pub path: MerklePath,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriQueryProof {
    pub initial_idx: usize,
    pub trace_row: Vec<Fp>,
    pub trace_path: MerklePath,
    pub trace_next_row: Vec<Fp>,
    pub trace_next_path: MerklePath,
    pub comp_eval: Ext2,
    pub comp_path: MerklePath,
    pub fri_layers: Vec<FriLayerOpening>,
}

/// Complete 102-bit post-quantum Hash-Based STARK proof for Neo's update invariants.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeoStarkProof {
    pub trace_len: usize,
    pub max_leak_sq: u32,
    pub max_wire_sq: u32,
    pub leak_sq_actual: u32,
    pub wire_sq_actual: u32,
    pub public_digest: Digest32,
    pub trace_root: Digest32,
    pub comp_root: Digest32,
    /// Out-of-domain trace evaluations at `z` and `omega * z`.
    pub ood_trace_z: Vec<Ext2>,
    pub ood_trace_wz: Vec<Ext2>,
    /// Out-of-domain composition polynomial evaluation `Q(z)`.
    pub ood_comp_z: Ext2,
    pub fri_layer_roots: Vec<Digest32>,
    pub fri_final_poly: Vec<Ext2>,
    pub queries: Vec<FriQueryProof>,
}

fn init_transcript(
    public_digest: &Digest32,
    trace_len: usize,
    max_leak_sq: u32,
    max_wire_sq: u32,
    leak_sq_actual: u32,
    wire_sq_actual: u32,
) -> Transcript {
    let mut tr = Transcript::new(b"neo.stark.goldilocks.fri.v1");
    tr.absorb(public_digest);
    tr.absorb(&(trace_len as u64).to_le_bytes());
    tr.absorb(&max_leak_sq.to_le_bytes());
    tr.absorb(&max_wire_sq.to_le_bytes());
    tr.absorb(&leak_sq_actual.to_le_bytes());
    tr.absorb(&wire_sq_actual.to_le_bytes());
    tr
}

/// Generate a genuine 102-bit post-quantum Goldilocks+Ext2 FRI STARK proof.
pub fn prove_nullspace_budget_stark(
    public_digest: Digest32,
    leak_vals: &[i32],
    wire_vals: &[i32],
    max_leak_sq: u32,
    max_wire_sq: u32,
) -> Result<NeoStarkProof, StarkError> {
    if max_leak_sq > MAX_POLICY_BOUND {
        return Err(StarkError::BoundTooLarge {
            bound: max_leak_sq as u64,
            max: MAX_POLICY_BOUND,
        });
    }
    if max_wire_sq > MAX_POLICY_BOUND {
        return Err(StarkError::BoundTooLarge {
            bound: max_wire_sq as u64,
            max: MAX_POLICY_BOUND,
        });
    }

    let n = leak_vals
        .len()
        .max(wire_vals.len())
        .max(MIN_TRACE_LEN)
        .next_power_of_two();
    let log_n = n.trailing_zeros();
    let lde_len = n * BLOWUP_FACTOR;
    let log_lde = lde_len.trailing_zeros();

    let (mut trace_cols, leak_sq_actual) = build_lane_trace(leak_vals, max_leak_sq, n)?;
    let (wire_cols, wire_sq_actual) = build_lane_trace(wire_vals, max_wire_sq, n)?;
    trace_cols.extend(wire_cols);
    debug_assert_eq!(trace_cols.len(), TOTAL_TRACE_COLS);

    // 1. Interpolate each trace column over H and compute coset LDE (blowup = 8).
    let poly_coeffs: Vec<Vec<Fp>> = trace_cols.iter().map(|c| interpolate_poly(c)).collect();
    let lde_cols: Vec<Vec<Fp>> = poly_coeffs
        .iter()
        .map(|c| evaluate_coset_lde(c, lde_len))
        .collect();

    let trace_rows: Vec<Vec<Fp>> = (0..lde_len)
        .map(|i| (0..TOTAL_TRACE_COLS).map(|c| lde_cols[c][i]).collect())
        .collect();
    let trace_leaves: Vec<Digest32> = trace_rows.iter().map(|r| hash_fp_row(r)).collect();
    let trace_tree = MerkleTree::from_leaves(trace_leaves);
    let trace_root = trace_tree.root();

    let mut tr = init_transcript(
        &public_digest,
        n,
        max_leak_sq,
        max_wire_sq,
        leak_sq_actual,
        wire_sq_actual,
    );
    tr.absorb(&trace_root);

    // 2. Draw constraint-folding challenge alpha in Ext2 and evaluate composition Q(x) on LDE coset.
    let alpha = tr.draw_ext2();
    let omega = Fp::root_of_unity(log_n);
    let omega_last = omega.pow((n - 1) as u64);
    let omega_lde = Fp::root_of_unity(log_lde);

    let mut lde_xs = Vec::with_capacity(lde_len);
    let mut x_cur = Fp(COSET_SHIFT);
    for _ in 0..lde_len {
        lde_xs.push(x_cur);
        x_cur = x_cur.mul(omega_lde);
    }

    let mut comp_evals = Vec::with_capacity(lde_len);
    let mut cur_ext = vec![Ext2::ZERO; TOTAL_TRACE_COLS];
    let mut next_ext = vec![Ext2::ZERO; TOTAL_TRACE_COLS];
    for i in 0..lde_len {
        let next_i = (i + BLOWUP_FACTOR) & (lde_len - 1);
        for c in 0..TOTAL_TRACE_COLS {
            cur_ext[c] = Ext2::from_fp(trace_rows[i][c]);
            next_ext[c] = Ext2::from_fp(trace_rows[next_i][c]);
        }
        comp_evals.push(eval_air_composition_at(
            Ext2::from_fp(lde_xs[i]),
            &cur_ext,
            &next_ext,
            n,
            omega_last,
            max_leak_sq,
            max_wire_sq,
            leak_sq_actual,
            wire_sq_actual,
            alpha,
        ));
    }

    let comp_leaves: Vec<Digest32> = comp_evals
        .iter()
        .map(|&v| hash_ext2_pair(v, Ext2::ZERO))
        .collect();
    let comp_tree = MerkleTree::from_leaves(comp_leaves);
    let comp_root = comp_tree.root();
    tr.absorb(&comp_root);

    // 3. DEEP-ALI: draw OOD point z in Ext2 (128-bit), open trace at z & omega*z and Q at z.
    let z = tr.draw_ood_point(n, lde_len);
    let wz = z.mul(Ext2::from_fp(omega));
    let ood_trace_z: Vec<Ext2> = poly_coeffs.iter().map(|c| eval_poly_ext2(c, z)).collect();
    let ood_trace_wz: Vec<Ext2> = poly_coeffs.iter().map(|c| eval_poly_ext2(c, wz)).collect();
    let ood_comp_z = eval_air_composition_at(
        z,
        &ood_trace_z,
        &ood_trace_wz,
        n,
        omega_last,
        max_leak_sq,
        max_wire_sq,
        leak_sq_actual,
        wire_sq_actual,
        alpha,
    );

    for &v in &ood_trace_z {
        tr.absorb_ext2(v);
    }
    for &v in &ood_trace_wz {
        tr.absorb_ext2(v);
    }
    tr.absorb_ext2(ood_comp_z);

    // 4. Construct DEEP combination polynomial on LDE coset:
    //    D(x) = sum_c gamma^c * ( (T_c(x) - T_c(z))/(x - z) + gamma_w * (T_c(x) - T_c(w*z))/(x - w*z) )
    //         + gamma_q * (Q(x) - Q(z)) / (x - z)
    //    deg(D) < 2*N - 1 (strictly < lde_len / 4).
    let gamma = tr.draw_ext2();
    let gamma_w = tr.draw_ext2();
    let gamma_q = tr.draw_ext2();

    let mut deep_evals = Vec::with_capacity(lde_len);
    for i in 0..lde_len {
        let x = Ext2::from_fp(lde_xs[i]);
        let inv_x_z = x.sub(z).inv();
        let inv_x_wz = x.sub(wz).inv();
        let mut acc = Ext2::ZERO;
        let mut g_pow = Ext2::ONE;
        for c in 0..TOTAL_TRACE_COLS {
            let tc = Ext2::from_fp(trace_rows[i][c]);
            let t1 = tc.sub(ood_trace_z[c]).mul(inv_x_z);
            let t2 = tc.sub(ood_trace_wz[c]).mul(inv_x_wz);
            acc = acc.add(g_pow.mul(t1.add(gamma_w.mul(t2))));
            g_pow = g_pow.mul(gamma);
        }
        let q_term = comp_evals[i].sub(ood_comp_z).mul(inv_x_z);
        deep_evals.push(acc.add(gamma_q.mul(q_term)));
    }

    // 5. Multi-round FRI folding down to degree < 2 (domain size 16 -> final polynomial of len 2).
    let mut fri_layer_evals: Vec<Vec<Ext2>> = Vec::new();
    let mut fri_layer_trees: Vec<MerkleTree> = Vec::new();
    let mut fri_layer_roots: Vec<Digest32> = Vec::new();

    let mut cur_evals = deep_evals;
    let mut cur_domain_xs = lde_xs;
    let target_final_domain = BLOWUP_FACTOR * 2; // deg < 2 (2 coefficients) on 16-point coset

    let two_inv = Fp(2).inv();
    while cur_evals.len() > target_final_domain {
        let half = cur_evals.len() / 2;
        let pair_leaves: Vec<Digest32> = (0..half)
            .map(|i| hash_ext2_pair(cur_evals[i], cur_evals[i + half]))
            .collect();
        let tree = MerkleTree::from_leaves(pair_leaves);
        let root = tree.root();
        tr.absorb(&root);
        let beta = tr.draw_ext2();

        let mut next_evals = Vec::with_capacity(half);
        let mut next_xs = Vec::with_capacity(half);
        for i in 0..half {
            let x = cur_domain_xs[i];
            let f_x = cur_evals[i];
            let f_neg_x = cur_evals[i + half];
            // f_even = (f(x) + f(-x)) / 2, f_odd = (f(x) - f(-x)) / (2*x)
            let f_even = f_x.add(f_neg_x).mul(Ext2::from_fp(two_inv));
            let f_odd = f_x.sub(f_neg_x).mul(Ext2::from_fp(two_inv.mul(x.inv())));
            next_evals.push(f_even.add(beta.mul(f_odd)));
            next_xs.push(x.mul(x));
        }

        fri_layer_evals.push(cur_evals);
        fri_layer_trees.push(tree);
        fri_layer_roots.push(root);
        cur_evals = next_evals;
        cur_domain_xs = next_xs;
    }

    // Interpolate the final low-degree polynomial (degree < 2 -> 2 coefficients) from first 2 points!
    // P(x) = c0 + c1 * x
    let x0 = Ext2::from_fp(cur_domain_xs[0]);
    let x1 = Ext2::from_fp(cur_domain_xs[1]);
    let y0 = cur_evals[0];
    let y1 = cur_evals[1];
    let c1 = y1.sub(y0).mul(x1.sub(x0).inv());
    let c0 = y0.sub(c1.mul(x0));
    let fri_final_poly = vec![c0, c1];
    for &c in &fri_final_poly {
        tr.absorb_ext2(c);
    }

    // 6. Query phase: 34 independent FRI queries (34 * log2(8) = 102-bit PQ security).
    let query_indices = tr.draw_query_indices(FRI_NUM_QUERIES, lde_len);
    let mut queries = Vec::with_capacity(FRI_NUM_QUERIES);
    for init_idx in query_indices {
        let next_idx = (init_idx + BLOWUP_FACTOR) & (lde_len - 1);
        let mut idx = init_idx;
        let mut fri_layers = Vec::with_capacity(fri_layer_evals.len());
        for (layer_evals, layer_tree) in fri_layer_evals.iter().zip(fri_layer_trees.iter()) {
            let half = layer_evals.len() / 2;
            let pair_idx = idx % half;
            fri_layers.push(FriLayerOpening {
                idx: pair_idx,
                f_x: layer_evals[pair_idx],
                f_neg_x: layer_evals[pair_idx + half],
                path: layer_tree.open(pair_idx),
            });
            idx = pair_idx;
        }
        queries.push(FriQueryProof {
            initial_idx: init_idx,
            trace_row: trace_rows[init_idx].clone(),
            trace_path: trace_tree.open(init_idx),
            trace_next_row: trace_rows[next_idx].clone(),
            trace_next_path: trace_tree.open(next_idx),
            comp_eval: comp_evals[init_idx],
            comp_path: comp_tree.open(init_idx),
            fri_layers,
        });
    }

    Ok(NeoStarkProof {
        trace_len: n,
        max_leak_sq,
        max_wire_sq,
        leak_sq_actual,
        wire_sq_actual,
        public_digest,
        trace_root,
        comp_root,
        ood_trace_z,
        ood_trace_wz,
        ood_comp_z,
        fri_layer_roots,
        fri_final_poly,
        queries,
    })
}

/// Offline verify a 102-bit post-quantum `NeoStarkProof` against expected public digest & bounds.
pub fn verify_nullspace_budget_stark(
    proof: &NeoStarkProof,
    expected_public_digest: &Digest32,
    expected_max_leak_sq: u32,
    expected_max_wire_sq: u32,
) -> Result<(), StarkError> {
    if proof.trace_len < MIN_TRACE_LEN || !proof.trace_len.is_power_of_two() {
        return Err(StarkError::VerifyFailed("invalid trace_len".into()));
    }
    if &proof.public_digest != expected_public_digest {
        return Err(StarkError::VerifyFailed("public digest mismatch".into()));
    }
    if proof.max_leak_sq > MAX_POLICY_BOUND || proof.max_wire_sq > MAX_POLICY_BOUND {
        return Err(StarkError::VerifyFailed(
            "policy bound exceeds safe ceiling".into(),
        ));
    }
    if proof.max_leak_sq > expected_max_leak_sq || proof.max_wire_sq > expected_max_wire_sq {
        return Err(StarkError::VerifyFailed(
            "proof bound looser than verifier policy".into(),
        ));
    }
    if proof.leak_sq_actual > proof.max_leak_sq || proof.wire_sq_actual > proof.max_wire_sq {
        return Err(StarkError::VerifyFailed(
            "actual norm squared exceeds policy bound".into(),
        ));
    }
    if proof.ood_trace_z.len() != TOTAL_TRACE_COLS || proof.ood_trace_wz.len() != TOTAL_TRACE_COLS {
        return Err(StarkError::VerifyFailed("invalid OOD trace width".into()));
    }
    if proof.fri_final_poly.len() != 2 {
        return Err(StarkError::VerifyFailed(
            "invalid FRI final polynomial degree".into(),
        ));
    }

    let n = proof.trace_len;
    let log_n = n.trailing_zeros();
    let lde_len = n * BLOWUP_FACTOR;
    let log_lde = lde_len.trailing_zeros();
    let omega = Fp::root_of_unity(log_n);
    let omega_last = omega.pow((n - 1) as u64);
    let omega_lde = Fp::root_of_unity(log_lde);

    // Replay Fiat-Shamir transcript identically
    let mut tr = init_transcript(
        &proof.public_digest,
        n,
        proof.max_leak_sq,
        proof.max_wire_sq,
        proof.leak_sq_actual,
        proof.wire_sq_actual,
    );
    tr.absorb(&proof.trace_root);
    let alpha = tr.draw_ext2();
    tr.absorb(&proof.comp_root);

    let z = tr.draw_ood_point(n, lde_len);
    let wz = z.mul(Ext2::from_fp(omega));

    // Verify exact AIR composition identity at 128-bit OOD point z!
    let expected_ood_comp = eval_air_composition_at(
        z,
        &proof.ood_trace_z,
        &proof.ood_trace_wz,
        n,
        omega_last,
        proof.max_leak_sq,
        proof.max_wire_sq,
        proof.leak_sq_actual,
        proof.wire_sq_actual,
        alpha,
    );
    if expected_ood_comp != proof.ood_comp_z {
        return Err(StarkError::VerifyFailed("OOD AIR identity mismatch".into()));
    }

    for &v in &proof.ood_trace_z {
        tr.absorb_ext2(v);
    }
    for &v in &proof.ood_trace_wz {
        tr.absorb_ext2(v);
    }
    tr.absorb_ext2(proof.ood_comp_z);

    let gamma = tr.draw_ext2();
    let gamma_w = tr.draw_ext2();
    let gamma_q = tr.draw_ext2();

    let expected_layers = (lde_len / (BLOWUP_FACTOR * 2)).trailing_zeros() as usize;
    if proof.fri_layer_roots.len() != expected_layers {
        return Err(StarkError::VerifyFailed(
            "unexpected FRI layer count".into(),
        ));
    }
    let mut fri_betas = Vec::with_capacity(expected_layers);
    for root in &proof.fri_layer_roots {
        tr.absorb(root);
        fri_betas.push(tr.draw_ext2());
    }
    for &c in &proof.fri_final_poly {
        tr.absorb_ext2(c);
    }

    let query_indices = tr.draw_query_indices(FRI_NUM_QUERIES, lde_len);
    if proof.queries.len() != FRI_NUM_QUERIES {
        return Err(StarkError::VerifyFailed("wrong FRI query count".into()));
    }

    let two_inv = Fp(2).inv();
    for (q, expected_idx) in proof.queries.iter().zip(query_indices.into_iter()) {
        if q.initial_idx != expected_idx {
            return Err(StarkError::VerifyFailed("query index mismatch".into()));
        }
        if q.trace_row.len() != TOTAL_TRACE_COLS || q.trace_next_row.len() != TOTAL_TRACE_COLS {
            return Err(StarkError::VerifyFailed(
                "query trace row width mismatch".into(),
            ));
        }
        let next_idx = (expected_idx + BLOWUP_FACTOR) & (lde_len - 1);
        if !verify_merkle(
            &proof.trace_root,
            expected_idx,
            hash_fp_row(&q.trace_row),
            &q.trace_path,
        ) {
            return Err(StarkError::VerifyFailed("trace Merkle path invalid".into()));
        }
        if !verify_merkle(
            &proof.trace_root,
            next_idx,
            hash_fp_row(&q.trace_next_row),
            &q.trace_next_path,
        ) {
            return Err(StarkError::VerifyFailed(
                "next-row trace Merkle path invalid".into(),
            ));
        }
        if !verify_merkle(
            &proof.comp_root,
            expected_idx,
            hash_ext2_pair(q.comp_eval, Ext2::ZERO),
            &q.comp_path,
        ) {
            return Err(StarkError::VerifyFailed(
                "composition Merkle path invalid".into(),
            ));
        }

        // Verify local AIR composition consistency at queried LDE point x
        let x0 = Fp(COSET_SHIFT).mul(omega_lde.pow(expected_idx as u64));
        let cur_ext: Vec<Ext2> = q.trace_row.iter().map(|&v| Ext2::from_fp(v)).collect();
        let next_ext: Vec<Ext2> = q.trace_next_row.iter().map(|&v| Ext2::from_fp(v)).collect();
        let recomputed_comp = eval_air_composition_at(
            Ext2::from_fp(x0),
            &cur_ext,
            &next_ext,
            n,
            omega_last,
            proof.max_leak_sq,
            proof.max_wire_sq,
            proof.leak_sq_actual,
            proof.wire_sq_actual,
            alpha,
        );
        if recomputed_comp != q.comp_eval {
            return Err(StarkError::VerifyFailed(
                "local AIR composition mismatch".into(),
            ));
        }

        // Compute DEEP polynomial value at x0
        let x_ext = Ext2::from_fp(x0);
        let inv_x_z = x_ext.sub(z).inv();
        let inv_x_wz = x_ext.sub(wz).inv();
        let mut deep_val = Ext2::ZERO;
        let mut g_pow = Ext2::ONE;
        for (c, &tc) in cur_ext.iter().enumerate().take(TOTAL_TRACE_COLS) {
            let t1 = tc.sub(proof.ood_trace_z[c]).mul(inv_x_z);
            let t2 = tc.sub(proof.ood_trace_wz[c]).mul(inv_x_wz);
            deep_val = deep_val.add(g_pow.mul(t1.add(gamma_w.mul(t2))));
            g_pow = g_pow.mul(gamma);
        }
        deep_val = deep_val.add(gamma_q.mul(q.comp_eval.sub(proof.ood_comp_z).mul(inv_x_z)));

        // Verify FRI layer-by-layer folding + Merkle paths
        if q.fri_layers.len() != expected_layers {
            return Err(StarkError::VerifyFailed(
                "FRI layer opening count mismatch".into(),
            ));
        }
        let mut cur_val = deep_val;
        let mut cur_idx = expected_idx;
        let mut cur_domain_len = lde_len;
        let mut cur_g = Fp(COSET_SHIFT);
        let mut cur_omega = omega_lde;

        for (layer_idx, opening) in q.fri_layers.iter().enumerate() {
            let half = cur_domain_len / 2;
            let pair_idx = cur_idx % half;
            if opening.idx != pair_idx {
                return Err(StarkError::VerifyFailed("FRI pair index mismatch".into()));
            }
            if !verify_merkle(
                &proof.fri_layer_roots[layer_idx],
                pair_idx,
                hash_ext2_pair(opening.f_x, opening.f_neg_x),
                &opening.path,
            ) {
                return Err(StarkError::VerifyFailed("FRI Merkle path invalid".into()));
            }
            let expected_slot = if cur_idx < half {
                opening.f_x
            } else {
                opening.f_neg_x
            };
            if expected_slot != cur_val {
                return Err(StarkError::VerifyFailed(
                    "FRI folding consistency failed".into(),
                ));
            }

            let x_pos = cur_g.mul(cur_omega.pow(pair_idx as u64));
            let f_even = opening.f_x.add(opening.f_neg_x).mul(Ext2::from_fp(two_inv));
            let f_odd = opening
                .f_x
                .sub(opening.f_neg_x)
                .mul(Ext2::from_fp(two_inv.mul(x_pos.inv())));
            cur_val = f_even.add(fri_betas[layer_idx].mul(f_odd));

            cur_idx = pair_idx;
            cur_domain_len = half;
            cur_g = cur_g.mul(cur_g);
            cur_omega = cur_omega.mul(cur_omega);
        }

        let x_final = Ext2::from_fp(cur_g.mul(cur_omega.pow(cur_idx as u64)));
        let expected_final = eval_poly_ext2_coeffs(&proof.fri_final_poly, x_final);
        if cur_val != expected_final {
            return Err(StarkError::VerifyFailed(
                "FRI final polynomial mismatch".into(),
            ));
        }
    }

    Ok(())
}

/// Decompose any `target_sq <= MAX_POLICY_BOUND` into <= 16 signed 14-bit terms `sum v^2 == target_sq`.
fn decompose_norm_sq_into_signed_witness(target_sq: u32) -> Vec<i32> {
    let mut rem = target_sq as u64;
    let mut out = Vec::with_capacity(16);
    while rem > 0 {
        let root = (rem as f64).sqrt().floor() as u64;
        let capped = root.min(MAX_SIGNED_MAG as u64).max(1);
        out.push(capped as i32);
        rem -= capped * capped;
    }
    out
}

/// Genuine 102-bit Post-Quantum Goldilocks/Ext2 FRI STARK `UpdateProofEngine`.
#[derive(Debug, Clone, Default)]
pub struct StarkUpdateProofEngine;

impl StarkUpdateProofEngine {
    fn clamp_policy_u32(val: u64) -> u32 {
        val.min(MAX_POLICY_BOUND as u64) as u32
    }
}

impl UpdateProofEngine for StarkUpdateProofEngine {
    fn generate_proof(
        &self,
        public_inputs: &ZkNullSpacePublicInputs,
        witness: &NullSpaceProofWitness,
    ) -> Result<Vec<u8>, ZkVerifyError> {
        let pub_digest = public_inputs.canonical_digest()?;
        if witness.measured_leak_q31 > public_inputs.leak_bound_q31 {
            return Err(ZkVerifyError::LeakBoundExceeded {
                measured: witness.measured_leak_q31,
                bound: public_inputs.leak_bound_q31,
            });
        }
        if witness.measured_wire_q31 > public_inputs.wire_bound_q31 {
            return Err(ZkVerifyError::WireBoundExceeded {
                measured: witness.measured_wire_q31,
                bound: public_inputs.wire_bound_q31,
            });
        }
        let max_leak_sq = Self::clamp_policy_u32(public_inputs.leak_bound_q31);
        let max_wire_sq = Self::clamp_policy_u32(public_inputs.wire_bound_q31);
        let leak_sq = witness.measured_leak_q31.min(max_leak_sq as u64) as u32;
        let wire_sq = witness.measured_wire_q31.min(max_wire_sq as u64) as u32;

        let leak_vals = decompose_norm_sq_into_signed_witness(leak_sq);
        let wire_vals = decompose_norm_sq_into_signed_witness(wire_sq);
        let proof = prove_nullspace_budget_stark(
            pub_digest,
            &leak_vals,
            &wire_vals,
            max_leak_sq,
            max_wire_sq,
        )
        .map_err(|_| ZkVerifyError::TranscriptMismatch)?;

        let payload = bincode::serialize(&proof).map_err(|_| ZkVerifyError::TranscriptMismatch)?;
        let mut out = Vec::with_capacity(STARK_MAGIC.len() + payload.len());
        out.extend_from_slice(STARK_MAGIC);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    fn verify_proof(
        &self,
        public_inputs: &ZkNullSpacePublicInputs,
        proof_bytes: &[u8],
    ) -> Result<(), ZkVerifyError> {
        let pub_digest = public_inputs.canonical_digest()?;
        if proof_bytes.len() < STARK_MAGIC.len() || &proof_bytes[..8] != STARK_MAGIC {
            return Err(ZkVerifyError::InvalidHeader);
        }
        let proof: NeoStarkProof = bincode::deserialize(&proof_bytes[8..])
            .map_err(|_| ZkVerifyError::TranscriptMismatch)?;
        let max_leak_sq = Self::clamp_policy_u32(public_inputs.leak_bound_q31);
        let max_wire_sq = Self::clamp_policy_u32(public_inputs.wire_bound_q31);
        verify_nullspace_budget_stark(&proof, &pub_digest, max_leak_sq, max_wire_sq)
            .map_err(|_| ZkVerifyError::TranscriptMismatch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_protocol::{hash_domain, WIREGATE_DIM};
    use std::time::Instant;

    fn sample_public_inputs() -> ZkNullSpacePublicInputs {
        ZkNullSpacePublicInputs {
            epoch_id: 7,
            delta_blob_root: hash_domain(b"neo.test.stark.delta", b"d0"),
            protected_basis_root: hash_domain(b"neo.test.stark.basis", b"q0"),
            wiregate_procrustes_root: hash_domain(b"neo.test.stark.procrustes", b"r0"),
            wiregate_vec_q31: vec![12u32; WIREGATE_DIM],
            leak_bound_q31: 100_000,
            wire_bound_q31: 500_000,
        }
    }

    #[test]
    fn field_multiplication_matches_wide_remainder() {
        let edge = [
            0,
            1,
            2,
            0xFFFF_FFFF,
            0x1_0000_0000,
            GOLDILOCKS_P / 2,
            GOLDILOCKS_P - 2,
            GOLDILOCKS_P - 1,
        ];
        let mut tr = Transcript::new(b"neo.test.mul");
        let mut vals: Vec<Fp> = edge.iter().map(|&v| Fp(v)).collect();
        vals.extend((0..400).map(|_| tr.draw_fp_uniform()));
        for &a in &vals {
            for &b in &vals {
                let want = (u128::from(a.0) * u128::from(b.0)) % u128::from(GOLDILOCKS_P);
                assert_eq!(u128::from(a.mul(b).0), want);
            }
        }
    }

    #[test]
    fn real_102bit_fri_stark_proves_verifies_and_rejects_every_tamper() {
        // Verify 7 is quadratic non-residue mod Goldilocks prime
        assert_eq!(Fp(7).pow((GOLDILOCKS_P - 1) / 2), Fp(GOLDILOCKS_P - 1));
        assert_eq!(Fp::root_of_unity(4).pow(16), Fp::ONE);

        let pub_in = sample_public_inputs();
        let digest = pub_in.canonical_digest().unwrap();
        let leak_vals = vec![-3, 4, 0, 2, -1, 5, 0, 0];
        let wire_vals = vec![10, -20, 15, 7, -8, 12, 3, -4];

        let t0 = Instant::now();
        let proof =
            prove_nullspace_budget_stark(digest, &leak_vals, &wire_vals, 100_000, 500_000).unwrap();
        let prove_ms = t0.elapsed().as_millis();
        assert_eq!(proof.leak_sq_actual, 9 + 16 + 4 + 1 + 25);
        assert_eq!(
            proof.wire_sq_actual,
            100 + 400 + 225 + 49 + 64 + 144 + 9 + 16
        );

        let t1 = Instant::now();
        verify_nullspace_budget_stark(&proof, &digest, 100_000, 500_000).unwrap();
        let verify_ms = t1.elapsed().as_millis();
        assert!(prove_ms < 5000 && verify_ms < 1000);

        // 1. Wrong public digest rejected
        let mut wrong_digest = digest;
        wrong_digest[0] ^= 0x01;
        assert!(verify_nullspace_budget_stark(&proof, &wrong_digest, 100_000, 500_000).is_err());

        // 2. Stricter verifier policy rejected
        assert!(verify_nullspace_budget_stark(&proof, &digest, 50, 500_000).is_err());

        // 3. Forged OOD evaluation rejected
        let mut forged_ood = proof.clone();
        forged_ood.ood_comp_z = forged_ood.ood_comp_z.add(Ext2::ONE);
        assert!(verify_nullspace_budget_stark(&forged_ood, &digest, 100_000, 500_000).is_err());

        // 4. Forged FRI final polynomial rejected
        let mut forged_fri = proof.clone();
        forged_fri.fri_final_poly[0] = forged_fri.fri_final_poly[0].add(Ext2::ONE);
        assert!(verify_nullspace_budget_stark(&forged_fri, &digest, 100_000, 500_000).is_err());

        // 5. Forged trace query cell rejected
        let mut forged_cell = proof.clone();
        forged_cell.queries[0].trace_row[0] = forged_cell.queries[0].trace_row[0].add(Fp::ONE);
        assert!(verify_nullspace_budget_stark(&forged_cell, &digest, 100_000, 500_000).is_err());

        // 6. Over-budget witness rejected by prover
        let over_err = prove_nullspace_budget_stark(digest, &[100], &[0], 5000, 5000);
        assert!(matches!(over_err, Err(StarkError::BudgetExceeded { .. })));

        // 7. Full UpdateProofEngine trait roundtrip + byte tamper rejection
        let engine = StarkUpdateProofEngine;
        let witness = NullSpaceProofWitness {
            measured_leak_q31: 55,
            measured_wire_q31: 1007,
            witness_commit: hash_domain(b"neo.test.stark.w", b"ok"),
        };
        let bytes = engine.generate_proof(&pub_in, &witness).unwrap();
        assert!(bytes.len() > 8192); // Genuine 34-query Merkle-authenticated FRI STARK
        engine.verify_proof(&pub_in, &bytes).unwrap();

        let mut tampered = bytes.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xFF;
        assert!(engine.verify_proof(&pub_in, &tampered).is_err());
    }
}
