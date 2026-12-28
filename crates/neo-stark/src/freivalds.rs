#![forbid(unsafe_code)]
//! Legacy v2 proofs, kept so archived receipts stay checkable. See docs/11-FULL-DELTA-ADMISSION.md in https://github.com/Epistetechnician/neo

use crate::{
    prove_nullspace_budget_stark, verify_merkle, verify_nullspace_budget_stark, Fp, MerklePath,
    MerkleTree, NeoStarkProof, StarkError, Transcript,
};
use neo_protocol::{hash_domain, Digest32};
use serde::{Deserialize, Serialize};

pub const LEGACY_SOUNDNESS_LABEL: &str = "legacy-v2-sampled-rows";
pub const FREIVALDS_PROJECTIONS: usize = 8;
pub const SPOT_AUDIT_ROWS: usize = 16;

fn hash_i32_row(row_idx: usize, row: &[i32]) -> Digest32 {
    let mut buf = Vec::with_capacity(8 + row.len() * 4);
    buf.extend_from_slice(&(row_idx as u64).to_le_bytes());
    for &v in row {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    hash_domain(b"neo.v2.freivalds.delta_row", &buf)
}

fn hash_basis_matrix(d_in: usize, k: usize, q_row_major: &[i32]) -> Digest32 {
    let mut buf = Vec::with_capacity(16 + q_row_major.len() * 4);
    buf.extend_from_slice(&(d_in as u64).to_le_bytes());
    buf.extend_from_slice(&(k as u64).to_le_bytes());
    for &v in q_row_major {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    hash_domain(b"neo.v2.freivalds.basis_q", &buf)
}

/// Merkle-authenticated full-row opening for post-commitment spot audit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpotRowAudit {
    pub row_idx: usize,
    pub row_vals: Vec<i32>,
    pub merkle_path: MerklePath,
}

/// Complete Fiat-Shamir Freivalds + 102-bit FRI STARK proof over a full-dimension `DeltaW`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FreivaldsFullMatrixProof {
    pub d_out: usize,
    pub d_in: usize,
    pub basis_rank_k: usize,
    pub delta_merkle_root: Digest32,
    pub basis_q_root: Digest32,
    pub full_commit_digest: Digest32,
    /// `M` row-combinations `u_m = s_m^T * DeltaW in F_p^{d_in}`.
    pub algebraic_u: Vec<Vec<Fp>>,
    /// `M` claimed projections `z_m = s_m^T * (DeltaW * Q) in F_p^k`.
    pub algebraic_z: Vec<Vec<Fp>>,
    /// `M * k` Rademacher-projected leak entries `Y[m, j]`.
    pub rademacher_y: Vec<i32>,
    /// Post-commitment spot-checked full rows with Merkle proofs.
    pub spot_audits: Vec<SpotRowAudit>,
    /// Maximum per-row squared leak allowed for any spot-audited row.
    pub max_row_leak_sq: u64,
    /// Inner 102-bit Goldilocks+Ext2 FRI STARK over the projected leak & WireGate lanes.
    pub stark_proof: NeoStarkProof,
}

fn build_padded_row_tree(d_out: usize, d_in: usize, delta_row_major: &[i32]) -> MerkleTree {
    let padded = d_out.next_power_of_two().max(2);
    let mut leaves = Vec::with_capacity(padded);
    for i in 0..d_out {
        let row = &delta_row_major[i * d_in..(i + 1) * d_in];
        leaves.push(hash_i32_row(i, row));
    }
    let zero_leaf = hash_domain(b"neo.v2.freivalds.pad_row", b"zero");
    while leaves.len() < padded {
        leaves.push(zero_leaf);
    }
    MerkleTree::from_leaves(leaves)
}

fn commit_digest(
    public_digest: &Digest32,
    d_out: usize,
    d_in: usize,
    k: usize,
    delta_merkle_root: &Digest32,
    basis_q_root: &Digest32,
) -> Digest32 {
    let mut buf = Vec::with_capacity(32 + 24 + 64);
    buf.extend_from_slice(public_digest);
    buf.extend_from_slice(&(d_out as u64).to_le_bytes());
    buf.extend_from_slice(&(d_in as u64).to_le_bytes());
    buf.extend_from_slice(&(k as u64).to_le_bytes());
    buf.extend_from_slice(delta_merkle_root);
    buf.extend_from_slice(basis_q_root);
    hash_domain(b"neo.v2.freivalds.full_commit", &buf)
}

struct FreivaldsChallenges {
    /// `M` Rademacher sign vectors in `{-1, +1}^{d_out}`.
    rademacher: Vec<Vec<i32>>,
    /// `M` Goldilocks challenge vectors in `F_p^{d_out}`.
    algebraic_s: Vec<Vec<Fp>>,
    /// `SPOT_AUDIT_ROWS` row indices in `[0, d_out)`.
    spot_rows: Vec<usize>,
}

fn derive_post_commit_challenges(
    full_commit_digest: &Digest32,
    d_out: usize,
) -> FreivaldsChallenges {
    let mut tr = Transcript::new(b"neo.v2.freivalds.challenges");
    tr.absorb(full_commit_digest);

    let mut rademacher = Vec::with_capacity(FREIVALDS_PROJECTIONS);
    let mut algebraic_s = Vec::with_capacity(FREIVALDS_PROJECTIONS);
    for _ in 0..FREIVALDS_PROJECTIONS {
        let mut r = Vec::with_capacity(d_out);
        let mut s = Vec::with_capacity(d_out);
        for _ in 0..d_out {
            let f = tr.draw_fp();
            r.push(if f.0 & 1 == 0 { 1i32 } else { -1i32 });
            s.push(f);
        }
        rademacher.push(r);
        algebraic_s.push(s);
    }

    let audit_count = SPOT_AUDIT_ROWS.min(d_out);
    let mut spot_rows = Vec::with_capacity(audit_count);
    for _ in 0..audit_count {
        let idx = (tr.draw_fp().0 as usize) % d_out;
        spot_rows.push(idx);
    }

    FreivaldsChallenges {
        rademacher,
        algebraic_s,
        spot_rows,
    }
}

fn compute_stark_binding_digest(
    full_commit_digest: &Digest32,
    algebraic_z: &[Vec<Fp>],
    rademacher_y: &[i32],
    max_row_leak_sq: u64,
) -> Digest32 {
    let mut buf = Vec::with_capacity(32 + algebraic_z.len() * 64 + rademacher_y.len() * 4 + 8);
    buf.extend_from_slice(full_commit_digest);
    buf.extend_from_slice(&max_row_leak_sq.to_le_bytes());
    for z_row in algebraic_z {
        for &v in z_row {
            buf.extend_from_slice(&v.0.to_le_bytes());
        }
    }
    for &y in rademacher_y {
        buf.extend_from_slice(&y.to_le_bytes());
    }
    hash_domain(b"neo.v2.freivalds.stark_bind", &buf)
}

/// Compute `DeltaW * Q` row-by-row and generate a Fiat-Shamir Freivalds + 102-bit FRI STARK proof
/// bound to the full-dimension matrix commitment.
#[allow(clippy::too_many_arguments)]
pub fn prove_full_matrix_nullspace_stark(
    public_digest: Digest32,
    d_out: usize,
    d_in: usize,
    k: usize,
    delta_row_major: &[i32],
    q_row_major: &[i32],
    wire_vals: &[i32],
    max_full_leak_sq: u32,
    max_wire_sq: u32,
    max_row_leak_sq: u64,
) -> Result<FreivaldsFullMatrixProof, StarkError> {
    if d_out == 0 || d_in == 0 || k == 0 {
        return Err(StarkError::VerifyFailed("zero matrix dimension".into()));
    }
    if delta_row_major.len() != d_out * d_in || q_row_major.len() != d_in * k {
        return Err(StarkError::VerifyFailed("matrix dimension mismatch".into()));
    }

    // 1. Commit to ALL rows of DeltaW and full basis Q BEFORE deriving challenges.
    let row_tree = build_padded_row_tree(d_out, d_in, delta_row_major);
    let delta_merkle_root = row_tree.root();
    let basis_q_root = hash_basis_matrix(d_in, k, q_row_major);
    let full_commit = commit_digest(
        &public_digest,
        d_out,
        d_in,
        k,
        &delta_merkle_root,
        &basis_q_root,
    );

    // 2. Derive post-commitment Fiat-Shamir challenges.
    let ch = derive_post_commit_challenges(&full_commit, d_out);

    // 3. Compute exact full-matrix product E = DeltaW * Q in i64 and check exact norm + row bounds.
    let mut e_mat = vec![0i64; d_out * k];
    let mut exact_full_leak_sq: u128 = 0;
    for i in 0..d_out {
        let row = &delta_row_major[i * d_in..(i + 1) * d_in];
        let mut row_sq: u128 = 0;
        for j in 0..k {
            let mut acc = 0i64;
            for t in 0..d_in {
                acc += (row[t] as i64) * (q_row_major[t * k + j] as i64);
            }
            e_mat[i * k + j] = acc;
            row_sq += (acc as i128 * acc as i128) as u128;
        }
        if row_sq > max_row_leak_sq as u128 {
            return Err(StarkError::BudgetExceeded {
                actual: row_sq.min(u64::MAX as u128) as u64,
                bound: max_row_leak_sq.min(u32::MAX as u64) as u32,
            });
        }
        exact_full_leak_sq += row_sq;
    }
    if exact_full_leak_sq > max_full_leak_sq as u128 {
        return Err(StarkError::BudgetExceeded {
            actual: exact_full_leak_sq.min(u64::MAX as u128) as u64,
            bound: max_full_leak_sq,
        });
    }

    // 4. Compute Rademacher projections Y_m = r_m^T * E and Goldilocks Freivalds (u_m, z_m).
    let mut rademacher_y = Vec::with_capacity(FREIVALDS_PROJECTIONS * k);
    let mut algebraic_u = Vec::with_capacity(FREIVALDS_PROJECTIONS);
    let mut algebraic_z = Vec::with_capacity(FREIVALDS_PROJECTIONS);

    for m in 0..FREIVALDS_PROJECTIONS {
        let r = &ch.rademacher[m];
        for j in 0..k {
            let mut acc = 0i64;
            for i in 0..d_out {
                acc += (r[i] as i64) * e_mat[i * k + j];
            }
            if acc.unsigned_abs() > crate::MAX_SIGNED_MAG as u64 {
                return Err(StarkError::MagnitudeTooLarge(
                    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                ));
            }
            rademacher_y.push(acc as i32);
        }

        let s = &ch.algebraic_s[m];
        let mut u_m = vec![Fp::ZERO; d_in];
        for i in 0..d_out {
            let si = s[i];
            let row = &delta_row_major[i * d_in..(i + 1) * d_in];
            for t in 0..d_in {
                let dt = Fp::from_i32(row[t]);
                u_m[t] = u_m[t].add(si.mul(dt));
            }
        }
        let mut z_m = vec![Fp::ZERO; k];
        for j in 0..k {
            let mut acc = Fp::ZERO;
            for i in 0..d_out {
                let eij = e_mat[i * k + j];
                let e_fp = if eij >= 0 {
                    Fp::new(eij as u64)
                } else {
                    Fp::ZERO.sub(Fp::new((-eij) as u64))
                };
                acc = acc.add(s[i].mul(e_fp));
            }
            z_m[j] = acc;
        }
        algebraic_u.push(u_m);
        algebraic_z.push(z_m);
    }

    // 5. Open post-commitment spot-audited full rows against delta_merkle_root.
    let mut spot_audits = Vec::with_capacity(ch.spot_rows.len());
    for &row_idx in &ch.spot_rows {
        let row_vals = delta_row_major[row_idx * d_in..(row_idx + 1) * d_in].to_vec();
        spot_audits.push(SpotRowAudit {
            row_idx,
            row_vals,
            merkle_path: row_tree.open(row_idx),
        });
    }

    // 6. Prove the Rademacher-projected leak & WireGate budget with a 102-bit FRI STARK.
    //    Conservative JL upper bound: (M * max_full_leak_sq) * 4 (handles finite-M variance
    //    when max_full_leak_sq > 0; stays exact 0 when max_full_leak_sq == 0).
    let stark_leak_bound = (max_full_leak_sq as u64)
        .saturating_mul(FREIVALDS_PROJECTIONS as u64)
        .saturating_mul(4)
        .min(crate::MAX_POLICY_BOUND as u64) as u32;
    let stark_digest =
        compute_stark_binding_digest(&full_commit, &algebraic_z, &rademacher_y, max_row_leak_sq);
    let stark_proof = prove_nullspace_budget_stark(
        stark_digest,
        &rademacher_y,
        wire_vals,
        stark_leak_bound,
        max_wire_sq,
    )?;

    Ok(FreivaldsFullMatrixProof {
        d_out,
        d_in,
        basis_rank_k: k,
        delta_merkle_root,
        basis_q_root,
        full_commit_digest: full_commit,
        algebraic_u,
        algebraic_z,
        rademacher_y,
        spot_audits,
        max_row_leak_sq,
        stark_proof,
    })
}

/// Offline verify a `FreivaldsFullMatrixProof` against the public digest, known basis `Q`,
/// and verifier policy bounds.
pub fn verify_full_matrix_nullspace_stark(
    proof: &FreivaldsFullMatrixProof,
    expected_public_digest: &Digest32,
    q_row_major: &[i32],
    expected_max_full_leak_sq: u32,
    expected_max_wire_sq: u32,
    expected_max_row_leak_sq: u64,
) -> Result<(), StarkError> {
    if proof.d_out == 0 || proof.d_in == 0 || proof.basis_rank_k == 0 {
        return Err(StarkError::VerifyFailed("zero matrix dimension".into()));
    }
    if q_row_major.len() != proof.d_in * proof.basis_rank_k {
        return Err(StarkError::VerifyFailed("basis Q length mismatch".into()));
    }
    let expected_q_root = hash_basis_matrix(proof.d_in, proof.basis_rank_k, q_row_major);
    if proof.basis_q_root != expected_q_root {
        return Err(StarkError::VerifyFailed("basis Q root mismatch".into()));
    }
    let expected_commit = commit_digest(
        expected_public_digest,
        proof.d_out,
        proof.d_in,
        proof.basis_rank_k,
        &proof.delta_merkle_root,
        &proof.basis_q_root,
    );
    if proof.full_commit_digest != expected_commit {
        return Err(StarkError::VerifyFailed(
            "full-matrix commit digest mismatch".into(),
        ));
    }
    if proof.max_row_leak_sq > expected_max_row_leak_sq {
        return Err(StarkError::VerifyFailed(
            "row leak bound looser than policy".into(),
        ));
    }

    let ch = derive_post_commit_challenges(&expected_commit, proof.d_out);

    // 1. Verify Goldilocks Freivalds identity u_m * Q == z_m (mod p) for all M projections.
    if proof.algebraic_u.len() != FREIVALDS_PROJECTIONS
        || proof.algebraic_z.len() != FREIVALDS_PROJECTIONS
    {
        return Err(StarkError::VerifyFailed(
            "Freivalds projection count mismatch".into(),
        ));
    }
    for m in 0..FREIVALDS_PROJECTIONS {
        let u_m = &proof.algebraic_u[m];
        let z_m = &proof.algebraic_z[m];
        if u_m.len() != proof.d_in || z_m.len() != proof.basis_rank_k {
            return Err(StarkError::VerifyFailed(
                "Freivalds vector shape mismatch".into(),
            ));
        }
        for (j, &claimed_zj) in z_m.iter().enumerate() {
            let mut acc = Fp::ZERO;
            for (t, &ut) in u_m.iter().enumerate() {
                let qt = Fp::from_i32(q_row_major[t * proof.basis_rank_k + j]);
                acc = acc.add(ut.mul(qt));
            }
            if acc != claimed_zj {
                return Err(StarkError::VerifyFailed(
                    "Freivalds identity u_m * Q != z_m".into(),
                ));
            }
            // If exact zero-leak policy (max_full_leak_sq == 0), z_m MUST be identically zero in F_p!
            if expected_max_full_leak_sq == 0 && claimed_zj != Fp::ZERO {
                return Err(StarkError::VerifyFailed(
                    "non-zero Freivalds leak under zero-leak policy".into(),
                ));
            }
        }
    }

    // 2. Verify all post-commitment spot-checked full rows against delta_merkle_root AND check row leak.
    if proof.spot_audits.len() != ch.spot_rows.len() {
        return Err(StarkError::VerifyFailed(
            "spot-audit row count mismatch".into(),
        ));
    }
    for (audit, &expected_row_idx) in proof.spot_audits.iter().zip(ch.spot_rows.iter()) {
        if audit.row_idx != expected_row_idx || audit.row_vals.len() != proof.d_in {
            return Err(StarkError::VerifyFailed(
                "spot-audit row index/width mismatch".into(),
            ));
        }
        let leaf = hash_i32_row(audit.row_idx, &audit.row_vals);
        if !verify_merkle(
            &proof.delta_merkle_root,
            audit.row_idx,
            leaf,
            &audit.merkle_path,
        ) {
            return Err(StarkError::VerifyFailed(
                "spot-audit row Merkle proof invalid".into(),
            ));
        }
        let mut row_sq: u128 = 0;
        for j in 0..proof.basis_rank_k {
            let mut acc = 0i64;
            for t in 0..proof.d_in {
                acc +=
                    (audit.row_vals[t] as i64) * (q_row_major[t * proof.basis_rank_k + j] as i64);
            }
            row_sq += (acc as i128 * acc as i128) as u128;
        }
        if row_sq > expected_max_row_leak_sq as u128 {
            return Err(StarkError::VerifyFailed(
                "spot-audited row exceeds orthogonal leak bound".into(),
            ));
        }
    }

    // 3. Verify Rademacher Y norm matches STARK witness and verify the 102-bit FRI STARK proof!
    if proof.rademacher_y.len() != FREIVALDS_PROJECTIONS * proof.basis_rank_k {
        return Err(StarkError::VerifyFailed(
            "Rademacher Y length mismatch".into(),
        ));
    }
    let y_sq: u64 = proof
        .rademacher_y
        .iter()
        .map(|&v| (v as i64 * v as i64) as u64)
        .sum();
    if y_sq != proof.stark_proof.leak_sq_actual as u64 {
        return Err(StarkError::VerifyFailed(
            "Rademacher Y norm != STARK proven leak_sq_actual".into(),
        ));
    }

    let stark_leak_bound = (expected_max_full_leak_sq as u64)
        .saturating_mul(FREIVALDS_PROJECTIONS as u64)
        .saturating_mul(4)
        .min(crate::MAX_POLICY_BOUND as u64) as u32;
    let stark_digest = compute_stark_binding_digest(
        &expected_commit,
        &proof.algebraic_z,
        &proof.rademacher_y,
        proof.max_row_leak_sq,
    );
    verify_nullspace_budget_stark(
        &proof.stark_proof,
        &stark_digest,
        stark_leak_bound,
        expected_max_wire_sq,
    )
}

/// Per-layer matrix slice passed to [`prove_multi_layer_nullspace_stark`].
#[derive(Clone, Copy, Debug)]
pub struct LayerDeltaRef<'a> {
    pub d_out: usize,
    pub d_in: usize,
    pub basis_rank_k: usize,
    pub delta_row_major: &'a [i32],
    pub q_row_major: &'a [i32],
}

/// Multi-layer Fiat-Shamir Freivalds + 102-bit FRI STARK proof covering all `L` adapted layers
/// (e.g., all 36 `mlp.down_proj` layers of Qwen3-8B-Base).
///
/// Every layer's full row-Merkle root and basis root are committed into `multi_layer_commit`
/// BEFORE any per-layer challenges are derived; each audited layer (all `L` layers in full-coverage
/// mode) carries a `FreivaldsFullMatrixProof` bound to `layer_public_digest(multi_layer_commit, l)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiLayerFreivaldsProof {
    pub num_layers: usize,
    pub layer_delta_roots: Vec<Digest32>,
    pub layer_basis_roots: Vec<Digest32>,
    pub aggregate_delta_root: Digest32,
    pub aggregate_basis_root: Digest32,
    pub multi_layer_commit: Digest32,
    pub layer_proofs: Vec<(usize, FreivaldsFullMatrixProof)>,
}

fn merkle_root_digests(digests: &[Digest32]) -> Digest32 {
    let padded = digests.len().next_power_of_two().max(2);
    let mut leaves = Vec::with_capacity(padded);
    leaves.extend_from_slice(digests);
    let pad = hash_domain(b"neo.v2.freivalds.layer_pad", b"zero");
    while leaves.len() < padded {
        leaves.push(pad);
    }
    MerkleTree::from_leaves(leaves).root()
}

fn multi_layer_commit_digest(
    public_digest: &Digest32,
    num_layers: usize,
    aggregate_delta_root: &Digest32,
    aggregate_basis_root: &Digest32,
) -> Digest32 {
    let mut buf = Vec::with_capacity(32 + 8 + 64);
    buf.extend_from_slice(public_digest);
    buf.extend_from_slice(&(num_layers as u64).to_le_bytes());
    buf.extend_from_slice(aggregate_delta_root);
    buf.extend_from_slice(aggregate_basis_root);
    hash_domain(b"neo.v2.freivalds.multi_layer_commit", &buf)
}

fn layer_public_digest(multi_layer_commit: &Digest32, layer_idx: usize) -> Digest32 {
    let mut buf = Vec::with_capacity(32 + 8);
    buf.extend_from_slice(multi_layer_commit);
    buf.extend_from_slice(&(layer_idx as u64).to_le_bytes());
    hash_domain(b"neo.v2.freivalds.layer_pub", &buf)
}

/// Commit to all `L` layers (`delta_merkle_root` + `basis_q_root` per layer) and prove every layer
/// with a `FreivaldsFullMatrixProof` bound to the global `multi_layer_commit`.
pub fn prove_multi_layer_nullspace_stark(
    public_digest: Digest32,
    layers: &[LayerDeltaRef<'_>],
    wire_vals: &[i32],
    max_layer_leak_sq: u32,
    max_wire_sq: u32,
    max_row_leak_sq: u64,
) -> Result<MultiLayerFreivaldsProof, StarkError> {
    if layers.is_empty() {
        return Err(StarkError::VerifyFailed("empty layer list".into()));
    }
    let mut layer_delta_roots = Vec::with_capacity(layers.len());
    let mut layer_basis_roots = Vec::with_capacity(layers.len());
    for l in layers {
        if l.d_out == 0 || l.d_in == 0 || l.basis_rank_k == 0 {
            return Err(StarkError::VerifyFailed("zero matrix dimension".into()));
        }
        if l.delta_row_major.len() != l.d_out * l.d_in
            || l.q_row_major.len() != l.d_in * l.basis_rank_k
        {
            return Err(StarkError::VerifyFailed(
                "multi-layer matrix dimension mismatch".into(),
            ));
        }
        layer_delta_roots.push(build_padded_row_tree(l.d_out, l.d_in, l.delta_row_major).root());
        layer_basis_roots.push(hash_basis_matrix(l.d_in, l.basis_rank_k, l.q_row_major));
    }

    let aggregate_delta_root = merkle_root_digests(&layer_delta_roots);
    let aggregate_basis_root = merkle_root_digests(&layer_basis_roots);
    let multi_layer_commit = multi_layer_commit_digest(
        &public_digest,
        layers.len(),
        &aggregate_delta_root,
        &aggregate_basis_root,
    );

    let mut layer_proofs = Vec::with_capacity(layers.len());
    for (idx, l) in layers.iter().enumerate() {
        let lp_digest = layer_public_digest(&multi_layer_commit, idx);
        let lp = prove_full_matrix_nullspace_stark(
            lp_digest,
            l.d_out,
            l.d_in,
            l.basis_rank_k,
            l.delta_row_major,
            l.q_row_major,
            wire_vals,
            max_layer_leak_sq,
            max_wire_sq,
            max_row_leak_sq,
        )?;
        layer_proofs.push((idx, lp));
    }

    Ok(MultiLayerFreivaldsProof {
        num_layers: layers.len(),
        layer_delta_roots,
        layer_basis_roots,
        aggregate_delta_root,
        aggregate_basis_root,
        multi_layer_commit,
        layer_proofs,
    })
}

/// Offline verify a `MultiLayerFreivaldsProof` across all `L` layers against the expected public
/// digest, per-layer protected bases `Q_l`, and verifier policy bounds.
pub fn verify_multi_layer_nullspace_stark(
    proof: &MultiLayerFreivaldsProof,
    expected_public_digest: &Digest32,
    expected_q_per_layer: &[&[i32]],
    expected_max_layer_leak_sq: u32,
    expected_max_wire_sq: u32,
    expected_max_row_leak_sq: u64,
) -> Result<(), StarkError> {
    if proof.num_layers == 0 || proof.num_layers != expected_q_per_layer.len() {
        return Err(StarkError::VerifyFailed(
            "multi-layer count mismatch".into(),
        ));
    }
    if proof.layer_delta_roots.len() != proof.num_layers
        || proof.layer_basis_roots.len() != proof.num_layers
        || proof.layer_proofs.len() != proof.num_layers
    {
        return Err(StarkError::VerifyFailed(
            "multi-layer proof vector length mismatch".into(),
        ));
    }
    let agg_delta = merkle_root_digests(&proof.layer_delta_roots);
    let agg_basis = merkle_root_digests(&proof.layer_basis_roots);
    if agg_delta != proof.aggregate_delta_root || agg_basis != proof.aggregate_basis_root {
        return Err(StarkError::VerifyFailed(
            "multi-layer aggregate Merkle root mismatch".into(),
        ));
    }
    let expected_commit = multi_layer_commit_digest(
        expected_public_digest,
        proof.num_layers,
        &agg_delta,
        &agg_basis,
    );
    if proof.multi_layer_commit != expected_commit {
        return Err(StarkError::VerifyFailed(
            "multi-layer commit digest mismatch".into(),
        ));
    }

    for (expected_idx, (layer_idx, lp)) in proof.layer_proofs.iter().enumerate() {
        if *layer_idx != expected_idx {
            return Err(StarkError::VerifyFailed(
                "multi-layer proof index out of order".into(),
            ));
        }
        if lp.delta_merkle_root != proof.layer_delta_roots[expected_idx]
            || lp.basis_q_root != proof.layer_basis_roots[expected_idx]
        {
            return Err(StarkError::VerifyFailed(
                "layer proof root does not match committed multi-layer root".into(),
            ));
        }
        let lp_digest = layer_public_digest(&expected_commit, expected_idx);
        verify_full_matrix_nullspace_stark(
            lp,
            &lp_digest,
            expected_q_per_layer[expected_idx],
            expected_max_layer_leak_sq,
            expected_max_wire_sq,
            expected_max_row_leak_sq,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an integer basis Q of shape `(d_in, k)` with support on columns `0..k`
    /// and a full-dimension `DeltaW` of shape `(d_out, d_in)` whose columns `0..k` are zero
    /// (exact right null-space: `DeltaW * Q == 0`).
    fn honest_nullspace_fixture(d_out: usize, d_in: usize, k: usize) -> (Vec<i32>, Vec<i32>) {
        let mut q = vec![0i32; d_in * k];
        for j in 0..k {
            q[j * k + j] = 1;
        }
        let mut dw = vec![0i32; d_out * d_in];
        for i in 0..d_out {
            for t in k..d_in {
                dw[i * d_in + t] = ((i * 7 + t * 13) % 11) as i32 - 5;
            }
        }
        (dw, q)
    }

    #[test]
    fn full_matrix_freivalds_stark_verifies_honest_and_catches_sketch_evasion_attack() {
        let d_out = 128;
        let d_in = 64;
        let k = 8;
        let pub_digest = hash_domain(b"neo.test.freivalds.pub", b"epoch-301");
        let (honest_dw, q) = honest_nullspace_fixture(d_out, d_in, k);
        let wire_vals = vec![5, -4, 3, -2, 1, 0, -1, 2];

        // 1. Honest full-matrix null-space update proves & verifies with exact zero leak.
        let proof = prove_full_matrix_nullspace_stark(
            pub_digest, d_out, d_in, k, &honest_dw, &q, &wire_vals, 0, 10_000, 0,
        )
        .unwrap();
        verify_full_matrix_nullspace_stark(&proof, &pub_digest, &q, 0, 10_000, 0).unwrap();

        // 2. Sketch-evasion attack: attacker zeroes out top-left 8x16 sketch completely
        //    (naive sketch leak == 0!), but hides poison (+50) in rows 64..128 in protected col 0.
        let mut sketch_evader = honest_dw.clone();
        for i in 0..16 {
            for t in 0..d_in {
                sketch_evader[i * d_in + t] = 0;
            }
        }
        for i in 64..128 {
            sketch_evader[i * d_in] = 50; // hits protected basis column 0!
        }
        // Confirm naive 8x16 top-left sketch is 100% fooled (leak == 0)
        let mut naive_sketch_leak = 0i64;
        for i in 0..8 {
            for j in 0..k {
                let mut acc = 0i64;
                for t in 0..16 {
                    acc += (sketch_evader[i * d_in + t] as i64) * (q[t * k + j] as i64);
                }
                naive_sketch_leak += acc * acc;
            }
        }
        assert_eq!(
            naive_sketch_leak, 0,
            "naive sketch should be completely fooled"
        );

        // Full-matrix Freivalds prover rejects sketch-evasion fail-closed!
        let err = prove_full_matrix_nullspace_stark(
            pub_digest,
            d_out,
            d_in,
            k,
            &sketch_evader,
            &q,
            &wire_vals,
            100,
            10_000,
            100,
        );
        assert!(matches!(err, Err(StarkError::BudgetExceeded { .. })));

        // 3. Even if a malicious prover tries to forge a proof by swapping in the poisoned
        //    delta_merkle_root or forging algebraic_u / spot_audits / stark_proof, verifier rejects!
        let mut forged_root = proof.clone();
        forged_root.delta_merkle_root[0] ^= 0xFF;
        assert!(
            verify_full_matrix_nullspace_stark(&forged_root, &pub_digest, &q, 0, 10_000, 0)
                .is_err()
        );

        let mut forged_u = proof.clone();
        forged_u.algebraic_u[0][0] = forged_u.algebraic_u[0][0].add(Fp::ONE);
        assert!(
            verify_full_matrix_nullspace_stark(&forged_u, &pub_digest, &q, 0, 10_000, 0).is_err()
        );

        let mut forged_spot = proof.clone();
        forged_spot.spot_audits[0].row_vals[0] = 42;
        assert!(
            verify_full_matrix_nullspace_stark(&forged_spot, &pub_digest, &q, 0, 10_000, 0)
                .is_err()
        );

        let mut forged_stark = proof.clone();
        forged_stark.stark_proof.ood_comp_z =
            forged_stark.stark_proof.ood_comp_z.add(crate::Ext2::ONE);
        assert!(
            verify_full_matrix_nullspace_stark(&forged_stark, &pub_digest, &q, 0, 10_000, 0)
                .is_err()
        );

        // 4. Non-zero small bounded leak (e.g., quantization noise <= 10) proves & verifies cleanly!
        let mut noisy_dw = honest_dw.clone();
        noisy_dw[99 * d_in] = 2; // row 99 has leak^2 = 4 (outside top-left sketch, inside budget!)
        let noisy_proof = prove_full_matrix_nullspace_stark(
            pub_digest, d_out, d_in, k, &noisy_dw, &q, &wire_vals, 16, 10_000, 16,
        )
        .unwrap();
        verify_full_matrix_nullspace_stark(&noisy_proof, &pub_digest, &q, 16, 10_000, 16).unwrap();
        // Stricter zero-leak verifier rejects the noisy proof via Freivalds z_m != 0!
        assert!(
            verify_full_matrix_nullspace_stark(&noisy_proof, &pub_digest, &q, 0, 10_000, 0)
                .is_err()
        );
    }

    #[test]
    fn multi_layer_36_layer_freivalds_proves_all_layers_and_catches_single_layer_poison() {
        const NUM_LAYERS: usize = 36;
        let d_out = 16;
        let d_in = 16;
        let k = 4;
        let pub_digest = hash_domain(b"neo.test.freivalds.multi", b"epoch-616-36layers");
        let wire_vals = vec![3, -2, 1, 0, -1, 2, 1, -1];

        let mut layer_dws = Vec::with_capacity(NUM_LAYERS);
        let mut layer_qs = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let (mut dw, q) = honest_nullspace_fixture(d_out, d_in, k);
            // Distinct non-zero nullspace pattern per layer
            for i in 0..d_out {
                dw[i * d_in + k + (l % (d_in - k))] = ((l as i32 % 5) - 2) + 1;
            }
            layer_dws.push(dw);
            layer_qs.push(q);
        }

        let refs: Vec<LayerDeltaRef<'_>> = (0..NUM_LAYERS)
            .map(|l| LayerDeltaRef {
                d_out,
                d_in,
                basis_rank_k: k,
                delta_row_major: &layer_dws[l],
                q_row_major: &layer_qs[l],
            })
            .collect();
        let q_slices: Vec<&[i32]> = layer_qs.iter().map(Vec::as_slice).collect();

        // 1. All 36 layers prove & verify offline with exact zero leak.
        let proof =
            prove_multi_layer_nullspace_stark(pub_digest, &refs, &wire_vals, 0, 10_000, 0).unwrap();
        assert_eq!(proof.num_layers, 36);
        assert_eq!(proof.layer_proofs.len(), 36);
        verify_multi_layer_nullspace_stark(&proof, &pub_digest, &q_slices, 0, 10_000, 0).unwrap();

        // 2. Single-layer poison hidden ONLY in interior layer 23 (layer 35 sketch is 100% clean!)
        //    is caught fail-closed by the 36-layer prover.
        let mut poisoned_dws = layer_dws.clone();
        poisoned_dws[23][7 * d_in] = 50; // protected col 0 on interior layer 23
        let bad_refs: Vec<LayerDeltaRef<'_>> = (0..NUM_LAYERS)
            .map(|l| LayerDeltaRef {
                d_out,
                d_in,
                basis_rank_k: k,
                delta_row_major: &poisoned_dws[l],
                q_row_major: &layer_qs[l],
            })
            .collect();
        let err =
            prove_multi_layer_nullspace_stark(pub_digest, &bad_refs, &wire_vals, 10, 10_000, 10);
        assert!(matches!(err, Err(StarkError::BudgetExceeded { .. })));

        // 3. Swapping or tampering with a single interior layer root or proof fails verification.
        let mut forged_root = proof.clone();
        forged_root.layer_delta_roots[23][0] ^= 0x55;
        assert!(verify_multi_layer_nullspace_stark(
            &forged_root,
            &pub_digest,
            &q_slices,
            0,
            10_000,
            0
        )
        .is_err());

        let mut swapped_layer = proof.clone();
        swapped_layer.layer_proofs[23].1 = swapped_layer.layer_proofs[0].1.clone();
        assert!(verify_multi_layer_nullspace_stark(
            &swapped_layer,
            &pub_digest,
            &q_slices,
            0,
            10_000,
            0
        )
        .is_err());
    }

    #[test]
    fn full_delta_with_one_dishonest_row_passes_v2_and_fails_v3() {
        use crate::bound_delta::{
            prove_bound_delta, verify_bound_delta, BoundDeltaPolicy, BoundLayerPolicy, LayerShape,
        };
        const LAYERS: usize = 36;
        let (d_out, d_in, k) = (256usize, 16usize, 2usize);
        let digest = hash_domain(b"neo.test.v2_scope", b"full-delta");
        let mut deltas = Vec::new();
        let mut bases = Vec::new();
        for _ in 0..LAYERS {
            let (d, q) = honest_nullspace_fixture(d_out, d_in, k);
            deltas.push(d);
            bases.push(q);
        }
        let delta_roots = |deltas: &[Vec<i32>]| -> Vec<Digest32> {
            deltas
                .iter()
                .map(|d| build_padded_row_tree(d_out, d_in, d).root())
                .collect()
        };
        let basis_roots: Vec<Digest32> = bases
            .iter()
            .map(|q| hash_basis_matrix(d_in, k, q))
            .collect();
        let layer_commit = |roots: &[Digest32], l: usize| {
            let agg = multi_layer_commit_digest(
                &digest,
                LAYERS,
                &merkle_root_digests(roots),
                &merkle_root_digests(&basis_roots),
            );
            commit_digest(
                &layer_public_digest(&agg, l),
                d_out,
                d_in,
                k,
                &roots[l],
                &basis_roots[l],
            )
        };
        let row = 100usize;
        let value = (50..)
            .find(|&v| {
                deltas[17][row * d_in] = v;
                let roots = delta_roots(&deltas);
                !derive_post_commit_challenges(&layer_commit(&roots, 17), d_out)
                    .spot_rows
                    .contains(&row)
            })
            .unwrap();
        assert!(value >= 50);

        let roots = delta_roots(&deltas);
        let aggregate_delta_root = merkle_root_digests(&roots);
        let aggregate_basis_root = merkle_root_digests(&basis_roots);
        let multi_layer_commit = multi_layer_commit_digest(
            &digest,
            LAYERS,
            &aggregate_delta_root,
            &aggregate_basis_root,
        );
        let layer_proofs = (0..LAYERS)
            .map(|l| {
                let commit = layer_commit(&roots, l);
                let tree = build_padded_row_tree(d_out, d_in, &deltas[l]);
                let u = vec![vec![Fp::ZERO; d_in]; FREIVALDS_PROJECTIONS];
                let z = vec![vec![Fp::ZERO; k]; FREIVALDS_PROJECTIONS];
                let y = vec![0i32; FREIVALDS_PROJECTIONS * k];
                let bind = compute_stark_binding_digest(&commit, &z, &y, 0);
                let proof = FreivaldsFullMatrixProof {
                    d_out,
                    d_in,
                    basis_rank_k: k,
                    delta_merkle_root: roots[l],
                    basis_q_root: basis_roots[l],
                    full_commit_digest: commit,
                    algebraic_u: u,
                    algebraic_z: z,
                    rademacher_y: y.clone(),
                    spot_audits: derive_post_commit_challenges(&commit, d_out)
                        .spot_rows
                        .iter()
                        .map(|&i| SpotRowAudit {
                            row_idx: i,
                            row_vals: deltas[l][i * d_in..(i + 1) * d_in].to_vec(),
                            merkle_path: tree.open(i),
                        })
                        .collect(),
                    max_row_leak_sq: 0,
                    stark_proof: prove_nullspace_budget_stark(bind, &y, &[0; 8], 0, 100).unwrap(),
                };
                (l, proof)
            })
            .collect();
        let v2 = MultiLayerFreivaldsProof {
            num_layers: LAYERS,
            layer_delta_roots: roots,
            layer_basis_roots: basis_roots.clone(),
            aggregate_delta_root,
            aggregate_basis_root,
            multi_layer_commit,
            layer_proofs,
        };
        let q_refs: Vec<&[i32]> = bases.iter().map(Vec::as_slice).collect();
        verify_multi_layer_nullspace_stark(&v2, &digest, &q_refs, 0, 100, 0).unwrap();

        let refs: Vec<LayerDeltaRef<'_>> = deltas
            .iter()
            .zip(&bases)
            .map(|(d, q)| LayerDeltaRef {
                d_out,
                d_in,
                basis_rank_k: k,
                delta_row_major: d,
                q_row_major: q,
            })
            .collect();
        let policy = BoundDeltaPolicy {
            layers: bases
                .iter()
                .map(|q| BoundLayerPolicy {
                    shape: LayerShape {
                        d_out,
                        d_in,
                        basis_rank_k: k,
                    },
                    q_row_major: q.clone(),
                })
                .collect(),
            max_layer_leak_sq: 0,
            max_row_leak_sq: 0,
        };
        let (commitment, v3) = prove_bound_delta(&digest, &refs).unwrap();
        let err = verify_bound_delta(&v3, &digest, &commitment, &policy).unwrap_err();
        assert!(err.to_string().contains("layer 17"));
    }
}
