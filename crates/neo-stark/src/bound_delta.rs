#![forbid(unsafe_code)]

use crate::freivalds::LayerDeltaRef;
use crate::{
    evaluate_coset_lde, verify_merkle, Fp, MerklePath, MerkleTree, StarkError, Transcript,
    GOLDILOCKS_P,
};
use neo_protocol::{hash_domain, Digest32};
use serde::{Deserialize, Serialize};

pub const RATE_INV: usize = 4;
pub const COLUMN_QUERIES: usize = 189;
pub const COMBINATIONS: usize = 3;
pub const MAX_CODE_LEN: usize = 1 << 20;
const HASH_BLOCK_ROWS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerShape {
    pub d_out: usize,
    pub d_in: usize,
    pub basis_rank_k: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundLayerPolicy {
    pub shape: LayerShape,
    pub q_row_major: Vec<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundDeltaPolicy {
    pub layers: Vec<BoundLayerPolicy>,
    pub max_layer_leak_sq: u64,
    pub max_row_leak_sq: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct DeltaMatrixRef<'a> {
    pub d_out: usize,
    pub d_in: usize,
    pub delta_row_major: &'a [i32],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColumnOpening {
    pub values: Vec<Fp>,
    pub path: MerklePath,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundLayerProof {
    pub shape: LayerShape,
    pub column_root: Digest32,
    pub residual: Vec<i64>,
    pub combinations: Vec<Vec<Fp>>,
    pub columns: Vec<ColumnOpening>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundMultiLayerProof {
    pub layers: Vec<BoundLayerProof>,
}

fn fail(msg: impl Into<String>) -> StarkError {
    StarkError::VerifyFailed(msg.into())
}

fn code_len(d_in: usize) -> Result<usize, StarkError> {
    if d_in == 0 || d_in > MAX_CODE_LEN / RATE_INV {
        return Err(fail("layer d_in outside supported range"));
    }
    Ok(d_in.next_power_of_two().max(2) * RATE_INV)
}

pub fn soundness_error_log2(d_in: usize) -> Result<f64, StarkError> {
    let n = code_len(d_in)? as f64;
    let miss = (1.0 + d_in as f64 / n) / 2.0;
    let query = COLUMN_QUERIES as f64 * miss.log2();
    let algebra = COMBINATIONS as f64 * ((n + 1.0) / GOLDILOCKS_P as f64).log2();
    let hi = query.max(algebra);
    Ok(hi + (1.0 + (query.min(algebra) - hi).exp2()).log2())
}

fn check_matrix(d_out: usize, d_in: usize, len: usize) -> Result<usize, StarkError> {
    if d_out == 0 || d_out.checked_mul(d_in) != Some(len) {
        return Err(fail("matrix dimension mismatch"));
    }
    code_len(d_in)
}

fn encode_row(row: &[i32], n: usize) -> Vec<Fp> {
    let coeffs: Vec<Fp> = row.iter().map(|&v| Fp::from_i64(i64::from(v))).collect();
    evaluate_coset_lde(&coeffs, n)
}

fn column_hasher(d_out: usize, col: usize) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(b"neo.v3.bound_delta.column\0");
    h.update(&(d_out as u64).to_le_bytes());
    h.update(&(col as u64).to_le_bytes());
    h
}

fn hash_column(d_out: usize, col: usize, values: &[Fp]) -> Digest32 {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.0.to_le_bytes()).collect();
    let mut h = column_hasher(d_out, col);
    h.update(&bytes);
    *h.finalize().as_bytes()
}

fn column_tree(m: &DeltaMatrixRef<'_>) -> Result<MerkleTree, StarkError> {
    let n = check_matrix(m.d_out, m.d_in, m.delta_row_major.len())?;
    let mut hashers: Vec<blake3::Hasher> = (0..n).map(|c| column_hasher(m.d_out, c)).collect();
    let mut bytes = Vec::with_capacity(HASH_BLOCK_ROWS * 8);
    for block in m.delta_row_major.chunks(m.d_in * HASH_BLOCK_ROWS) {
        let encoded: Vec<Vec<Fp>> = block
            .chunks_exact(m.d_in)
            .map(|row| encode_row(row, n))
            .collect();
        for (c, h) in hashers.iter_mut().enumerate() {
            bytes.clear();
            for row in &encoded {
                bytes.extend_from_slice(&row[c].0.to_le_bytes());
            }
            h.update(&bytes);
        }
    }
    Ok(MerkleTree::from_leaves(
        hashers.iter().map(|h| *h.finalize().as_bytes()).collect(),
    ))
}

fn delta_commitment(layers: impl ExactSizeIterator<Item = (usize, usize, Digest32)>) -> Digest32 {
    let mut buf = Vec::with_capacity(16 + layers.len() * 56);
    buf.extend_from_slice(&(RATE_INV as u64).to_le_bytes());
    buf.extend_from_slice(&(layers.len() as u64).to_le_bytes());
    for (idx, (d_out, d_in, root)) in layers.enumerate() {
        buf.extend_from_slice(&(idx as u64).to_le_bytes());
        buf.extend_from_slice(&(d_out as u64).to_le_bytes());
        buf.extend_from_slice(&(d_in as u64).to_le_bytes());
        buf.extend_from_slice(&root);
    }
    hash_domain(b"neo.v3.bound_delta.commitment", &buf)
}

pub fn commit_full_delta(layers: &[DeltaMatrixRef<'_>]) -> Result<Digest32, StarkError> {
    if layers.is_empty() {
        return Err(fail("empty layer list"));
    }
    let roots = layers
        .iter()
        .map(|m| Ok((m.d_out, m.d_in, column_tree(m)?.root())))
        .collect::<Result<Vec<_>, StarkError>>()?;
    Ok(delta_commitment(roots.into_iter()))
}

fn statement_digest(
    context: &Digest32,
    commitment: &Digest32,
    layers: &[BoundLayerProof],
    bases: &[&[i32]],
) -> Digest32 {
    let mut buf = Vec::with_capacity(64 + layers.len() * 72);
    buf.extend_from_slice(context);
    buf.extend_from_slice(commitment);
    for (layer, q) in layers.iter().zip(bases) {
        let q_bytes: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let e_bytes: Vec<u8> = layer
            .residual
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        buf.extend_from_slice(&(layer.shape.basis_rank_k as u64).to_le_bytes());
        buf.extend_from_slice(&hash_domain(b"neo.v3.bound_delta.basis", &q_bytes));
        buf.extend_from_slice(&hash_domain(b"neo.v3.bound_delta.residual", &e_bytes));
    }
    hash_domain(b"neo.v3.bound_delta.statement", &buf)
}

fn layer_transcript(statement: &Digest32, idx: usize) -> Transcript {
    let mut tr = Transcript::new(b"neo.v3.bound_delta.layer");
    tr.absorb(statement);
    tr.absorb(&(idx as u64).to_le_bytes());
    tr
}

fn draw_coefficients(tr: &mut Transcript, d_out: usize) -> Vec<Vec<Fp>> {
    (0..COMBINATIONS)
        .map(|_| (0..d_out).map(|_| tr.draw_fp_uniform()).collect())
        .collect()
}

fn draw_columns(tr: &mut Transcript, combinations: &[Vec<Fp>], n: usize) -> Vec<usize> {
    for u in combinations {
        let bytes: Vec<u8> = u.iter().flat_map(|v| v.0.to_le_bytes()).collect();
        tr.absorb(&bytes);
    }
    tr.draw_query_indices(COLUMN_QUERIES, n)
}

fn product_fits_field(d_in: usize, q_row_major: &[i32]) -> bool {
    let max_q = q_row_major
        .iter()
        .map(|q| q.unsigned_abs())
        .max()
        .unwrap_or(0);
    ((d_in as u128) << 31) * u128::from(max_q) < u128::from(GOLDILOCKS_P / 2)
}

fn residual_of(l: &LayerDeltaRef<'_>) -> Vec<i64> {
    let k = l.basis_rank_k;
    let mut out = Vec::with_capacity(l.d_out * k);
    for row in l.delta_row_major.chunks_exact(l.d_in) {
        let mut acc = vec![0i64; k];
        for (&w, q_row) in row.iter().zip(l.q_row_major.chunks_exact(k)) {
            for (a, &q) in acc.iter_mut().zip(q_row) {
                *a += i64::from(w) * i64::from(q);
            }
        }
        out.extend(acc);
    }
    out
}

pub fn prove_bound_delta(
    context: &Digest32,
    layers: &[LayerDeltaRef<'_>],
) -> Result<(Digest32, BoundMultiLayerProof), StarkError> {
    for l in layers {
        check_matrix(l.d_out, l.d_in, l.delta_row_major.len())?;
        if l.basis_rank_k == 0 || l.q_row_major.len() != l.d_in * l.basis_rank_k {
            return Err(fail("basis dimension mismatch"));
        }
        if !product_fits_field(l.d_in, l.q_row_major) {
            return Err(fail("basis can wrap the field"));
        }
    }
    prove_with_residuals(context, layers, layers.iter().map(residual_of).collect())
}

fn prove_with_residuals(
    context: &Digest32,
    layers: &[LayerDeltaRef<'_>],
    residuals: Vec<Vec<i64>>,
) -> Result<(Digest32, BoundMultiLayerProof), StarkError> {
    if layers.is_empty() {
        return Err(fail("empty layer list"));
    }
    let mut trees = Vec::with_capacity(layers.len());
    let mut proofs = Vec::with_capacity(layers.len());
    for (l, residual) in layers.iter().zip(residuals) {
        let tree = column_tree(&DeltaMatrixRef {
            d_out: l.d_out,
            d_in: l.d_in,
            delta_row_major: l.delta_row_major,
        })?;
        proofs.push(BoundLayerProof {
            shape: LayerShape {
                d_out: l.d_out,
                d_in: l.d_in,
                basis_rank_k: l.basis_rank_k,
            },
            column_root: tree.root(),
            residual,
            combinations: Vec::new(),
            columns: Vec::new(),
        });
        trees.push(tree);
    }
    let commitment = delta_commitment(
        proofs
            .iter()
            .map(|p| (p.shape.d_out, p.shape.d_in, p.column_root)),
    );
    let bases: Vec<&[i32]> = layers.iter().map(|l| l.q_row_major).collect();
    let statement = statement_digest(context, &commitment, &proofs, &bases);

    for (idx, ((l, tree), proof)) in layers.iter().zip(&trees).zip(&mut proofs).enumerate() {
        let n = code_len(l.d_in)?;
        let mut tr = layer_transcript(&statement, idx);
        let coefficients = draw_coefficients(&mut tr, l.d_out);
        proof.combinations = coefficients
            .iter()
            .map(|s| {
                let mut u = vec![Fp::ZERO; l.d_in];
                for (&si, row) in s.iter().zip(l.delta_row_major.chunks_exact(l.d_in)) {
                    for (ut, &w) in u.iter_mut().zip(row) {
                        *ut = ut.add(si.mul(Fp::from_i64(i64::from(w))));
                    }
                }
                u
            })
            .collect();
        let queries = draw_columns(&mut tr, &proof.combinations, n);
        proof.columns = queries
            .iter()
            .map(|&c| ColumnOpening {
                values: Vec::with_capacity(l.d_out),
                path: tree.open(c),
            })
            .collect();
        for row in l.delta_row_major.chunks_exact(l.d_in) {
            let encoded = encode_row(row, n);
            for (opening, &c) in proof.columns.iter_mut().zip(&queries) {
                opening.values.push(encoded[c]);
            }
        }
    }
    Ok((commitment, BoundMultiLayerProof { layers: proofs }))
}

fn canonical(values: &[Fp]) -> bool {
    values.iter().all(|v| v.0 < GOLDILOCKS_P)
}

fn dot(a: impl Iterator<Item = Fp>, b: impl Iterator<Item = Fp>) -> Fp {
    a.zip(b).fold(Fp::ZERO, |acc, (x, y)| acc.add(x.mul(y)))
}

fn check_layer_structure(
    idx: usize,
    layer: &BoundLayerProof,
    policy: &BoundLayerPolicy,
) -> Result<(), StarkError> {
    let shape = policy.shape;
    let n = code_len(shape.d_in)?;
    if shape.d_out == 0
        || shape.basis_rank_k == 0
        || policy.q_row_major.len() != shape.d_in * shape.basis_rank_k
    {
        return Err(fail(format!("layer {idx} policy is malformed")));
    }
    if !product_fits_field(shape.d_in, &policy.q_row_major) {
        return Err(fail(format!("layer {idx} basis can wrap the field")));
    }
    if layer.shape != shape {
        return Err(fail(format!("layer {idx} shape differs from policy")));
    }
    let depth = n.trailing_zeros() as usize;
    if layer.residual.len() != shape.d_out * shape.basis_rank_k
        || layer.combinations.len() != COMBINATIONS
        || layer
            .combinations
            .iter()
            .any(|u| u.len() != shape.d_in || !canonical(u))
        || layer.columns.len() != COLUMN_QUERIES
        || layer.columns.iter().any(|c| {
            c.values.len() != shape.d_out || c.path.siblings.len() != depth || !canonical(&c.values)
        })
    {
        return Err(fail(format!("layer {idx} proof is malformed")));
    }
    Ok(())
}

pub fn verify_bound_delta(
    proof: &BoundMultiLayerProof,
    context: &Digest32,
    declared_commitment: &Digest32,
    policy: &BoundDeltaPolicy,
) -> Result<(), StarkError> {
    if policy.layers.is_empty() || proof.layers.len() != policy.layers.len() {
        return Err(fail(format!(
            "proof covers {} layers, policy requires {}",
            proof.layers.len(),
            policy.layers.len()
        )));
    }
    for (idx, (layer, lp)) in proof.layers.iter().zip(&policy.layers).enumerate() {
        check_layer_structure(idx, layer, lp)?;
    }
    let commitment = delta_commitment(
        proof
            .layers
            .iter()
            .map(|p| (p.shape.d_out, p.shape.d_in, p.column_root)),
    );
    if &commitment != declared_commitment {
        return Err(fail("proof is bound to a different delta commitment"));
    }
    let bases: Vec<&[i32]> = policy
        .layers
        .iter()
        .map(|l| l.q_row_major.as_slice())
        .collect();
    let statement = statement_digest(context, &commitment, &proof.layers, &bases);
    for (idx, (layer, lp)) in proof.layers.iter().zip(&policy.layers).enumerate() {
        verify_layer(idx, layer, lp, &statement, policy)?;
    }
    Ok(())
}

fn verify_layer(
    idx: usize,
    layer: &BoundLayerProof,
    lp: &BoundLayerPolicy,
    statement: &Digest32,
    policy: &BoundDeltaPolicy,
) -> Result<(), StarkError> {
    let k = lp.shape.basis_rank_k;
    let n = code_len(lp.shape.d_in)?;
    let mut total = 0u128;
    for row in layer.residual.chunks_exact(k) {
        let row_sq = row.iter().fold(0u128, |acc, &e| {
            let m = u128::from(e.unsigned_abs());
            acc.saturating_add(m * m)
        });
        if row_sq > u128::from(policy.max_row_leak_sq) {
            return Err(fail(format!("layer {idx} row leak exceeds budget")));
        }
        total = total.saturating_add(row_sq);
    }
    if total > u128::from(policy.max_layer_leak_sq) {
        return Err(fail(format!("layer {idx} leak exceeds budget")));
    }

    let mut tr = layer_transcript(statement, idx);
    let coefficients = draw_coefficients(&mut tr, lp.shape.d_out);
    let queries = draw_columns(&mut tr, &layer.combinations, n);
    for (s, u) in coefficients.iter().zip(&layer.combinations) {
        for j in 0..k {
            let lhs = dot(
                u.iter().copied(),
                lp.q_row_major
                    .iter()
                    .skip(j)
                    .step_by(k)
                    .map(|&q| Fp::from_i64(i64::from(q))),
            );
            let rhs = dot(
                s.iter().copied(),
                layer
                    .residual
                    .iter()
                    .skip(j)
                    .step_by(k)
                    .map(|&e| Fp::from_i64(e)),
            );
            if lhs != rhs {
                return Err(fail(format!("layer {idx} Freivalds identity failed")));
            }
        }
    }
    for (opening, &c) in layer.columns.iter().zip(&queries) {
        let leaf = hash_column(lp.shape.d_out, c, &opening.values);
        if !verify_merkle(&layer.column_root, c, leaf, &opening.path) {
            return Err(fail(format!("layer {idx} column opening invalid")));
        }
    }
    for (s, u) in coefficients.iter().zip(&layer.combinations) {
        let encoded = evaluate_coset_lde(u, n);
        for (opening, &c) in layer.columns.iter().zip(&queries) {
            if dot(s.iter().copied(), opening.values.iter().copied()) != encoded[c] {
                return Err(fail(format!(
                    "layer {idx} combination disagrees with committed delta"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: usize = 36;
    const D_OUT: usize = 24;
    const D_IN: usize = 12;
    const K: usize = 2;
    const CTX: Digest32 = [7; 32];

    struct Fixture {
        deltas: Vec<Vec<i32>>,
        bases: Vec<Vec<i32>>,
    }

    impl Fixture {
        fn new() -> Self {
            let mut deltas = Vec::new();
            let mut bases = Vec::new();
            for l in 0..L {
                let mut q = vec![0; D_IN * K];
                for j in 0..K {
                    q[((l + j) % D_IN) * K + j] = 3;
                }
                let d = (0..D_OUT * D_IN)
                    .map(|i| {
                        let t = i % D_IN;
                        let protected = (0..K).any(|j| (l + j) % D_IN == t);
                        if protected {
                            0
                        } else {
                            ((i * 7 + l * 5) % 11) as i32 - 5
                        }
                    })
                    .collect();
                deltas.push(d);
                bases.push(q);
            }
            Self { deltas, bases }
        }

        fn refs(&self) -> Vec<LayerDeltaRef<'_>> {
            self.deltas
                .iter()
                .zip(&self.bases)
                .map(|(d, q)| LayerDeltaRef {
                    d_out: D_OUT,
                    d_in: D_IN,
                    basis_rank_k: K,
                    delta_row_major: d,
                    q_row_major: q,
                })
                .collect()
        }

        fn policy(&self, budget: u64) -> BoundDeltaPolicy {
            BoundDeltaPolicy {
                layers: self
                    .bases
                    .iter()
                    .map(|q| BoundLayerPolicy {
                        shape: LayerShape {
                            d_out: D_OUT,
                            d_in: D_IN,
                            basis_rank_k: K,
                        },
                        q_row_major: q.clone(),
                    })
                    .collect(),
                max_layer_leak_sq: budget,
                max_row_leak_sq: budget,
            }
        }

        fn commitment(&self) -> Digest32 {
            let m: Vec<_> = self
                .deltas
                .iter()
                .map(|d| DeltaMatrixRef {
                    d_out: D_OUT,
                    d_in: D_IN,
                    delta_row_major: d,
                })
                .collect();
            commit_full_delta(&m).unwrap()
        }
    }

    fn reason(r: Result<(), StarkError>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn honest_36_layers_verify_and_holder_recomputes_commitment() {
        let f = Fixture::new();
        let (c, p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        assert_eq!(c, f.commitment());
        verify_bound_delta(&p, &CTX, &c, &f.policy(0)).unwrap();
    }

    #[test]
    fn small_leak_passes_exact_budget_and_fails_one_below() {
        let mut f = Fixture::new();
        f.deltas[9][5 * D_IN + 9] = 2;
        let (c, p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        verify_bound_delta(&p, &CTX, &c, &f.policy(36)).unwrap();
        assert!(reason(verify_bound_delta(&p, &CTX, &c, &f.policy(35))).contains("layer 9"));
    }

    #[test]
    fn tampered_middle_layer_is_rejected() {
        let mut f = Fixture::new();
        let (honest_c, honest_p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        f.deltas[17][3 * D_IN + 5] = 1;
        assert_ne!(honest_c, f.commitment());
        assert!(verify_bound_delta(&honest_p, &CTX, &f.commitment(), &f.policy(0)).is_err());

        let (c, p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        assert!(reason(verify_bound_delta(&p, &CTX, &c, &f.policy(0))).contains("layer 17"));

        let zeros = vec![vec![0i64; D_OUT * K]; L];
        let (c, p) = prove_with_residuals(&CTX, &f.refs(), zeros).unwrap();
        assert!(reason(verify_bound_delta(&p, &CTX, &c, &f.policy(0)))
            .contains("layer 17 Freivalds identity failed"));
    }

    #[test]
    fn combinations_from_a_different_delta_are_rejected() {
        let clean = Fixture::new();
        let mut poisoned = Fixture::new();
        poisoned.deltas[17][3 * D_IN + 5] = 1;
        let zeros = vec![vec![0i64; D_OUT * K]; L];
        let (c, mut p) = prove_with_residuals(&CTX, &poisoned.refs(), zeros).unwrap();
        let policy = poisoned.policy(0);
        let bases: Vec<&[i32]> = poisoned.bases.iter().map(Vec::as_slice).collect();
        let statement = statement_digest(&CTX, &c, &p.layers, &bases);
        let n = code_len(D_IN).unwrap();
        let mut tr = layer_transcript(&statement, 17);
        let s = draw_coefficients(&mut tr, D_OUT);
        p.layers[17].combinations = s
            .iter()
            .map(|s| {
                (0..D_IN)
                    .map(|t| {
                        dot(
                            s.iter().copied(),
                            clean.deltas[17]
                                .iter()
                                .skip(t)
                                .step_by(D_IN)
                                .map(|&w| Fp::from_i64(i64::from(w))),
                        )
                    })
                    .collect()
            })
            .collect();
        let queries = draw_columns(&mut tr, &p.layers[17].combinations, n);
        let m = DeltaMatrixRef {
            d_out: D_OUT,
            d_in: D_IN,
            delta_row_major: &poisoned.deltas[17],
        };
        let tree = column_tree(&m).unwrap();
        let rows: Vec<Vec<Fp>> = poisoned.deltas[17]
            .chunks_exact(D_IN)
            .map(|r| encode_row(r, n))
            .collect();
        p.layers[17].columns = queries
            .iter()
            .map(|&q| ColumnOpening {
                values: rows.iter().map(|r| r[q]).collect(),
                path: tree.open(q),
            })
            .collect();
        assert!(reason(verify_bound_delta(&p, &CTX, &c, &policy))
            .contains("layer 17 combination disagrees with committed delta"));
    }

    #[test]
    fn swapped_layers_are_rejected() {
        let f = Fixture::new();
        let (c, p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        let mut swapped = p.clone();
        swapped.layers.swap(4, 21);
        assert!(reason(verify_bound_delta(&swapped, &CTX, &c, &f.policy(0)))
            .contains("different delta commitment"));

        let mut reordered = Fixture::new();
        reordered.deltas.swap(4, 21);
        assert_ne!(reordered.commitment(), c);
        let (c2, p2) = prove_bound_delta(&CTX, &reordered.refs()).unwrap();
        assert!(verify_bound_delta(&p2, &CTX, &c2, &f.policy(0)).is_err());
    }

    #[test]
    fn dropped_layer_and_wrong_shape_are_rejected() {
        let f = Fixture::new();
        let (c, p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        let mut dropped = p.clone();
        dropped.layers.remove(12);
        assert!(reason(verify_bound_delta(&dropped, &CTX, &c, &f.policy(0)))
            .contains("covers 35 layers, policy requires 36"));

        let (c35, p35) = prove_bound_delta(&CTX, &f.refs()[..35]).unwrap();
        assert!(verify_bound_delta(&p35, &CTX, &c35, &f.policy(0)).is_err());

        let mut reshaped = p;
        reshaped.layers[12].shape.d_out = 1;
        assert!(
            reason(verify_bound_delta(&reshaped, &CTX, &c, &f.policy(0))).contains("shape differs")
        );
    }

    #[test]
    fn replay_against_another_delta_or_context_is_rejected() {
        let f = Fixture::new();
        let (c, p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        let mut other = Fixture::new();
        other.deltas[0][D_IN - 1] += 1;
        let policy = f.policy(0);
        assert!(
            reason(verify_bound_delta(&p, &CTX, &other.commitment(), &policy))
                .contains("different delta commitment")
        );
        assert!(verify_bound_delta(&p, &[8; 32], &c, &policy).is_err());
    }

    #[test]
    fn non_canonical_field_elements_and_malformed_policy_are_rejected() {
        let f = Fixture::new();
        let (c, p) = prove_bound_delta(&CTX, &f.refs()).unwrap();
        let mut bad = p.clone();
        bad.layers[0].combinations[0][0].0 = GOLDILOCKS_P;
        assert!(verify_bound_delta(&bad, &CTX, &c, &f.policy(0)).is_err());
        let mut wrap = f.policy(0);
        wrap.layers[0].q_row_major[0] = i32::MAX;
        assert!(reason(verify_bound_delta(&p, &CTX, &c, &wrap)).contains("wrap"));
        let empty = BoundDeltaPolicy {
            layers: vec![],
            ..f.policy(0)
        };
        assert!(
            verify_bound_delta(&BoundMultiLayerProof { layers: vec![] }, &CTX, &c, &empty).is_err()
        );
    }

    #[test]
    fn computed_soundness_error_is_below_two_to_minus_128() {
        for d_in in [1, 12, 64, 1024, 4096, 12288, MAX_CODE_LEN / RATE_INV] {
            let bits = soundness_error_log2(d_in).unwrap();
            println!("d_in={d_in} log2_error={bits:.3}");
            assert!(bits <= -128.0, "d_in={d_in} gives 2^{bits}");
        }
    }
}
