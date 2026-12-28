#![forbid(unsafe_code)]

use crate::bound_delta::LayerShape;
use neo_protocol::{hash_domain, Digest32};
use thiserror::Error;

pub const MAGIC: &[u8; 8] = b"NEOFACT1";
pub const MAX_LAYERS: usize = 4096;
pub const MAX_DIM: usize = 1 << 18;
pub const MAX_TOTAL_RANK: usize = 4096;
const MAX_SCALE_LOG2: u32 = 60;
const MAX_THREADS: usize = 8;

#[derive(Debug, Error, PartialEq, Eq)]
#[error("{0}")]
pub struct FactoredError(String);

fn fail<T>(msg: impl Into<String>) -> Result<T, FactoredError> {
    Err(FactoredError(msg.into()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredLayer {
    pub d_out: usize,
    pub d_in: usize,
    pub rank: usize,
    pub b_row_major: Vec<i16>,
    pub a_row_major: Vec<i16>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredDelta {
    pub scale_log2: u32,
    pub layers: Vec<FactoredLayer>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactoredLayerPolicy {
    pub shape: LayerShape,
    pub q_row_major: Vec<i32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactoredPolicy {
    pub layers: Vec<FactoredLayerPolicy>,
    pub scale_log2: u32,
    pub q_scale_log2: u32,
    pub max_rank: usize,
    pub max_layer_leak_sq: f64,
    pub max_layer_norm_sq: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FullMerge {
    pub sum_digest: Digest32,
    pub divisor: usize,
    pub layer_leak_sq: Vec<f64>,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], FactoredError> {
        if n > self.0.len() {
            return fail("factored delta is truncated");
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, FactoredError> {
        let mut raw = [0u8; 4];
        raw.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(raw))
    }

    fn i16s(&mut self, n: usize) -> Result<Vec<i16>, FactoredError> {
        Ok(self
            .take(n * 2)?
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect())
    }
}

fn check_layer(l: &FactoredLayer) -> Result<(), FactoredError> {
    let dims_ok = (1..=MAX_DIM).contains(&l.d_out)
        && (1..=MAX_DIM).contains(&l.d_in)
        && (1..=MAX_TOTAL_RANK).contains(&l.rank);
    if !dims_ok || l.b_row_major.len() != l.d_out * l.rank || l.a_row_major.len() != l.rank * l.d_in
    {
        return fail("factored layer dimensions are invalid");
    }
    Ok(())
}

impl FactoredDelta {
    pub fn to_bytes(&self) -> Result<Vec<u8>, FactoredError> {
        if self.layers.is_empty() || self.layers.len() > MAX_LAYERS {
            return fail("factored delta has an invalid layer count");
        }
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&self.scale_log2.to_le_bytes());
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            check_layer(l)?;
            for v in [l.d_out, l.d_in, l.rank] {
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
            for v in l.b_row_major.iter().chain(&l.a_row_major) {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FactoredError> {
        let mut r = Reader(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return fail("not a factored delta");
        }
        let scale_log2 = r.u32()?;
        let count = r.u32()? as usize;
        if count == 0 || count > MAX_LAYERS {
            return fail("factored delta has an invalid layer count");
        }
        let mut layers = Vec::new();
        for _ in 0..count {
            let (d_out, d_in, rank) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
            if d_out > MAX_DIM || d_in > MAX_DIM || rank > MAX_TOTAL_RANK {
                return fail("factored layer dimensions are invalid");
            }
            let l = FactoredLayer {
                d_out,
                d_in,
                rank,
                b_row_major: r.i16s(d_out * rank)?,
                a_row_major: r.i16s(rank * d_in)?,
            };
            check_layer(&l)?;
            layers.push(l);
        }
        if !r.0.is_empty() {
            return fail("factored delta has trailing bytes");
        }
        Ok(Self { scale_log2, layers })
    }

    pub fn corner(
        &self,
        layer: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, FactoredError> {
        let Some(l) = self.layers.get(layer) else {
            return fail("compact layer is out of range");
        };
        if rows == 0 || cols == 0 || rows > l.d_out || cols > l.d_in {
            return fail("compact slice is larger than its layer");
        }
        let unit = pow2_neg(self.scale_log2);
        let mut row = vec![0i64; l.d_in];
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            row.fill(0);
            add_row(l, r, &mut row);
            out.extend(row[..cols].iter().map(|&v| v as f64 * unit));
        }
        Ok(out)
    }
}

pub fn commit_factored_bytes(bytes: &[u8]) -> Digest32 {
    hash_domain(b"neo.v4.factored_delta", bytes)
}

fn pow2_neg(log2: u32) -> f64 {
    (-f64::from(log2)).exp2()
}

fn add_row(l: &FactoredLayer, r: usize, acc: &mut [i64]) {
    let coeffs = &l.b_row_major[r * l.rank..(r + 1) * l.rank];
    for (&b, a_row) in coeffs.iter().zip(l.a_row_major.chunks_exact(l.d_in)) {
        for (w, &a) in acc.iter_mut().zip(a_row) {
            *w += i64::from(i32::from(b) * i32::from(a));
        }
    }
}

fn a_times_q(l: &FactoredLayer, p: &FactoredLayerPolicy) -> Vec<i64> {
    let k = p.shape.basis_rank_k;
    let mut out = vec![0i64; l.rank * k];
    for (a_row, acc) in l
        .a_row_major
        .chunks_exact(l.d_in)
        .zip(out.chunks_exact_mut(k))
    {
        for (&a, q_row) in a_row.iter().zip(p.q_row_major.chunks_exact(k)) {
            for (s, &q) in acc.iter_mut().zip(q_row) {
                *s += i64::from(a) * i64::from(q);
            }
        }
    }
    out
}

fn add_leak_row(l: &FactoredLayer, aq: &[i64], r: usize, acc: &mut [i128]) {
    let coeffs = &l.b_row_major[r * l.rank..(r + 1) * l.rank];
    for (&b, aq_row) in coeffs.iter().zip(aq.chunks_exact(acc.len())) {
        for (s, &v) in acc.iter_mut().zip(aq_row) {
            *s += i128::from(b) * i128::from(v);
        }
    }
}

fn sum_sq(row: &[i128]) -> Option<u128> {
    row.iter().try_fold(0u128, |acc, v| {
        let m = v.unsigned_abs();
        acc.checked_add(m.checked_mul(m)?)
    })
}

fn leak_sq(
    parts: &[(&FactoredLayer, Vec<i64>)],
    d_out: usize,
    k: usize,
) -> Result<u128, FactoredError> {
    let mut total = 0u128;
    let mut row = vec![0i128; k];
    for r in 0..d_out {
        row.fill(0);
        for (l, aq) in parts {
            add_leak_row(l, aq, r, &mut row);
        }
        match sum_sq(&row).and_then(|s| total.checked_add(s)) {
            Some(t) => total = t,
            None => return fail("leak is too large to represent"),
        }
    }
    Ok(total)
}

fn norm_sq(l: &FactoredLayer) -> i128 {
    let n = l.rank;
    let mut gram_a = vec![0i64; n * n];
    let mut gram_b = vec![0i64; n * n];
    let gram = |x: &dyn Fn(usize, usize) -> i16, len: usize, out: &mut [i64]| {
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = (0..len)
                    .map(|t| i64::from(x(i, t)) * i64::from(x(j, t)))
                    .sum();
            }
        }
    };
    gram(&|i, t| l.a_row_major[i * l.d_in + t], l.d_in, &mut gram_a);
    gram(&|i, t| l.b_row_major[t * n + i], l.d_out, &mut gram_b);
    gram_a
        .iter()
        .zip(&gram_b)
        .map(|(&x, &y)| i128::from(x) * i128::from(y))
        .sum()
}

pub fn sum_rows(parts: &[&FactoredLayer], mut f: impl FnMut(&[i64])) {
    let Some(first) = parts.first() else { return };
    let mut row = vec![0i64; first.d_in];
    for r in 0..first.d_out {
        row.fill(0);
        for l in parts {
            add_row(l, r, &mut row);
        }
        f(&row);
    }
}

pub fn parallel_map<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_THREADS)
        .min(count.max(1));
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    std::thread::scope(|s| {
        for (start, chunk) in slots.chunks_mut(count.div_ceil(threads).max(1)).enumerate() {
            let (f, base) = (&f, start * count.div_ceil(threads).max(1));
            s.spawn(move || {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(f(base + i));
                }
            });
        }
    });
    slots.into_iter().flatten().collect()
}

fn per_layer<T: Send>(
    count: usize,
    f: impl Fn(usize) -> Result<T, FactoredError> + Sync,
) -> Result<Vec<T>, FactoredError> {
    parallel_map(count, f).into_iter().collect()
}

impl FactoredPolicy {
    pub fn validate(&self) -> Result<(), FactoredError> {
        if self.layers.is_empty()
            || self.layers.len() > MAX_LAYERS
            || self.scale_log2 > MAX_SCALE_LOG2
            || self.q_scale_log2 > MAX_SCALE_LOG2
            || !(1..=MAX_TOTAL_RANK).contains(&self.max_rank)
            || !(self.max_layer_leak_sq.is_finite() && self.max_layer_leak_sq >= 0.0)
            || !(self.max_layer_norm_sq.is_finite() && self.max_layer_norm_sq >= 0.0)
        {
            return fail("factored policy is malformed");
        }
        for (i, p) in self.layers.iter().enumerate() {
            let s = p.shape;
            if !(1..=MAX_DIM).contains(&s.d_out)
                || !(1..=MAX_DIM).contains(&s.d_in)
                || s.basis_rank_k == 0
                || s.basis_rank_k > s.d_in
                || p.q_row_major.len() != s.d_in * s.basis_rank_k
            {
                return fail(format!("factored policy layer {i} is malformed"));
            }
            let widest = p.q_row_major.iter().map(|q| q.unsigned_abs()).max();
            if u128::from(widest.unwrap_or(0)) * (s.d_in as u128) >= 1 << 47 {
                return fail(format!("factored policy layer {i} basis can overflow"));
            }
        }
        Ok(())
    }

    fn check_shapes(&self, delta: &FactoredDelta) -> Result<(), FactoredError> {
        if delta.scale_log2 != self.scale_log2 {
            return fail("factored delta scale differs from policy");
        }
        if delta.layers.len() != self.layers.len() {
            return fail(format!(
                "factored delta covers {} layers, policy requires {}",
                delta.layers.len(),
                self.layers.len()
            ));
        }
        for (i, (l, p)) in delta.layers.iter().zip(&self.layers).enumerate() {
            check_layer(l)?;
            if (l.d_out, l.d_in) != (p.shape.d_out, p.shape.d_in) {
                return fail(format!("layer {i} shape differs from policy"));
            }
            if l.rank > self.max_rank {
                return fail(format!("layer {i} rank exceeds policy"));
            }
        }
        Ok(())
    }

    fn leak_unit(&self) -> f64 {
        pow2_neg(2 * (self.scale_log2 + self.q_scale_log2))
    }

    pub fn verify(&self, delta: &FactoredDelta) -> Result<(), FactoredError> {
        self.validate()?;
        self.check_shapes(delta)?;
        per_layer(self.layers.len(), |i| {
            let (l, p) = (&delta.layers[i], &self.layers[i]);
            let norm = norm_sq(l) as f64 * pow2_neg(2 * self.scale_log2);
            if norm > self.max_layer_norm_sq {
                return fail(format!("layer {i} norm exceeds budget"));
            }
            let k = p.shape.basis_rank_k;
            let leak = leak_sq(&[(l, a_times_q(l, p))], l.d_out, k)? as f64 * self.leak_unit();
            if leak > self.max_layer_leak_sq {
                return fail(format!("layer {i} leak exceeds budget"));
            }
            Ok(())
        })?;
        Ok(())
    }

    pub fn merge(&self, deltas: &[&FactoredDelta]) -> Result<FullMerge, FactoredError> {
        self.validate()?;
        if deltas.is_empty() {
            return fail("no deltas to merge");
        }
        for d in deltas {
            self.check_shapes(d)?;
        }
        let parts = per_layer(self.layers.len(), |i| {
            let p = &self.layers[i];
            let layers: Vec<&FactoredLayer> = deltas.iter().map(|d| &d.layers[i]).collect();
            if layers.iter().map(|l| l.rank).sum::<usize>() > MAX_TOTAL_RANK {
                return fail(format!("layer {i} merged rank is too large"));
            }
            let mut h = layer_hasher(i, p.shape.d_out, p.shape.d_in);
            let mut bytes = Vec::with_capacity(p.shape.d_in * 8);
            sum_rows(&layers, |row| {
                bytes.clear();
                for v in row {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                h.update(&bytes);
            });
            let with_aq: Vec<_> = layers.iter().map(|&l| (l, a_times_q(l, p))).collect();
            let leak = leak_sq(&with_aq, p.shape.d_out, p.shape.basis_rank_k)?;
            let n = deltas.len() as f64;
            Ok((
                *h.finalize().as_bytes(),
                leak as f64 * self.leak_unit() / (n * n),
            ))
        })?;
        let mut buf = Vec::with_capacity(16 + parts.len() * 32);
        buf.extend_from_slice(&self.scale_log2.to_le_bytes());
        buf.extend_from_slice(&(deltas.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for (d, _) in &parts {
            buf.extend_from_slice(d);
        }
        Ok(FullMerge {
            sum_digest: hash_domain(b"neo.v4.full_merge", &buf),
            divisor: deltas.len(),
            layer_leak_sq: parts.into_iter().map(|(_, leak)| leak).collect(),
        })
    }
}

fn layer_hasher(idx: usize, d_out: usize, d_in: usize) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(b"neo.v4.full_merge.layer\0");
    for v in [idx, d_out, d_in] {
        h.update(&(v as u64).to_le_bytes());
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    const D_OUT: usize = 6;
    const D_IN: usize = 9;
    const K: usize = 2;

    fn policy(layers: usize) -> FactoredPolicy {
        let mut q = vec![0i32; D_IN * K];
        q[0] = 16;
        q[K + 1] = 16;
        FactoredPolicy {
            layers: vec![
                FactoredLayerPolicy {
                    shape: LayerShape {
                        d_out: D_OUT,
                        d_in: D_IN,
                        basis_rank_k: K,
                    },
                    q_row_major: q,
                };
                layers
            ],
            scale_log2: 10,
            q_scale_log2: 4,
            max_rank: 3,
            max_layer_leak_sq: 0.0,
            max_layer_norm_sq: 100.0,
        }
    }

    fn delta(layers: usize, seed: i16) -> FactoredDelta {
        let rank = 3;
        FactoredDelta {
            scale_log2: 10,
            layers: (0..layers as i16)
                .map(|l| FactoredLayer {
                    d_out: D_OUT,
                    d_in: D_IN,
                    rank,
                    b_row_major: (0..(D_OUT * rank) as i16)
                        .map(|i| (i * 7 + l + seed) % 11 - 5)
                        .collect(),
                    a_row_major: (0..rank * D_IN)
                        .map(|i| {
                            if i % D_IN < K {
                                0
                            } else {
                                (i as i16 * 5 + l * 3 + seed) % 13 - 6
                            }
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    fn dense(l: &FactoredLayer) -> Vec<i64> {
        let mut out = vec![0i64; l.d_out * l.d_in];
        for r in 0..l.d_out {
            for c in 0..l.d_in {
                out[r * l.d_in + c] = (0..l.rank)
                    .map(|t| {
                        i64::from(l.b_row_major[r * l.rank + t])
                            * i64::from(l.a_row_major[t * l.d_in + c])
                    })
                    .sum();
            }
        }
        out
    }

    fn err<T: std::fmt::Debug>(r: Result<T, FactoredError>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn encoding_round_trips_and_rejects_every_other_form() {
        let bytes = delta(3, 1).to_bytes().unwrap();
        assert_eq!(FactoredDelta::from_bytes(&bytes).unwrap(), delta(3, 1));
        for cut in 0..bytes.len() {
            assert!(FactoredDelta::from_bytes(&bytes[..cut]).is_err());
        }
        let mut long = bytes.clone();
        long.push(0);
        assert!(err(FactoredDelta::from_bytes(&long)).contains("trailing"));
        let mut huge = bytes;
        huge[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(err(FactoredDelta::from_bytes(&huge)).contains("dimensions"));
    }

    #[test]
    fn every_byte_changes_the_commitment() {
        let bytes = delta(2, 1).to_bytes().unwrap();
        let c = commit_factored_bytes(&bytes);
        for i in 0..bytes.len() {
            let mut t = bytes.clone();
            t[i] ^= 1;
            assert_ne!(commit_factored_bytes(&t), c);
        }
    }

    #[test]
    fn leak_and_norm_match_a_dense_recomputation_at_the_exact_budget() {
        let mut p = policy(2);
        let mut d = delta(2, 1);
        p.verify(&d).unwrap();
        d.layers[1].a_row_major[0] = 3;
        assert!(err(p.verify(&d)).contains("layer 1 leak"));

        let w = dense(&d.layers[1]);
        let leak: i64 = (0..D_OUT)
            .flat_map(|r| (0..K).map(move |j| (r, j)))
            .map(|(r, j)| (w[r * D_IN + j] * 16).pow(2))
            .sum();
        let exact = leak as f64 / (1u64 << 28) as f64;
        p.max_layer_leak_sq = exact;
        p.verify(&d).unwrap();
        p.max_layer_leak_sq = exact * (1.0 - 1e-12);
        assert!(p.verify(&d).is_err());

        p.max_layer_leak_sq = exact;
        let norm = |l: &FactoredLayer| {
            dense(l).iter().map(|v| v * v).sum::<i64>() as f64 / (1u64 << 20) as f64
        };
        let widest = norm(&d.layers[0]).max(norm(&d.layers[1]));
        p.max_layer_norm_sq = widest;
        p.verify(&d).unwrap();
        p.max_layer_norm_sq = widest * (1.0 - 1e-12);
        assert!(err(p.verify(&d)).contains("norm"));
    }

    #[test]
    fn merge_digest_is_the_exact_dense_sum_and_ignores_order() {
        let p = policy(5);
        let (x, y) = (delta(5, 1), delta(5, 4));
        let m = p.merge(&[&x, &y]).unwrap();
        assert_eq!(m, p.merge(&[&y, &x]).unwrap());
        assert_eq!(m.divisor, 2);
        let mut buf = 10u32.to_le_bytes().to_vec();
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        for (i, (a, b)) in x.layers.iter().zip(&y.layers).enumerate() {
            let mut h = layer_hasher(i, D_OUT, D_IN);
            for (u, v) in dense(a).iter().zip(dense(b)) {
                h.update(&(u + v).to_le_bytes());
            }
            buf.extend_from_slice(h.finalize().as_bytes());
        }
        assert_eq!(m.sum_digest, hash_domain(b"neo.v4.full_merge", &buf));

        let mut changed = y;
        changed.layers[4].b_row_major[0] += 1;
        assert_ne!(p.merge(&[&x, &changed]).unwrap().sum_digest, m.sum_digest);
        assert_ne!(p.merge(&[&x]).unwrap().sum_digest, m.sum_digest);
        assert!(p.merge(&[]).is_err());
    }

    #[test]
    fn merged_leak_is_the_leak_of_the_average() {
        let mut p = policy(1);
        p.max_layer_leak_sq = 1e9;
        let (mut x, mut y) = (delta(1, 1), delta(1, 1));
        x.layers[0].a_row_major[0] = 2;
        y.layers[0].a_row_major[0] = -2;
        assert!(p.merge(&[&x]).unwrap().layer_leak_sq[0] > 0.0);
        assert_eq!(p.merge(&[&x, &y]).unwrap().layer_leak_sq, vec![0.0]);
        let one = p.merge(&[&x]).unwrap().layer_leak_sq[0];
        assert_eq!(p.merge(&[&x, &x]).unwrap().layer_leak_sq[0], one);
    }

    #[test]
    fn shape_rank_scale_and_layer_count_come_from_the_policy() {
        let p = policy(3);
        assert!(err(p.verify(&delta(2, 1))).contains("covers 2 layers"));
        let mut d = delta(3, 1);
        d.scale_log2 = 9;
        assert!(err(p.verify(&d)).contains("scale"));
        let mut low = policy(3);
        low.max_rank = 2;
        assert!(err(low.verify(&delta(3, 1))).contains("rank"));
        let mut wide = policy(3);
        wide.layers[1].q_row_major[0] = i32::MAX;
        wide.layers[1].shape.d_in = D_IN;
        assert!(wide.validate().is_ok());
        wide.max_layer_leak_sq = f64::NAN;
        assert!(wide.validate().is_err());
    }

    #[test]
    fn extreme_entries_do_not_overflow() {
        let mut p = policy(1);
        p.max_layer_leak_sq = f64::MAX;
        p.max_layer_norm_sq = f64::MAX;
        p.layers[0].q_row_major.fill(i32::MIN);
        let l = FactoredLayer {
            d_out: D_OUT,
            d_in: D_IN,
            rank: 3,
            b_row_major: vec![i16::MIN; D_OUT * 3],
            a_row_major: vec![i16::MIN; 3 * D_IN],
        };
        let d = FactoredDelta {
            scale_log2: 10,
            layers: vec![l],
        };
        p.verify(&d).unwrap_err();
        assert_eq!(
            d.corner(0, 1, 1).unwrap()[0],
            3.0 * (1u64 << 30) as f64 / 1024.0
        );
    }
}
