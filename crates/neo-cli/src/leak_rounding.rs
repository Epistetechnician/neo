use neo_stark::factored_delta::FactoredLayerPolicy;

const LANES: usize = 8;
const MAX_STEPS: f64 = 8.0;
const PASSES: [(f64, usize); 6] = [(1e1, 1), (1e2, 1), (1e3, 4), (1e4, 4), (1e5, 4), (1e6, 4)];

pub fn round_bf16(x: f64) -> Option<u16> {
    let bits = (x as f32).to_bits();
    let (keep, rest) = ((bits >> 16) as u16, bits & 0xFFFF);
    let up = rest > 0x8000 || (rest == 0x8000 && keep & 1 == 1);
    let out = keep + u16::from(up && (bits & 0x7F80_0000) != 0x7F80_0000);
    ((out & 0x7F80) != 0x7F80).then_some(out)
}

pub fn bf16_value(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

pub fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((1023 + exponent.clamp(-1022, 1023)) as u64) << 52)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0f64; LANES];
    let (a_full, a_rest) = a.split_at(a.len() - a.len() % LANES);
    let (b_full, b_rest) = b.split_at(a_full.len());
    for (x, y) in a_full.chunks_exact(LANES).zip(b_full.chunks_exact(LANES)) {
        for i in 0..LANES {
            lanes[i] += x[i] * y[i];
        }
    }
    for (lane, (x, y)) in lanes.iter_mut().zip(a_rest.iter().zip(b_rest)) {
        *lane += x * y;
    }
    lanes.iter().fold(0.0, |sum, lane| sum + lane)
}

fn add_scaled(sum: &mut [f64], by: f64, q: &[f64]) {
    for (s, q) in sum.iter_mut().zip(q) {
        *s += by * q;
    }
}

pub struct LeakRounder {
    q: Vec<f64>,
    q_norm_sq: Vec<f64>,
    k: usize,
}

impl LeakRounder {
    pub fn new(layer: &FactoredLayerPolicy, q_scale_log2: u32) -> Self {
        let k = layer.shape.basis_rank_k;
        let unit = power_of_two(-(q_scale_log2 as i32));
        let q: Vec<f64> = layer
            .q_row_major
            .iter()
            .map(|&v| f64::from(v) * unit)
            .collect();
        let q_norm_sq = q.chunks_exact(k).map(|r| dot(r, r)).collect();
        Self { q, q_norm_sq, k }
    }

    pub fn round_row(&self, target: &[f64]) -> Option<Vec<u16>> {
        let mut bits = target
            .iter()
            .map(|&t| round_bf16(t))
            .collect::<Option<Vec<u16>>>()?;
        let steps: Vec<f64> = bits
            .iter()
            .map(|b| power_of_two(i32::from(((b >> 7) & 0xFF).max(1)) - 134))
            .collect();
        let mut order: Vec<usize> = (0..target.len()).collect();
        order.sort_by_key(|&j| (std::cmp::Reverse((bits[j] >> 7) & 0xFF), j));
        let mut errors: Vec<f64> = bits
            .iter()
            .zip(target)
            .map(|(&b, t)| bf16_value(b) - t)
            .collect();
        let mut leak = vec![0f64; self.k];
        for (e, q) in errors.iter().zip(self.q.chunks_exact(self.k)) {
            add_scaled(&mut leak, *e, q);
        }
        for (weight, part) in PASSES {
            for &j in &order[order.len() - order.len() / part..] {
                let q = &self.q[j * self.k..(j + 1) * self.k];
                let others = dot(&leak, q) - errors[j] * self.q_norm_sq[j];
                let best = -weight * others / (1.0 + weight * self.q_norm_sq[j]);
                let reach = MAX_STEPS * steps[j];
                let next = round_bf16(target[j] + best.clamp(-reach, reach))?;
                if next != bits[j] {
                    let error = bf16_value(next) - target[j];
                    add_scaled(&mut leak, error - errors[j], q);
                    errors[j] = error;
                    bits[j] = next;
                }
            }
        }
        Some(bits)
    }

    pub fn leak_and_norm(&self, before: &[f64], after: &[u16]) -> (f64, f64) {
        let mut leak = vec![0f64; self.k];
        let mut norm = 0.0;
        for ((old, &new), q) in before.iter().zip(after).zip(self.q.chunks_exact(self.k)) {
            let change = bf16_value(new) - old;
            if change != 0.0 {
                norm += change * change;
                add_scaled(&mut leak, change, q);
            }
        }
        (dot(&leak, &leak), norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_stark::bound_delta::LayerShape;

    #[test]
    fn rounding_keeps_every_bf16_value_and_picks_the_nearest_with_ties_to_even() {
        for bits in 0..=u16::MAX {
            if bits & 0x7F80 == 0x7F80 {
                assert_eq!(round_bf16(bf16_value(bits)), None);
                continue;
            }
            assert_eq!(round_bf16(bf16_value(bits)), Some(bits));
            let next = bits + 1;
            if next & 0x7F80 == 0x7F80 {
                continue;
            }
            let (a, b) = (bf16_value(bits), bf16_value(next));
            let even = if bits & 1 == 0 { bits } else { next };
            assert_eq!(round_bf16(a + (b - a) * 0.5), Some(even));
            assert_eq!(round_bf16(a + (b - a) * 0.4375), Some(bits));
            assert_eq!(round_bf16(a + (b - a) * 0.5625), Some(next));
        }
        assert_eq!(round_bf16(f64::MAX), None);
        assert_eq!(round_bf16(f64::from(f32::MAX)), None);
    }

    #[test]
    fn cancelled_rows_leak_far_less_and_stay_close_to_the_target() {
        let (n, k) = (2048usize, 11usize);
        let mut state = 7u64;
        let mut noise = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as f64 / f64::from(1u32 << 30) - 1.0
        };
        let q_row_major = (0..n * k).map(|_| (noise() * 20_000.0) as i32).collect();
        let target: Vec<f64> = (0..n).map(|_| noise() * 0.05).collect();
        let layer = FactoredLayerPolicy {
            shape: LayerShape {
                d_out: 1,
                d_in: n,
                basis_rank_k: k,
            },
            q_row_major,
        };
        let r = LeakRounder::new(&layer, 20);
        let nearest: Vec<u16> = target.iter().map(|&t| round_bf16(t).unwrap()).collect();
        let cancelled = r.round_row(&target).unwrap();
        let (plain_leak, plain_error) = r.leak_and_norm(&target, &nearest);
        let (leak, error) = r.leak_and_norm(&target, &cancelled);
        assert!(leak < plain_leak / 1000.0, "{leak} {plain_leak}");
        assert!(error < plain_error * 1.5, "{error} {plain_error}");
        assert_eq!(cancelled, r.round_row(&target).unwrap());
        assert!(r.round_row(&vec![f64::MAX; n]).is_none());
        assert!(r.round_row(&vec![f64::NAN; n]).is_none());
    }
}
