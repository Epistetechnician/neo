use crate::leak_rounding::{bf16_value, power_of_two, LeakRounder};
use neo_mesh::factored::{ArchivedUpdate, BaseModelSpec, FactoredMode};
use neo_protocol::{hash_domain, Digest32};
use neo_stark::factored_delta::{parallel_map, sum_rows, FactoredDelta, FactoredLayer};
use serde::de::{Error as _, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const MAX_HEADER_BYTES: u64 = 100_000_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorInfo {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}

struct Header(BTreeMap<String, TensorInfo>);

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Entries;
        impl<'de> Visitor<'de> for Entries {
            type Value = Header;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a safetensors header")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Header, A::Error> {
                let mut out = BTreeMap::new();
                while let Some(name) = map.next_key::<String>()? {
                    if name == "__metadata__" {
                        map.next_value::<IgnoredAny>()?;
                        continue;
                    }
                    let info = map.next_value()?;
                    if out.insert(name.clone(), info).is_some() {
                        return Err(A::Error::custom(format!("tensor {name} is listed twice")));
                    }
                }
                Ok(Header(out))
            }
        }
        d.deserialize_map(Entries)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Tensor {
    file: PathBuf,
    offset: u64,
    len: u64,
    dtype: String,
    shape: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct Model {
    tensors: BTreeMap<String, Tensor>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FinalWeights {
    pub base_root: Digest32,
    pub final_root: Digest32,
    pub max_layer_leak_sq: f64,
    pub max_layer_norm_sq: f64,
}

fn dtype_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" => 1,
        "BF16" | "F16" | "U16" | "I16" => 2,
        "F32" | "U32" | "I32" => 4,
        "F64" | "U64" | "I64" => 8,
        _ => return None,
    })
}

fn read_header(path: &Path) -> Result<Vec<(String, Tensor)>, String> {
    let ctx = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let mut f = File::open(path).map_err(|e| ctx(&e))?;
    let size = f.metadata().map_err(|e| ctx(&e))?.len();
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| ctx(&e))?;
    let header_len = u64::from_le_bytes(len);
    if header_len > MAX_HEADER_BYTES || header_len + 8 > size {
        return Err(ctx(&"header length is invalid"));
    }
    let mut raw = vec![0u8; header_len as usize];
    f.read_exact(&mut raw).map_err(|e| ctx(&e))?;
    let Header(entries) = serde_json::from_slice(&raw).map_err(|e| ctx(&e))?;
    let start = 8 + header_len;
    let mut out = Vec::with_capacity(entries.len());
    for (name, t) in entries {
        let (a, b) = t.data_offsets;
        let want = t
            .shape
            .iter()
            .try_fold(dtype_bytes(&t.dtype).unwrap_or(0), |n, &d| n.checked_mul(d));
        if dtype_bytes(&t.dtype).is_none() || b.checked_sub(a) != want {
            return Err(ctx(&format!("tensor {name} has an invalid type or size")));
        }
        out.push((
            name,
            Tensor {
                file: path.to_path_buf(),
                offset: a,
                len: b - a,
                dtype: t.dtype,
                shape: t.shape,
            },
        ));
    }
    out.sort_by_key(|(_, t)| (t.offset, t.len));
    let mut at = 0;
    for (name, t) in &mut out {
        if t.offset != at {
            return Err(ctx(&format!("tensor {name} leaves a gap or overlaps")));
        }
        at += t.len;
        t.offset += start;
    }
    if start + at != size {
        return Err(ctx(&"file has bytes that belong to no tensor"));
    }
    Ok(out)
}

fn weight_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let ctx = |e: std::io::Error| format!("{}: {e}", dir.display());
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(ctx)? {
        let path = entry.map_err(ctx)?.path();
        if path.extension().is_some_and(|e| e == "safetensors") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

impl Tensor {
    fn reader(&self) -> Result<std::io::Take<File>, String> {
        let mut f = File::open(&self.file).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(self.offset))
            .map_err(|e| e.to_string())?;
        Ok(f.take(self.len))
    }

    fn read(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(self.len as usize);
        self.reader()?
            .read_to_end(&mut out)
            .map_err(|e| e.to_string())?;
        if out.len() as u64 != self.len {
            return Err(format!("{} changed while reading", self.file.display()));
        }
        Ok(out)
    }

    fn hash(&self) -> Result<Digest32, String> {
        let mut h = tensor_hasher();
        h.update_reader(self.reader()?).map_err(|e| e.to_string())?;
        if h.count() != self.len + TENSOR_DOMAIN.len() as u64 {
            return Err(format!("{} changed while reading", self.file.display()));
        }
        Ok(*h.finalize().as_bytes())
    }
}

const TENSOR_DOMAIN: &[u8] = b"neo.v5.tensor\0";

fn tensor_hasher() -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(TENSOR_DOMAIN);
    h
}

fn hash_bytes(bytes: &[u8]) -> Digest32 {
    let mut h = tensor_hasher();
    h.update(bytes);
    *h.finalize().as_bytes()
}

impl Model {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let mut tensors = BTreeMap::new();
        for file in weight_files(dir)? {
            for (name, t) in read_header(&file)? {
                if tensors.insert(name.clone(), t).is_some() {
                    return Err(format!("tensor {name} is in two files"));
                }
            }
        }
        if tensors.is_empty() {
            return Err(format!("{} has no safetensors weights", dir.display()));
        }
        Ok(Self { tensors })
    }

    pub fn root(&self) -> Result<Digest32, String> {
        let list: Vec<&Tensor> = self.tensors.values().collect();
        let hashes = parallel_map(list.len(), |i| list[i].hash())
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self.root_of(&hashes))
    }

    fn root_of(&self, hashes: &[Digest32]) -> Digest32 {
        let mut buf = (self.tensors.len() as u64).to_le_bytes().to_vec();
        for ((name, t), hash) in self.tensors.iter().zip(hashes) {
            for text in [name, &t.dtype] {
                buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
                buf.extend_from_slice(text.as_bytes());
            }
            buf.extend_from_slice(&(t.shape.len() as u64).to_le_bytes());
            for d in &t.shape {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(hash);
        }
        hash_domain(b"neo.v5.model_root", &buf)
    }
}

fn add_update(
    name: &str,
    base: &[u8],
    parts: &[&FactoredLayer],
    scale_log2: u32,
    rounder: &LeakRounder,
) -> Result<(Vec<u8>, f64, f64), String> {
    let unit = power_of_two(-(scale_log2 as i32));
    let divisor = parts.len() as f64;
    let mut rows = base.chunks_exact(parts[0].d_in * 2);
    let mut out = Some(Vec::with_capacity(base.len()));
    let (mut leak_sq, mut norm_sq) = (0.0, 0.0);
    sum_rows(parts, |sum| {
        let (Some(bytes), Some(row)) = (out.as_mut(), rows.next()) else {
            return;
        };
        let old: Vec<f64> = row
            .chunks_exact(2)
            .map(|b| bf16_value(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let target: Vec<f64> = old
            .iter()
            .zip(sum)
            .map(|(old, &s)| old + s as f64 * unit / divisor)
            .collect();
        match rounder.round_row(&target) {
            Some(new) => {
                let (leak, norm) = rounder.leak_and_norm(&old, &new);
                leak_sq += leak;
                norm_sq += norm;
                bytes.extend(new.iter().flat_map(|v| v.to_le_bytes()));
            }
            None => out = None,
        }
    });
    out.map(|bytes| (bytes, leak_sq, norm_sq))
        .ok_or_else(|| format!("tensor {name} has a non-finite weight"))
}

fn copy_model(base_dir: &Path, out: &Path) -> Result<(), String> {
    std::fs::create_dir(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for entry in std::fs::read_dir(base_dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if let (true, Some(name)) = (path.is_file(), path.file_name()) {
            let mut from = File::open(&path).map_err(|e| e.to_string())?;
            let mut to = File::create_new(out.join(name)).map_err(|e| e.to_string())?;
            std::io::copy(&mut from, &mut to).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn write_tensor(out: &Path, t: &Tensor, bytes: &[u8]) -> Result<(), String> {
    let name = t.file.file_name().ok_or("weight file has no name")?;
    let mut f = File::options()
        .write(true)
        .open(out.join(name))
        .map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(t.offset))
        .map_err(|e| e.to_string())?;
    f.write_all(bytes).map_err(|e| e.to_string())
}

pub fn final_weights(
    mode: &FactoredMode,
    updates: &[ArchivedUpdate],
    spec: &BaseModelSpec,
    base_dir: &Path,
    published: Option<&Path>,
    write: Option<&Path>,
) -> Result<FinalWeights, String> {
    let base = Model::open(base_dir)?;
    let published = published.map(Model::open).transpose()?;
    let layers = &mode.policy.layers;
    if spec.tensor_names.len() != layers.len() {
        return Err("tensor_names must name one tensor per layer".into());
    }
    let mut target = BTreeMap::new();
    for (i, (name, l)) in spec.tensor_names.iter().zip(layers).enumerate() {
        let t = base
            .tensors
            .get(name)
            .ok_or_else(|| format!("base model has no tensor {name}"))?;
        if t.dtype != "BF16" || t.shape != [l.shape.d_out as u64, l.shape.d_in as u64] {
            return Err(format!("tensor {name} is not BF16 with the policy shape"));
        }
        if target.insert(name.as_str(), i).is_some() {
            return Err(format!("tensor {name} is named twice"));
        }
    }
    if let Some(p) = &published {
        if !p.tensors.keys().eq(base.tensors.keys()) {
            return Err("published model has different tensor names than the base".into());
        }
    }
    let deltas = updates
        .iter()
        .map(|u| FactoredDelta::from_bytes(&u.factors).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    if deltas.is_empty() || deltas.iter().any(|d| d.layers.len() != layers.len()) {
        return Err("updates do not match the policy".into());
    }
    if let Some(out) = write {
        copy_model(base_dir, out)?;
    }
    let list: Vec<(&String, &Tensor)> = base.tensors.iter().collect();
    let hashes = parallel_map(list.len(), |i| {
        let (name, t) = list[i];
        let (before, after, size) = match target.get(name.as_str()) {
            None => {
                let h = t.hash()?;
                (h, h, (0.0, 0.0))
            }
            Some(&layer) => {
                let old = t.read()?;
                let parts: Vec<&FactoredLayer> = deltas.iter().map(|d| &d.layers[layer]).collect();
                let rounder = LeakRounder::new(&layers[layer], mode.policy.q_scale_log2);
                let (new, leak_sq, norm_sq) =
                    add_update(name, &old, &parts, mode.policy.scale_log2, &rounder)?;
                if leak_sq.is_nan() || leak_sq > spec.max_final_leak_sq {
                    return Err(format!(
                        "tensor {name} leaks {leak_sq:e} after rounding, over the limit of {:e}",
                        spec.max_final_leak_sq
                    ));
                }
                if let Some(out) = write {
                    write_tensor(out, t, &new)?;
                }
                (hash_bytes(&old), hash_bytes(&new), (leak_sq, norm_sq))
            }
        };
        if let Some(p) = published.as_ref().and_then(|p| p.tensors.get(name)) {
            if p.dtype != t.dtype || p.shape != t.shape || p.hash()? != after {
                return Err(format!("published tensor {name} is not base plus merge"));
            }
        }
        Ok(((before, after), size))
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?;
    let (hashes, sizes): (Vec<_>, Vec<_>) = hashes.into_iter().unzip();
    let (before, after): (Vec<_>, Vec<_>) = hashes.into_iter().unzip();
    let roots = FinalWeights {
        base_root: base.root_of(&before),
        final_root: base.root_of(&after),
        max_layer_leak_sq: sizes.iter().map(|s| s.0).fold(0.0, f64::max),
        max_layer_norm_sq: sizes.iter().map(|s| s.1).fold(0.0, f64::max),
    };
    if hex::encode(roots.base_root) != spec.root_hex {
        return Err("base model differs from the one in the spec".into());
    }
    if let Some(out) = write {
        if Model::open(out)?.root()? != roots.final_root {
            return Err("written model differs from the computed weights".into());
        }
    }
    Ok(roots)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Result<Vec<(String, Tensor)>, String> {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "neo-header-{}-{}.safetensors",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(data);
        std::fs::write(&path, raw).unwrap();
        let out = read_header(&path);
        std::fs::remove_file(&path).unwrap();
        out
    }

    #[test]
    fn headers_that_two_readers_could_disagree_on_are_refused() {
        let a = r#""a":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}"#;
        let b = r#""b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}"#;
        let ok = file(&format!("{{{b},{a},\"__metadata__\":{{}}}}"), &[0; 6]).unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!(ok[1].1.offset - ok[0].1.offset, 4);
        for (header, data, want) in [
            (format!("{{{a},{a}}}"), 4, "twice"),
            (format!("{{{a}}}"), 5, "belong to no tensor"),
            (format!("{{{a},{b}}}"), 5, "belong to no tensor"),
            (format!("{{{b}}}"), 6, "gap or overlaps"),
            (
                format!("{{{a},{}}}", b.replace("[4,6]", "[2,4]")),
                4,
                "gap or overlaps",
            ),
            (
                format!("{{{}}}", a.replace("BF16", "F4")),
                4,
                "type or size",
            ),
            (
                format!("{{{}}}", a.replace("[1,2]", "[2,2]")),
                4,
                "type or size",
            ),
            (
                format!("{{{}}}", a.replace("[0,4]", "[4,0]")),
                4,
                "type or size",
            ),
            (
                format!("{{{}}}", a.replace("[1,2]", "[18446744073709551615,3]")),
                4,
                "type or size",
            ),
        ] {
            let err = file(&header, &vec![0; data]).unwrap_err();
            assert!(err.contains(want), "{header}: {err}");
        }
    }
}
