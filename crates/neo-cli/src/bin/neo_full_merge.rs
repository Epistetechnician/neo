use neo_custody::pq::{PqKeypair, PqPublicIdentity};
use neo_mesh::factored::{ArchivedUpdate, FactoredSpec};
use neo_protocol::AssumptionTier;
use neo_stark::factored_delta::commit_factored_bytes;
use serde::Deserialize;
use std::path::{Path, PathBuf};

type Error = Box<dyn std::error::Error>;

#[derive(Deserialize)]
struct Spec {
    epoch_id: u64,
    d_out: usize,
    d_in: usize,
    #[serde(default)]
    worker_seeds: Vec<u8>,
    #[serde(default)]
    worker_pubkeys: Vec<PqPublicIdentity>,
    factored_delta: FactoredSpec,
}

#[derive(Deserialize)]
struct Admitted {
    worker_id: String,
    commitment: String,
}

#[derive(Deserialize)]
struct MergeClaim {
    policy_digest: String,
    sum_digest: String,
    divisor: usize,
}

#[derive(Deserialize)]
struct Receipt {
    epoch_id: u64,
    admitted_full_deltas: Vec<Admitted>,
    full_merge: MergeClaim,
}

fn read_archive(dir: &Path, admitted: &[Admitted]) -> Result<Vec<ArchivedUpdate>, Error> {
    let mut updates = Vec::with_capacity(admitted.len());
    for a in admitted {
        if a.worker_id.len() != 64 || !a.worker_id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("receipt has a malformed worker_id".into());
        }
        let factors = std::fs::read(dir.join(format!("{}.factors", a.worker_id)))?;
        let raw = std::fs::read(dir.join(format!("{}.envelope.json", a.worker_id)))?;
        let envelope: neo_protocol::NeoDeltaEnvelope = serde_json::from_slice(&raw)?;
        if hex::encode(envelope.worker_id) != a.worker_id
            || hex::encode(commit_factored_bytes(&factors)) != a.commitment
        {
            return Err(format!("archive of {} differs from the receipt", a.worker_id).into());
        }
        updates.push(ArchivedUpdate { envelope, factors });
    }
    Ok(updates)
}

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [spec_path, receipt_path, archive] = args.as_slice() else {
        return Err(
            "usage: neo_full_merge <mesh_spec.json> <mesh_receipt.json> <updates_dir>".into(),
        );
    };
    let spec_path = PathBuf::from(spec_path);
    let spec: Spec = serde_json::from_slice(&std::fs::read(&spec_path)?)?;
    let receipt: Receipt = serde_json::from_slice(&std::fs::read(receipt_path)?)?;
    if receipt.epoch_id != spec.epoch_id {
        return Err("receipt and spec are for different epochs".into());
    }
    if hex::encode(spec.factored_delta.digest()) != receipt.full_merge.policy_digest {
        return Err("receipt was made under a different policy".into());
    }
    let dir = spec_path.parent().unwrap_or(Path::new(""));
    let mode = spec.factored_delta.load(dir, spec.d_out, spec.d_in)?;
    let mut registered = spec.worker_pubkeys;
    registered.extend(
        spec.worker_seeds
            .iter()
            .map(|s| PqKeypair::from_seed([*s; 32]).public_identity().clone()),
    );
    let updates = read_archive(Path::new(archive), &receipt.admitted_full_deltas)?;
    let merge = mode.verify_archive(
        spec.epoch_id,
        AssumptionTier::T1LatticePq,
        &registered,
        &updates,
    )?;
    if hex::encode(merge.sum_digest) != receipt.full_merge.sum_digest
        || merge.divisor != receipt.full_merge.divisor
    {
        return Err("recomputed merge differs from the receipt".into());
    }
    println!(
        "{}",
        serde_json::json!({
            "verified": true,
            "epoch_id": spec.epoch_id,
            "workers": updates.len(),
            "layers": mode.policy.layers.len(),
            "sum_digest": hex::encode(merge.sum_digest),
            "divisor": merge.divisor,
            "max_layer_leak_sq": merge.layer_leak_sq.iter().copied().fold(0.0, f64::max),
        })
    );
    Ok(())
}
