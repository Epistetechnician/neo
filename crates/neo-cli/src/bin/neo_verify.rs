#![forbid(unsafe_code)]

use std::fs;
use std::process::ExitCode;

use neo_cli::{verify_epoch_bundle, verify_epoch_bundle_with_pq_agg, EpochReceiptBundle};
use neo_custody::{ExternalCommandPqSigAggVerifier, PqSigAggPolicy};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let (bundle_path, verifier_cmd) = match args.as_slice() {
        [_, path] => (path.as_str(), None),
        [_, path, flag, cmd] if flag == "--pq-agg-verifier-cmd" => {
            (path.as_str(), Some(cmd.as_str()))
        }
        _ => {
            eprintln!(
                "Usage: neo_verify <receipt_bundle.json> [--pq-agg-verifier-cmd <verifier_bin>]"
            );
            return ExitCode::from(2);
        }
    };
    let raw = match fs::read_to_string(bundle_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read receipt bundle {bundle_path}: {e}");
            return ExitCode::from(1);
        }
    };
    let bundle: EpochReceiptBundle = match serde_json::from_str(&raw) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to parse receipt bundle JSON: {e}");
            return ExitCode::from(1);
        }
    };
    let result = match verifier_cmd {
        Some(cmd) => {
            let verifier = ExternalCommandPqSigAggVerifier::new(cmd);
            verify_epoch_bundle_with_pq_agg(&bundle, &verifier, &PqSigAggPolicy::default())
        }
        None => verify_epoch_bundle(&bundle),
    };
    match result {
        Ok(()) => {
            println!(
                "VERIFIED epoch={} admitted={} decision={:?} leak={:.3e}",
                bundle.anchor.epoch_id,
                bundle.admitted_count,
                bundle.promotion_verdict.decision,
                bundle.post_merge_orth_leak_sq
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("REJECTED: {e}");
            ExitCode::from(1)
        }
    }
}
