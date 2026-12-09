#![forbid(unsafe_code)]

use std::fs;
use std::process::ExitCode;

use neo_cli::{verify_epoch_bundle, EpochReceiptBundle};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: neo_verify <receipt_bundle.json>");
        return ExitCode::from(2);
    }
    let raw = match fs::read_to_string(&args[1]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read receipt bundle {}: {e}", args[1]);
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
    match verify_epoch_bundle(&bundle) {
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
