#![forbid(unsafe_code)]

use std::fs;
use std::process::ExitCode;

use neo_cli::{execute_epoch, EpochRunRequest};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: neo_node <request.json> <receipt_bundle.json>");
        return ExitCode::from(2);
    }
    let raw = match fs::read_to_string(&args[1]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read request {}: {e}", args[1]);
            return ExitCode::from(1);
        }
    };
    let req: EpochRunRequest = match serde_json::from_str(&raw) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("failed to parse request JSON: {e}");
            return ExitCode::from(1);
        }
    };
    match execute_epoch(&req) {
        Ok(bundle) => {
            let out = serde_json::to_string_pretty(&bundle).expect("serialize bundle");
            if let Err(e) = fs::write(&args[2], out) {
                eprintln!("failed to write receipt bundle {}: {e}", args[2]);
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("epoch execution failed: {e}");
            ExitCode::from(1)
        }
    }
}
