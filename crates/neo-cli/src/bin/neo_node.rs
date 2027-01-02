#![forbid(unsafe_code)]

use std::fs;
use std::process::ExitCode;

use neo_cli::{
    execute_epoch, execute_epoch_with_pq_agg_prover, resolve_coordinator_keypair, EpochRunRequest,
};

struct CliArgs<'a> {
    request_path: &'a str,
    bundle_path: &'a str,
    pq_agg_prover_cmd: Option<&'a str>,
    pq_agg_regime: &'a str,
}

fn parse_args(args: &[String]) -> Result<CliArgs<'_>, String> {
    if args.len() < 3 {
        return Err("missing <request.json> <receipt_bundle.json>".to_string());
    }
    let request_path = args[1].as_str();
    let bundle_path = args[2].as_str();
    let mut pq_agg_prover_cmd = None;
    let mut pq_agg_regime = "FullProvenJohnson128";
    let mut regime_explicit = false;

    let mut i = 3;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args
            .get(i + 1)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--pq-agg-prover-cmd" => pq_agg_prover_cmd = Some(val),
            "--pq-agg-regime" => {
                pq_agg_regime = val;
                regime_explicit = true;
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 2;
    }

    if regime_explicit && pq_agg_prover_cmd.is_none() {
        return Err("--pq-agg-regime requires --pq-agg-prover-cmd <prover_bin>".to_string());
    }

    Ok(CliArgs {
        request_path,
        bundle_path,
        pq_agg_prover_cmd,
        pq_agg_regime,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 2 && args[1] == "--print-coordinator-pubkey" {
        return match resolve_coordinator_keypair() {
            Ok(kp) => {
                println!("{}", hex::encode(&kp.public_identity().ed25519_pk));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("failed to resolve coordinator keypair: {e}");
                ExitCode::from(1)
            }
        };
    }
    let cli = match parse_args(&args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            eprintln!(
                "Usage: neo_node <request.json> <receipt_bundle.json> [--pq-agg-prover-cmd <prover_bin> [--pq-agg-regime <FullProvenJohnson128|L1L2ProvenJohnson128|Conjectured128>]] | neo_node --print-coordinator-pubkey"
            );
            return ExitCode::from(2);
        }
    };
    let raw = match fs::read_to_string(cli.request_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read request {}: {e}", cli.request_path);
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
    let result = match cli.pq_agg_prover_cmd {
        Some(cmd) => execute_epoch_with_pq_agg_prover(&req, cmd, cli.pq_agg_regime),
        None => execute_epoch(&req),
    };
    match result {
        Ok(bundle) => {
            let out = serde_json::to_string_pretty(&bundle).expect("serialize bundle");
            if let Err(e) = fs::write(cli.bundle_path, out) {
                eprintln!("failed to write receipt bundle {}: {e}", cli.bundle_path);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parse_args_supports_optional_pq_agg_prover_and_fails_closed() {
        let a1 = s(&["neo_node", "req.json", "out.json"]);
        let basic = parse_args(&a1).expect("basic");
        assert_eq!(basic.request_path, "req.json");
        assert_eq!(basic.bundle_path, "out.json");
        assert!(basic.pq_agg_prover_cmd.is_none());
        assert_eq!(basic.pq_agg_regime, "FullProvenJohnson128");

        let a2 = s(&[
            "neo_node",
            "req.json",
            "out.json",
            "--pq-agg-prover-cmd",
            "/bin/bridge",
            "--pq-agg-regime",
            "FullProvenJohnson128",
        ]);
        let with_pq = parse_args(&a2).expect("with_pq");
        assert_eq!(with_pq.pq_agg_prover_cmd, Some("/bin/bridge"));
        assert_eq!(with_pq.pq_agg_regime, "FullProvenJohnson128");

        assert!(parse_args(&s(&[
            "neo_node",
            "req.json",
            "out.json",
            "--pq-agg-regime",
            "FullProvenJohnson128"
        ]))
        .is_err());
    }
}
