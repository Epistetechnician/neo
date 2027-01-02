#![forbid(unsafe_code)]

use std::fs;
use std::process::ExitCode;

use neo_cli::{
    verify_epoch_bundle, verify_epoch_bundle_with_pq_agg, verify_pinned_coordinator_ed25519_pk,
    EpochReceiptBundle, BOUND_DELTA_LABEL,
};
use neo_custody::{
    AppleSepAnchorBundle, AppleSepAnchorVerifier, ExternalCommandAppleSepVerifier,
    ExternalCommandPqSigAggVerifier, PqSigAggPolicy,
};

struct CliArgs<'a> {
    bundle_path: &'a str,
    pq_agg_verifier_cmd: Option<&'a str>,
    pq_agg_allow_small_batch: bool,
    require_bound_delta: bool,
    sep_anchor_path: Option<&'a str>,
    sep_verifier_cmd: Option<&'a str>,
}

fn parse_args(args: &[String]) -> Result<CliArgs<'_>, String> {
    if args.len() < 2 {
        return Err("missing <receipt_bundle.json>".to_string());
    }
    let bundle_path = args[1].as_str();
    let mut pq_agg_verifier_cmd = None;
    let mut pq_agg_allow_small_batch = false;
    let mut require_bound_delta = false;
    let mut sep_anchor_path = None;
    let mut sep_verifier_cmd = None;

    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--pq-agg-allow-small-batch" {
            pq_agg_allow_small_batch = true;
            i += 1;
            continue;
        }
        if flag == "--require-bound-delta" {
            require_bound_delta = true;
            i += 1;
            continue;
        }
        let val = args
            .get(i + 1)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--pq-agg-verifier-cmd" => pq_agg_verifier_cmd = Some(val),
            "--sep-anchor" => sep_anchor_path = Some(val),
            "--sep-verifier-cmd" => sep_verifier_cmd = Some(val),
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 2;
    }

    if sep_anchor_path.is_some() && sep_verifier_cmd.is_none() {
        return Err(
            "--sep-anchor requires --sep-verifier-cmd <abzu_sep_verify> (fail-closed)".to_string(),
        );
    }
    if sep_verifier_cmd.is_some() && sep_anchor_path.is_none() {
        return Err("--sep-verifier-cmd requires --sep-anchor <sep_anchor.json>".to_string());
    }

    Ok(CliArgs {
        bundle_path,
        pq_agg_verifier_cmd,
        pq_agg_allow_small_batch,
        require_bound_delta,
        sep_anchor_path,
        sep_verifier_cmd,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cli = match parse_args(&args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            eprintln!(
                "Usage: neo_verify <receipt_bundle.json> [--pq-agg-verifier-cmd <verifier_bin>] [--pq-agg-allow-small-batch] [--require-bound-delta] [--sep-anchor <sep_anchor.json> --sep-verifier-cmd <abzu_sep_verify>]"
            );
            return ExitCode::from(2);
        }
    };

    let raw = match fs::read_to_string(cli.bundle_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read receipt bundle {}: {e}", cli.bundle_path);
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

    let mut pq_policy = PqSigAggPolicy::default();
    if cli.pq_agg_allow_small_batch {
        pq_policy.require_smaller_than_ml_dsa_65 = false;
    }

    let result = match cli.pq_agg_verifier_cmd {
        Some(cmd) => {
            let verifier = ExternalCommandPqSigAggVerifier::new(cmd);
            verify_epoch_bundle_with_pq_agg(&bundle, &verifier, &pq_policy)
        }
        None => {
            if cli.pq_agg_allow_small_batch {
                verify_epoch_bundle_with_pq_agg(
                    &bundle,
                    &neo_custody::DeterministicPqSigAggAdapter,
                    &pq_policy,
                )
            } else {
                verify_epoch_bundle(&bundle)
            }
        }
    };
    if let Err(e) = result {
        eprintln!("REJECTED: {e}");
        return ExitCode::from(1);
    }

    let pinned_pk = std::env::var("NEO_PINNED_COORDINATOR_ED25519_PK")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let require_pinned = matches!(
        std::env::var("NEO_REQUIRE_PINNED_COORDINATOR")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    );
    match pinned_pk {
        Some(ref pk_hex) => {
            if let Err(e) = verify_pinned_coordinator_ed25519_pk(&bundle, pk_hex) {
                eprintln!("REJECTED: {e}");
                return ExitCode::from(1);
            }
        }
        None if require_pinned => {
            eprintln!(
                "REJECTED: NEO_PINNED_COORDINATOR_ED25519_PK is required when NEO_REQUIRE_PINNED_COORDINATOR is set"
            );
            return ExitCode::from(1);
        }
        None => {}
    }

    let delta_soundness = bundle.delta_soundness();
    if delta_soundness != BOUND_DELTA_LABEL {
        if cli.require_bound_delta {
            eprintln!("REJECTED: delta soundness is {delta_soundness}");
            return ExitCode::from(1);
        }
        eprintln!(
            "WARNING: {delta_soundness}: only sampled delta rows are bound to the commitment"
        );
    }

    let pq_summary = match &bundle.pq_sig_agg_receipt {
        Some(agg) => format!(
            " pq_agg=verified(n={},regime={:?},wire={}B)",
            agg.inner_k * agg.b1 * agg.b2,
            agg.regime,
            agg.wire_bytes
        ),
        None => String::new(),
    };

    if let (Some(anchor_path), Some(sep_cmd)) = (cli.sep_anchor_path, cli.sep_verifier_cmd) {
        let anchor_raw = match fs::read_to_string(anchor_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("failed to read SEP anchor {anchor_path}: {e}");
                return ExitCode::from(1);
            }
        };
        let sep_anchor: AppleSepAnchorBundle = match serde_json::from_str(&anchor_raw) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("failed to parse SEP anchor JSON: {e}");
                return ExitCode::from(1);
            }
        };
        let bundle_digest_hex = hex::encode(bundle.bundle_digest);
        let verifier = ExternalCommandAppleSepVerifier::new(sep_cmd);
        match verifier.verify_sep_anchor(&sep_anchor, &bundle_digest_hex) {
            Ok(v) => {
                println!(
                    "VERIFIED epoch={} admitted={} decision={:?} leak={:.3e}{} delta_soundness={delta_soundness} sep_key_id={} sep_model={} sep_counter={}",
                    bundle.anchor.epoch_id,
                    bundle.admitted_count,
                    bundle.promotion_verdict.decision,
                    bundle.post_merge_orth_leak_sq,
                    pq_summary,
                    v.key_id_hex,
                    v.hardware_model,
                    v.sign_counter
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("REJECTED (sep-anchor): {e}");
                return ExitCode::from(1);
            }
        }
    }

    println!(
        "VERIFIED epoch={} admitted={} decision={:?} leak={:.3e}{} delta_soundness={delta_soundness}",
        bundle.anchor.epoch_id,
        bundle.admitted_count,
        bundle.promotion_verdict.decision,
        bundle.post_merge_orth_leak_sq,
        pq_summary
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parse_args_enforces_paired_sep_flags_and_supports_all_combinations() {
        let a1 = s(&["neo_verify", "b.json"]);
        let basic = parse_args(&a1).expect("basic");
        assert_eq!(basic.bundle_path, "b.json");
        assert!(basic.pq_agg_verifier_cmd.is_none());
        assert!(!basic.pq_agg_allow_small_batch);
        assert!(basic.sep_anchor_path.is_none());
        assert!(!basic.require_bound_delta);
        let strict = s(&["neo_verify", "b.json", "--require-bound-delta"]);
        assert!(parse_args(&strict).expect("strict").require_bound_delta);

        let a2 = s(&[
            "neo_verify",
            "b.json",
            "--pq-agg-verifier-cmd",
            "/bin/pq",
            "--pq-agg-allow-small-batch",
            "--sep-anchor",
            "sep.json",
            "--sep-verifier-cmd",
            "/bin/sep",
        ]);
        let both = parse_args(&a2).expect("both");
        assert_eq!(both.pq_agg_verifier_cmd, Some("/bin/pq"));
        assert!(both.pq_agg_allow_small_batch);
        assert_eq!(both.sep_anchor_path, Some("sep.json"));
        assert_eq!(both.sep_verifier_cmd, Some("/bin/sep"));

        assert!(parse_args(&s(&["neo_verify", "b.json", "--sep-anchor", "sep.json"])).is_err());
        assert!(parse_args(&s(&[
            "neo_verify",
            "b.json",
            "--sep-verifier-cmd",
            "/bin/sep"
        ]))
        .is_err());
    }
}
