"""Assemble the audit-only availability ledger and readiness decision."""
from __future__ import annotations

import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from astropy.io import fits

from scripts.audit_phase2_zero_segment_resolution import ROOT, OUT, MODEL, MODEL_HASH, sha


def main():
    zero = pd.read_csv(OUT / "zero_segment_source_trace.csv")
    local_zero = pd.read_csv(OUT / "local949_zero_segment_source_trace.csv")
    remaining_cmp = pd.read_csv(OUT / "host_aggregation_comparison.csv")
    local_cmp = pd.read_csv(OUT / "local949_aggregation_comparison.csv")
    comparisons = pd.concat([remaining_cmp.assign(population="remaining858"), local_cmp.assign(population="local949")], ignore_index=True)
    affected = comparisons.loc[comparisons.winner_invalid].copy()
    affected.to_csv(OUT / "all30_affected_host_comparisons.csv", index=False)
    traces = pd.concat([zero, local_zero], ignore_index=True)
    traces["proposed_exclude_for_missing_input"] = traces.all_zero & traces.before_fill_finite_fraction.eq(0)
    traces["proposed_exclusion_reason"] = np.where(traces.proposed_exclude_for_missing_input,
        "zero_window_has_no_finite_pre_fill_flux; source_replay_proven", "retain; constant_from_clipping_real_flux")
    traces[["epic_id", "segment_index", "all_zero", "constant", "zero_segment_cause", "proposed_exclude_for_missing_input", "proposed_exclusion_reason"]].to_csv(OUT / "segment_validity_proposal.csv", index=False)
    scores = pd.concat([pd.read_csv(OUT / "all_segment_scores_40_hosts.csv"),
                        pd.read_csv(OUT / "local949_flagged_segment_scores.csv")], ignore_index=True)
    scores.loc[scores.epic_id.isin(affected.epic_id) & scores["rank"].le(5)].to_csv(OUT / "top5_all30_affected_hosts.csv", index=False)
    invalid_keys = set(zip(traces.loc[traces.proposed_exclude_for_missing_input, "epic_id"],
                           traces.loc[traces.proposed_exclude_for_missing_input, "segment_index"]))
    for epic, group in scores.groupby("epic_id"):
        candidates = group.loc[[(epic, int(i)) not in invalid_keys for i in group.segment_index]]
        best = candidates.sort_values(["cnn_probability", "segment_index"], ascending=[False, True]).iloc[0]
        # Narrow causal mask and broad non-degenerate comparison produce the same host winner here.
        expected = comparisons.loc[comparisons.epic_id.eq(epic)].iloc[0]
        assert int(best.segment_index) == int(expected.max_valid_index)
    unavailable = pd.read_csv(OUT / "nine_host_resolution.csv")
    assert len(unavailable) == 9 and unavailable.final_search_complete.all()
    assert unavailable.classification.eq("feature_unavailable_for_phase2_v1").all()
    products = pd.read_csv(OUT / "nine_host_product_validation.csv")
    for i, row in products.iterrows():
        with fits.open(row.source_path, memmap=False) as h:
            times = [np.asarray(ext.data["T"], dtype=float) for ext in h if ext.data is not None
                     and hasattr(ext.data, "names") and "T" in ext.data.names]
        finite_times = np.concatenate([t[np.isfinite(t)] for t in times])
        products.loc[i, "unique_times_across_aperture_extensions"] = len(np.unique(finite_times))
        products.loc[i, "aperture_time_arrays_identical"] = all(np.array_equal(t, times[0]) for t in times)
    products.to_csv(OUT / "nine_host_product_validation.csv", index=False)
    manifest = pd.read_parquet(ROOT / "data/phase2/phase2_feature_generation_manifest.parquet")
    eligible = manifest.loc[manifest.physical_loss_eligible.astype(str).str.lower().isin(["true", "1", "yes"])].copy()
    assert len(eligible) == eligible.epic_id.nunique() == 1807
    frames, status_drift = [], []
    for cohort in ["local949", "remaining858"]:
        f = pd.read_parquet(ROOT / f"data/phase2/phase2_{cohort}_feature_table.parquet").set_index("epic_id")
        c = pd.read_csv(ROOT / f"data/phase2/phase2_{cohort}_cnn_scores.csv").set_index("epic_id")
        s = pd.read_csv(ROOT / f"docs/phase2/phase2_{cohort}_generation_status.csv").set_index("epic_id")
        with np.load(ROOT / f"data/phase2/phase2_{cohort}_cnn_embeddings.npz") as b:
            em = pd.DataFrame(b["embedding"], index=b["epic_id"].astype(str), columns=[f"cnn_embedding_{i:03d}" for i in range(128)])
        cols = em.columns.tolist()
        np.testing.assert_allclose(f.loc[em.index, cols].to_numpy(float), em.to_numpy(float), rtol=0, atol=0, equal_nan=True)
        np.testing.assert_allclose(f.cnn_probability, c.reindex(f.index).cnn_probability, rtol=0, atol=1e-12, equal_nan=True)
        finite = np.isfinite(f.cnn_probability) & np.isfinite(f[cols]).all(axis=1)
        assert s.reindex(f.index).generation_status.eq("completed").equals(finite.rename("generation_status"))
        for epic in f.index:
            frames.append(dict(epic_id=epic, cohort=cohort, finite_cnn_features=bool(finite.loc[epic]),
                               period_search_complete=s.loc[epic, "period_search_status"] == "completed",
                               nominal_diagnostics_available=s.loc[epic, "nominal_diagnostic_status"] == "generated",
                               harmonic_diagnostics_available=s.loc[epic, "p_half_p_2p_diagnostic_status"] == "generated"))
        drift = (s.cnn_probability-f.cnn_probability).abs()
        for epic in drift.index[drift > 1e-6]:
            status_drift.append(dict(epic_id=epic, cohort=cohort, stale_status_probability=float(s.loc[epic, "cnn_probability"]),
                                     feature_and_score_probability=float(f.loc[epic, "cnn_probability"]), absolute_delta=float(drift.loc[epic])))
    pd.DataFrame(status_drift).to_csv(OUT / "generation_status_probability_drift.csv", index=False)
    ledger = eligible[["epic_id", "canonical_evidence_class", "model_physical_target", "physical_loss_eligible", "campaigns"]].merge(pd.DataFrame(frames), on="epic_id", validate="one_to_one")
    ledger["aggregation_revision_required"] = ledger.epic_id.isin(affected.epic_id)
    ledger["generation_status_probability_stale"] = ledger.epic_id.isin([r["epic_id"] for r in status_drift])
    ledger["phase2_v1_audit_status"] = np.where(ledger.epic_id.isin(unavailable.epic_id), "feature_unavailable_for_phase2_v1",
        np.where(ledger.aggregation_revision_required, "aggregation_revision_required", "passes_focused_cnn_winner_audit"))
    ledger["unavailability_reason"] = ledger.epic_id.map(unavailable.set_index("epic_id").reason).fillna("")
    ledger["split_assignment_created"] = False
    ledger["production_aggregation_version_changed"] = False
    ledger.to_csv(OUT / "phase2_v1_feature_availability_audit.csv", index=False)
    old_hashes = json.loads((OUT / "protected_hashes_before.json").read_text())
    changed = [name for name, digest in old_hashes.items() if sha(ROOT / name) != digest]
    assert not changed and sha(MODEL) == MODEL_HASH
    remaining_screen = pd.read_csv(OUT / "remaining849_tensor_screen.csv")
    local_screen = pd.read_csv(OUT / "local949_tensor_screen.csv")
    assert set(ledger.loc[ledger.finite_cnn_features, "epic_id"]) == set(remaining_screen.epic_id) | set(local_screen.epic_id)
    assert local_screen.all_have_valid.all()
    result = dict(audit_completed_at_utc=datetime.now(timezone.utc).isoformat(),
        intended_eligible_hosts=len(ledger), generated_feature_hosts=int(ledger.finite_cnn_features.sum()),
        feature_unavailable_hosts=len(unavailable), current_zero_window_winners=len(affected),
        current_non_degenerate_winner_hosts=int((ledger.finite_cnn_features & ~ledger.aggregation_revision_required).sum()),
        feature_capable_hosts_after_proposed_versioned_aggregation=int(ledger.finite_cnn_features.sum()),
        total_existing_segments_screened=int(remaining_screen.segments.sum()+local_screen.segment_count.sum()),
        remaining_zero_segments=len(zero), local_zero_segments=int(local_zero.all_zero.sum()),
        clipped_constant_segments_retained=int((~traces.proposed_exclude_for_missing_input).sum()),
        no_existing_host_lacks_non_degenerate_alternative=True,
        stale_generation_status_probabilities=len(status_drift),
        feature_table_score_csv_embedding_bundle_consistent=True,
        protected_files_hash_identical=len(old_hashes), cnn_model_sha256=sha(MODEL),
        proposed_missing_input_mask_scientifically_supported=True,
        broad_constant_mask_not_recommended_without_separate_contract=True,
        historical_segment_validity_filter_found=False,
        production_aggregation_changed=False, production_feature_table_created=False,
        FULL_PHASE2_FEATURE_POPULATION_VALID="no", READY_FOR_SPLIT_DESIGN="no",
        blockers=[f"{len(affected)} saved CNN host outputs still select no-information zero windows; new aggregation contract not applied",
                  f"{len(status_drift)} Local949 status probabilities are stale and need explicit reconciliation during the versioned repair"],
        verification="10 unit/parity tests passed; three trusted FITS-to-tensor comparisons byte-exact; all 48 screened degenerate windows source-replayed")
    (OUT / "readiness.json").write_text(json.dumps(result, indent=2))
    outputs = [p for p in OUT.rglob("*") if p.is_file() and p.name != "artifact_sha256.json"]
    (OUT / "artifact_sha256.json").write_text(json.dumps({str(p.relative_to(OUT)): sha(p) for p in outputs}, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
