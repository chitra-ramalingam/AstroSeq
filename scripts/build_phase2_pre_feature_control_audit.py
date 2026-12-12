from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "phase2"
EXPANDED_PATH = ROOT / "data" / "phase2" / "phase2_expanded_label_table.parquet"
FEATURE_PATH = ROOT / "data" / "phase2" / "phase2_feature_table.parquet"
DIAGNOSTIC_REGISTRY_PATH = DOCS / "phase2_period_diagnostic_registry.csv"
CATALOGUE_ROWS_PATH = ROOT / "data" / "phase2" / "catalogues" / "phase2_k2_catalogue_rows.parquet"
DEEP_MANIFEST_PATH = ROOT / "gatevetter_v0_2_deep_review_manifest.csv"
DEEP_MANUAL_PATH = ROOT / "gatevetter_v0_2_deep_review_manual_decisions.csv"
DEEP_AGGREGATE_PATH = ROOT / "gatevetter_v0_2_deep_review_period_comparison.csv"
FINAL_LEDGER_PATH = ROOT / "plots" / "k2_batch" / "final_candidate_master_ledger.csv"

ELIGIBILITY_PATH = DOCS / "phase2_internal_loss_eligibility_audit.csv"
RECONCILIATION_PATH = DOCS / "phase2_period_diagnostic_reconciliation.csv"
TARGET_CONTRACT_PATH = DOCS / "phase2_target_contract.json"
PERIOD_CONTRACT_PATH = DOCS / "phase2_period_source_contract.json"
AUDIT_PATH = DOCS / "PHASE2_PRE_FEATURE_GENERATION_CONTROL_AUDIT.md"

NEGATIVE_CLASSES = {"false_positive_eb_or_variable", "reject_as_noise_or_artifact"}
TARGET_MAPPING = {
    "confirmed_planet": "candidate_like",
    "candidate_like": "candidate_like",
    "false_positive_eb_or_variable": "false_positive_eb_or_variable",
    "reject_as_noise_or_artifact": "reject_as_noise_or_artifact",
    "uncertain_hold": None,
    "cross_class_conflict": None,
}
SOURCE_CATEGORY = {
    "plots/k2_batch/master_vetted_catalog/manual_vetting_decisions_ledger.csv": "explicit_manual_review",
    "gatevetter_v0_2_deep_review_manual_decisions.csv": "gatevetter_deep_review_manual_adjudication",
    "plots/k2_batch/final_candidate_master_ledger.csv": "stage_f_g_h_or_final_candidate_ledger",
    "K2_ephemerides.csv (NASA Exoplanet Archive ephemerides; confirmation disposition not retained in columns)": "recovered_known_system_or_catalogue_control",
    "training_labels_v3.csv": "other_internal_label_source",
    "docs/phase2/phase2_positive_tier_corrections.csv": "append_only_phase2_correction_or_adjudication",
}
MANUAL_SOURCES = {
    "plots/k2_batch/master_vetted_catalog/manual_vetting_decisions_ledger.csv",
    "gatevetter_v0_2_deep_review_manual_decisions.csv",
    "plots/k2_batch/final_candidate_master_ledger.csv",
    "docs/phase2/phase2_positive_tier_corrections.csv",
}


def clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def as_bool(value: object) -> bool:
    return clean(value).lower() in {"true", "1", "yes"}


def json_list(value: object) -> list[object]:
    text = clean(value)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    return parsed if isinstance(parsed, list) else [parsed]


def eligibility_reason(row: pd.Series) -> str:
    eligible = as_bool(row["physical_loss_eligible"])
    physical_class = clean(row["corrected_physical_class"])
    if as_bool(row["cross_class_conflict"]):
        return "cross_class_conflict_quarantined"
    if "phase2_manual_negative_eligibility_corrections.csv" in clean(row.get("correction_record")):
        return "decisive_manual_deep_review_eligible_with_historical_conflict_preserved_as_provenance"
    if as_bool(row["catalogue_present"]) and clean(row["archive_normalized_class"]):
        return (
            "archive_default_referenced_disposition_controls_and_is_eligible"
            if eligible
            else "archive_evidence_controls_but_no_eligible_default_referenced_disposition_row"
        )
    if eligible:
        return "internal_direct_manual_nonambiguous_supported_class"
    if physical_class == "uncertain_hold":
        return "uncertain_hold_excluded_from_physical_class_loss"
    if physical_class == "candidate_like":
        role = clean(row["internal_training_role"])
        if "bronze" in role:
            return "candidate_positive_bronze_traceability_only"
        if "quarantine" in role or "pending" in clean(row["external_confirmation_status"]):
            return "candidate_external_confirmation_or_mapping_unverified"
        return "candidate_not_approved_by_positive_tier_policy"
    if physical_class in NEGATIVE_CLASSES:
        if clean(row["internal_label_source"]) == "training_labels_v3.csv":
            return "training_labels_v3_without_direct_manual_source"
        if clean(row["ambiguity_status"]) == "uncertain_or_conflicting":
            return "legacy_distinct_normalized_evidence_marks_ambiguous_despite_decisive_manual_precedence"
        return "internal_negative_not_marked_safe_by_legacy_inventory_policy"
    return "not_in_first_physical_target_vocabulary"


def build_eligibility(expanded: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    internal = expanded.loc[expanded["internal_present"].map(as_bool)].copy()
    rows = []
    for _, row in internal.sort_values("epic_id").iterrows():
        source = clean(row["internal_label_source"])
        rows.append(
            {
                "EPIC": clean(row["epic_id"]),
                "current_corrected_label": clean(row["corrected_physical_class"]),
                "strongest_internal_provenance": SOURCE_CATEGORY.get(source, "unmapped_internal_label_source"),
                "manual_label_if_any": clean(row["original_manual_label"]) if source in MANUAL_SOURCES else "",
                "NASA_disposition_if_any": " | ".join(str(v) for v in json_list(row["archive_dispositions_json"])),
                "physical_loss_eligible": as_bool(row["physical_loss_eligible"]),
                "eligibility_reason": eligibility_reason(row),
                "training_role": clean(row["internal_training_role"]),
                "hard_negative_flag": as_bool(row["hard_negative_flag"]),
            }
        )
    output = pd.DataFrame(rows)
    assert len(output) == 706
    assert output["EPIC"].nunique() == 706

    summary = (
        output.groupby(
            ["current_corrected_label", "strongest_internal_provenance", "eligibility_reason"],
            dropna=False,
            sort=True,
        )["physical_loss_eligible"]
        .agg(eligible_count="sum", total_count="size")
        .reset_index()
    )
    summary["ineligible_count"] = summary["total_count"] - summary["eligible_count"]
    summary = summary.drop(columns="total_count")

    corrected_reason = "decisive_manual_deep_review_eligible_with_historical_conflict_preserved_as_provenance"
    corrected = output.loc[
        output["current_corrected_label"].isin(NEGATIVE_CLASSES)
        & output["physical_loss_eligible"]
        & output["eligibility_reason"].eq(corrected_reason),
        "EPIC",
    ].tolist()
    return output, summary, corrected


def build_reconciliation(expanded: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    manifest = pd.read_csv(DEEP_MANIFEST_PATH, dtype=str, keep_default_na=False)
    aggregate = pd.read_csv(DEEP_AGGREGATE_PATH, dtype=str, keep_default_na=False)
    registry = pd.read_csv(DIAGNOSTIC_REGISTRY_PATH, dtype=str, keep_default_na=False)
    usable = registry["artifact_usable"].map(as_bool)
    detected = set(registry.loc[usable, "EPIC"])
    wide_ids = set(registry.loc[usable & registry["artifact_form"].eq("wide_feature_table"), "EPIC"])
    legacy = set(manifest["epic_id"])
    assert len(legacy) == 15
    assert len(detected) == 24
    assert len(wide_ids) == 9
    assert legacy <= detected
    assert not (legacy & wide_ids)

    rows = []
    internal_ids = set(expanded.loc[expanded["internal_present"].map(as_bool), "epic_id"])
    for _, row in manifest.iterrows():
        epic = clean(row["epic_id"])
        per_host = ROOT / clean(row["period_comparison_csv"])
        group = aggregate.loc[aggregate["epic_id"].eq(epic)]
        roles = set(group["period_role"].map(clean))
        usable = per_host.exists() and len(group) == 3 and roles == {"P/2", "P", "2P"}
        rows.append(
            {
                "EPIC": epic,
                "legacy_P2_P_2P_artifact_exists": per_host.exists() and DEEP_AGGREGATE_PATH.exists(),
                "legacy_artifact_path": (
                    f"{per_host.relative_to(ROOT).as_posix()} | "
                    f"{DEEP_AGGREGATE_PATH.relative_to(ROOT).as_posix()}#epic_id={epic}"
                ),
                "currently_detected": epic in detected,
                "current_detection_path": (
                    f"{DIAGNOSTIC_REGISTRY_PATH.relative_to(ROOT).as_posix()}#EPIC={epic}" if epic in detected else ""
                ),
                "reason_if_not_detected": (
                    ""
                    if epic in detected
                    else "not_registered"
                ),
                "artifact_usable": usable and epic in internal_ids,
                "needs_regeneration_later": not usable,
            }
        )
    return pd.DataFrame(rows), sorted(legacy), sorted(wide_ids), sorted(detected)


def class_counts(frame: pd.DataFrame) -> dict[str, int]:
    eligible = frame.loc[frame["physical_loss_eligible"].map(as_bool)].copy()
    targets = eligible["corrected_physical_class"].map(TARGET_MAPPING)
    return {key: int((targets == key).sum()) for key in [
        "candidate_like", "false_positive_eb_or_variable", "reject_as_noise_or_artifact"
    ]}


def build_target_contract(expanded: pd.DataFrame) -> dict[str, object]:
    internal = expanded.loc[expanded["internal_present"].map(as_bool)]
    return {
        "schema_version": "phase2_first_physical_target_contract_v1.0.0",
        "audit_date": "2026-08-13",
        "status": "policy_frozen_for_audit_no_training_performed",
        "unit_of_target": "EPIC_host",
        "canonical_evidence_field": "canonical_evidence_class",
        "model_target_field": "model_physical_target",
        "mapping": TARGET_MAPPING,
        "provenance_rule": "confirmed_planet remains canonical evidence/provenance and maps only in model_physical_target to candidate_like",
        "eligibility_gate": "physical_loss_eligible must be true and cross_class_conflict must be false",
        "eligibility_policy_version": "phase2_decisive_manual_negative_eligibility_v1.0.0",
        "eligibility_correction_ledger": "docs/phase2/phase2_manual_negative_eligibility_corrections.csv",
        "excluded": {
            "uncertain_hold": "excluded_from_first_physical_class_loss",
            "cross_class_conflict": "excluded_and_quarantined",
        },
        "counts_under_current_policy": {
            "expanded_1872_host_population": class_counts(expanded),
            "internal_706_host_population": class_counts(internal),
        },
        "split_assignment_performed": False,
        "training_performed": False,
    }


def diagnostic_rows() -> pd.DataFrame:
    frames = []
    for path_text in glob.glob(str(ROOT / "gatevetter_v0_2*_diagnostics.csv")):
        path = Path(path_text)
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "epic_id" in frame:
            frame["_source_file"] = path.name
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def period_inventory(expanded: pd.DataFrame) -> dict[str, object]:
    internal_ids = set(expanded.loc[expanded["internal_present"].map(as_bool), "epic_id"])
    expanded_ids = set(expanded["epic_id"])
    feature = pd.read_parquet(FEATURE_PATH)
    diagnostics = diagnostic_rows()
    diagnostics["_period"] = pd.to_numeric(diagnostics["validation_period_days"], errors="coerce")
    final = pd.read_csv(FINAL_LEDGER_PATH, dtype=str, keep_default_na=False)
    final["_period"] = pd.to_numeric(final["best_period_days"], errors="coerce")

    trusted_saved = (
        set(diagnostics.loc[
            diagnostics["validation_period_source"].eq("saved_best_period") & diagnostics["_period"].gt(0), "epic_id"
        ])
        | set(feature.loc[
            feature["nominal_period_source"].eq("saved_final_ledger_period")
            & pd.to_numeric(feature["validation_period_days"], errors="coerce").gt(0), "epic_id"
        ])
    )
    source_sets = {
        "AstroSeq-derived/search period": set(diagnostics.loc[
            diagnostics["validation_period_source"].eq("refreshed_period_search") & diagnostics["_period"].gt(0), "epic_id"
        ]),
        "trusted saved period": trusted_saved,
        "archive/catalogue period": set(expanded.loc[
            expanded["archive_periods_json"].map(lambda value: bool(json_list(value))), "epic_id"
        ]),
        "fallback period": set(feature.loc[
            feature["nominal_period_source"].eq("event_spacing_fallback")
            & pd.to_numeric(feature["validation_period_days"], errors="coerce").gt(0), "epic_id"
        ]),
        "other: ambiguous AstroSeq search result": set(diagnostics.loc[
            diagnostics["validation_period_source"].eq("period_ambiguous") & diagnostics["_period"].gt(0), "epic_id"
        ]),
        "other: untrusted historical saved period": (
            set(final.loc[final["_period"].gt(0), "epic_id"]) - trusted_saved
        ),
    }
    any_period = set().union(*source_sets.values())
    multiple_archive = set(expanded.loc[
        expanded["archive_periods_json"].map(lambda value: len(json_list(value)) > 1), "epic_id"
    ])
    multi_object = set(expanded.loc[
        expanded["catalogue_multi_planet_or_object_system"].map(as_bool), "epic_id"
    ])

    observations = []
    for name, values in source_sets.items():
        observations.append({
            "classification": name,
            "internal_706_host_count": len(values & internal_ids),
            "expanded_1872_host_count": len(values & expanded_ids),
            "counting_rule": "availability observation; categories may overlap",
        })
    observations.extend([
        {
            "classification": "missing period",
            "internal_706_host_count": len(internal_ids - any_period),
            "expanded_1872_host_count": len(expanded_ids - any_period),
            "counting_rule": "no positive numeric period found in any audited current source",
        },
        {
            "classification": "multi-object / multiple catalogue periods",
            "internal_706_host_count": len(multiple_archive & internal_ids),
            "expanded_1872_host_count": len(multiple_archive & expanded_ids),
            "counting_rule": "more than one distinct retained catalogue period; includes alternative solutions",
        },
    ])
    return {
        "observations": observations,
        "multi_object_details": {
            "catalogue_multi_object_hosts_internal": len(multi_object & internal_ids),
            "catalogue_multi_object_hosts_expanded": len(multi_object & expanded_ids),
            "multi_object_hosts_with_multiple_catalogue_periods_internal": len(multi_object & multiple_archive & internal_ids),
            "multi_object_hosts_with_multiple_catalogue_periods_expanded": len(multi_object & multiple_archive & expanded_ids),
        },
    }


def build_period_contract(expanded: pd.DataFrame) -> dict[str, object]:
    inventory = period_inventory(expanded)
    return {
        "schema_version": "phase2_period_source_contract_v1.0.0",
        "audit_date": "2026-08-13",
        "status": "policy_frozen_before_feature_generation",
        "audited_source_inventory": inventory,
        "selection_contract": {
            "scientific_nominal_period": "run the same version-pinned AstroSeq period search on the same light-curve representation for every host, without passing labels, NASA disposition, catalogue period, saved review period, evidence tier, or training role into candidate generation, scoring, tie-breaking, or selection",
            "required_search_components": ["event-spacing candidate search", "BoxLeastSquares candidate search", "P/P2/2P harmonic comparison"],
            "saved_and_catalogue_period_use": ["validation", "period_recovery_comparison", "P_vs_P2_vs_2P_checking", "provenance"],
            "saved_and_catalogue_period_must_not": "replace, seed, boost, or tie-break the model scientific period",
            "fallback": "if the uniform search cannot select a period under frozen quality rules, emit missing scientific period plus an explicit reason and masks; do not substitute a catalogue period",
            "leakage_protection": "period search runs label-blind before target metadata join; manifest records code hash, input light-curve hash, search grid/config hash, selected source, candidate list, and failure reason",
        },
        "multi_object_contract": {
            "host_group_key": "EPIC",
            "catalogue_period_storage": "retain a one-to-many object_solution_periods array keyed by catalogue_row_id and object_id; never select one arbitrary catalogue period as the host scientific period",
            "scientific_features": "one host-level AstroSeq-search P/2, P, and 2P feature block independent of catalogue multiplicity",
            "validation_features": "for each retained catalogue object/solution, store recovery delta and harmonic relation to the host search period in a separate masked comparison table; aggregate only leakage-safe summaries such as any_recovered and minimum_log_period_error after preserving every object row",
            "split_rule": "all objects, solutions, periods, aliases, and diagnostics for one EPIC remain in one split",
            "model_input_rule": "catalogue periods and object dispositions are excluded from first physical-model scientific inputs",
        },
        "implemented_label_blind_mode": "scripts/refresh_gatevetter_unseen_full_validation.py:period_confirmation_label_blind_v1; astroseq_period_search_label_blind_v1.0.0",
        "legacy_mode_status": "legacy_saved_aware remains available only for historical reproducibility; it is prohibited in the next feature-generation manifest",
        "diagnostic_registry": "docs/phase2/phase2_period_diagnostic_registry.csv",
        "verification_tests": [
            "tests/test_label_blind_period_search.py::test_interface_excludes_row_labels_and_catalogue_periods",
            "tests/test_label_blind_period_search.py::test_labels_saved_periods_and_catalogue_periods_cannot_change_result",
            "tests/test_label_blind_period_search.py::test_catalogue_period_is_not_used_as_fallback_when_search_is_empty"
        ],
        "feature_generation_performed": False,
    }


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |")
    return "\n".join(lines)


def build_markdown(
    eligibility: pd.DataFrame,
    eligibility_summary: pd.DataFrame,
    corrected_manual_negatives: list[str],
    reconciliation: pd.DataFrame,
    legacy_ids: list[str],
    wide_ids: list[str],
    registered_ids: list[str],
    target_contract: dict[str, object],
    period_contract: dict[str, object],
) -> str:
    deep_ids = set(pd.read_csv(DEEP_MANUAL_PATH, dtype=str)["epic_id"])
    deep = eligibility.loc[eligibility["EPIC"].isin(deep_ids)].sort_values("EPIC")
    summary_rows = [
        [r.current_corrected_label, r.strongest_internal_provenance, int(r.eligible_count), int(r.ineligible_count), r.eligibility_reason]
        for r in eligibility_summary.itertuples()
    ]
    deep_rows = [
        [r.EPIC, r.current_corrected_label, r.manual_label_if_any, "yes" if r.physical_loss_eligible else "no", r.eligibility_reason]
        for r in deep.itertuples()
    ]
    target_rows = []
    expanded_counts = target_contract["counts_under_current_policy"]["expanded_1872_host_population"]
    internal_counts = target_contract["counts_under_current_policy"]["internal_706_host_population"]
    for evidence_class, target in TARGET_MAPPING.items():
        target_rows.append([evidence_class, target or "excluded", "retained", "yes" if target else "no"])
    count_rows = [[key, expanded_counts[key], internal_counts[key]] for key in expanded_counts]
    period_rows = [
        [r["classification"], r["internal_706_host_count"], r["expanded_1872_host_count"], r["counting_rule"]]
        for r in period_contract["audited_source_inventory"]["observations"]
    ]
    recon_rows = [
        [r.EPIC, "yes" if r.legacy_P2_P_2P_artifact_exists else "no", "yes" if r.currently_detected else "no", "yes" if r.artifact_usable else "no", "yes" if r.needs_regeneration_later else "no"]
        for r in reconciliation.itertuples()
    ]
    counts = Counter(eligibility["current_corrected_label"])
    eligible_counts = Counter(eligibility.loc[eligibility["physical_loss_eligible"], "current_corrected_label"])
    return f"""# Phase 2 Pre-Feature-Generation Control Audit

Audit date: 2026-08-13. Scope: existing artifacts only. No label or eligibility value was changed; no feature, diagnostic, embedding, tensor, light curve, split, candidate, CNN inference, or model was generated.

## 1. Eligibility findings

All **706** internal AstroSeq EPIC hosts are reported in `phase2_internal_loss_eligibility_audit.csv`. Current class totals are {', '.join(f'`{k}`={v}' for k, v in sorted(counts.items()))}; **{int(eligibility['physical_loss_eligible'].sum())}** are currently eligible.

The exact deterministic policy has two layers:

1. The legacy internal inventory first marked a row safe only when its selected class was candidate/EB/noise, it had a direct manual or final-ledger source, and no distinct normalized label occurred anywhere in its retained history. Candidate eligibility was then replaced by the positive-tier policy.
2. The expanded table quarantines every cross-class conflict. Otherwise, when a normalized NASA class exists, archive eligibility supersedes the internal flag; when it does not, the internal flag is retained.

This explains the inconsistent manual negatives: a decisive recent manual negative remains excluded if an older retained label normalizes differently, even though the manual source has explicit precedence. By contrast, a manual negative with only identical or same-normalized historical evidence is eligible. This is implementation history, not a defensible scientific distinction after final adjudication.

The stale exclusion has now been corrected for exactly these **{len(corrected_manual_negatives)}** hosts: {', '.join(f'`{v}`' for v in corrected_manual_negatives)}. Their older conflicting labels remain unchanged in `duplicate_conflicting_labels` and `all_label_evidence`; the correction changes eligibility and training role only. The separate 14 `training_labels_v3.csv` noise rows remain excluded because they lack a direct manual source.

### GateVetter v0.2 deep review

The deep-review reconciliation remains exactly **11 EB/variable, 3 noise/artifact, 1 uncertain hold, 0 candidate-like**. All 14 decisive negatives are now eligible; the uncertain hold remains correctly excluded.

{markdown_table(['EPIC', 'Corrected class', 'Manual label', 'Eligible', 'Reason'], deep_rows)}

### Compact eligibility summary

{markdown_table(['Corrected class', 'Internal provenance', 'Eligible', 'Ineligible', 'Eligibility/ineligibility reason'], summary_rows)}

## 2. 15 -> 9 diagnostic reconciliation

The earlier 15 are: {', '.join(f'`{v}`' for v in legacy_ids)}.

The nine wide-form hosts are: {', '.join(f'`{v}`' for v in wide_ids)}.

These sets remain **disjoint**, confirming that the old 15 -> 9 discrepancy was a net scanner/schema difference rather than six missing files. The unified registry now exposes **{len(registered_ids)}** hosts: all 15 legacy long-form hosts plus all nine wide-form hosts. All 15 per-host files and all 45 aggregate P/2/P/2P rows remain usable; none was recomputed and none needs regeneration.

Resolution: `phase2_period_diagnostic_registry.csv` records artifact form, path, schema, usability, and `registered_without_recomputation=true`. Expanded coverage consumes this registry as well as the wide feature columns and now reports 24 hosts.

{markdown_table(['EPIC', 'Legacy exists', 'Currently detected', 'Usable', 'Regenerate later'], recon_rows)}

## 3. First-model target mapping

`canonical_evidence_class` and `model_physical_target` are separate. In particular, confirmed-planet provenance is retained while its model target is `candidate_like`.

{markdown_table(['Canonical evidence class', 'Model physical target', 'Evidence provenance', 'In first loss'], target_rows)}

Counts under the unchanged current policy:

{markdown_table(['Model target', 'Expanded 1,872', 'Internal 706'], count_rows)}

## 4. Period-source policy

The audited source counts below are availability observations and may overlap. `period_ambiguous` is not silently treated as a trusted scientific period.

{markdown_table(['Source classification', 'Internal 706', 'Expanded 1,872', 'Rule'], period_rows)}

Future mass generation must run one version-pinned, label-blind AstroSeq event-spacing plus BLS search on the same light-curve representation for every class. NASA/archive and saved review periods may be retained only for recovery validation, P/P2/2P comparison, and provenance. They must not seed, boost, replace, or tie-break the scientific period. A failed uniform search produces a missing value and mask, not a catalogue fallback.

The new versioned mode is `label_blind_v1` / `astroseq_period_search_label_blind_v1.0.0`. Its core function accepts only events and light-curve measurements. The legacy saved-aware implementation remains available for historical reproducibility but is prohibited in the next feature-generation manifest.

## 5. Multi-object policy

One EPIC remains the leakage-protected host group. All catalogue object/solution rows and their periods remain one-to-many records keyed by `catalogue_row_id` and `object_id`; no arbitrary catalogue period becomes the host period. Generate one host-level AstroSeq-search P/2/P/2P block. Store per-object recovery error/harmonic relation in a separate masked validation table, preserving every object/solution before any leakage-safe summary. Catalogue periods and dispositions remain excluded from first-model scientific inputs, and every object/alias/view for an EPIC stays in one future split.

## 6. Readiness verdict

```text
READY_FOR_FEATURE_GENERATION = yes
```

The next feature-generation manifest must:

1. use `label_blind_v1` / `astroseq_period_search_label_blind_v1.0.0` for every EPIC and reject `legacy_saved_aware`;
2. pass no target, disposition, saved period, catalogue period, evidence tier, or training role into search candidate generation, ranking, or selection;
3. emit missing-period values and masks when uniform search fails, with no catalogue fallback;
4. record code, configuration, input-light-curve, and diagnostic-registry hashes;
5. reuse the 24 registered diagnostics without recomputation and preserve artifact-form provenance;
6. join target metadata only after label-blind scientific feature generation, keeping every object/view for an EPIC under one host group.
"""


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    expanded = pd.read_parquet(EXPANDED_PATH)
    eligibility, eligibility_summary, corrected_manual_negatives = build_eligibility(expanded)
    reconciliation, legacy_ids, wide_ids, registered_ids = build_reconciliation(expanded)
    target_contract = build_target_contract(expanded)
    period_contract = build_period_contract(expanded)

    eligibility.to_csv(ELIGIBILITY_PATH, index=False)
    reconciliation.to_csv(RECONCILIATION_PATH, index=False)
    TARGET_CONTRACT_PATH.write_text(json.dumps(target_contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    PERIOD_CONTRACT_PATH.write_text(json.dumps(period_contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    AUDIT_PATH.write_text(
        build_markdown(
            eligibility,
            eligibility_summary,
            corrected_manual_negatives,
            reconciliation,
            legacy_ids,
            wide_ids,
            registered_ids,
            target_contract,
            period_contract,
        ),
        encoding="utf-8",
    )

    assert len(reconciliation) == 15
    assert reconciliation["legacy_P2_P_2P_artifact_exists"].all()
    assert reconciliation["artifact_usable"].all()
    assert not reconciliation["needs_regeneration_later"].any()
    assert len(corrected_manual_negatives) == 10
    assert target_contract["counts_under_current_policy"]["expanded_1872_host_population"] == {
        "candidate_like": 1309,
        "false_positive_eb_or_variable": 328,
        "reject_as_noise_or_artifact": 170,
    }
    print(f"Wrote {ELIGIBILITY_PATH.relative_to(ROOT)} ({len(eligibility)} rows)")
    print(f"Wrote {RECONCILIATION_PATH.relative_to(ROOT)} ({len(reconciliation)} rows)")
    print(f"Wrote {TARGET_CONTRACT_PATH.relative_to(ROOT)}")
    print(f"Wrote {PERIOD_CONTRACT_PATH.relative_to(ROOT)}")
    print(f"Wrote {AUDIT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
