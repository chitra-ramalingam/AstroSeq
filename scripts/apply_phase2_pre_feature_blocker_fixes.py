from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "phase2"
DATA = ROOT / "data" / "phase2"
INVENTORY_PATH = DOCS / "phase2_label_inventory.csv"
DEEP_MANUAL_PATH = ROOT / "gatevetter_v0_2_deep_review_manual_decisions.csv"
DEEP_MANIFEST_PATH = ROOT / "gatevetter_v0_2_deep_review_manifest.csv"
DEEP_AGGREGATE_PATH = ROOT / "gatevetter_v0_2_deep_review_period_comparison.csv"
FEATURE_PATH = DATA / "phase2_feature_table.parquet"
POSITIVE_DIAGNOSTICS_PATH = DATA / "phase2_positive_period_diagnostics.csv"
ELIGIBILITY_CORRECTIONS_PATH = DOCS / "phase2_manual_negative_eligibility_corrections.csv"
DIAGNOSTIC_REGISTRY_PATH = DOCS / "phase2_period_diagnostic_registry.csv"

CORRECTION_SOURCE = "docs/phase2/phase2_manual_negative_eligibility_corrections.csv"
ELIGIBLE_NEGATIVE_CLASSES = {
    "false_positive_eb_or_variable",
    "reject_as_noise_or_artifact",
}
WIDE_COLUMNS = ["p_half_primary_depth", "p_primary_depth", "2p_primary_depth"]


def clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def as_bool(value: object) -> bool:
    return clean(value).lower() in {"true", "1", "yes"}


def append_once(value: object, addition: str, separator: str = " || ") -> str:
    text = clean(value)
    repeated = f"{addition}{separator}{addition}"
    while repeated in text:
        text = text.replace(repeated, addition)
    if addition in text:
        return text
    values = [part.strip() for part in text.split(separator) if part.strip()]
    values.append(addition)
    return separator.join(values)


def decisive_manual_negative_ids(inventory: pd.DataFrame, deep_manual: pd.DataFrame) -> list[str]:
    negative_ids = set(
        deep_manual.loc[deep_manual["final_label"].isin(ELIGIBLE_NEGATIVE_CLASSES), "epic_id"]
    )
    selected = sorted(
        epic
        for epic in negative_ids
        if epic in set(inventory["epic_id"])
        and (
            clean(inventory.loc[inventory["epic_id"].eq(epic), "ambiguity_status"].iloc[0])
            == "uncertain_or_conflicting"
        )
    )
    if len(negative_ids) != 14:
        raise AssertionError(f"Expected 14 decisive deep-review negatives, found {len(negative_ids)}")
    if len(selected) != 10:
        raise AssertionError(f"Expected exactly 10 ineligible decisive negatives, found {len(selected)}")
    return selected


def apply_eligibility_corrections(
    inventory: pd.DataFrame,
    deep_manual: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = inventory.copy()
    selected = decisive_manual_negative_ids(out, deep_manual)
    deep = deep_manual.set_index("epic_id")
    corrections = []
    for epic in selected:
        idx = out["epic_id"].eq(epic)
        row = out.loc[idx].iloc[0]
        manual = deep.loc[epic]
        corrections.append(
            {
                "epic_id": epic,
                "current_corrected_label": clean(row["current_final_label"]),
                "decisive_manual_label": clean(manual["final_label"]),
                "previous_physical_loss_eligible": "false",
                "new_physical_loss_eligible": "true",
                "previous_training_role": (
                    "" if clean(row.get("training_role")) == "negative_deep_review_adjudicated"
                    else clean(row.get("training_role"))
                ),
                "new_training_role": "negative_deep_review_adjudicated",
                "correction_basis": "decisive GateVetter v0.2 human deep-review label supersedes the legacy ambiguity gate for eligibility only",
                "historical_conflicting_evidence_preserved": "true",
                "duplicate_conflicting_labels_preserved": clean(row.get("duplicate_conflicting_labels")),
                "all_label_evidence_preserved": clean(row.get("all_label_evidence")),
                "manual_review_source": "gatevetter_v0_2_deep_review_manual_decisions.csv",
                "correction_date": "2026-08-13",
            }
        )
        out.loc[idx, "physical_loss_eligible"] = "true"
        out.loc[idx, "safe_for_supervised_training"] = "true"
        out.loc[idx, "validation_or_traceability_only"] = "false"
        out.loc[idx, "training_role"] = "negative_deep_review_adjudicated"
        out.loc[idx, "original_evidence_preserved"] = "true"
        out.loc[idx, "correction_record"] = out.loc[idx, "correction_record"].map(
            lambda value: append_once(value, CORRECTION_SOURCE)
        )
        out.loc[idx, "possible_leakage_concerns"] = out.loc[idx, "possible_leakage_concerns"].map(
            lambda value: append_once(
                value,
                "historical normalized-label conflict retained as provenance; eligibility follows decisive human deep review",
                "; ",
            )
        )

    weak_mask = out["label_source"].eq("training_labels_v3.csv") & out["current_final_label"].eq(
        "reject_as_noise_or_artifact"
    )
    weak = out.loc[weak_mask]
    if len(weak) != 14 or weak["physical_loss_eligible"].map(as_bool).any():
        raise AssertionError("The 14 weak training_labels_v3 noise rows must remain ineligible")
    if not out.loc[out["epic_id"].isin(selected), "duplicate_conflicting_labels"].equals(
        inventory.loc[inventory["epic_id"].isin(selected), "duplicate_conflicting_labels"]
    ):
        raise AssertionError("Historical duplicate/conflicting labels changed")
    if not out.loc[out["epic_id"].isin(selected), "all_label_evidence"].equals(
        inventory.loc[inventory["epic_id"].isin(selected), "all_label_evidence"]
    ):
        raise AssertionError("Historical all-label evidence changed")
    return out, pd.DataFrame(corrections)


def build_diagnostic_registry() -> pd.DataFrame:
    manifest = pd.read_csv(DEEP_MANIFEST_PATH, dtype=str, keep_default_na=False)
    aggregate = pd.read_csv(DEEP_AGGREGATE_PATH, dtype=str, keep_default_na=False)
    feature = pd.read_parquet(FEATURE_PATH)
    rows: list[dict[str, object]] = []

    for _, manifest_row in manifest.iterrows():
        epic = clean(manifest_row["epic_id"])
        artifact = ROOT / clean(manifest_row["period_comparison_csv"])
        group = aggregate.loc[aggregate["epic_id"].eq(epic)]
        usable = artifact.exists() and len(group) == 3 and set(group["period_role"].map(clean)) == {
            "P/2", "P", "2P"
        }
        rows.append(
            {
                "EPIC": epic,
                "artifact_form": "legacy_long_form",
                "artifact_path": artifact.relative_to(ROOT).as_posix(),
                "aggregate_or_companion_path": f"{DEEP_AGGREGATE_PATH.relative_to(ROOT).as_posix()}#epic_id={epic}",
                "period_roles": "P/2|P|2P",
                "schema_contract": "three rows keyed by epic_id+period_role",
                "artifact_usable": usable,
                "registered_without_recomputation": True,
                "registration_version": "phase2_period_diagnostic_registry_v1.0.0",
            }
        )

    wide = feature.loc[feature[WIDE_COLUMNS].notna().all(axis=1)].copy()
    for epic in sorted(wide["epic_id"].astype(str)):
        rows.append(
            {
                "EPIC": epic,
                "artifact_form": "wide_feature_table",
                "artifact_path": f"{FEATURE_PATH.relative_to(ROOT).as_posix()}#epic_id={epic}",
                "aggregate_or_companion_path": (
                    f"{POSITIVE_DIAGNOSTICS_PATH.relative_to(ROOT).as_posix()}#epic_id={epic}"
                    if POSITIVE_DIAGNOSTICS_PATH.exists()
                    else ""
                ),
                "period_roles": "p_half|p|2p",
                "schema_contract": "wide p_half_*/p_*/2p_* columns",
                "artifact_usable": True,
                "registered_without_recomputation": True,
                "registration_version": "phase2_period_diagnostic_registry_v1.0.0",
            }
        )

    registry = pd.DataFrame(rows).sort_values(["EPIC", "artifact_form"]).reset_index(drop=True)
    if len(registry) != 24 or registry["EPIC"].nunique() != 24:
        raise AssertionError(
            f"Expected 15 legacy plus 9 disjoint wide-form hosts, found {len(registry)} rows/{registry['EPIC'].nunique()} hosts"
        )
    if not registry["artifact_usable"].all() or not registry["registered_without_recomputation"].all():
        raise AssertionError("Only usable, existing diagnostics may be registered")
    counts = registry["artifact_form"].value_counts().to_dict()
    if counts != {"legacy_long_form": 15, "wide_feature_table": 9}:
        raise AssertionError(f"Unexpected registry composition: {json.dumps(counts, sort_keys=True)}")
    return registry


def main() -> None:
    inventory = pd.read_csv(INVENTORY_PATH, dtype=str, keep_default_na=False)
    deep_manual = pd.read_csv(DEEP_MANUAL_PATH, dtype=str, keep_default_na=False)
    corrected, corrections = apply_eligibility_corrections(inventory, deep_manual)
    registry = build_diagnostic_registry()
    corrected.to_csv(INVENTORY_PATH, index=False)
    corrections.to_csv(ELIGIBILITY_CORRECTIONS_PATH, index=False)
    registry.to_csv(DIAGNOSTIC_REGISTRY_PATH, index=False)
    print(f"Promoted {len(corrections)} decisive manual negatives; retained 14 weak rows as ineligible")
    print(f"Registered {len(registry)} existing diagnostic hosts without recomputation")


if __name__ == "__main__":
    main()
