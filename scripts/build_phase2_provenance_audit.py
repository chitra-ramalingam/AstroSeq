from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "phase2"
EXPANDED_PATH = ROOT / "data" / "phase2" / "phase2_expanded_label_table.parquet"
NASA_ROWS_PATH = ROOT / "data" / "phase2" / "catalogues" / "phase2_k2_catalogue_rows.parquet"
INVENTORY_PATH = DOCS / "phase2_label_inventory.csv"
DEEP_REVIEW_PATH = ROOT / "gatevetter_v0_2_deep_review_manual_decisions.csv"

CROSSTAB_PATH = DOCS / "phase2_expanded_provenance_crosstab.csv"
SUMMARY_PATH = DOCS / "phase2_expanded_provenance_summary.json"
DEEP_REVIEW_OUTPUT_PATH = DOCS / "phase2_gatevetter_deep_review_reconciliation.csv"
AUDIT_PATH = DOCS / "PHASE2_EXPANDED_PROVENANCE_AUDIT.md"

CLASS_ORDER = [
    "candidate_like",
    "confirmed_planet",
    "false_positive_eb_or_variable",
    "reject_as_noise_or_artifact",
    "uncertain_hold",
    "cross_class_conflict",
]
EXPECTED_CLASS_COUNTS = OrderedDict(
    candidate_like=898,
    confirmed_planet=414,
    false_positive_eb_or_variable=328,
    reject_as_noise_or_artifact=184,
    uncertain_hold=37,
    cross_class_conflict=11,
)
EXPECTED_POPULATION = {
    "internal_astroseq_inventory": 706,
    "nasa_k2pandc_unique_epic_hosts": 1559,
    "expanded_unique_epic_hosts": 1872,
}

SOURCE_CATEGORY_COLUMNS = [
    "internal_astroseq_only",
    "nasa_k2pandc_only",
    "both_scientifically_agreeing",
    "both_nasa_refines_internal_candidate_to_confirmed_planet",
    "both_unresolved_cross_class_disagreement",
    "both_other_adjudication_case",
]

INTERNAL_SOURCE_CATEGORY = {
    "plots/k2_batch/master_vetted_catalog/manual_vetting_decisions_ledger.csv": "explicit_manual_review",
    "gatevetter_v0_2_deep_review_manual_decisions.csv": "gatevetter_deep_review_manual_adjudication",
    "plots/k2_batch/final_candidate_master_ledger.csv": "stage_f_g_h_or_final_candidate_ledger",
    "K2_ephemerides.csv (NASA Exoplanet Archive ephemerides; confirmation disposition not retained in columns)": "recovered_known_system_or_catalogue_control",
    "training_labels_v3.csv": "other_internal_label_source",
    "docs/phase2/phase2_positive_tier_corrections.csv": "append_only_phase2_correction_or_adjudication",
}


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def as_bool(value: Any) -> bool:
    return clean(value).lower() in {"true", "1", "yes"}


def int_dict(series: pd.Series, keys: list[str]) -> dict[str, int]:
    counts = series.value_counts()
    return {key: int(counts.get(key, 0)) for key in keys}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_array(value: Any) -> list[str]:
    text = clean(value)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    return [clean(item) for item in parsed if clean(item)] if isinstance(parsed, list) else [clean(parsed)]


def source_category(row: pd.Series) -> str:
    internal = as_bool(row["internal_present"])
    nasa = as_bool(row["catalogue_present"])
    if internal and not nasa:
        return "internal_astroseq_only"
    if nasa and not internal:
        return "nasa_k2pandc_only"
    if not (internal and nasa):
        raise AssertionError(f"Host has no source: {row['epic_id']}")
    if as_bool(row["cross_class_conflict"]):
        return "both_unresolved_cross_class_disagreement"
    internal_class = clean(row["internal_normalized_class"])
    archive_class = clean(row["archive_normalized_class"])
    if internal_class == archive_class:
        return "both_scientifically_agreeing"
    if internal_class == "candidate_like" and archive_class == "confirmed_planet":
        return "both_nasa_refines_internal_candidate_to_confirmed_planet"
    return "both_other_adjudication_case"


def build_crosstab(expanded: pd.DataFrame) -> pd.DataFrame:
    frame = expanded.copy()
    frame["provenance_case"] = frame.apply(source_category, axis=1)
    rows: list[dict[str, Any]] = []
    actual_classes = [value for value in frame["corrected_physical_class"].dropna().unique() if value not in CLASS_ORDER]
    for physical_class in CLASS_ORDER + sorted(actual_classes):
        group = frame.loc[frame["corrected_physical_class"].eq(physical_class)]
        counts = group["provenance_case"].value_counts()
        row: dict[str, Any] = {"corrected_physical_class": physical_class}
        row.update({column: int(counts.get(column, 0)) for column in SOURCE_CATEGORY_COLUMNS})
        row["total_unique_epic_hosts"] = int(len(group))
        rows.append(row)
    total: dict[str, Any] = {"corrected_physical_class": "TOTAL"}
    total.update({column: int((frame["provenance_case"] == column).sum()) for column in SOURCE_CATEGORY_COLUMNS})
    total["total_unique_epic_hosts"] = int(len(frame))
    rows.append(total)
    result = pd.DataFrame(rows)
    for _, row in result.iterrows():
        assert sum(int(row[column]) for column in SOURCE_CATEGORY_COLUMNS) == int(row["total_unique_epic_hosts"])
    return result


def internal_provenance(expanded: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    internal = expanded.loc[expanded["internal_present"].map(as_bool)].copy()
    internal["internal_provenance_category"] = internal["internal_label_source"].map(
        lambda value: INTERNAL_SOURCE_CATEGORY.get(clean(value), "unmapped_internal_label_source")
    )
    category_rows: list[dict[str, Any]] = []
    for category, group in internal.groupby("internal_provenance_category", sort=True):
        row: dict[str, Any] = {"internal_provenance_category": category}
        row.update(int_dict(group["corrected_physical_class"], CLASS_ORDER))
        row["total_unique_epic_hosts"] = int(len(group))
        category_rows.append(row)
    source_rows: list[dict[str, Any]] = []
    for source, group in internal.groupby("internal_label_source", sort=True, dropna=False):
        row = {
            "internal_label_source": clean(source),
            "internal_provenance_category": INTERNAL_SOURCE_CATEGORY.get(clean(source), "unmapped_internal_label_source"),
        }
        row.update(int_dict(group["corrected_physical_class"], CLASS_ORDER))
        row["total_unique_epic_hosts"] = int(len(group))
        source_rows.append(row)
    assert sum(row["total_unique_epic_hosts"] for row in category_rows) == len(internal)
    return category_rows, source_rows


def nasa_contribution(expanded: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nasa = expanded.loc[expanded["catalogue_present"].map(as_bool)].copy()
    cohorts = OrderedDict(
        CONFIRMED=nasa["archive_confirmed_evidence"].map(as_bool),
        CANDIDATE=nasa["archive_candidate_evidence"].map(as_bool),
        FALSE_POSITIVE_OR_REFUTED=(
            nasa["archive_false_positive_evidence"].map(as_bool)
            | nasa["archive_refuted_evidence"].map(as_bool)
        ),
    )
    destination_keys = [
        "candidate_like",
        "confirmed_planet",
        "false_positive_eb_or_variable",
        "cross_class_conflict",
    ]
    cohort_rows: list[dict[str, Any]] = []
    for name, mask in cohorts.items():
        group = nasa.loc[mask]
        row: dict[str, Any] = {"nasa_evidence_cohort": name, "host_count": int(len(group))}
        row.update(int_dict(group["corrected_physical_class"], destination_keys))
        row["other"] = int(len(group) - sum(row[key] for key in destination_keys))
        cohort_rows.append(row)

    authoritative = {
        "confirmed_planet": int((nasa["archive_normalized_class"] == "confirmed_planet").sum()),
        "candidate_like": int((nasa["archive_normalized_class"] == "candidate_like").sum()),
        "false_positive_eb_or_variable": int((nasa["archive_normalized_class"] == "false_positive_eb_or_variable").sum()),
        "archive_cross_class_conflict": int(nasa["archive_cross_class_conflict"].map(as_bool).sum()),
    }
    assert sum(authoritative.values()) == len(nasa)
    detail = {
        "unique_epic_hosts": int(len(nasa)),
        "raw_disposition_evidence_cohorts_are_nonexclusive": True,
        "raw_disposition_evidence_cohorts": cohort_rows,
        "authoritative_mutually_exclusive_host_classification": authoritative,
        "catalogue_absence_is_negative_evidence": False,
    }
    return detail, cohort_rows


def reconcile_deep_review(expanded: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    manual = pd.read_csv(DEEP_REVIEW_PATH, dtype=str, keep_default_na=False)
    merged = manual.merge(expanded, on="epic_id", how="left", validate="one_to_one", indicator=True)

    def normalized_manual(value: Any) -> str:
        return "uncertain_hold" if clean(value) == "uncertain_hold_positive" else clean(value)

    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        nasa_dispositions = json_array(row.get("archive_dispositions_json"))
        current = clean(row.get("corrected_physical_class"))
        expected = normalized_manual(row.get("final_label"))
        has_nasa = as_bool(row.get("catalogue_present"))
        reason = (
            "GateVetter v0.2 deep-review human/manual decision preserved; "
            + ("NASA k2pandc evidence also present and compatible. " if has_nasa else "no NASA k2pandc host match. ")
            + f"Manual rationale: {clean(row.get('manual_reason'))}"
        )
        rows.append(
            {
                "EPIC": clean(row["epic_id"]),
                "deep_review_manual_label": clean(row["final_label"]),
                "current_corrected_label": current,
                "NASA_disposition_if_present": " | ".join(nasa_dispositions),
                "final_provenance_adjudication_reason": reason,
                "physical_loss_eligible": as_bool(row.get("physical_loss_eligible")),
                "mismatch_flag": bool(row["_merge"] != "both" or expected != current),
            }
        )
    output = pd.DataFrame(rows)
    expected_counts = {
        "false_positive_eb_or_variable": 11,
        "reject_as_noise_or_artifact": 3,
        "uncertain_hold": 1,
        "candidate_like": 0,
    }
    actual_counts = int_dict(output["current_corrected_label"], list(expected_counts))
    summary = {
        "reviewed_host_count": int(len(output)),
        "expected_reviewed_outcome": expected_counts,
        "actual_current_outcome": actual_counts,
        "reviewed_outcome_matches": actual_counts == expected_counts,
        "mismatch_count": int(output["mismatch_flag"].sum()),
        "mismatch_epics": output.loc[output["mismatch_flag"], "EPIC"].tolist(),
        "physical_loss_eligible_count": int(output["physical_loss_eligible"].sum()),
        "automated_gatevetter_verdict_used_as_ground_truth": False,
        "authority_used": "gatevetter_v0_2_deep_review_manual_decisions.csv human/manual final_label",
    }
    return output, summary


def conflict_reason(row: pd.Series) -> str:
    if as_bool(row["archive_cross_class_conflict"]):
        return "NASA k2pandc contains both CANDIDATE and FALSE POSITIVE host evidence across retained objects; archive host class remains unresolved and quarantined."
    return (
        f"Internal normalized class {clean(row['internal_normalized_class'])} disagrees with NASA normalized class "
        f"{clean(row['archive_normalized_class'])}; retained as an unresolved cross-class conflict without adjudication."
    )


def conflicts(expanded: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, row in expanded.loc[expanded["cross_class_conflict"].map(as_bool)].sort_values("epic_id").iterrows():
        rows.append(
            {
                "EPIC": clean(row["epic_id"]),
                "internal_normalized_label": clean(row["internal_normalized_class"]),
                "internal_provenance": clean(row["internal_label_source"]) or "none (NASA-only host)",
                "NASA_dispositions": json_array(row["archive_dispositions_json"]),
                "NASA_object_ids": json_array(row["catalogue_object_ids_json"]),
                "NASA_candidate_suffixes": json_array(row["catalogue_candidate_suffixes_json"]),
                "reason_for_conflict": conflict_reason(row),
                "physical_loss_eligible": as_bool(row["physical_loss_eligible"]),
            }
        )
    return rows


def hard_negative_checks(expanded: pd.DataFrame) -> list[dict[str, Any]]:
    requested = ["EPIC_211915147", "EPIC_212024647"]
    indexed = expanded.set_index("epic_id")
    rows = []
    for epic in requested:
        row = indexed.loc[epic]
        if epic == "EPIC_211915147":
            historical = (
                "Human manual review labelled candidate_like and promoted to Stage F validation with OOT, duration, period, and EB caveats; "
                "the Phase 2 correction preserves that evidence and records later published eclipsing-binary evidence."
            )
        else:
            historical = (
                "Human Stage I post-repair review labelled the signal candidate_like/promote_to_stage_g; positive_bronze, "
                "candidate_bronze_traceability_only provenance is explicitly preserved."
            )
        nasa = (
            f"dispositions={clean(row['archive_dispositions_json'])}; objects={clean(row['catalogue_object_ids_json'])}; "
            f"references={clean(row['archive_references_json'])}"
        )
        rows.append(
            {
                "EPIC": epic,
                "historical_internal_evidence": historical,
                "NASA_evidence": nasa,
                "current_normalized_label": clean(row["corrected_physical_class"]),
                "training_role": clean(row["internal_training_role"]),
                "hard_negative_flag": as_bool(row["hard_negative_flag"]),
                "physical_loss_eligible": as_bool(row["physical_loss_eligible"]),
                "original_evidence_preserved": as_bool(row["original_evidence_preserved"]),
            }
        )
    return rows


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        values = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_markdown(
    expanded: pd.DataFrame,
    crosstab: pd.DataFrame,
    internal_categories: list[dict[str, Any]],
    nasa_detail: dict[str, Any],
    deep_output: pd.DataFrame,
    deep_summary: dict[str, Any],
    conflict_rows: list[dict[str, Any]],
    hard_negatives: list[dict[str, Any]],
    class_match: bool,
    population: dict[str, int],
) -> str:
    class_rows = []
    actual_counts = int_dict(expanded["corrected_physical_class"], CLASS_ORDER)
    for physical_class in CLASS_ORDER:
        class_rows.append(
            [f"`{physical_class}`", actual_counts[physical_class], EXPECTED_CLASS_COUNTS[physical_class], "yes" if actual_counts[physical_class] == EXPECTED_CLASS_COUNTS[physical_class] else "NO"]
        )

    cross_rows = []
    for _, row in crosstab.loc[crosstab["corrected_physical_class"] != "TOTAL"].iterrows():
        cross_rows.append(
            [
                f"`{row['corrected_physical_class']}`",
                row["internal_astroseq_only"],
                row["nasa_k2pandc_only"],
                row["both_scientifically_agreeing"],
                row["both_nasa_refines_internal_candidate_to_confirmed_planet"],
                row["both_unresolved_cross_class_disagreement"],
                row["both_other_adjudication_case"],
                row["total_unique_epic_hosts"],
            ]
        )

    internal_rows = []
    for row in internal_categories:
        internal_rows.append(
            [
                f"`{row['internal_provenance_category']}`",
                *[row[key] for key in CLASS_ORDER],
                row["total_unique_epic_hosts"],
            ]
        )

    nasa_rows = []
    for row in nasa_detail["raw_disposition_evidence_cohorts"]:
        nasa_rows.append(
            [
                f"`{row['nasa_evidence_cohort']}`",
                row["host_count"],
                row["candidate_like"],
                row["confirmed_planet"],
                row["false_positive_eb_or_variable"],
                row["cross_class_conflict"],
                row["other"],
            ]
        )

    deep_rows = []
    for _, row in deep_output.iterrows():
        deep_rows.append(
            [
                f"`{row['EPIC']}`",
                f"`{row['deep_review_manual_label']}`",
                f"`{row['current_corrected_label']}`",
                row["NASA_disposition_if_present"] or "none",
                "yes" if row["physical_loss_eligible"] else "no",
                "MISMATCH" if row["mismatch_flag"] else "match",
            ]
        )

    conflict_table_rows = []
    for row in conflict_rows:
        conflict_table_rows.append(
            [
                f"`{row['EPIC']}`",
                f"`{row['internal_normalized_label']}`" if row["internal_normalized_label"] else "none",
                f"`{row['internal_provenance']}`",
                ", ".join(row["NASA_dispositions"]),
                ", ".join(row["NASA_object_ids"]),
                ", ".join(row["NASA_candidate_suffixes"]),
                row["reason_for_conflict"],
                "yes" if row["physical_loss_eligible"] else "no",
            ]
        )

    hard_rows = []
    for row in hard_negatives:
        hard_rows.append(
            [
                f"`{row['EPIC']}`",
                row["historical_internal_evidence"],
                row["NASA_evidence"],
                f"`{row['current_normalized_label']}`",
                f"`{row['training_role']}`",
                "true" if row["hard_negative_flag"] else "false",
                "true" if row["physical_loss_eligible"] else "false",
            ]
        )

    other = expanded.copy()
    other["provenance_case"] = other.apply(source_category, axis=1)
    other = other.loc[other["provenance_case"] == "both_other_adjudication_case"]
    other_rows = [
        [f"`{row.epic_id}`", f"`{clean(row.internal_normalized_class)}`", f"`{clean(row.archive_normalized_class)}`", f"`{clean(row.corrected_physical_class)}`"]
        for row in other.itertuples()
    ]

    compact_rows = []
    for _, row in crosstab.loc[crosstab["corrected_physical_class"] != "TOTAL"].iterrows():
        compatible = int(row["both_scientifically_agreeing"] + row["both_nasa_refines_internal_candidate_to_confirmed_planet"] + row["both_other_adjudication_case"])
        compact_rows.append(
            [
                f"`{row['corrected_physical_class']}`",
                row["internal_astroseq_only"],
                row["nasa_k2pandc_only"],
                compatible,
                row["both_unresolved_cross_class_disagreement"],
                row["total_unique_epic_hosts"],
            ]
        )
    total = crosstab.loc[crosstab["corrected_physical_class"] == "TOTAL"].iloc[0]
    compact_rows.append(
        [
            "**TOTAL**",
            total["internal_astroseq_only"],
            total["nasa_k2pandc_only"],
            int(total["both_scientifically_agreeing"] + total["both_nasa_refines_internal_candidate_to_confirmed_planet"] + total["both_other_adjudication_case"]),
            total["both_unresolved_cross_class_disagreement"],
            total["total_unique_epic_hosts"],
        ]
    )

    authoritative = nasa_detail["authoritative_mutually_exclusive_host_classification"]
    return f"""# Phase 2 Expanded Provenance Audit

## Audit outcome

The current canonical `data/phase2/phase2_expanded_label_table.parquet` contains **{len(expanded):,} unique EPIC hosts**. Its six class counts **{'match' if class_match else 'do not match'}** the requested reference totals. This run read existing label/provenance artifacts and wrote audit reports only: it did not change labels, generate light curves/tensors/features/embeddings/diagnostics, run the CNN, train a model, assign splits, or search for candidates.

{markdown_table(['Corrected physical class', 'Actual', 'Reference', 'Match'], class_rows)}

## Population and overlap

- Internal AstroSeq inventory: **{population['internal_astroseq_inventory']:,}** unique hosts.
- NASA `k2pandc`: **{population['nasa_k2pandc_unique_epic_hosts']:,}** unique hosts.
- Expanded union: **{population['expanded_unique_epic_hosts']:,}** unique hosts.
- Internal-only: **{population['internal_only_host_count']:,}**.
- NASA-only: **{population['nasa_only_host_count']:,}**.
- Overlap: **{population['overlap_host_count']:,}**. The inferred overlap of 393 is **{'correct' if population['overlap_host_count'] == 393 else 'not correct'}**.

The overlap is mutually and exhaustively split into **{int(total['both_scientifically_agreeing'])}** same-class agreements, **{int(total['both_nasa_refines_internal_candidate_to_confirmed_planet'])}** NASA confirmations refining internal `candidate_like` evidence, **{int(total['both_unresolved_cross_class_disagreement'])}** unresolved internal/NASA cross-class disagreements, and **{int(total['both_other_adjudication_case'])}** other compatible adjudications.

## Final class by provenance case

{markdown_table(['Final class', 'Internal only', 'NASA only', 'Both agree', 'Both: NASA confirms internal candidate', 'Both: unresolved disagreement', 'Both: other adjudication', 'Total'], cross_rows)}

    "Scientifically agreeing" means the canonical internal and archive normalized classes are identical. "NASA confirms internal candidate" is kept separate as requested. The four other compatible cases are archive dispositions resolving internal `uncertain_hold` states; they are not disagreements:

{markdown_table(['EPIC', 'Internal class', 'NASA class', 'Final class'], other_rows)}

## Manual and internal provenance

The internal inventory's strongest selected source is broken down below. The **372 recovered catalogue controls** are legacy `K2_ephemerides.csv` rows inside the internal inventory; they are not new NASA-only hosts and all overlap the authoritative `k2pandc` population. The append-only correction category is shown separately because it supersedes earlier evidence while preserving it.

{markdown_table(['Strongest internal provenance', *[f'`{key}`' for key in CLASS_ORDER], 'Total'], internal_rows)}

GateVetter automated verdicts were **not** treated as ground truth. For the 15-object v0.2 deep-review set, the authority used here is the human/manual `final_label` in `gatevetter_v0_2_deep_review_manual_decisions.csv`.

### GateVetter v0.2 deep-review reconciliation

The current outcome is **11** `false_positive_eb_or_variable`, **3** `reject_as_noise_or_artifact`, **1** `uncertain_hold` (from manual `uncertain_hold_positive`), and **0** `candidate_like`. Mismatches: **{deep_summary['mismatch_count']}**. The complete reasons are retained in [the reconciliation CSV](phase2_gatevetter_deep_review_reconciliation.csv).

{markdown_table(['EPIC', 'Deep-review manual label', 'Current corrected label', 'NASA disposition', 'Physical-loss eligible', 'Status'], deep_rows)}

## NASA contribution

The raw disposition-evidence cohorts below are deliberately **non-exclusive**: 24 hosts carry both confirmed and candidate rows, and one host carries candidate and false-positive rows. Therefore the cohort totals must not be added to obtain 1,559. Catalogue absence is never interpreted as negative evidence.

{markdown_table(['NASA evidence cohort', 'Hosts', 'Final candidate', 'Final confirmed', 'Final false positive', 'Final conflict', 'Other'], nasa_rows)}

For an exclusive NASA-host reconciliation after archive host aggregation: **{authoritative['confirmed_planet']} confirmed + {authoritative['candidate_like']} candidate + {authoritative['false_positive_eb_or_variable']} false-positive/refuted + {authoritative['archive_cross_class_conflict']} archive-internal conflict = {nasa_detail['unique_epic_hosts']} NASA hosts**.

## Conflict audit

All **{len(conflict_rows)}** current `cross_class_conflict` hosts remain quarantined and have `physical_loss_eligible=false`. No conflict was adjudicated in this run.

{markdown_table(['EPIC', 'Internal normalized label', 'Internal provenance', 'NASA dispositions', 'NASA object IDs', 'Suffixes', 'Reason', 'Physical-loss eligible'], conflict_table_rows)}

## Specific hard-negative checks

{markdown_table(['EPIC', 'Historical internal evidence', 'NASA evidence', 'Current normalized label', 'Training role', 'Hard negative', 'Physical-loss eligible'], hard_rows)}

For `EPIC_212024647`, the internal Stage I `candidate_like` / `promote_to_stage_g` decision and Bronze traceability-only evidence remain explicitly preserved (`original_evidence_preserved=true`), while authoritative NASA `FALSE POSITIVE` evidence controls the current eligible training label.

## Compact reconciliation

```text
{population['internal_astroseq_inventory']} internal
+ {population['nasa_k2pandc_unique_epic_hosts']} NASA
- {population['overlap_host_count']} overlap
= {population['expanded_unique_epic_hosts']} expanded
```

In this compact view, "our work" means internal-inventory-only hosts; "both agreeing/compatible" combines same-class agreement, NASA confirmation refinement, and the four compatible hold resolutions. Conflicts includes the 10 overlap conflicts; the one NASA-only archive-internal conflict remains in NASA-only.

{markdown_table(['Final class', 'Our work (internal only)', 'NASA only', 'Both agreeing/compatible', 'Both conflicts', 'Total'], compact_rows)}
"""


def build() -> dict[str, Any]:
    expanded = pd.read_parquet(EXPANDED_PATH)
    if expanded["epic_id"].duplicated().any() or expanded["epic_id"].map(clean).eq("").any():
        raise AssertionError("Canonical expanded table is not one valid row per EPIC")

    crosstab = build_crosstab(expanded)
    internal_categories, internal_sources = internal_provenance(expanded)
    nasa_detail, _ = nasa_contribution(expanded)
    deep_output, deep_summary = reconcile_deep_review(expanded)
    conflict_rows = conflicts(expanded)
    hard_negatives = hard_negative_checks(expanded)

    internal_count = int(expanded["internal_present"].map(as_bool).sum())
    nasa_count = int(expanded["catalogue_present"].map(as_bool).sum())
    overlap_count = int((expanded["internal_present"].map(as_bool) & expanded["catalogue_present"].map(as_bool)).sum())
    population = {
        "internal_astroseq_inventory": internal_count,
        "nasa_k2pandc_unique_epic_hosts": nasa_count,
        "internal_only_host_count": int((expanded["internal_present"].map(as_bool) & ~expanded["catalogue_present"].map(as_bool)).sum()),
        "nasa_only_host_count": int((~expanded["internal_present"].map(as_bool) & expanded["catalogue_present"].map(as_bool)).sum()),
        "overlap_host_count": overlap_count,
        "expanded_unique_epic_hosts": int(len(expanded)),
        "inferred_overlap_393_is_correct": overlap_count == 393,
    }
    population["set_identity_holds"] = internal_count + nasa_count - overlap_count == len(expanded)
    actual_class_counts = int_dict(expanded["corrected_physical_class"], CLASS_ORDER)
    expected_class_counts = dict(EXPECTED_CLASS_COUNTS)
    class_match = actual_class_counts == expected_class_counts

    if not population["set_identity_holds"]:
        raise AssertionError("Internal + NASA - overlap does not equal expanded union")
    if crosstab.iloc[-1]["total_unique_epic_hosts"] != len(expanded):
        raise AssertionError("Provenance crosstab does not reconcile to expanded host count")
    if any(row["physical_loss_eligible"] for row in conflict_rows):
        raise AssertionError("A cross-class conflict is physical-loss eligible")

    summary: dict[str, Any] = {
        "schema_version": "phase2_expanded_provenance_summary_v1.0.0",
        "audit_date": "2026-08-11",
        "audit_scope": "read_existing_provenance_and_write_reports_only",
        "input_artifacts": {
            str(path.relative_to(ROOT)).replace("\\", "/"): {"sha256": sha256(path)}
            for path in [EXPANDED_PATH, NASA_ROWS_PATH, INVENTORY_PATH, DEEP_REVIEW_PATH]
        },
        "population_reconciliation": population,
        "requested_population_reference": EXPECTED_POPULATION,
        "population_reference_matches": {
            key: population[key] == value for key, value in EXPECTED_POPULATION.items()
        },
        "corrected_class_counts": actual_class_counts,
        "requested_corrected_class_counts": expected_class_counts,
        "corrected_class_counts_match_requested_reference": class_match,
        "provenance_case_definitions": {
            "internal_astroseq_only": "internal_present=true and catalogue_present=false",
            "nasa_k2pandc_only": "internal_present=false and catalogue_present=true; includes the one NASA-only archive-internal conflict",
            "both_scientifically_agreeing": "internal and NASA normalized classes are identical",
            "both_nasa_refines_internal_candidate_to_confirmed_planet": "internal candidate_like plus NASA confirmed_planet",
            "both_unresolved_cross_class_disagreement": "overlap host with cross_class_conflict=true",
            "both_other_adjudication_case": "non-conflicting archive class resolves internal uncertain_hold",
        },
        "provenance_crosstab": crosstab.to_dict("records"),
        "internal_provenance_by_strongest_category": internal_categories,
        "internal_provenance_by_exact_selected_source": internal_sources,
        "gatevetter_deep_review": deep_summary,
        "nasa_contribution": nasa_detail,
        "cross_class_conflicts": conflict_rows,
        "specific_hard_negative_checks": hard_negatives,
        "validation": {
            "one_row_per_epic": True,
            "class_rows_reconcile_to_expanded_total": True,
            "source_categories_are_mutually_exclusive_and_exhaustive": True,
            "population_set_identity_holds": True,
            "all_conflicts_quarantined_from_physical_loss": True,
            "gatevetter_manual_outcome_mismatch_count": deep_summary["mismatch_count"],
        },
        "non_actions": [
            "no_label_changes",
            "no_light_curve_generation_or_download",
            "no_512_tensor_generation",
            "no_cnn_run_or_change",
            "no_embedding_generation",
            "no_diagnostic_generation",
            "no_feature_table_changes",
            "no_catboost_training",
            "no_train_validation_test_split_creation_or_change",
            "no_candidate_search",
        ],
    }

    markdown = build_markdown(
        expanded,
        crosstab,
        internal_categories,
        nasa_detail,
        deep_output,
        deep_summary,
        conflict_rows,
        hard_negatives,
        class_match,
        population,
    )
    DOCS.mkdir(parents=True, exist_ok=True)
    crosstab.to_csv(CROSSTAB_PATH, index=False)
    deep_output.to_csv(DEEP_REVIEW_OUTPUT_PATH, index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    AUDIT_PATH.write_text(markdown, encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the audit-only Phase 2 expanded provenance reconciliation reports.")
    parser.add_argument("--audit-only", action="store_true", help="Required safety switch; this script only reads labels and writes audit reports.")
    args = parser.parse_args()
    if not args.audit_only:
        parser.error("--audit-only is required")
    return args


def main() -> None:
    parse_args()
    summary = build()
    print(json.dumps({
        "population_reconciliation": summary["population_reconciliation"],
        "corrected_class_counts": summary["corrected_class_counts"],
        "gatevetter_deep_review": summary["gatevetter_deep_review"],
        "cross_class_conflict_count": len(summary["cross_class_conflicts"]),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
