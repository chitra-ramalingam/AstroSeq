from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from astropy.io import fits


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PARQUET = ROOT / "data" / "phase2" / "phase2_feature_generation_manifest.parquet"
MANIFEST_PREVIEW = ROOT / "docs" / "phase2" / "phase2_feature_generation_manifest_preview.csv"
REPORT_CSV = ROOT / "docs" / "phase2" / "phase2_k2_light_curve_archive_reconciliation.csv"
CANDIDATES_CSV = ROOT / "docs" / "phase2" / "phase2_k2_light_curve_archive_candidates.csv"
SUMMARY_JSON = ROOT / "docs" / "phase2" / "phase2_k2_light_curve_archive_reconciliation_summary.json"

EPIC_RE = re.compile(r"(?<!\d)(\d{8,10})(?!\d)")
CAMPAIGN_RE = re.compile(r"-c(\d{2})\d?(?:_|-)", re.IGNORECASE)
LIGHT_CURVE_SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz", ".npz")
SKIP_DIR_NAMES = {".git", ".venv", "node_modules", "__pycache__", "$recycle.bin", "system volume information"}
FLUX_COLUMNS = ("FLUX", "PDCSAP_FLUX", "SAP_FLUX", "FCOR", "CORR_FLUX", "RAW_FLUX")


def clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return clean(value).lower() in {"true", "1", "yes"}


def canonical_epic(value: object) -> str:
    match = EPIC_RE.search(clean(value).replace("EPIC_", "").replace("EPIC ", ""))
    return f"EPIC_{match.group(1)}" if match else ""


def parse_json_list(value: object) -> list[str]:
    text = clean(value)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    if not isinstance(parsed, list):
        return [clean(parsed)]
    return [clean(item) for item in parsed if clean(item)]


def json_compact(values: Iterable[object]) -> str:
    return json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))


def normalized_path(path: Path) -> str:
    return path.resolve().as_posix()


def campaign_from_text(value: object) -> str:
    text = clean(value)
    if not text:
        return ""
    try:
        return str(int(float(text)))
    except ValueError:
        match = re.search(r"(?:campaign|c)\s*0*(\d{1,2})", text, re.IGNORECASE)
        return str(int(match.group(1))) if match else ""


def campaign_from_path(path: Path) -> str:
    match = CAMPAIGN_RE.search(path.name)
    if not match:
        match = CAMPAIGN_RE.search(path.parent.name)
    return str(int(match.group(1))) if match else ""


def source_from_path(path: Path) -> str:
    text = normalized_path(path).lower()
    if "/.lightkurve/cache/mastdownload/hlsp/" in text:
        return "lightkurve_mastDownload_HLSP"
    if "/.lightkurve/cache/mastdownload/k2/" in text:
        return "lightkurve_mastDownload_K2"
    if "/k2_cache/mastdownload/hlsp/" in text:
        return "repository_k2_cache_HLSP"
    if "/k2_cache/mastdownload/k2/" in text:
        return "repository_k2_cache_K2"
    if "/lc_cache/" in text:
        return "repository_lc_cache_npz"
    if text.startswith(normalized_path(ROOT).lower() + "/"):
        return "repository_other"
    return "user_profile_other"


def is_reparse_point(path: Path) -> bool:
    try:
        attrs = path.stat(follow_symlinks=False).st_file_attributes
    except (AttributeError, OSError):
        return path.is_symlink()
    return bool(attrs & 0x400)


def candidate_epics(path: Path, target_numbers: set[str]) -> set[str]:
    matches = {match.group(1) for match in EPIC_RE.finditer(str(path))}
    return {f"EPIC_{value}" for value in matches & target_numbers}


def enumerate_candidates(search_roots: Iterable[Path], target_epics: set[str]) -> tuple[dict[str, list[Path]], dict[str, Any]]:
    target_numbers = {value.removeprefix("EPIC_") for value in target_epics}
    found: dict[str, list[Path]] = defaultdict(list)
    scanned_files = 0
    candidate_files = 0
    errors: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    root_counts: dict[str, dict[str, int]] = {}

    for root in search_roots:
        root = root.resolve()
        root_scanned = 0
        root_candidates = 0
        if not root.exists():
            root_counts[normalized_path(root)] = {"files_scanned": 0, "matching_files": 0}
            continue

        def onerror(exc: OSError) -> None:
            errors.append({"root": normalized_path(root), "error": f"{type(exc).__name__}:{exc}"})

        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False, onerror=onerror):
            base = Path(dirpath)
            kept_dirs: list[str] = []
            for dirname in dirnames:
                child = base / dirname
                if dirname.lower() in SKIP_DIR_NAMES or is_reparse_point(child):
                    continue
                kept_dirs.append(dirname)
            dirnames[:] = kept_dirs

            for filename in filenames:
                scanned_files += 1
                root_scanned += 1
                lower = filename.lower()
                if not lower.endswith(LIGHT_CURVE_SUFFIXES):
                    continue
                path = base / filename
                epics = candidate_epics(path, target_numbers)
                if not epics:
                    continue
                key = normalized_path(path).lower()
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                candidate_files += 1
                root_candidates += 1
                for epic in epics:
                    found[epic].append(path)

        root_counts[normalized_path(root)] = {"files_scanned": root_scanned, "matching_files": root_candidates}

    for epic in found:
        found[epic] = sorted(found[epic], key=lambda path: normalized_path(path).lower())
    details = {
        "search_roots": [normalized_path(path) for path in search_roots],
        "files_scanned": scanned_files,
        "matching_files": candidate_files,
        "root_counts": root_counts,
        "scan_errors": errors,
    }
    return found, details


def header_epic_ids(headers: Iterable[Any]) -> set[str]:
    ids: set[str] = set()
    for header in headers:
        for key in ("EPICID", "EPIC_ID", "KEPLERID", "TARGETID", "TARGID", "OBJECT"):
            value = header.get(key)
            epic = canonical_epic(value)
            if epic:
                ids.add(epic)
    return ids


def header_campaigns(headers: Iterable[Any]) -> set[str]:
    campaigns: set[str] = set()
    for header in headers:
        for key in ("CAMPAIGN", "CAMPAIGNID", "CAMPAIGN_ID"):
            campaign = campaign_from_text(header.get(key))
            if campaign:
                campaigns.add(campaign)
    return campaigns


def campaign_validation(actual_campaigns: set[str], expected_campaigns: set[str]) -> tuple[bool, str]:
    known_expected = {value for value in expected_campaigns if value != "-1"}
    if not known_expected:
        return True, "expected_campaign_unspecified"
    if not actual_campaigns:
        return True, "campaign_not_recorded_K2_host_level_reuse_allowed"
    overlap = actual_campaigns & known_expected
    if overlap:
        return True, "campaign_matches_manifest"
    return False, f"campaign_mismatch_expected={sorted(known_expected)}_actual={sorted(actual_campaigns)}"


@dataclass
class CandidateRecord:
    epic: str
    expected_campaign: str
    current_manifest_status: str
    existing_k2_path: str
    file_format: str
    campaign: str
    campaign_validation: str
    mission_validation: str
    identity_validation: str
    structural_validation: str
    finite_cadences: int
    source: str
    usable: bool
    usability_reason: str


def validate_fits_candidate(path: Path, epic: str, expected: set[str], current_status: str) -> CandidateRecord:
    actual_campaigns: set[str] = set()
    finite_count = 0
    mission_validation = "unreadable"
    identity_validation = "unreadable"
    structural_validation = "unreadable"
    reasons: list[str] = []
    try:
        with fits.open(path, memmap=not path.name.lower().endswith(".gz"), mode="readonly") as hdul:
            headers = [hdu.header for hdu in hdul]
            missions = {clean(header.get("MISSION")).upper() for header in headers if clean(header.get("MISSION"))}
            telescopes = {clean(header.get("TELESCOP")).upper() for header in headers if clean(header.get("TELESCOP"))}
            header_ids = header_epic_ids(headers)
            actual_campaigns = header_campaigns(headers)
            if not actual_campaigns:
                from_path = campaign_from_path(path)
                if from_path:
                    actual_campaigns.add(from_path)

            if "K2" in missions:
                mission_ok = True
                mission_validation = "validated_K2_header"
            elif "KEPLER" in telescopes and actual_campaigns and ("k2" in str(path).lower() or "ktwo" in str(path).lower()):
                mission_ok = True
                mission_validation = "validated_Kepler_telescope_K2_product_markers"
            else:
                mission_ok = False
                mission_validation = f"not_validated_mission={sorted(missions)}_telescope={sorted(telescopes)}"

            if header_ids:
                identity_ok = header_ids == {epic} or epic in header_ids
                identity_validation = "validated_EPIC_header" if identity_ok else f"EPIC_header_mismatch={sorted(header_ids)}"
            else:
                identity_ok = epic.removeprefix("EPIC_") in str(path)
                identity_validation = "validated_EPIC_filename_only" if identity_ok else "EPIC_identity_not_validated"

            for hdu in hdul:
                data = getattr(hdu, "data", None)
                names = {str(name).upper(): str(name) for name in (getattr(data, "names", None) or [])}
                if "TIME" not in names:
                    continue
                flux_key = next((names[name] for name in FLUX_COLUMNS if name in names), "")
                if not flux_key:
                    continue
                time = np.asarray(data[names["TIME"]], dtype=float)
                flux = np.asarray(data[flux_key], dtype=float)
                if time.shape != flux.shape:
                    continue
                finite_count = max(finite_count, int((np.isfinite(time) & np.isfinite(flux)).sum()))
            structural_ok = finite_count >= 512
            structural_validation = "validated_time_flux_min_512" if structural_ok else f"insufficient_finite_time_flux={finite_count}"
            campaign_ok, campaign_status = campaign_validation(actual_campaigns, expected)
            usable = mission_ok and identity_ok and structural_ok and campaign_ok
            if not mission_ok:
                reasons.append("mission_not_K2")
            if not identity_ok:
                reasons.append("EPIC_identity_mismatch")
            if not structural_ok:
                reasons.append("insufficient_finite_cadences")
            if not campaign_ok:
                reasons.append("campaign_mismatch")
            if usable:
                reasons.append("validated_existing_K2_light_curve")
    except Exception as exc:
        campaign_status = "not_checked"
        usable = False
        structural_validation = f"read_failure:{type(exc).__name__}:{exc}"
        reasons.append("read_failure")

    return CandidateRecord(
        epic=epic,
        expected_campaign=json_compact(sorted(expected, key=lambda value: int(value) if value.lstrip("-").isdigit() else 999)),
        current_manifest_status=current_status,
        existing_k2_path=normalized_path(path),
        file_format="FITS.GZ" if path.name.lower().endswith(".gz") else "FITS",
        campaign=json_compact(sorted(actual_campaigns, key=lambda value: int(value) if value.lstrip("-").isdigit() else 999)),
        campaign_validation=campaign_status,
        mission_validation=mission_validation,
        identity_validation=identity_validation,
        structural_validation=structural_validation,
        finite_cadences=finite_count,
        source=source_from_path(path),
        usable=usable,
        usability_reason=";".join(reasons),
    )


def scalar_from_npz(bundle: Any, keys: Iterable[str]) -> str:
    for key in keys:
        if key not in bundle.files:
            continue
        value = bundle[key]
        if np.asarray(value).size == 0:
            continue
        return clean(np.asarray(value).reshape(-1)[0])
    return ""


def validate_npz_candidate(path: Path, epic: str, expected: set[str], current_status: str) -> CandidateRecord:
    actual_campaigns: set[str] = set()
    finite_count = 0
    reasons: list[str] = []
    try:
        with np.load(path, allow_pickle=False) as bundle:
            mission = scalar_from_npz(bundle, ("mission", "MISSION"))
            mission_ok = mission.upper() == "K2"
            mission_validation = "validated_K2_npz_metadata" if mission_ok else f"not_validated_mission={mission or 'missing'}"
            stored_epic = canonical_epic(scalar_from_npz(bundle, ("epic_id", "EPIC", "target_id", "targetid")))
            if stored_epic:
                identity_ok = stored_epic == epic
                identity_validation = "validated_EPIC_npz_metadata" if identity_ok else f"EPIC_npz_mismatch={stored_epic}"
            else:
                identity_ok = epic.removeprefix("EPIC_") in path.name
                identity_validation = "validated_EPIC_filename_only" if identity_ok else "EPIC_identity_not_validated"
            campaign = campaign_from_text(scalar_from_npz(bundle, ("campaign", "CAMPAIGN")))
            if campaign:
                actual_campaigns.add(campaign)
            time = np.asarray(bundle["time"], dtype=float) if "time" in bundle.files else np.array([])
            flux = np.asarray(bundle["flux"], dtype=float) if "flux" in bundle.files else np.array([])
            if time.shape == flux.shape:
                finite_count = int((np.isfinite(time) & np.isfinite(flux)).sum())
            empty = bool(np.asarray(bundle["empty"]).reshape(-1)[0]) if "empty" in bundle.files else False
            structural_ok = not empty and finite_count >= 512
            structural_validation = "validated_time_flux_min_512" if structural_ok else f"empty={empty}_finite_time_flux={finite_count}"
            campaign_ok, campaign_status = campaign_validation(actual_campaigns, expected)
            usable = mission_ok and identity_ok and structural_ok and campaign_ok
            if not mission_ok:
                reasons.append("mission_not_K2")
            if not identity_ok:
                reasons.append("EPIC_identity_mismatch")
            if not structural_ok:
                reasons.append("empty_or_insufficient_finite_cadences")
            if not campaign_ok:
                reasons.append("campaign_mismatch")
            if usable:
                reasons.append("validated_existing_K2_light_curve")
    except Exception as exc:
        mission_validation = "unreadable"
        identity_validation = "unreadable"
        structural_validation = f"read_failure:{type(exc).__name__}:{exc}"
        campaign_status = "not_checked"
        usable = False
        reasons.append("read_failure")

    return CandidateRecord(
        epic=epic,
        expected_campaign=json_compact(sorted(expected, key=lambda value: int(value) if value.lstrip("-").isdigit() else 999)),
        current_manifest_status=current_status,
        existing_k2_path=normalized_path(path),
        file_format="NPZ",
        campaign=json_compact(sorted(actual_campaigns, key=lambda value: int(value) if value.lstrip("-").isdigit() else 999)),
        campaign_validation=campaign_status,
        mission_validation=mission_validation,
        identity_validation=identity_validation,
        structural_validation=structural_validation,
        finite_cadences=finite_count,
        source=source_from_path(path),
        usable=usable,
        usability_reason=";".join(reasons),
    )


def validate_candidate(path: Path, epic: str, expected: set[str], current_status: str) -> CandidateRecord:
    if path.name.lower().endswith(".npz"):
        return validate_npz_candidate(path, epic, expected, current_status)
    return validate_fits_candidate(path, epic, expected, current_status)


def build_host_report(targets: pd.DataFrame, candidates: list[CandidateRecord]) -> pd.DataFrame:
    by_epic: dict[str, list[CandidateRecord]] = defaultdict(list)
    for candidate in candidates:
        by_epic[candidate.epic].append(candidate)
    rows: list[dict[str, Any]] = []
    for _, target in targets.sort_values("epic_id").iterrows():
        epic = clean(target["epic_id"])
        records = by_epic.get(epic, [])
        k2_records = [record for record in records if record.mission_validation.startswith("validated_")]
        usable = [record for record in records if record.usable]
        preferred = usable or k2_records
        rows.append(
            {
                "EPIC": epic,
                "expected_campaign": clean(target["campaigns"]),
                "current_manifest_status": clean(target["light_curve_action"]),
                "current_local_light_curve_status": clean(target["local_light_curve_status"]),
                "same_EPIC_candidate_found": bool(records),
                "existing_K2_file_found": bool(k2_records),
                "existing_K2_path": json_compact(record.existing_k2_path for record in preferred),
                "candidate_paths_checked": json_compact(record.existing_k2_path for record in records),
                "file_format": json_compact(sorted({record.file_format for record in records})),
                "campaign": json_compact(sorted({campaign for record in records for campaign in parse_json_list(record.campaign)}, key=lambda value: int(value) if value.lstrip("-").isdigit() else 999)),
                "mission_validation": json_compact(sorted({record.mission_validation for record in records})),
                "usable": bool(usable),
                "candidate_file_count": len(records),
                "usable_file_count": len(usable),
                "usability_reason": "validated_existing_K2_light_curve" if usable else ("no_candidate_file_found" if not records else "candidate_files_failed_validation"),
                "manifest_update_eligible": bool(usable) and clean(target["light_curve_action"]) == "acquire_light_curve",
            }
        )
    return pd.DataFrame(rows)


def apply_manifest_updates(manifest: pd.DataFrame, host_report: pd.DataFrame, candidates: list[CandidateRecord]) -> tuple[pd.DataFrame, list[str]]:
    by_epic: dict[str, list[CandidateRecord]] = defaultdict(list)
    for candidate in candidates:
        if candidate.usable:
            by_epic[candidate.epic].append(candidate)
    update_epics = set(host_report.loc[host_report["manifest_update_eligible"], "EPIC"])
    updated = manifest.copy()
    for epic in sorted(update_epics):
        mask = updated["epic_id"].eq(epic)
        records = sorted(by_epic[epic], key=lambda record: record.existing_k2_path.lower())
        paths = [record.existing_k2_path for record in records]
        sources = sorted({record.source for record in records})
        campaigns = sorted(
            {campaign for record in records for campaign in parse_json_list(record.campaign)},
            key=lambda value: int(value) if value.lstrip("-").isdigit() else 999,
        )
        updated.loc[mask, "local_light_curve_available"] = True
        updated.loc[mask, "local_light_curve_path"] = json_compact(paths)
        updated.loc[mask, "local_light_curve_source"] = "|".join(sources)
        updated.loc[mask, "local_light_curve_campaigns"] = json_compact(campaigns)
        updated.loc[mask, "local_light_curve_status"] = "local_light_curve_immediately_usable"
        updated.loc[mask, "local_light_curve_status_reason"] = "reconciled_existing_archive_validated_K2_light_curve"
        updated.loc[mask, "light_curve_action"] = "reuse_existing"
        updated.loc[mask & ~updated["tensor_512_available"].map(as_bool), "tensor_action"] = "generate"
        updated.loc[mask & ~updated["cnn_probability_available"].map(as_bool), "cnn_probability_action"] = "generate"
        updated.loc[mask & ~updated["embedding_128_available"].map(as_bool), "embedding_action"] = "generate"
        updated.loc[mask, "nominal_diagnostics_action"] = "generate"
        updated.loc[mask & ~updated["period_diagnostics_available"].map(as_bool), "period_diagnostics_action"] = "generate"
        updated.loc[mask, "period_search_action"] = "run_label_blind_period_search"
        updated.loc[mask, "overall_feature_action"] = "generate"
        updated.loc[mask, "blocking_reason"] = "not_blocked"
    return updated, sorted(update_epics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile the 1,872-host manifest against local K2 light-curve archives.")
    parser.add_argument("--apply", action="store_true", help="Apply confirmed acquire_light_curve -> reuse_existing updates to both manifest files.")
    parser.add_argument("--user-root", type=Path, default=Path.home(), help="User profile root to scan recursively.")
    parser.add_argument("--extra-root", type=Path, action="append", default=[], help="Additional storage root to scan; may be repeated.")
    args = parser.parse_args()

    manifest = pd.read_parquet(MANIFEST_PARQUET)
    preview = pd.read_csv(MANIFEST_PREVIEW)
    assert len(manifest) == manifest["epic_id"].nunique() == 1872
    assert list(manifest["epic_id"]) == list(preview["epic_id"])
    blocked = manifest["physical_loss_eligible"].map(as_bool) & ~manifest["local_light_curve_available"].map(as_bool)
    targets = manifest.loc[blocked].copy()
    assert len(targets) == 858, f"Expected 858 blocked eligible hosts, found {len(targets)}"

    roots = [ROOT, args.user_root, *args.extra_root]
    candidates_by_epic, scan_details = enumerate_candidates(roots, set(targets["epic_id"]))
    candidate_records: list[CandidateRecord] = []
    target_index = targets.set_index("epic_id")
    for epic, paths in sorted(candidates_by_epic.items()):
        expected = set(parse_json_list(target_index.loc[epic, "campaigns"]))
        current_status = clean(target_index.loc[epic, "light_curve_action"])
        for path in paths:
            candidate_records.append(validate_candidate(path, epic, expected, current_status))

    host_report = build_host_report(targets, candidate_records)
    candidate_frame = pd.DataFrame([asdict(record) for record in candidate_records])
    if candidate_frame.empty:
        candidate_frame = pd.DataFrame(columns=list(CandidateRecord.__dataclass_fields__))

    updated_manifest, update_epics = apply_manifest_updates(manifest, host_report, candidate_records)
    host_report["manifest_update_applied"] = host_report["EPIC"].isin(update_epics) & bool(args.apply)
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    host_report.to_csv(REPORT_CSV, index=False, lineterminator="\n")
    candidate_frame.to_csv(CANDIDATES_CSV, index=False, lineterminator="\n")

    if args.apply:
        updated_manifest.to_parquet(MANIFEST_PARQUET, index=False)
        updated_manifest.to_csv(MANIFEST_PREVIEW, index=False, lineterminator="\n")

    summary = {
        "schema_version": "phase2_k2_light_curve_archive_reconciliation_v1.0.0",
        "manifest_host_count": int(len(manifest)),
        "eligible_blocked_host_count": int(len(targets)),
        "initial_action_counts": {str(key): int(value) for key, value in targets["light_curve_action"].value_counts().sort_index().items()},
        "hosts_with_any_candidate_file": int(host_report["same_EPIC_candidate_found"].sum()),
        "hosts_with_any_K2_candidate_file": int(host_report["existing_K2_file_found"].sum()),
        "hosts_with_usable_existing_K2_file": int(host_report["usable"].sum()),
        "manifest_rows_updated_to_reuse_existing": len(update_epics) if args.apply else 0,
        "validated_rows_available_for_update": len(update_epics),
        "remaining_acquire_light_curve_rows": int(updated_manifest["light_curve_action"].eq("acquire_light_curve").sum()) if args.apply else int(manifest["light_curve_action"].eq("acquire_light_curve").sum()),
        "candidate_file_count": len(candidate_records),
        "usable_candidate_file_count": int(sum(record.usable for record in candidate_records)),
        "candidate_source_counts": dict(sorted(Counter(record.source for record in candidate_records).items())),
        "usable_source_counts": dict(sorted(Counter(record.source for record in candidate_records if record.usable).items())),
        "scan": scan_details,
        "apply": bool(args.apply),
        "updated_epics": update_epics if args.apply else [],
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"scan", "updated_epics"}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
