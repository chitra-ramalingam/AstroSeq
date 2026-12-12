"""Stage, validate, then publish the audited Phase 2 input-validity repair.

Default mode stages only. --publish verifies the saved stage against current
inputs, backs up every replaced file, publishes, and verifies bytes on disk.
No tensors, weights, labels, period searches, or diagnostics are regenerated.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd

from scripts.audit_phase2_zero_segment_resolution import ROOT, OUT as AUDIT, MODEL, MODEL_HASH, sha, numeric_sha
from src.Classifiers.K2.K2_FrozenCnnAggregation import AGGREGATION_VERSION, validity_from_sources, select_host_segment

RUN = ROOT / "docs/phase2/valid_input_aggregation_v1"
STAGE = RUN / "staged"
BACKUP = RUN / "before"
FULL = ROOT / "data/phase2/phase2_full1798_feature_table.parquet"
CURRENT = ROOT / "docs/phase2/phase2_feature_population_current.json"
EMBCOLS = [f"cnn_embedding_{i:03d}" for i in range(128)]
COHORTS = ("local949", "remaining858")


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def paths(cohort):
    return dict(features=ROOT / f"data/phase2/phase2_{cohort}_feature_table.parquet",
                scores=ROOT / f"data/phase2/phase2_{cohort}_cnn_scores.csv",
                embeddings=ROOT / f"data/phase2/phase2_{cohort}_cnn_embeddings.npz",
                status=ROOT / f"docs/phase2/phase2_{cohort}_generation_status.csv")


def protected_files():
    candidates = [MODEL, ROOT / "src/Classifiers/K2/K2_FrozenCnnPreprocessing.py",
                  ROOT / "splits/infer_c5/X_infer.npy", ROOT / "splits/infer_c5/meta_infer.parquet"]
    candidates += list((ROOT / "data/phase2").glob("phase2_*"))
    candidates += list((ROOT / "docs/phase2").glob("phase2_*"))
    for cohort in COHORTS:
        candidates += list((ROOT / f"data/phase2/{cohort}_tensors").glob("*.npz"))
        candidates += list((ROOT / f"data/phase2/{cohort}_science_checkpoints").rglob("*"))
    candidates += list((ROOT / "data/phase2/catalogues").rglob("*"))
    candidates += list(AUDIT.rglob("*"))
    mutations = {p for c in COHORTS for p in paths(c).values()}
    return sorted({p for p in candidates if p.is_file() and p not in mutations and p != CURRENT and p != FULL})


def tensor_for(epic, status_row, trusted_x, trusted_meta):
    reused = status_row.tensor_status == "reused"
    if reused:
        ids = trusted_meta.index[trusted_meta.star_id.eq(epic)].to_numpy()
        tensor = np.array(trusted_x[ids], dtype=np.float32)
        meta = trusted_meta.loc[ids].reset_index(drop=True).copy()
        source = json.loads(status_row.input_light_curve_path)
        if len(source) == 1:
            meta["input_light_curve_path"] = source[0]
    else:
        with np.load(ROOT / status_row.tensor_path, allow_pickle=False) as b:
            tensor = b["tensor"].copy()
            meta = pd.DataFrame({k: b[k].copy() for k in ("start", "end", "seg_mid_time", "input_light_curve_path")})
    return tensor, meta, reused


def save_staged(destination, obj):
    staged = STAGE / rel(destination)
    staged.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix == ".parquet":
        obj.to_parquet(staged, index=False)
    elif destination.suffix == ".csv":
        obj.to_csv(staged, index=False)
    elif destination.suffix == ".npz":
        np.savez_compressed(staged, **obj)
    else:
        write_json(staged, obj)
    return staged


def validate_cohort(f, c, s, bundle, old_f, old_bundle, affected):
    if not (f.index.is_unique and c.index.is_unique and s.index.is_unique):
        raise AssertionError("duplicate EPIC")
    assert set(f.index) == set(c.index) == set(s.index) == set(bundle["epic_id"].astype(str))
    ids = bundle["epic_id"].astype(str)
    np.testing.assert_allclose(f.loc[ids, EMBCOLS].to_numpy(float), bundle["embedding"], rtol=0, atol=0, equal_nan=True)
    for values in (c.loc[ids, "cnn_probability"].to_numpy(float), s.loc[ids, "cnn_probability"].to_numpy(float)):
        np.testing.assert_allclose(f.loc[ids, "cnn_probability"], values, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(f.loc[ids, "cnn_probability"].to_numpy(np.float32), bundle["cnn_probability"])
    finite = np.isfinite(f.cnn_probability) & np.isfinite(f[EMBCOLS]).all(axis=1)
    assert finite.equals(s.generation_status.eq("completed").rename(finite.name))
    assert f.loc[finite, "cnn_valid_segment_count"].gt(0).all()
    unaffected = [epic for epic in f.index if epic not in affected]
    np.testing.assert_array_equal(f.loc[unaffected, ["cnn_probability", *EMBCOLS]].to_numpy(), old_f.loc[unaffected, ["cnn_probability", *EMBCOLS]].to_numpy())
    untouched = [col for col in old_f if col not in {"cnn_probability", "cnn_embedding_aggregation", "feature_provenance", *EMBCOLS}]
    pd.testing.assert_frame_equal(f[untouched], old_f[untouched], check_exact=True)
    keep = np.array([epic not in affected for epic in ids])
    np.testing.assert_array_equal(bundle["embedding"][keep], old_bundle["embedding"][keep])
    np.testing.assert_array_equal(bundle["cnn_probability"][keep], old_bundle["cnn_probability"][keep])


def stage():
    if (RUN / "publication.json").exists():
        raise RuntimeError("repair already published; use the current manifest")
    RUN.mkdir(parents=True, exist_ok=True)
    assert sha(MODEL) == MODEL_HASH
    baseline = json.loads((AUDIT / "protected_hashes_before.json").read_text(encoding="utf-8"))
    assert all(sha(ROOT / name) == digest for name, digest in baseline.items()), "audit input baseline changed"
    sources_before = {rel(p): sha(p) for c in COHORTS for p in paths(c).values()}
    protected_before = {rel(p): sha(p) for p in protected_files()}
    write_json(RUN / "protected_hashes.json", protected_before)
    expected = pd.read_csv(AUDIT / "all30_affected_host_comparisons.csv").set_index("epic_id")
    expected_masks = pd.read_csv(AUDIT / "segment_validity_proposal.csv")
    expected_excluded = set(zip(expected_masks.loc[expected_masks.proposed_exclude_for_missing_input, "epic_id"],
                                expected_masks.loc[expected_masks.proposed_exclude_for_missing_input, "segment_index"]))
    audit_traces = pd.concat([pd.read_csv(AUDIT / name) for name in ("zero_segment_source_trace.csv", "local949_zero_segment_source_trace.csv")])
    for row in audit_traces.drop_duplicates("input_light_curve_path").itertuples():
        assert sha(Path(row.input_light_curve_path)) == row.source_sha256
    unavailable = pd.read_csv(AUDIT / "nine_host_resolution.csv").set_index("epic_id")
    assert unavailable.final_search_complete.all()
    import tensorflow as tf
    warnings.filterwarnings("ignore", message="The structure of `inputs` doesn't match")
    model = tf.keras.models.load_model(MODEL, compile=False)
    encoder = tf.keras.Model(model.inputs, model.get_layer("global_average_pooling1d_2").output)
    model.trainable = encoder.trainable = False
    tx = np.load(ROOT / "splits/infer_c5/X_infer.npy", mmap_mode="r")
    tm = pd.read_parquet(ROOT / "splits/infer_c5/meta_infer.parquet")
    output_paths, repaired, mask_rows, combined, ledger_rows = [], [], [], [], []
    observed_excluded = set()
    status_drift_count = 0
    now = datetime.now(timezone.utc).isoformat()
    for cohort in COHORTS:
        pth = paths(cohort)
        f = pd.read_parquet(pth["features"]).set_index("epic_id")
        c = pd.read_csv(pth["scores"]).set_index("epic_id")
        s = pd.read_csv(pth["status"]).set_index("epic_id")
        with np.load(pth["embeddings"], allow_pickle=False) as b:
            bundle = {k: b[k].copy() for k in b.files}
        old_f, old_bundle = f.copy(deep=True), {k: v.copy() for k, v in bundle.items()}
        bi = {epic: i for i, epic in enumerate(bundle["epic_id"].astype(str))}
        provenance = bundle["embedding_provenance"].astype(str).tolist()
        status_drift_count += int(((s.cnn_probability-f.cnn_probability).abs() > 1e-6).sum())
        for frame in (f, c, s):
            frame["cnn_aggregation_version"] = AGGREGATION_VERSION
            frame["cnn_valid_segment_count"] = 0
            frame["cnn_excluded_segment_count"] = 0
            frame["cnn_aggregation_provenance"] = ""
            frame["feature_available_for_phase2_v1"] = False
            frame["feature_unavailability_reason"] = ""
        for epic, row in s.iterrows():
            if row.generation_status != "completed":
                assert epic in unavailable.index
                for frame in (f, c, s):
                    frame.at[epic, "feature_unavailability_reason"] = unavailable.loc[epic, "reason"]
                ledger_rows.append(dict(epic_id=epic, feature_available_for_phase2_v1=False,
                    feature_status="feature_unavailable_for_phase2_v1", reason=unavailable.loc[epic, "reason"],
                    aggregation_changed=False, cohort=cohort))
                continue
            tensor, metadata, reused = tensor_for(epic, row, tx, tm)
            valid, prefill = validity_from_sources(tensor, metadata, adapt_short_cadence=not reused)
            excluded = np.flatnonzero(~valid).tolist()
            observed_excluded.update((epic, i) for i in excluded)
            assert valid.any(), f"{epic}: no valid input window remains"
            proof = dict(version=AGGREGATION_VERSION, excluded_segment_indices=excluded,
                         total_segments=len(tensor), valid_segments=int(valid.sum()),
                         mask_basis="zero_window_with_no_finite_standardized_flux_before_fill",
                         preprocessing_unchanged=True, audit="docs/phase2/zero_segment_resolution_v1/AUDIT.md")
            proof_text = json.dumps(proof, sort_keys=True, separators=(",", ":"))
            for frame in (f, c, s):
                frame.at[epic, "cnn_valid_segment_count"] = int(valid.sum())
                frame.at[epic, "cnn_excluded_segment_count"] = len(excluded)
                frame.at[epic, "cnn_aggregation_provenance"] = proof_text
                frame.at[epic, "feature_available_for_phase2_v1"] = True
            f.at[epic, "cnn_embedding_aggregation"] = AGGREGATION_VERSION
            c.at[epic, "cnn_embedding_aggregation"] = AGGREGATION_VERSION
            for i in excluded:
                mask_rows.append(dict(epic_id=epic, segment_index=i, prefill_finite_fraction=float(prefill[i]),
                                      input_light_curve_path=str(metadata.iloc[i].input_light_curve_path),
                                      start=int(metadata.iloc[i].start), end_exclusive=int(metadata.iloc[i].end),
                                      segment_sha256=numeric_sha(tensor[i]), aggregation_version=AGGREGATION_VERSION))
            if epic in expected.index:
                x = tensor[:, :, :1]
                probabilities = np.asarray(model(x, training=False), dtype=np.float32).reshape(-1)
                embeddings = np.asarray(encoder(x, training=False), dtype=np.float32)
                best = select_host_segment(probabilities, embeddings, valid)
                assert best == int(expected.loc[epic, "max_valid_index"])
                assert abs(float(probabilities[best])-float(expected.loc[epic, "max_valid_probability"])) < 2e-6
                assert not np.all(tensor[best, :, 0] == 0)
                old_probability = float(f.at[epic, "cnn_probability"])
                index = bi[epic]
                bundle["embedding"][index] = embeddings[best]
                bundle["cnn_probability"][index] = probabilities[best]
                f.loc[epic, EMBCOLS] = embeddings[best]
                f.at[epic, "cnn_probability"] = float(probabilities[best])
                c.at[epic, "cnn_probability"] = float(probabilities[best])
                for name, value in dict(cnn_best_segment_start=int(metadata.iloc[best].start),
                                        cnn_best_segment_end=int(metadata.iloc[best].end),
                                        cnn_best_segment_mid_time=float(metadata.iloc[best].seg_mid_time)).items():
                    c.at[epic, name] = value
                provenance[index] += f";aggregation={AGGREGATION_VERSION};selected_segment={best}"
                s.at[epic, "embedding_provenance"] = provenance[index]
                feature_provenance = json.loads(f.at[epic, "feature_provenance"])
                feature_provenance.update(embedding_provenance=provenance[index], cnn_aggregation=proof,
                                          cnn_selected_segment=best, cnn_aggregation_updated_at=now)
                f.at[epic, "feature_provenance"] = json.dumps(feature_provenance, sort_keys=True, separators=(",", ":"))
                repaired.append(dict(epic_id=epic, cohort=cohort, previous_probability=old_probability,
                                     cnn_probability=float(probabilities[best]), selected_segment=best,
                                     cnn_embedding_sha256=numeric_sha(embeddings[best]), excluded_count=len(excluded)))
                print(f"reaggregated {epic}: {old_probability:.6f} -> {probabilities[best]:.6f}", flush=True)
            # Reconcile status from authoritative repaired feature values for every host.
            s.at[epic, "cnn_probability"] = f.at[epic, "cnn_probability"]
            ledger_rows.append(dict(epic_id=epic, feature_available_for_phase2_v1=True, feature_status="feature_valid",
                                   reason="", aggregation_changed=epic in expected.index, cohort=cohort))
        bundle["embedding_provenance"] = np.asarray(provenance)
        bundle["aggregation_version"] = np.array(AGGREGATION_VERSION)
        bundle["valid_segment_count"] = f.loc[bundle["epic_id"].astype(str), "cnn_valid_segment_count"].to_numpy(np.int64)
        bundle["excluded_segment_count"] = f.loc[bundle["epic_id"].astype(str), "cnn_excluded_segment_count"].to_numpy(np.int64)
        validate_cohort(f, c, s, bundle, old_f, old_bundle, set(expected.index))
        for key, obj in [("features", f.reset_index()), ("scores", c.reset_index()), ("status", s.reset_index()), ("embeddings", bundle)]:
            staged = save_staged(pth[key], obj)
            output_paths.append(pth[key])
        # Validate serialized data as well as in-memory frames.
        sf = pd.read_parquet(STAGE / rel(pth["features"])).set_index("epic_id")
        sc = pd.read_csv(STAGE / rel(pth["scores"])).set_index("epic_id")
        ss = pd.read_csv(STAGE / rel(pth["status"])).set_index("epic_id")
        with np.load(STAGE / rel(pth["embeddings"])) as b:
            validate_cohort(sf, sc, ss, {k: b[k] for k in b.files}, old_f, old_bundle, set(expected.index))
        combined.append(sf)
    assert observed_excluded == expected_excluded
    assert set(r["epic_id"] for r in repaired) == set(expected.index)
    full = pd.concat(combined, axis=0, sort=False)
    assert full.index.is_unique
    # This pre-existing schema difference is a mask-only alignment, not a new period value.
    full["missing__period_ambiguity_flag"] = full.period_ambiguity_flag.isna()
    eligible_manifest = pd.read_parquet(ROOT / "data/phase2/phase2_feature_generation_manifest.parquet")
    eligible_manifest = eligible_manifest.loc[eligible_manifest.physical_loss_eligible.astype(str).str.lower().isin(["true", "1"])]
    assert set(full.index) == set(eligible_manifest.epic_id)
    physical = eligible_manifest.set_index("epic_id")
    for col in ["canonical_evidence_class", "model_physical_target"]:
        assert full[col].equals(physical.loc[full.index, col])
    available = full.feature_available_for_phase2_v1
    assert set(full.index[~available]) == set(unavailable.index)
    final = full.loc[available].sort_index()
    assert len(final) == len(eligible_manifest)-len(unavailable)
    assert np.isfinite(final[["cnn_probability", *EMBCOLS]].to_numpy(float)).all()
    assert final.cnn_valid_segment_count.gt(0).all()
    assert final.period_search_mode.eq("label_blind_v1").all()
    assert final.cnn_model_sha256.eq(MODEL_HASH).all()
    # Missingness masks must match their actual input field, including legitimate diagnostic NaNs.
    for name in final.columns:
        if name.startswith("missing__") and name[9:] in final:
            assert np.array_equal(final[name].to_numpy(bool), final[name[9:]].isna().to_numpy()), name
    save_staged(FULL, final.reset_index())
    output_paths.append(FULL)
    ledger = eligible_manifest[["epic_id", "canonical_evidence_class", "model_physical_target", "campaigns", "physical_loss_eligible"]].merge(pd.DataFrame(ledger_rows), on="epic_id", validate="one_to_one")
    ledger_path = ROOT / "data/phase2/phase2_v1_feature_availability.csv"
    save_staged(ledger_path, ledger)
    output_paths.append(ledger_path)
    test = subprocess.run([sys.executable, "-m", "unittest", "tests.test_phase2_frozen_cnn_aggregation", "tests.test_phase2_frozen_cnn_preprocessing_parity", "tests.test_label_blind_period_search", "-v"], cwd=ROOT, capture_output=True, text=True)
    (RUN / "verification_tests.txt").write_text(test.stdout+test.stderr, encoding="utf-8")
    if test.returncode:
        raise RuntimeError("required aggregation/preprocessing/leakage tests failed")
    assert all(sha(ROOT / name) == digest for name, digest in protected_before.items())
    assert all(sha(ROOT / name) == digest for name, digest in sources_before.items())
    pd.DataFrame(repaired).to_csv(RUN / "repaired_hosts.csv", index=False)
    pd.DataFrame(mask_rows).to_csv(RUN / "excluded_segments.csv", index=False)
    summary = dict(aggregation_version=AGGREGATION_VERSION, staged_at_utc=now,
        feature_table=rel(FULL), feature_table_sha256=sha(STAGE / rel(FULL)),
        availability_ledger=rel(ledger_path), intended_eligible_hosts=len(full), feature_valid_hosts=len(final),
        feature_unavailable_hosts=len(unavailable), reaggregated_hosts=len(repaired),
        excluded_segments=len(mask_rows), reconciled_stale_status_probabilities=status_drift_count,
        target_counts=final.model_physical_target.value_counts().to_dict(),
        canonical_evidence_counts=final.canonical_evidence_class.value_counts().to_dict(),
        cnn_model_sha256=sha(MODEL), protected_files=len(protected_before),
        tensor_preprocessing_changed=False, cnn_weights_changed=False,
        non_cnn_features_unchanged=True, unaffected_cnn_values_byte_identical=True,
        tests_passed=True, split_assignments_created=False, training_performed=False,
        FULL_PHASE2_FEATURE_POPULATION_VALID="yes", READY_FOR_SPLIT_DESIGN="yes",
        FULL1807_FEATURE_POPULATION_VALID="no", publication_state="verified_on_disk_after_publication",
        historical_audits="Pre-repair audit and generation summaries are retained as historical evidence; this manifest is authoritative for the repaired population.",
        model_input_warning="Feature table includes label/provenance metadata. A leakage-safe model feature allowlist and EPIC/campaign split contract are still required before training.")
    save_staged(CURRENT, summary)
    output_paths.append(CURRENT)
    stage_manifest = dict(input_hashes=sources_before, protected_hashes_path=rel(RUN / "protected_hashes.json"),
                          outputs={rel(p): sha(STAGE / rel(p)) for p in output_paths}, summary=summary)
    write_json(RUN / "stage_manifest.json", stage_manifest)
    print(json.dumps(summary, indent=2), flush=True)


def publish():
    if (RUN / "publication.json").exists():
        raise RuntimeError("already published")
    plan = json.loads((RUN / "stage_manifest.json").read_text(encoding="utf-8"))
    protected = json.loads((ROOT / plan["protected_hashes_path"]).read_text(encoding="utf-8"))
    assert all(sha(ROOT / p) == h for p, h in plan["input_hashes"].items()), "production inputs changed since staging"
    assert all(sha(ROOT / p) == h for p, h in protected.items()), "protected input changed"
    assert all(sha(STAGE / p) == h for p, h in plan["outputs"].items()), "staged output changed"
    order = sorted(plan["outputs"], key=lambda p: (p == rel(CURRENT), p == rel(FULL), p))
    replaced = []
    existed = {}
    for name in order:
        path = ROOT / name
        existed[name] = path.exists()
        if path.exists():
            backup = BACKUP / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists():
                assert sha(backup) == sha(path), "existing backup is from a different state"
            else:
                shutil.copy2(path, backup)
    write_json(RUN / "publication_journal.json", dict(state="publishing", order=order, existed=existed))
    try:
        for name in order:
            path = ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name+".aggregation_v1.tmp")
            shutil.copy2(STAGE / name, temp)
            os.replace(temp, path)
            replaced.append(name)
        assert all(sha(ROOT / p) == h for p, h in plan["outputs"].items())
        assert all(sha(ROOT / p) == h for p, h in protected.items())
    except BaseException:
        for name in reversed(replaced):
            path = ROOT / name
            if existed[name]:
                shutil.copy2(BACKUP / name, path)
            else:
                # Only newly created, explicitly enumerated outputs inside the workspace.
                assert path.resolve().is_relative_to(ROOT.resolve())
                path.unlink()
        write_json(RUN / "publication_journal.json", dict(state="rolled_back", replaced=replaced))
        raise
    result = dict(state="published_and_verified", published_at_utc=datetime.now(timezone.utc).isoformat(),
                  output_hashes=plan["outputs"], protected_files_unchanged=len(protected),
                  backups=rel(BACKUP), summary=plan["summary"])
    write_json(RUN / "publication.json", result)
    write_json(RUN / "publication_journal.json", dict(state="complete"))
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    publish() if args.publish else stage()
