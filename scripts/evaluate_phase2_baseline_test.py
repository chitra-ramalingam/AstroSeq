"""Lock baseline v1 before test access, then evaluate the saved model without fitting.

Existing output is never overwritten. --verify-only checks saved predictions/metrics
and protected hashes without performing inference again.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/phase2/baseline_v1"
FREEZE = ROOT / "docs/phase2/split_freeze_v1"
DEFAULT_OUTPUT = ROOT / "experiments/phase2/baseline_v1_final_test"
PREPROCESSING = "numeric float64; infinities to NaN; CatBoost nan_mode Min; no learned preprocessing"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hashes(hashes):
    for name, expected in hashes.items():
        require(sha(ROOT / name) == expected, f"Protected hash mismatch: {name}")


def verify_parameters(actual, recorded):
    """CBM metadata serializes floats to fewer digits; protected model bytes are exact."""
    if isinstance(recorded, dict):
        require(actual.keys() == recorded.keys(), "Model parameter keys mismatch")
        for key in recorded:
            verify_parameters(actual[key], recorded[key])
    elif isinstance(recorded, list):
        require(len(actual) == len(recorded), "Model parameter list mismatch")
        for a, b in zip(actual, recorded):
            verify_parameters(a, b)
    elif isinstance(recorded, float):
        require(np.isclose(actual, recorded, rtol=1e-9, atol=1e-12), "Model numeric parameter mismatch")
    else:
        require(actual == recorded, "Model parameter mismatch")


def validate_predictions(frame, rows, classes):
    require(not frame.epic_id.duplicated().any(), "Duplicate prediction hosts")
    require(set(frame.epic_id) == set(rows.epic_id), "Prediction coverage mismatch")
    expected = rows.set_index("epic_id").loc[frame.epic_id]
    for field in ("group_id", "model_physical_target"):
        require(np.array_equal(frame[field].to_numpy(), expected[field].to_numpy()), f"Prediction {field} mismatch")
    probabilities = frame[["probability__" + c for c in classes]].to_numpy(dtype=float)
    require(np.isfinite(probabilities).all(), "Nonfinite probability")
    require(((probabilities >= 0) & (probabilities <= 1)).all(), "Out-of-range probability")
    require(np.allclose(probabilities.sum(axis=1), 1, atol=1e-12, rtol=0), "Probability normalization failure")
    require(np.array_equal(frame.predicted_class, np.asarray(classes)[probabilities.argmax(axis=1)]),
            "Prediction/argmax mismatch")
    return probabilities


def calculate_metrics(frame, classes):
    truth, predicted = frame.model_physical_target, frame.predicted_class
    probabilities = frame[["probability__" + c for c in classes]].to_numpy(dtype=float)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0)
    cm = confusion_matrix(truth, predicted, labels=classes)
    return dict(n_hosts=len(frame), class_order=classes, weighting="unweighted",
                macro_f1=float(f1_score(truth, predicted, labels=classes, average="macro", zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
                confusion_matrix=cm.tolist(), confusion_matrix_axes="rows actual; columns predicted",
                per_class={c: dict(precision=float(precision[i]), recall=float(recall[i]),
                                   f1=float(f1[i]), support=int(support[i]),
                                   average_precision=float(average_precision_score(truth == c, probabilities[:, i])))
                           for i, c in enumerate(classes)},
                candidate_like=candidate_statistics(cm))


def candidate_statistics(cm):
    cm = np.asarray(cm)
    actual = int(cm[0].sum())
    selected = int(cm[:, 0].sum())
    recovered, eb, noise = (int(x) for x in cm[:, 0])
    return dict(actual_candidate_hosts=actual, recovered=recovered, recovery=recovered / actual,
                missed_as_eb_variable=int(cm[0, 1]), missed_as_noise=int(cm[0, 2]),
                predicted_candidate_hosts=selected, true_candidates=recovered,
                eb_variable_false_positives=eb, noise_false_positives=noise,
                contamination=(eb + noise) / selected if selected else None,
                precision=recovered / selected if selected else None,
                eb_contamination_fraction=eb / selected if selected else None,
                noise_contamination_fraction=noise / selected if selected else None,
                eb_false_positive_rate=eb / int(cm[1].sum()),
                noise_false_positive_rate=noise / int(cm[2].sum()))


def same_metrics(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            same_metrics(actual[key], value)
    elif isinstance(expected, float):
        require(abs(actual - expected) < 1e-12, "Saved metric inconsistency")
    else:
        require(actual == expected, "Saved metric inconsistency")


def verify_saved(out):
    lock = read(out / "lock_record.json")
    check_hashes(lock["protected_sha256"])
    manifest = pd.read_csv(FREEZE / "split_manifest.csv")
    test = manifest.loc[manifest.partition.eq("test")]
    predictions = pd.read_csv(out / "test_predictions.csv")
    probabilities = validate_predictions(predictions, test, lock["class_order"])
    metrics = calculate_metrics(predictions, lock["class_order"])
    same_metrics(metrics, read(out / "test_metrics.json"))
    # Independent arithmetic from the saved confusion matrix.
    cm = np.asarray(metrics["confusion_matrix"], dtype=float)
    recalls = cm.diagonal() / cm.sum(axis=1)
    precisions = np.divide(cm.diagonal(), cm.sum(axis=0), out=np.zeros(3), where=cm.sum(axis=0) != 0)
    f1 = np.divide(2 * precisions * recalls, precisions + recalls,
                   out=np.zeros(3), where=(precisions + recalls) != 0)
    require(abs(recalls.mean() - metrics["balanced_accuracy"]) < 1e-12, "Confusion/recall inconsistency")
    require(abs(f1.mean() - metrics["macro_f1"]) < 1e-12, "Confusion/F1 inconsistency")
    if (out / "artifact_hashes.json").exists():
        for name, expected in read(out / "artifact_hashes.json").items():
            require(sha(out / name) == expected, f"Output hash mismatch: {name}")
    return dict(prediction_coverage_exact=True, unique_hosts=len(predictions),
                probability_normalization=True,
                maximum_probability_sum_error=float(np.max(abs(probabilities.sum(axis=1) - 1))),
                predictions_equal_fixed_argmax=True, saved_metrics_recomputed=True,
                confusion_matrix_arithmetic_verified=True, protected_artifacts_unchanged=True)


def make_report(out, validation, test):
    lines = ["# AstroSeq Phase 2 baseline v1 — locked final test", "",
             "The saved full_catboost model was locked before test feature access and evaluated as-is: "
             "599 retained trees, 325 features in the saved order, seed 20260908. "
             "Float64 conversion, infinity-to-NaN and CatBoost Min missing-value handling match training. "
             "Class prediction uses the unchanged probability argmax. No fitting, iteration increase, "
             "calibration, threshold tuning, feature selection or partition change occurred.", "",
             "## Validation and test", "", "All metrics are unweighted. AP is one-vs-rest average precision.", "",
             "| Metric | Validation | Test |", "|---|---:|---:|"]
    for key in ("n_hosts", "macro_f1", "balanced_accuracy"):
        lines.append(f"| {key} | {validation[key]:.6f} | {test[key]:.6f} |")
    lines += ["", "| Class | Metric | Validation | Test |", "|---|---|---:|---:|"]
    for c in test["class_order"]:
        for key in ("support", "precision", "recall", "f1", "average_precision"):
            lines.append(f"| {c} | {key} | {validation['per_class'][c][key]:.6f} | {test['per_class'][c][key]:.6f} |")
    lines += ["", "## Confusion matrices", "",
              "Rows are actual; columns are predicted. Explicit order for both axes: " + ", ".join(test["class_order"]) + "."]
    for name, m in (("Validation", validation), ("Test", test)):
        lines += ["", name, "", "```text", *[str(row) for row in m["confusion_matrix"]], "```"]
    lines += ["", "## Candidate-like recovery and contamination", "",
              "Recovery denominator is all actual candidate-like hosts. Contamination denominator is all "
              "predicted candidate-like hosts; the EB/noise false-positive rates instead use each actual negative class.", "",
              "| Quantity | Validation | Test |", "|---|---:|---:|"]
    for key in test["candidate_like"]:
        lines.append(f"| {key} | {validation['candidate_like'][key]:.6f} | {test['candidate_like'][key]:.6f} |")
    cm = test["confusion_matrix"]
    s = test["candidate_like"]
    lines += ["", "## Observed failure modes", "",
              f"Candidate recovery is {s['recovered']}/{s['actual_candidate_hosts']} ({s['recovery']:.2%}). "
              f"The model misses {cm[0][1]} candidates as EB/variable and {cm[0][2]} as noise. "
              f"The {s['predicted_candidate_hosts']} predicted candidates include {cm[1][0]} EB/variable "
              f"and {cm[2][0]} noise hosts, giving {s['contamination']:.2%} contamination.", "",
              f"Noise recall is {test['per_class'][test['class_order'][2]]['recall']:.2%}: "
              f"{cm[2][0]} noise hosts are predicted candidate-like and {cm[2][1]} EB/variable. "
              f"Among EB/variable hosts, {cm[1][0]} are predicted candidate-like and {cm[1][2]} noise. "
              "These are descriptive errors in the frozen curated labels; candidate-like is not a claim of confirmed planetary identity.", "",
              "## Scope and test inspection status", "",
              "All 170 noise/artifact hosts in the full curated population are C5, reused-tensor and "
              "catalogue-absent. Known C5/acquisition/label-origin confounding remains even though those "
              "metadata are excluded from model inputs. Noise results apply to this curated population; "
              "they do not establish campaign-general performance.", "",
              "Identity/contamination adjudication remains unresolved. Frozen connected groups are "
              "precautionary partition units, not confirmed stellar identity claims. Unknown relationships "
              "may remain. The 49 historical encoder-exposure hosts remain restricted to training by the "
              "frozen split. No statistically established superiority or uncertainty claim is made.", "",
              "The test set has now been inspected. These results do not revise baseline v1. Any subsequent "
              "development must use a separate version and acknowledge this test inspection; this set is no "
              "longer an unseen confirmatory holdout for subsequent development. Historical baseline files "
              "retain their pre-test status as provenance; this final-test record supersedes that status.", "",
              "## Reproduction and verification", "",
              "See EVALUATION_COMMAND.md. lock_record.json was written before test feature access; "
              "test_access_record.json records inspection before reading. Saved predictions cover all 363 "
              "test hosts exactly once. Probabilities, metric consistency, and unchanged protected artifacts "
              "were checked. The model and all original experiment artifacts remain unchanged."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.verify_only:
        print(json.dumps(verify_saved(out), indent=2))
        return
    require(not out.exists(), "Output exists; use --verify-only or a distinct reproduction output directory")
    recommendation = read(BASE / "recommended_lock.json")
    protected = dict(recommendation["input_hashes"])
    for name, expected in read(BASE / "artifact_hashes.json").items():
        protected[(BASE / name).relative_to(ROOT).as_posix()] = expected
    protected[(BASE / "artifact_hashes.json").relative_to(ROOT).as_posix()] = sha(BASE / "artifact_hashes.json")
    check_hashes(protected)
    require(recommendation["model"] == "full_catboost" and recommendation["tree_count"] == 599,
            "Unexpected recommended model")
    model_dir = BASE / recommendation["model"]
    for name, field in (("model.cbm", "model_sha256"), ("features.json", "features_sha256"),
                        ("resolved_parameters.json", "resolved_parameters_sha256")):
        require(sha(model_dir / name) == recommendation[field], f"Recommended {name} mismatch")
    config = read(BASE / "configuration.json")
    require(config["preprocessing"] == PREPROCESSING, "Preprocessing mismatch")
    mapping = recommendation["class_mapping"]
    require(mapping == config["class_mapping"] == {
        "candidate_like": 0, "false_positive_eb_or_variable": 1, "reject_as_noise_or_artifact": 2}, "Class mapping mismatch")
    classes = sorted(mapping, key=mapping.get)
    features = read(model_dir / "features.json")
    require(features == read(BASE / "feature_lists.json")["full_catboost"], "Feature order mismatch")
    policy = read(FREEZE / "feature_policy.json")
    require(len(features) == len(set(features)) == 325, "Feature count mismatch")
    require(set(features) <= set(policy["primary_allowlist"] + policy["optional_embedding_allowlist"]), "Forbidden feature")
    require(not set(features).intersection(policy["excluded_table_fields"]), "Excluded feature")
    freeze = read(FREEZE / "freeze.json")
    require(freeze["state"] == "frozen", "Split is not frozen")
    for name in ("split_manifest.csv", "feature_policy.json"):
        require(sha(FREEZE / name) == freeze["artifact_sha256"][name], f"Freeze {name} mismatch")
    model = CatBoostClassifier().load_model(str(model_dir / "model.cbm"))
    require(model.tree_count_ == 599, "Retained tree count mismatch")
    require(model.feature_names_ == features, "Model feature order mismatch")
    require(model.classes_.tolist() == list(range(3)), "Model class order mismatch")
    verify_parameters(model.get_all_params(), read(model_dir / "resolved_parameters.json"))
    require(model.get_all_params()["nan_mode"] == "Min", "Missingness mode mismatch")
    versions = {name: importlib.metadata.version(name) for name in read(BASE / "dependency_versions.json")["packages"]}
    require(versions == read(BASE / "dependency_versions.json")["packages"], "Dependency version drift")
    # This durable lock is written BEFORE loading the test partition or test features.
    out.mkdir(parents=True)
    lock = dict(status="locked_for_final_test", locked_at_utc=datetime.now(timezone.utc).isoformat(),
                authorization="User explicitly authorized locking baseline v1 and final evaluation as-is",
                recommendation=recommendation, feature_order=features, preprocessing=PREPROCESSING,
                class_mapping=mapping, class_order=classes, tree_count=599,
                prediction_rule="argmax in saved class order; no calibration or custom thresholds",
                parameter_metadata_check="Exact non-float comparison; float rtol=1e-9, atol=1e-12 for CBM serialization rounding; model and parameter file SHA256 exact",
                loaded_model_parameters=model.get_all_params(),
                protected_sha256=protected, evaluation_script_sha256=sha(__file__),
                baseline_revision_allowed=False, refit_allowed=False)
    dump(out / "lock_record.json", lock)
    dump(out / "dependency_versions.json", dict(python=sys.version, platform=platform.platform(), packages=versions))
    dump(out / "test_access_record.json", dict(status="test_inspection_started",
         time_utc=datetime.now(timezone.utc).isoformat(), lock_sha256=sha(out / "lock_record.json"),
         future_development="Must be separately versioned and acknowledge that this test set has been inspected"))
    manifest = pd.read_csv(FREEZE / "split_manifest.csv")
    rows = manifest.loc[manifest.partition.eq("test"), ["epic_id", "group_id", "model_physical_target"]].copy()
    require(len(rows) == 363 and rows.epic_id.is_unique, "Test host count mismatch")
    require({c: int(rows.model_physical_target.eq(c).sum()) for c in classes} ==
            {c: freeze["counts"]["test"][c] for c in classes}, "Test supports mismatch")
    require(not set(rows.group_id) & set(manifest.loc[manifest.partition.ne("test"), "group_id"]), "Test group overlap")
    table = ROOT / "data/phase2/phase2_full1798_feature_table.parquet"
    frame = pd.read_parquet(table, columns=["epic_id"] + features,
                            filters=[("epic_id", "in", rows.epic_id.tolist())])
    require(frame.epic_id.is_unique and set(frame.epic_id) == set(rows.epic_id), "Test feature coverage mismatch")
    frame = rows.merge(frame, on="epic_id", validate="one_to_one")
    x = frame[features].astype(float).replace([np.inf, -np.inf], np.nan)
    probabilities = model.predict_proba(x, thread_count=4)
    predictions = rows.copy()
    predictions["predicted_class"] = np.asarray(classes)[probabilities.argmax(axis=1)]
    for i, c in enumerate(classes):
        predictions["probability__" + c] = probabilities[:, i]
    validate_predictions(predictions, rows, classes)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    test = calculate_metrics(predictions, classes)
    dump(out / "test_metrics.json", test)
    val_predictions = pd.read_csv(model_dir / "validation_predictions.csv")
    validate_predictions(val_predictions, manifest.loc[manifest.partition.eq("validation")], classes)
    validation = calculate_metrics(val_predictions, classes)
    original_validation = read(model_dir / "metrics.json")
    same_metrics(validation, {k: original_validation[k] for k in ("macro_f1", "balanced_accuracy", "per_class", "confusion_matrix", "class_order")})
    dump(out / "validation_test_metrics.json", dict(validation=validation, test=test))
    comparison = []
    for scope, metrics in (("overall", ["macro_f1", "balanced_accuracy"]),
                           *[(c, ["support", "precision", "recall", "f1", "average_precision"]) for c in classes]):
        for metric in metrics:
            a, b = (validation, test) if scope == "overall" else (validation["per_class"][scope], test["per_class"][scope])
            comparison.append(dict(scope=scope, metric=metric, validation=a[metric], test=b[metric]))
    pd.DataFrame(comparison).to_csv(out / "validation_test_comparison.csv", index=False)
    make_report(out, validation, test)
    (out / "evaluation_script.py").write_bytes(Path(__file__).read_bytes())
    (out / "EVALUATION_COMMAND.md").write_text(
        "# Evaluation commands\n\nFrom `C:\\Projects\\AstroSeq\\AstroSeq`:\n\n```powershell\n"
        ".\\.venv\\Scripts\\python.exe scripts/evaluate_phase2_baseline_test.py\n```\n\n"
        "Original command creates this record and refuses overwrite. Verify the saved evaluation without inference:\n\n```powershell\n"
        ".\\.venv\\Scripts\\python.exe scripts/evaluate_phase2_baseline_test.py --verify-only\n```\n\n"
        "For an explicitly desired numerical reproduction, use a new output directory:\n\n```powershell\n"
        ".\\.venv\\Scripts\\python.exe scripts/evaluate_phase2_baseline_test.py --output experiments/phase2/baseline_v1_final_test_reproduction\n"
        "```\n\nA reproduction is not a new unseen test. The model remains fixed and no fitting occurs.\n",
        encoding="utf-8")
    verification = verify_saved(out)
    dump(out / "verification.json", verification)
    dump(out / "completion.json", dict(status="final_test_complete_baseline_unchanged",
         completed_at_utc=datetime.now(timezone.utc).isoformat(), test_inspected=True,
         n_test_hosts=363, lock_sha256=sha(out / "lock_record.json"),
         subsequent_development="Separate version required; acknowledge test inspection"))
    dump(out / "artifact_hashes.json", {p.relative_to(out).as_posix(): sha(p)
         for p in sorted(out.rglob("*")) if p.is_file()})
    print(json.dumps(test, indent=2))
    print(f"Final test complete: {out}")


if __name__ == "__main__":
    main()
