"""First Phase 2 experiment: immutable split_freeze_v1, train/validation only.

Run with .venv/Scripts/python.exe scripts/train_phase2_baseline.py.
No feature generation, CNN loading, test prediction, or test metric code exists here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "docs/phase2/split_freeze_v1"
TABLE = "data/phase2/phase2_full1798_feature_table.parquet"
CLASSES = ["candidate_like", "false_positive_eb_or_variable", "reject_as_noise_or_artifact"]
PARAMS = dict(iterations=600, depth=5, learning_rate=0.05, l2_leaf_reg=3.0,
              loss_function="MultiClass", eval_metric="MultiClass:use_weights=false",
              auto_class_weights="Balanced", random_seed=20260908, thread_count=4,
              task_type="CPU", bootstrap_type="Bayesian", bagging_temperature=1.0,
              random_strength=1.0, border_count=128, nan_mode="Min",
              allow_writing_files=False, verbose=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Frozen input hash mismatch: {path}")
    return actual


def feature_sets(policy):
    # Omit the CNN missingness flag consistently; representation means exactly 129 values.
    diagnostics = [x for x in policy["primary_allowlist"]
                   if x not in {"cnn_probability", "missing__cnn_probability"}]
    representation = ["cnn_probability"] + policy["optional_embedding_allowlist"]
    assert len(representation) == 129
    result = {"full_catboost": diagnostics + representation,
              "diagnostics_only_catboost": diagnostics,
              "cnn_representation_only_catboost": representation}
    allowed = set(policy["primary_allowlist"] + policy["optional_embedding_allowlist"])
    for names in result.values():
        assert len(names) == len(set(names)) and set(names) <= allowed
        assert not set(names).intersection(policy["excluded_table_fields"])
    return result


def load_development(manifest, features, table):
    """Filter at the Parquet reader: test feature/target rows never enter development frames."""
    development = {}
    for partition in ("train", "validation"):
        rows = manifest.loc[manifest.partition.eq(partition),
                            ["epic_id", "group_id", "model_physical_target"]].copy()
        frame = pd.read_parquet(table, columns=["epic_id"] + features,
                                filters=[("epic_id", "in", rows.epic_id.tolist())])
        if frame.epic_id.duplicated().any() or set(frame.epic_id) != set(rows.epic_id):
            raise ValueError("Feature rows do not exactly match requested development partition")
        development[partition] = rows.merge(frame, on="epic_id", validate="one_to_one")
    if set(development["train"].group_id) & set(development["validation"].group_id):
        raise ValueError("Training/validation groups overlap")
    return development


def metrics(y, probabilities, classes):
    predicted = np.argmax(probabilities, axis=1)
    precision, recall, f1, supports = precision_recall_fscore_support(
        y, predicted, labels=np.arange(len(classes)), zero_division=0)
    return dict(macro_f1=float(f1_score(y, predicted, average="macro")),
                balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
                class_order=classes, confusion_matrix=confusion_matrix(
                    y, predicted, labels=np.arange(len(classes))).tolist(),
                per_class={c: dict(precision=float(precision[i]), recall=float(recall[i]),
                                   f1=float(f1[i]), support=int(supports[i]),
                                   average_precision=float(average_precision_score(
                                       np.asarray(y) == i, probabilities[:, i])))
                           for i, c in enumerate(classes)})


def save_predictions(path, rows, probabilities, classes):
    out = rows[["epic_id", "group_id", "model_physical_target"]].copy()
    out["predicted_class"] = np.asarray(classes)[probabilities.argmax(axis=1)]
    for i, name in enumerate(classes):
        out["probability__" + name] = probabilities[:, i]
    out.to_csv(path, index=False)


def report(out, results, supports, selected, scalar):
    lines = ["# AstroSeq Phase 2 baseline v1 — validation only", "",
             "Frozen split: split_freeze_v1. All comparisons use the same hosts and assignments.",
             "Test data were not used for fitting, preprocessing, selection, predictions or metrics. "
             "Whole-file hashes necessarily cover the frozen table; feature reads filter to train/validation IDs.", "",
             "## Actual supports", "", "| Class | Train | Validation |", "|---|---:|---:|"]
    for c in CLASSES:
        lines.append(f"| {c} | {supports['train'][c]} | {supports['validation'][c]} |")
    lines += ["", "## Validation comparison", "", "| Model | Macro-F1 | Balanced accuracy | Trees |",
              "|---|---:|---:|---:|"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['macro_f1']:.6f} | {m['balanced_accuracy']:.6f} | {m.get('tree_count', '—')} |")
    for name, m in {**results, "original_scalar_cnn_binary": scalar}.items():
        lines += ["", f"## {name}", "", "| Class | Precision | Recall | F1 | AP (one-vs-rest) | Support |",
                  "|---|---:|---:|---:|---:|---:|"]
        for c, v in m["per_class"].items():
            lines.append(f"| {c} | {v['precision']:.6f} | {v['recall']:.6f} | {v['f1']:.6f} | {v['average_precision']:.6f} | {v['support']} |")
        lines += ["", "Confusion matrix: rows = actual, columns = predicted; class order: "
                  + ", ".join(m["class_order"]) + ".", "", "```text",
                  *[str(row) for row in m["confusion_matrix"]], "```"]
    lines += ["", "## Protocol and interpretation", "",
              "Fixed seed 20260908; CPU, four threads; depth 5, learning rate 0.05, maximum 600 trees, "
              "L2 3, 128 borders, Bayesian bootstrap. Training-derived balanced class weights. "
              "Early stopping patience 75 on unweighted validation multiclass log loss; retain the best iteration. "
              "No hyperparameter sweep, calibration, threshold tuning, scaling or learned imputation. "
              "NaNs use CatBoost Min handling; infinities map to NaN in memory only. "
              "Feature missingness flags follow the frozen allowlist, except the unused CNN probability flag. "
              "All reported metrics are unweighted. Majority baseline chooses the training majority and outputs one-hot scores.", "",
              "CNN-representation-only CatBoost is a newly trained three-class classifier using the frozen "
              "probability and 128 embeddings. It is distinct from the original scalar CNN morphology score. "
              "That original score is evaluated only as candidate-like versus combined negatives with a fixed "
              "0.5 threshold (candidate-like on equality); its values are not asserted to be calibrated Phase 2 probabilities. "
              f"Binary macro-F1={scalar['macro_f1']:.6f}, balanced accuracy={scalar['balanced_accuracy']:.6f}, "
              f"candidate-like ROC-AUC={scalar['candidate_roc_auc']:.6f}.", "",
              "Noise-class results apply to this curated population. All 170 noise/artifact hosts are C5, "
              "reused-tensor and catalogue-absent: known campaign/acquisition/label-origin confounding remains. "
              "Excluding provenance features does not remove confounding in scientific measurements or embeddings. "
              "These results do not establish campaign-general performance. No uncertainty/resampling claim is made; "
              "any future resampling must respect group_id and historical encoder exposure restrictions.", "",
              "## Recommendation to lock before the final test", "",
              f"Lock **{selected}** with the saved feature order, preprocessing, class mapping and "
              f"{results[selected]['tree_count']} retained trees. Selection rule specified before fitting: highest "
              "validation macro-F1, then balanced accuracy, then fewer features. "
              "Use the saved fitted model as-is for a single final test evaluation after locking; do not refit "
              "on validation or tune thresholds against test. This is a validation-selected baseline, not a "
              "statistically established superiority claim. See recommended_lock.json for exact hashes and configuration."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/phase2/baseline_v1")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite experiment: {out}")
    freeze = json.loads((FREEZE / "freeze.json").read_text())
    assert freeze["state"] == "frozen"
    # Verify frozen artifacts and declared inputs, without rerunning scientific audits.
    checked = {}
    for name, expected in freeze["artifact_sha256"].items():
        path = FREEZE / name
        checked[path.relative_to(ROOT).as_posix()] = verify_hash(path, expected)
    for name, expected in freeze["input_sha256"].items():
        checked[name] = verify_hash(ROOT / name, expected)
    checked[(FREEZE / "freeze.json").relative_to(ROOT).as_posix()] = sha(FREEZE / "freeze.json")
    policy = json.loads((FREEZE / "feature_policy.json").read_text())
    sets = feature_sets(policy)
    manifest = pd.read_csv(FREEZE / "split_manifest.csv")
    assert not manifest.epic_id.duplicated().any()
    development = load_development(manifest, sets["full_catboost"], ROOT / TABLE)
    supports = {p: {c: int(d.model_physical_target.eq(c).sum()) for c in CLASSES}
                for p, d in development.items()}
    for p, counts in supports.items():
        assert counts == {c: freeze["counts"][p][c] for c in CLASSES}
    train, val = development["train"], development["validation"]
    mapping = {c: i for i, c in enumerate(CLASSES)}
    y_train = train.model_physical_target.map(mapping).to_numpy(dtype=int)
    y_val = val.model_physical_target.map(mapping).to_numpy(dtype=int)
    out.mkdir(parents=True)
    dump(out / "input_hashes.json", checked)
    dump(out / "dependency_versions.json", dict(python=sys.version, platform=platform.platform(),
         packages={p: importlib.metadata.version(p) for p in ["catboost", "numpy", "pandas", "pyarrow", "scikit-learn"]}))
    dump(out / "configuration.json", dict(parameters=PARAMS, early_stopping_rounds=75,
         use_best_model=True, selection_rule="validation macro-F1, balanced accuracy, fewer features",
         class_mapping=mapping, test_evaluated=False, scalar_threshold=0.5,
         preprocessing="numeric float64; infinities to NaN; CatBoost nan_mode Min; no learned preprocessing",
         omitted_allowlisted_features=["missing__cnn_probability"], supports=supports,
         started_at_utc=datetime.now(timezone.utc).isoformat()))
    dump(out / "feature_lists.json", sets)
    pd.concat([d[["epic_id", "group_id", "model_physical_target"]].assign(partition=p)
               for p, d in development.items()]).to_csv(out / "development_assignments.csv", index=False)
    results = {}
    for name, features in sets.items():
        dest = out / name
        dest.mkdir()
        x_train = train[features].astype(float).replace([np.inf, -np.inf], np.nan)
        x_val = val[features].astype(float).replace([np.inf, -np.inf], np.nan)
        dump(dest / "input_missingness.json", {p: x.isna().sum().astype(int).to_dict()
                                               for p, x in [("train", x_train), ("validation", x_val)]})
        model = CatBoostClassifier(**PARAMS)
        model.fit(x_train, y_train, eval_set=(x_val, y_val), early_stopping_rounds=75, use_best_model=True)
        assert np.array_equal(model.classes_, np.arange(3))
        probabilities = model.predict_proba(x_val)
        model.save_model(str(dest / "model.cbm"))
        loaded = CatBoostClassifier().load_model(str(dest / "model.cbm"))
        np.testing.assert_allclose(loaded.predict_proba(x_val), probabilities, atol=1e-14, rtol=0)
        assert loaded.feature_names_ == features
        m = metrics(y_val, probabilities, CLASSES)
        m.update(tree_count=int(model.tree_count_), best_iteration_zero_based=int(model.best_iteration_),
                 feature_count=len(features), saved_model_prediction_roundtrip=True)
        results[name] = m
        dump(dest / "metrics.json", m)
        dump(dest / "resolved_parameters.json", model.get_all_params())
        dump(dest / "learning_history.json", model.get_evals_result())
        dump(dest / "features.json", features)
        save_predictions(dest / "validation_predictions.csv", val, probabilities, CLASSES)
        print(name, json.dumps(m), flush=True)
    majority = int(np.bincount(y_train).argmax())
    baseline = np.zeros((len(val), 3))
    baseline[:, majority] = 1
    results["majority_class_baseline"] = metrics(y_val, baseline, CLASSES)
    dump(out / "majority_baseline.json", dict(chosen_class=CLASSES[majority], scores="one-hot", metrics=results["majority_class_baseline"]))
    save_predictions(out / "majority_validation_predictions.csv", val, baseline, CLASSES)
    score = val.cnn_probability.to_numpy(dtype=float)
    assert np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()
    binary_classes = ["candidate_like", "combined_negatives"]
    scalar_prob = np.column_stack([score, 1 - score])
    binary_y = np.where(y_val == 0, 0, 1)
    scalar = metrics(binary_y, scalar_prob, binary_classes)
    scalar["candidate_roc_auc"] = float(roc_auc_score(y_val == 0, score))
    scalar["threshold"] = 0.5
    dump(out / "original_scalar_cnn_binary_metrics.json", scalar)
    save_predictions(out / "original_scalar_cnn_validation_predictions.csv", val, scalar_prob, binary_classes)
    dump(out / "validation_metrics.json", results)
    pd.DataFrame([dict(model=n, macro_f1=m["macro_f1"], balanced_accuracy=m["balanced_accuracy"],
                       feature_count=m.get("feature_count", 0), tree_count=m.get("tree_count", 0))
                  for n, m in results.items()]).to_csv(out / "validation_comparison.csv", index=False)
    selected = max(sets, key=lambda n: (results[n]["macro_f1"], results[n]["balanced_accuracy"], -len(sets[n])))
    dump(out / "recommended_lock.json", dict(status="recommended_for_lock_before_test", model=selected,
         model_sha256=sha(out / selected / "model.cbm"), features_sha256=sha(out / selected / "features.json"),
         resolved_parameters_sha256=sha(out / selected / "resolved_parameters.json"),
         tree_count=results[selected]["tree_count"], seed=PARAMS["random_seed"], class_mapping=mapping,
         input_hashes=checked, final_test_protocol="Use this saved model unchanged; no refit, calibration or threshold tuning"))
    report(out, results, supports, selected, scalar)
    # Verify protected bytes again after training; no scientific audit is repeated.
    for name, expected in checked.items():
        verify_hash(ROOT / name, expected)
    dump(out / "completion.json", dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),
         protected_inputs_unchanged=True, test_evaluated=False, recommended_model=selected,
         script_sha256=sha(__file__)))
    (out / "training_script.py").write_bytes(Path(__file__).read_bytes())
    dump(out / "artifact_hashes.json", {p.relative_to(out).as_posix(): sha(p)
         for p in sorted(out.rglob("*")) if p.is_file()})
    print(f"Completed: {out}; recommended: {selected}", flush=True)


if __name__ == "__main__":
    main()
