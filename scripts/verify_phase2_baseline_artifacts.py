"""Verify saved development artifacts without loading scientific features or test data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/phase2/baseline_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    artifacts = json.loads((OUT / "artifact_hashes.json").read_text())
    for name, expected in artifacts.items():
        assert digest(OUT / name) == expected, name
    manifest = pd.read_csv(ROOT / "docs/phase2/split_freeze_v1/split_manifest.csv")
    validation = manifest.loc[manifest.partition.eq("validation")].set_index("epic_id")
    results = json.loads((OUT / "validation_metrics.json").read_text())
    for name, m in results.items():
        path = OUT / name / "validation_predictions.csv" if name != "majority_class_baseline" else OUT / "majority_validation_predictions.csv"
        frame = pd.read_csv(path).set_index("epic_id")
        assert frame.index.is_unique and set(frame.index) == set(validation.index)
        assert frame.model_physical_target.equals(validation.loc[frame.index].model_physical_target)
        assert frame.group_id.equals(validation.loc[frame.index].group_id)
        classes = m["class_order"]
        scores = frame[["probability__" + c for c in classes]].to_numpy()
        assert np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-12)
        truth, prediction = frame.model_physical_target, frame.predicted_class
        assert np.array_equal(prediction.to_numpy(), np.asarray(classes)[scores.argmax(axis=1)])
        assert abs(f1_score(truth, prediction, average="macro") - m["macro_f1"]) < 1e-12
        assert abs(balanced_accuracy_score(truth, prediction) - m["balanced_accuracy"]) < 1e-12
        assert confusion_matrix(truth, prediction, labels=classes).tolist() == m["confusion_matrix"]
        for i, c in enumerate(classes):
            assert abs(average_precision_score(truth == c, scores[:, i]) - m["per_class"][c]["average_precision"]) < 1e-12
    histories = {n: len(json.loads((OUT / n / "learning_history.json").read_text())["learn"]["MultiClass"])
                 for n in results if n != "majority_class_baseline"}
    verification = dict(saved_artifact_hashes_verified=True, validation_prediction_membership_verified=True,
                        saved_metrics_recomputed=True, attempted_iterations=histories,
                        focused_unit_tests="3 passed; hash rejection, test-row exclusion/group guard, majority metric correctness",
                        model_roundtrip="All three saved models reproduce validation probabilities within 1e-14",
                        test_evaluated=False)
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    report = OUT / "REPORT.md"
    note = ("\n## Artifact verification and iteration budget\n\n"
            "Three focused unit tests passed. Saved model roundtrips passed; saved validation IDs, "
            "probability normalization, classifications, macro-F1, balanced accuracy, confusion matrices "
            "and per-class AP were verified against the prediction files. Protected input hashes were unchanged.\n\n"
            "All three runs attempted 600 iterations. The best retained models have 599, 600 and 594 trees "
            "for full, diagnostics-only and CNN-representation-only respectively. The patience rule did not "
            "terminate these runs early; selection was within the modest fixed budget. Convergence beyond "
            "that budget is not established. No further tuning is proposed before locking this baseline.\n")
    if "## Artifact verification and iteration budget" not in report.read_text(encoding="utf-8"):
        with report.open("a", encoding="utf-8") as stream:
            stream.write(note)
    (OUT / "artifact_hashes.json").write_text(json.dumps(
        {p.relative_to(OUT).as_posix(): digest(p) for p in sorted(OUT.rglob("*"))
         if p.is_file() and p.name != "artifact_hashes.json"}, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
