"""Read-only scientific audit; writes only a separate, versioned audit directory.

Never changes tensors, model, production features, periods, labels or splits.
Run from the repository: .venv/Scripts/python -m scripts.audit_phase2_zero_segment_resolution
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
from astropy.io import fits

from src.Classifiers.K2.K2_FrozenCnnPreprocessing import FrozenK2CNNTensorBuilder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/phase2/zero_segment_resolution_v1"
MODEL = ROOT / "models/k2_nocrop_flux_seed46_split303.best.keras"
MODEL_HASH = "547e278e436d91165ccd4f18cee2562d4a9befbbf8a2de7bb06357cda88b4443"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def numeric_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def stats(values, prefix):
    a = np.asarray(values)
    good = a[np.isfinite(a)].astype(float)
    result = {f"{prefix}_finite_fraction": float(np.isfinite(a).mean()),
              f"{prefix}_zero_fraction": float((a == 0).mean())}
    for name, fun in [("min", np.min), ("max", np.max), ("median", np.median),
                      ("mean", np.mean), ("std", np.std)]:
        result[f"{prefix}_{name}"] = float(fun(good)) if len(good) else None
    return result


def valid_segments(tensor):
    """Audit-only proposal: finite 512-point channel 0 with strictly positive range.

    No tuned threshold, class, score, catalogue, quality bit or campaign input.
    This is a minimal degeneracy test, not a guarantee of general science quality.
    """
    x = np.asarray(tensor)
    if x.ndim != 3 or x.shape[1] != 512 or x.shape[2] < 1:
        raise ValueError("expected (N, 512, C>=1)")
    flux = x[:, :, 0]
    return np.isfinite(flux).all(axis=1) & (np.ptp(flux, axis=1) > 0)


def choose(probabilities, valid):
    p = np.asarray(probabilities)
    indices = np.flatnonzero(np.asarray(valid, dtype=bool) & np.isfinite(p))
    return int(indices[np.argmax(p[indices])]) if len(indices) else None


def source_stages(path, *, adapt_short_cadence=True):
    builder = FrozenK2CNNTensorBuilder()
    with fits.open(path, memmap=False) as hdul:
        data = hdul[1].data
        col = next(c for c in ("FLUX", "PDCSAP_FLUX", "SAP_FLUX") if c in data.names)
        raw_t = np.array(data["TIME"], dtype=np.float64)
        raw_f = np.array(data[col], dtype=np.float32)
        original_rows = np.flatnonzero(np.isfinite(raw_t))
        quality_col = next((c for c in ("QUALITY", "SAP_QUALITY") if c in data.names), None)
        quality = np.array(data[quality_col], dtype=np.int64) if quality_col else None
        cadence = np.array(data["CADENCENO"]) if "CADENCENO" in data.names else None
        header = dict(hdul[0].header)
    t, f = builder.clean_time_cadences(raw_t, raw_f)
    short = adapt_short_cadence and len(t) > 1 and float(np.median(np.diff(np.sort(t)))) < builder.SHORT_CADENCE_THRESHOLD_DAYS
    adapted_t, adapted_f = builder.normalize_short_cadence(t, f) if adapt_short_cadence else (t, f)
    # Keep flatten and relative stages distinct for causal evidence.
    flatten_only = FrozenK2CNNTensorBuilder(replace(builder.config, force_relative_flux=False))
    _, flattened = flatten_only.flatten_and_relative(adapted_t, adapted_f)
    import lightkurve as lk
    _, trend_lc = lk.LightCurve(time=adapted_t, flux=adapted_f).flatten(
        window_length=401, polyorder=2, return_trend=True)
    flatten_trend = np.asarray(trend_lc.flux.value, dtype=np.float64)
    final_t, relative = builder.flatten_and_relative(adapted_t, adapted_f)
    before_fill = FrozenK2CNNTensorBuilder(replace(builder.config, fill_nonfinite_with_zero=False)).standardize_flux(relative.copy())
    standardized = builder.standardize_flux(relative.copy())
    original_bins = output_bins = None
    if short and len(adapted_t) != len(t):
        origin = float(np.min(t[np.isfinite(f)]))
        original_bins = np.floor((t - origin) / builder.LONG_CADENCE_DAYS).astype(np.int64)
        output_bins = np.unique(original_bins[np.isfinite(f)])
        assert len(output_bins) == len(adapted_t)
    return dict(time=final_t, raw=adapted_f, flattened=flattened, flatten_trend=flatten_trend, relative=relative,
                before_fill=before_fill, standardized=standardized, short=short,
                original_rows=original_rows, quality=quality, cadence=cadence,
                original_bins=original_bins, output_bins=output_bins, raw_source_flux=raw_f,
                header=header, flux_column=col, source_sha256=sha(path))


def trace_segment(stages, start, end):
    s = stages
    segment = slice(start, end)
    row = {"start_cadence_index": start, "end_cadence_index_exclusive": end,
           "time_start_bkjd": float(s["time"][start]), "time_end_bkjd_inclusive": float(s["time"][end-1]),
           "short_cadence_adapter_used": s["short"], "source_sha256": s["source_sha256"],
           "flux_column": s["flux_column"], "campaign": s["header"].get("CAMPAIGN"),
           "source_target": s["header"].get("OBJECT"), "source_keplerid": s["header"].get("KEPLERID")}
    for stage in ("raw", "flatten_trend", "flattened", "relative", "before_fill", "standardized"):
        row.update(stats(s[stage][segment], stage))
    if s["original_bins"] is not None:
        chosen_bins = s["output_bins"][segment]
        indices = s["original_rows"][np.isin(s["original_bins"], chosen_bins)]
        row["adapter_bin_start"] = int(chosen_bins[0])
        row["adapter_bin_end_inclusive"] = int(chosen_bins[-1])
    else:
        indices = s["original_rows"][segment]
    row.update(stats(s["raw_source_flux"][indices], "original_source_flux"))
    row["original_missing_nonfinite_fraction"] = 1 - row["original_source_flux_finite_fraction"]
    row["original_source_cadence_count"] = len(indices)
    if len(indices):
        row.update(original_fits_row_start=int(indices[0]), original_fits_row_end_inclusive=int(indices[-1]),
                   original_fits_rows_json=json.dumps(indices.tolist(), separators=(",", ":")))
        if s["cadence"] is not None:
            row.update(source_cadenceno_start=int(s["cadence"][indices[0]]),
                       source_cadenceno_end_inclusive=int(s["cadence"][indices[-1]]))
        if s["quality"] is not None:
            q = s["quality"][indices]
            v, n = np.unique(q, return_counts=True)
            row.update(quality_counts_json=json.dumps(dict(zip(v.astype(str), n.tolist()))),
                       coarse_point_fraction=float(((q & 4) != 0).mean()))
    if row["raw_zero_fraction"] == 1 and row["flattened_finite_fraction"] == 0:
        cause = "raw_zero_flux_flattened_to_nonfinite_then_zero_filled"
    elif row["raw_finite_fraction"] == 0:
        cause = "originally_nonfinite_flux_zero_filled"
    elif row["standardized_std"] == 0 and abs(row["standardized_min"] or 0) == 10 and (row["relative_std"] or 0) > 0:
        cause = "clipping_saturated_constant_with_real_flux_variation"
    elif row["relative_std"] == 0:
        cause = "flat_after_normalization"
    else:
        cause = "other_requires_review"
    row["zero_segment_cause"] = cause
    return row


def main():
    import tensorflow as tf
    import warnings
    warnings.filterwarnings("ignore", message="The structure of `inputs` doesn't match")
    OUT.mkdir(parents=True, exist_ok=True)
    assert sha(MODEL) == MODEL_HASH
    protected = [MODEL, ROOT / "src/Classifiers/K2/K2_FrozenCnnPreprocessing.py"]
    protected += list((ROOT / "data/phase2").glob("phase2_*"))
    protected += list((ROOT / "data/phase2").glob("*tensors/*.npz"))
    protected += list((ROOT / "docs/phase2").glob("phase2_*"))
    before = {str(p.relative_to(ROOT)): sha(p) for p in protected if p.is_file()}
    (OUT / "protected_hashes_before.json").write_text(json.dumps(before, indent=2))
    # Save exact historical sources as evidence, without checking out or editing git.
    for rev, filename in [("a508a1c", "K2_Dataset_builder.py"), ("a508a1c", "K2_trainer.py"),
                          ("45d1281", "K2_InferenceBuilder.py"), ("45d1281", "K2_EnsembleEvaluation.py")]:
        content = subprocess.check_output(["git", "show", f"{rev}:src/Classifiers/K2/{filename}"], cwd=ROOT)
        (OUT / f"historical_{rev}_{filename}.txt").write_bytes(content)
    model = tf.keras.models.load_model(MODEL, compile=False)
    encoder = tf.keras.Model(model.inputs, model.get_layer("global_average_pooling1d_2").output)
    statuses = pd.read_csv(ROOT / "docs/phase2/phase2_remaining858_generation_status.csv").set_index("epic_id")
    with np.load(ROOT / "data/phase2/phase2_remaining858_cnn_embeddings.npz") as b:
        old_embeddings = dict(zip(b["epic_id"].astype(str), b["embedding"].copy()))
    inventory, segments, comparisons, zero_trace = [], [], [], []
    # Screen all stored remaining tensors; infer only hosts containing degeneracy.
    for path in sorted((ROOT / "data/phase2/remaining858_tensors").glob("EPIC_*.npz")):
        with np.load(path) as b:
            tensor = b["tensor"].copy()
            meta = {k: b[k].copy() for k in ("start", "end", "input_light_curve_path")}
        valid = valid_segments(tensor)
        inventory.append(dict(epic_id=path.stem, segments=len(tensor), invalid_segments=int((~valid).sum()),
                              all_zero_segments=int(np.all(tensor == 0, axis=(1, 2)).sum()), tensor_sha256=sha(path)))
        if valid.all():
            continue
        x = tensor[:, :, :1]
        p = np.asarray(model(x, training=False), dtype=np.float32).reshape(-1)
        e = np.asarray(encoder(x, training=False), dtype=np.float32)
        assert np.isfinite(p).all() and e.shape == (len(tensor), 128) and np.isfinite(e).all()
        best = choose(p, np.ones(len(p), bool))
        best_valid = choose(p, valid)
        ranks = np.empty(len(p), dtype=int)
        ranks[np.argsort(-p, kind="stable")] = np.arange(1, len(p)+1)
        cache = {}
        for i in range(len(tensor)):
            source = str(meta["input_light_curve_path"][i])
            if source not in cache:
                cache[source] = source_stages(source)
            s = cache[source]
            start, end = int(meta["start"][i]), int(meta["end"][i])
            expected = s["standardized"][start:end]
            assert np.array_equal(expected, tensor[i, :, 0]), (path.stem, i, "source replay mismatch")
            row = dict(epic_id=path.stem, segment_index=i, rank=int(ranks[i]),
                       input_light_curve_path=source, start=start, end_exclusive=end,
                       all_zero=bool(np.all(tensor[i, :, 0] == 0)),
                       constant=bool(np.ptp(tensor[i, :, 0]) == 0),
                       finite_fraction=float(np.isfinite(tensor[i, :, 0]).mean()),
                       raw_finite_fraction=float(np.isfinite(s["raw"][start:end]).mean()),
                       pre_fill_finite_fraction=float(np.isfinite(s["before_fill"][start:end]).mean()),
                       audit_valid=bool(valid[i]), cnn_probability=float(p[i]),
                       embedding_sha256=numeric_sha(e[i]), segment_sha256=numeric_sha(tensor[i]),
                       historical_winner=i == best, proposed_valid_winner=i == best_valid)
            segments.append(row)
            if not valid[i]:
                zero_trace.append({**row, **trace_segment(s, start, end), "source_replay_exact": True})
        comparisons.append(dict(epic_id=path.stem, segment_count=len(p), invalid_segments=int((~valid).sum()),
                                max_all_index=best, max_all_probability=float(p[best]),
                                max_all_embedding_sha256=numeric_sha(e[best]), winner_invalid=bool(not valid[best]),
                                max_valid_index=best_valid, max_valid_rank=int(ranks[best_valid]) if best_valid is not None else None,
                                max_valid_probability=float(p[best_valid]) if best_valid is not None else None,
                                max_valid_embedding_sha256=numeric_sha(e[best_valid]) if best_valid is not None else None,
                                probability_delta=float(p[best_valid]-p[best]) if best_valid is not None else None,
                                embedding_l2_delta=float(np.linalg.norm(e[best_valid]-e[best])) if best_valid is not None else None,
                                saved_probability_abs_delta=abs(float(statuses.loc[path.stem, "cnn_probability"])-float(p[best])),
                                saved_embedding_max_abs_delta=float(np.max(np.abs(old_embeddings[path.stem]-e[best])))))
        print(f"audited {path.stem}: invalid={(~valid).sum()} all={best} valid={best_valid}", flush=True)
    pd.DataFrame(inventory).to_csv(OUT / "remaining849_tensor_screen.csv", index=False)
    sf = pd.DataFrame(segments).sort_values(["epic_id", "rank"])
    cf = pd.DataFrame(comparisons)
    zf = pd.DataFrame(zero_trace)
    sf.to_csv(OUT / "all_segment_scores_40_hosts.csv", index=False)
    sf.loc[sf["rank"].le(5) & sf["epic_id"].isin(cf.loc[cf["winner_invalid"], "epic_id"])].to_csv(OUT / "top5_segment_scores_28_affected_hosts.csv", index=False)
    cf.to_csv(OUT / "host_aggregation_comparison.csv", index=False)
    zf.to_csv(OUT / "zero_segment_source_trace.csv", index=False)
    after = {name: sha(ROOT / name) for name in before}
    assert before == after, "protected artifacts changed during audit"
    result = dict(audited_at_utc=datetime.now(timezone.utc).isoformat(),
                  scope="audit_only_no_production_mutation", model_sha256=sha(MODEL),
                  tensorflow_version=tf.__version__, numpy_version=np.__version__,
                  screened_hosts=len(inventory), screened_segments=sum(r["segments"] for r in inventory),
                  zero_segments=len(zf), zero_segment_hosts=len(cf), affected_hosts=int(cf["winner_invalid"].sum()),
                  causes=zf["zero_segment_cause"].value_counts().to_dict(),
                  all_have_valid_alternative=bool(cf["max_valid_index"].notna().all()),
                  saved_probability_max_abs_delta=float(cf["saved_probability_abs_delta"].max()),
                  saved_embedding_max_abs_delta=float(cf["saved_embedding_max_abs_delta"].max()),
                  protected_files=len(before), protected_hashes_unchanged=True,
                  proposed_aggregation="max_probability_over_finite_nonconstant_channel0_512_segments; stable first-index tie; no-valid => missing",
                  historical_mask_found=False, production_mask_applied=False)
    (OUT / "zero_segment_audit_summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
