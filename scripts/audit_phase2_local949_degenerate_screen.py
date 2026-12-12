"""Read-only consistency check of existing Local949 tensors; infer only five flagged hosts."""
from __future__ import annotations

import json
import warnings
import numpy as np
import pandas as pd

from scripts.audit_phase2_zero_segment_resolution import (
    ROOT, OUT, MODEL, MODEL_HASH, sha, numeric_sha, valid_segments, choose, source_stages, trace_segment,
)


def main():
    import tensorflow as tf
    warnings.filterwarnings("ignore", message="The structure of `inputs` doesn't match")
    assert sha(MODEL) == MODEL_HASH
    s = pd.read_csv(ROOT / "docs/phase2/phase2_local949_generation_status.csv")
    saved_scores = pd.read_csv(ROOT / "data/phase2/phase2_local949_cnn_scores.csv").set_index("epic_id")
    m = pd.read_parquet(ROOT / "splits/infer_c5/meta_infer.parquet")
    x = np.load(ROOT / "splits/infer_c5/X_infer.npy", mmap_mode="r")
    model = tf.keras.models.load_model(MODEL, compile=False)
    encoder = tf.keras.Model(model.inputs, model.get_layer("global_average_pooling1d_2").output)
    with np.load(ROOT / "data/phase2/phase2_local949_cnn_embeddings.npz") as b:
        old = dict(zip(b["epic_id"].astype(str), b["embedding"].copy()))
    inventory, comparisons, segments, trace = [], [], [], []
    for r in s.itertuples():
        reused = r.tensor_status == "reused"
        if reused:
            indices = m.index[m.star_id.eq(r.epic_id)].to_numpy()
            t = np.array(x[indices], dtype=np.float32)
            meta = m.loc[indices].reset_index(drop=True)
            sources = json.loads(r.input_light_curve_path)
            if len(sources) == 1:
                meta["input_light_curve_path"] = sources[0]
        else:
            with np.load(ROOT / r.tensor_path) as b:
                t = b["tensor"].copy()
                meta = pd.DataFrame({k: b[k].copy() for k in ("start", "end", "input_light_curve_path")})
        valid = valid_segments(t)
        inventory.append(dict(epic_id=r.epic_id, tensor_status=r.tensor_status, tensor_path=r.tensor_path,
                              segment_count=len(t), invalid_segments=int((~valid).sum()), all_have_valid=bool(valid.any())))
        if valid.all():
            continue
        p = np.asarray(model(t[:, :, :1], training=False), dtype=np.float32).reshape(-1)
        e = np.asarray(encoder(t[:, :, :1], training=False), dtype=np.float32)
        assert np.isfinite(p).all() and np.isfinite(e).all()
        best, alt = choose(p, np.ones(len(p), bool)), choose(p, valid)
        ranks = np.empty(len(p), int)
        ranks[np.argsort(-p, kind="stable")] = np.arange(1, len(p)+1)
        cache = {}
        for i in range(len(p)):
            row = dict(epic_id=r.epic_id, segment_index=i, rank=int(ranks[i]), start=int(meta.iloc[i].start),
                       end_exclusive=int(meta.iloc[i].end), all_zero=bool(np.all(t[i, :, 0] == 0)),
                       constant=bool(np.ptp(t[i, :, 0]) == 0), finite_fraction=float(np.isfinite(t[i, :, 0]).mean()),
                       audit_valid=bool(valid[i]), cnn_probability=float(p[i]), embedding_sha256=numeric_sha(e[i]),
                       historical_winner=i == best, proposed_valid_winner=i == alt)
            segments.append(row)
            if not valid[i]:
                source = str(meta.iloc[i].input_light_curve_path)
                if source not in cache:
                    cache[source] = source_stages(source, adapt_short_cadence=not reused)
                stages = cache[source]
                start, end = int(meta.iloc[i].start), int(meta.iloc[i].end)
                replay = bool(np.array_equal(stages["standardized"][start:end], t[i, :, 0]))
                assert replay, (r.epic_id, i, "source replay mismatch")
                trace.append({**row, **trace_segment(stages, start, end), "source_replay_exact": replay,
                              "input_light_curve_path": source, "trusted_reused_native_cadence": reused})
        comparisons.append(dict(epic_id=r.epic_id, tensor_status=r.tensor_status, segment_count=len(t),
                                invalid_segments=int((~valid).sum()), winner_invalid=bool(not valid[best]),
                                max_all_index=best, max_all_probability=float(p[best]),
                                max_valid_index=alt, max_valid_rank=int(ranks[alt]) if alt is not None else None,
                                max_valid_probability=float(p[alt]) if alt is not None else None,
                                probability_delta=float(p[alt]-p[best]) if alt is not None else None,
                                max_all_embedding_sha256=numeric_sha(e[best]),
                                max_valid_embedding_sha256=numeric_sha(e[alt]) if alt is not None else None,
                                saved_probability_abs_delta=abs(float(saved_scores.loc[r.epic_id, "cnn_probability"])-float(p[best])),
                                generation_status_probability_abs_delta=abs(float(r.cnn_probability)-float(p[best])),
                                saved_embedding_max_abs_delta=float(np.max(np.abs(old[r.epic_id]-e[best])))))
        print(r.epic_id, "invalid", (~valid).sum(), "winner", best, "alternative", alt, flush=True)
    pd.DataFrame(inventory).to_csv(OUT / "local949_tensor_screen.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "local949_aggregation_comparison.csv", index=False)
    pd.DataFrame(segments).sort_values(["epic_id", "rank"]).to_csv(OUT / "local949_flagged_segment_scores.csv", index=False)
    pd.DataFrame(trace).to_csv(OUT / "local949_zero_segment_source_trace.csv", index=False)
    print(json.dumps(dict(hosts=len(inventory), invalid_segments=sum(r["invalid_segments"] for r in inventory),
                          invalid_winners=sum(r["winner_invalid"] for r in comparisons)), indent=2))


if __name__ == "__main__":
    main()
