"""Versioned Phase 2 host aggregation; frozen tensor preprocessing is unchanged."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.Classifiers.K2.K2_FrozenCnnPreprocessing import FrozenK2CNNTensorBuilder


AGGREGATION_VERSION = "frozen_seed303_max_valid_input_v1"


def input_validity_mask(tensor: np.ndarray, prefill_finite_fraction: np.ndarray) -> np.ndarray:
    """Exclude only zero windows proven entirely non-finite before final filling.

    NaN evidence is permitted for nonzero windows, which need no source replay.
    Zero windows without evidence fail closed. Finite flat and clipped inputs
    retain historical behavior. Neither labels nor CNN scores are inputs.
    """
    x = np.asarray(tensor)
    fractions = np.asarray(prefill_finite_fraction, dtype=float)
    if x.ndim != 3 or x.shape[1:] not in ((512, 1), (512, 2)):
        raise ValueError("CNN aggregation requires (N, 512, 1 or 2) input")
    if fractions.shape != (len(x),):
        raise ValueError("one pre-fill evidence fraction is required per segment")
    if not np.isfinite(x).all():
        raise ValueError("non-finite tensor is an integrity failure")
    zero = np.all(x[:, :, 0] == 0, axis=1)
    evidence = fractions[zero]
    if not np.isfinite(evidence).all() or ((evidence < 0) | (evidence > 1)).any():
        raise ValueError("zero window requires valid pre-fill source evidence")
    return ~(zero & (fractions == 0))


def select_host_segment(probabilities: np.ndarray, embeddings: np.ndarray, valid: np.ndarray) -> int | None:
    """Return one aligned index; deterministic first-index ties; None means missing."""
    p = np.asarray(probabilities)
    e = np.asarray(embeddings)
    mask = np.asarray(valid, dtype=bool)
    if p.ndim != 1 or mask.shape != p.shape or e.shape != (len(p), 128):
        raise ValueError("probability, embedding and validity shapes do not align")
    if not np.isfinite(p).all() or not np.isfinite(e).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("invalid frozen CNN output")
    indices = np.flatnonzero(mask)
    return int(indices[np.argmax(p[indices])]) if len(indices) else None


def validity_from_sources(tensor, metadata, *, adapt_short_cadence=True):
    """Replay only sources containing all-zero windows, using the frozen contract.

    Metadata must identify each zero window's FITS source and processed start/end.
    This function never writes a tensor or changes a raw source.
    """
    from astropy.io import fits

    x = np.asarray(tensor)
    # Validate shape and finite tensors before looking for zero windows.
    if x.ndim != 3 or x.shape[1:] not in ((512, 1), (512, 2)) or len(metadata) != len(x):
        raise ValueError("tensor and source metadata are not aligned")
    fractions = np.full(len(x), np.nan)
    cache = {}
    builder = FrozenK2CNNTensorBuilder()
    before_fill_builder = FrozenK2CNNTensorBuilder(replace(builder.config, fill_nonfinite_with_zero=False))
    for index in np.flatnonzero(np.all(x[:, :, 0] == 0, axis=1)):
        row = metadata.iloc[index]
        source = str(row["input_light_curve_path"])
        if source not in cache:
            with fits.open(source, memmap=False) as hdul:
                data = hdul[1].data
                column = next(c for c in ("FLUX", "PDCSAP_FLUX", "SAP_FLUX") if c in data.names)
                time = np.array(data["TIME"], dtype=np.float64)
                flux = np.array(data[column], dtype=np.float32)
            time, flux = builder.clean_time_cadences(time, flux)
            if adapt_short_cadence:
                time, flux = builder.normalize_short_cadence(time, flux)
            _, relative = builder.flatten_and_relative(time, flux)
            prefill = before_fill_builder.standardize_flux(relative.copy())
            filled = builder.standardize_flux(relative.copy())
            cache[source] = (prefill, filled)
        prefill, filled = cache[source]
        start, end = int(row["start"]), int(row["end"])
        if start < 0 or end-start != 512 or end > len(filled):
            raise ValueError("invalid source cadence bounds")
        if not np.array_equal(filled[start:end], x[index, :, 0]):
            raise ValueError("source replay does not match stored zero window")
        fractions[index] = np.isfinite(prefill[start:end]).mean()
    return input_validity_mask(x, fractions), fractions
