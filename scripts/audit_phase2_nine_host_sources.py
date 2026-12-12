"""Final exact-target MAST/allowed-source audit; no production state changes."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astroquery.mast import Observations
import lightkurve as lk

from scripts.audit_phase2_zero_segment_resolution import ROOT, OUT, sha


def clean(value):
    return "" if np.ma.is_masked(value) or value is None else str(value)


def exact_product(filename, number):
    match = re.search(r"(?:ktwo|lightcurve_|everest_k2_llc_)(\d+)", filename.lower())
    return bool(match and int(match.group(1)) == int(number))


def records(table):
    return [{col: clean(row[col]) for col in table.colnames} for row in table]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Observations.TIMEOUT = 45
    failures = pd.read_csv(ROOT / "docs/phase2/phase2_remaining858_acquisition_status.csv")
    failures = failures.loc[failures.acquisition_status.eq("failed")]
    assert len(failures) == 9
    local = pd.read_csv(ROOT / "docs/phase2/phase2_remaining858_light_curve_provenance.csv")
    summaries, query_log, products_log = [], [], []
    for host in failures.itertuples():
        epic = host.epic_id
        number = epic.removeprefix("EPIC_")
        names = [f"ktwo{number.zfill(9)}", number, number.zfill(9), f"EPIC {number}"]
        started = datetime.now(timezone.utc).isoformat()
        # Search all campaigns, including engineering; no catalogue-period or label restriction.
        criteria = dict(target_name=names, project="K2", provenance_name=["K2", "EVEREST", "K2SFF"])
        query = dict(epic_id=epic, timestamp_utc=started, service="MAST Observations.query_criteria",
                     criteria=criteria, campaign_filter=None, network_error=None)
        candidates = {}
        try:
            obs = Observations.query_criteria(**criteria)
            query["observation_rows"] = records(obs)
            if len(obs):
                table = Observations.get_product_list(obs)
                query["product_rows"] = records(table)
                for row in records(table):
                    filename = row.get("productFilename", "")
                    if filename.lower().endswith(("_llc.fits", "_slc.fits")):
                        candidates[filename] = row
        except Exception as exc:
            query["network_error"] = f"{type(exc).__name__}: {exc}"
        query_log.append(query)
        # Independent Lightkurve supported search; retain even wrong-target resolutions as rejected evidence.
        search = None
        search_error = None
        try:
            search = lk.search_lightcurve(f"EPIC {number}", mission="K2", author=("K2", "EVEREST", "K2SFF"))
            query_log.append(dict(epic_id=epic, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                                  service="lightkurve.search_lightcurve", target=f"EPIC {number}", mission="K2",
                                  author=["K2", "EVEREST", "K2SFF"], campaign_filter=None,
                                  result_rows=records(search.table)))
            for row in records(search.table):
                candidates[row.get("productFilename", "")] = row
        except Exception as exc:
            search_error = f"{type(exc).__name__}: {exc}"
            query_log.append(dict(epic_id=epic, service="lightkurve.search_lightcurve", network_error=search_error))
        host_products = []
        for filename, rec in sorted(candidates.items()):
            row = dict(epic_id=epic, product_filename=filename, data_uri=rec.get("dataURI", ""),
                       source=rec.get("provenance_name", ""), exact_filename_identity=exact_product(filename, number),
                       validation="rejected", reason="product_target_epic_mismatch")
            if row["exact_filename_identity"]:
                matches = local.loc[local.product_filename.eq(filename), "source_path"]
                path = Path(matches.iloc[0]) if len(matches) else None
                if path is None or not path.exists():
                    # A newly discovered product is kept only in this separate audit directory.
                    path = OUT / "alternate_products" / filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        Observations.download_file(row["data_uri"], local_path=str(path), cache=True)
                    except Exception as exc:
                        row["reason"] = f"download_error:{type(exc).__name__}:{exc}"
                if path.exists():
                    row.update(source_path=str(path), source_sha256=sha(path))
                    with fits.open(path, memmap=False) as hdul:
                        headers = [dict(h.header) for h in hdul]
                        identities = [str(h[k]) for h in headers for k in ("KEPLERID", "EPICID", "EPIC") if k in h]
                        row["header_identities_json"] = json.dumps(identities)
                        header_ok = not identities or all(re.sub(r"\D", "", v).lstrip("0") == number.lstrip("0") for v in identities)
                        tables = [h.data for h in hdul if h.data is not None and hasattr(h.data, "names")]
                        row["extension_schema_json"] = json.dumps([dict(rows=len(t), columns=t.names) for t in tables])
                        # K2SFF engineering data has T/FCOR; inspect honestly without changing production loader.
                        possible = []
                        for t in tables:
                            tc = next((c for c in ("TIME", "T") if c in t.names), None)
                            fc = next((c for c in ("FLUX", "PDCSAP_FLUX", "SAP_FLUX", "FCOR") if c in t.names), None)
                            if tc and fc:
                                possible.append((len(t), int(np.isfinite(t[tc]).sum()), tc, fc))
                        row["time_flux_tables_json"] = json.dumps(possible)
                        row["max_finite_time_cadences"] = max((x[1] for x in possible), default=0)
                        if not header_ok:
                            row["reason"] = "fits_header_target_mismatch"
                        elif row["max_finite_time_cadences"] < 512:
                            row["reason"] = "below_512_cadences_without_padding"
                        else:
                            row.update(validation="recoverable_pending_frozen_preprocessing_validation", reason="exact_allowed_product_at_least_512_time_cadences")
            host_products.append(row)
            products_log.append(row)
        recoverable = any(r["validation"].startswith("recoverable") for r in host_products)
        incomplete = bool(query["network_error"] or search_error or any(str(r["reason"]).startswith("download_error") for r in host_products))
        short = any(r["reason"] == "below_512_cadences_without_padding" for r in host_products)
        mismatch = any(r["reason"] == "product_target_epic_mismatch" for r in host_products)
        reason = ("exact_allowed_product_found" if recoverable else "source_check_incomplete" if incomplete else
                  "only_exact_product_below_512_cadences" if short else
                  "no_exact_allowed_product; unrelated_target_resolution_rejected" if mismatch else
                  "no_exact_K2_EVEREST_K2SFF_light_curve_in_all_campaign_search")
        summaries.append(dict(epic_id=epic, checked_at_utc=started,
                              classification="recoverable" if recoverable else "feature_unavailable_for_phase2_v1",
                              final_search_complete=not incomplete, reason=reason,
                              candidate_products=len(host_products), exact_products=sum(r["exact_filename_identity"] for r in host_products),
                              original_label_and_provenance_retained=True, production_modified=False))
        (OUT / "nine_host_search_provenance.json").write_text(json.dumps(query_log, indent=2))
        pd.DataFrame(products_log).to_csv(OUT / "nine_host_product_validation.csv", index=False)
        pd.DataFrame(summaries).to_csv(OUT / "nine_host_resolution.csv", index=False)
        print(epic, reason, flush=True)
    assert all(r["final_search_complete"] for r in summaries), "Network failure is not evidence of catalogue absence"


if __name__ == "__main__":
    main()
