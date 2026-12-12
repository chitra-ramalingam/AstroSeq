# AstroSeq Phase 2 local research review

Implemented 2026-09-22. This checkout has a CLI and Streamlit dependencies, but no pre-existing UI or application inference service; the user confirmed a small local Streamlit entry point. No applicable AGENTS.md was present in the checked repository/ancestor paths, and `.agents` was empty. Existing CLI and scientific workflows were left unchanged.

## Launch

From `C:\Projects\AstroSeq\AstroSeq` in PowerShell:

```powershell
.venv\Scripts\python.exe -m streamlit run phase2_review_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open **http://127.0.0.1:8501** in a browser. Search for `201111557`, choose the host, inspect the prediction and evidence, enter a reviewer identifier and proposed assessment, then click **Save assessment**. Reopen the page or restart with the same database to retrieve the latest assessment and history. All 364 hosts remain available when filters are cleared, including retained predictions.

No configuration is required with this checkout and its existing `.venv`. The default persistent database is `outputs/phase2_review/assessments.sqlite3`, created on launch. To use another local store, set this **before starting Streamlit**, and use the same setting after restarting:

```powershell
$env:ASTROSEQ_REVIEW_DB = 'C:\path\to\review-assessments.sqlite3'
```

The database parent must be writable. The model, frozen feature policy, selective threshold, validation predictions, validation feature rows and existing local light-curve files must remain in their repository locations. Required runtime packages are already installed: Streamlit 1.51.0, CatBoost 1.2.8, pandas, NumPy, pyarrow, Plotly and the existing scientific/evidence dependencies (including astropy, lightkurve, matplotlib and scipy). No new package was installed; pyarrow is now explicitly listed in the project requirements. In a new environment, use those requirements; startup verifies numerical compatibility rather than silently accepting different predictions.

For a fresh checkout, supply the original local runtime inputs at these paths before launching the review app:

- `experiments/phase2/baseline_v1/full_catboost/model.cbm`
- `experiments/phase2/baseline_v1/full_catboost/validation_predictions.csv`
- `data/phase2/phase2_full1798_feature_table.parquet`
- `data/phase2/phase2_feature_generation_manifest.parquet`

Keep the cached FITS files at the checkout-relative locations recorded in the feature-generation manifest to display evidence. To resume an existing review, point `ASTROSEQ_REVIEW_DB` to the assessment database you already use.

## Implementation and supported inputs

- `phase2_review_app.py`: one searchable/filterable host list, one selected-host evidence view and a reviewer form/history. Every page identifies the hosts as **Development examples—previously used in evaluation**. Predicted class, policy outcome and reviewer completion are separate. An unresolved assessment counts as recorded, not as a resolved scientific classification.
- `src/Classifiers/K2/Phase2Review.py`: local inference adapter with pinned SHA-256 identities for the original model, ordered features, original configuration, frozen feature policy, saved validation predictions and selected threshold. Requires 599 trees, 325 distinct ordered features and original classes `[candidate_like, false_positive_eb_or_variable, reject_as_noise_or_artifact]`. Input must be a nonempty numeric/boolean pandas DataFrame in exactly the saved feature order. Missing, duplicate, reordered, extra or nonnumeric columns raise an explicit input error. Permitted NaNs remain; infinities map to NaN in memory, matching v1. No feature fabrication, learned imputation, calibration or fourth model class.
- The app reads only the 364 validation host IDs from their saved prediction artifact and selects their feature rows at the Parquet reader. Startup reproduces the saved scores at absolute tolerance `1e-14`, zero relative tolerance. It preserves all three scores and their argmax; margin below 0.40 produces `uncertain_hold`, otherwise it retains the physical prediction. The threshold is not editable.
- Evidence uses existing manifest paths for the selected allowed host only. It reuses `fits_time_flux`, `normalize_to_long_cadence`, `K2SNR.normalize`, `phase_centered` and `phase_bin_median`. It displays the existing local time-domain flux and folded residuals at saved `p_half`, `p` and `2p` periods and phase centers, gated on `label_blind_v1` provenance. No event/period searches, catalogue-period replacements, downloads or feature-generation calls run. Missing or unreadable evidence has an explicit unavailable message. Saved diagnostic values, missingness flags and the NaN count are visible; they are not presented as causal explanations.
- `src/Classifiers/K2/Phase2ReviewStore.py`: separate SQLite store. Append-only records include EPIC, prediction-run hash, model/policy versions and hashes, proposed assessment, notes, evidence references, reviewer, UTC timestamp and previous assessment ID. A unique submission identifier prevents replayed submissions; transactions check stale previous-assessment references. SQLite triggers reject UPDATE and DELETE. Canonical labels, features and predictions are never written. This is a local provenance log, not an authenticated identity system or tamper-proof audit service.

## Focused verification

`tests/test_phase2_review_app.py`: **7 tests passed**, covering:

1. All 364 validation predictions reproduce saved v1 scores within `1e-14`; exactly **83 needs review / 281 retained**.
2. Equality at margin 0.40 is retained; below-boundary, ties, invalid score vectors and original class order.
3. NaN preservation, v1 infinity handling, and explicit schema/type/order errors.
4. Corrupted model identity fails closed.
5. SQLite reopen, linked revision history, UTC timestamps, idempotent submission, stale-write rejection and append-only triggers.
6. Existing validation light curve and all three saved folds, prohibited non-validation host access, missing evidence, and rejected catalogue-period provenance.
7. Streamlit AppTest search, evidence rendering, save, ordinary rerun without duplicate, reopen with history, append revision, completion/class/policy filters, and access to all 364 hosts after clearing filters.

Run focused verification:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p test_phase2_review_app.py -v
```

All test assessments use temporary databases. The browser smoke check used a separate disposable database under `outputs/phase2_review_ui_test_20260922`, never the default store. Browser verification searched EPIC_201111557, displayed its light curve and saved P/2, P and 2P folds, saved a clearly synthetic unresolved assessment, and retrieved it after browser reload and a Streamlit process restart. Screenshots and test output are under `outputs/phase2_review_verification`.

Before/after checks confirm unchanged SHA-256 hashes for every pinned baseline/policy artifact. The mixed-population feature table, evidence manifest, frozen split and historical label inventory retain identical file size and nanosecond modification time; their whole contents were not read or hashed to avoid accessing test rows. The tests' protected-artifact checks passed. No historical science data write path was added.

## Remaining limitations

Validation has already informed development; these are research examples, not independent evaluation or verified classifications. This app supports the existing validation development population only; it does not acquire new hosts, regenerate features, retrain, deploy, or access test hosts. Evidence availability depends on the existing local FITS files and saved periods. Display-time light-curve normalization is recomputed through existing helpers and is not a new scientific measurement or stored feature. First evidence rendering can take several seconds; subsequent selections are cached for the local process. Artifact changes require a process restart and successful identity checks. Reviewer identifiers are self-reported, and local database backup remains the user's responsibility.

## Review-screen update (2026-09-24)

The open EPIC, physical model prediction, score margin and model review outcome now sit above a wide two-column review area. The existing time-domain plot and a selectable saved P/2, P or 2P fold occupy the larger left column; Plotly's fullscreen control enlarges either plot. The narrower right column contains the three model scores, a separately named human review status, the assessment fields and history. The former empty-history text is **“Not yet reviewed by you.”**

The filtered queue shows completed/total progress and the current position. **Save & next** appends the assessment for the currently open EPIC and advances one host; **Skip for now** advances without writing an assessment. A normal **Save assessment** keeps the host open. Draft values are held in Streamlit session state while switching saved folds. Selecting another host with an unsaved draft prompts the reviewer to keep reviewing or discard the draft before navigation. Changing queue filters leaves the open host and draft in place. Drafts are session-local; closing or reloading the browser can discard them, so the page displays an unsaved-draft warning while one exists.

Focused tests now pass **8/8**, including fold-switch draft retention, navigation warning, skip with no database row, Save & next on the correct EPIC, reopen persistence and ordinary-rerun idempotency. The model adapter, 0.40 policy, scientific measurements and assessment-store schema did not change. A desktop-width screenshot of the updated two-column view is saved at `outputs/phase2_review_verification/layout_20260924.png`.

## Filtered host selector correction (2026-10-07)

The Open host selector now contains only hosts matching the current filters. When a filter change excludes the open host and its form has no unsaved draft, the app opens the first matching host. With an unsaved draft, it keeps that host and draft visible while leaving the filtered selector unselected; choosing another host still requires the existing discard confirmation. This prevents a reviewed host from appearing in the "Not yet reviewed" queue after refresh. The nine focused tests pass, including a fresh-session filter check and draft-preservation check. A read-only check of the live app showed 0 of 358 hosts assessed under "Not yet reviewed" and confirmed that EPIC_201111557 was absent from that selector. No assessment records, scientific data, model inputs, or policy settings were changed.
