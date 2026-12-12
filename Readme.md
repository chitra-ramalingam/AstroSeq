# AstroSeq: 1D CNN Transit Classifier for TESS / Kepler / K2 / TOI

AstroSeq is an end-to-end pipeline for **exoplanet transit detection** using **1D convolutional neural networks** on real mission data from **TESS**, **Kepler**, **K2**, and **TOIs**.

It:

- Downloads light curves via **Lightkurve** (MAST backend)
- Builds **segment-level labels** from ephemerides (NASA Exoplanet Archive / KOI fields)
- Trains a **1D Inception-ResNet-style CNN** to classify segments as *transit / non-transit*
- Aggregates segment scores to **star-level “transit likelihood” scores** (Starwise 1D CNN)

This repo is for learning, experimentation, and practical exoplanet ML.

---

## Table of Contents

- [How to run it](#how-to-run-it)
- [Data Sources & Time Systems](#data-sources--time-systems)
- [Label Construction (Segment-Level)](#label-construction-segment-level)
- [Model: 1D Inception-ResNet Style CNN](#model-1d-inception-resnet-style-cnn)
- [Training & Metrics](#training--metrics)
- [Starwise 1D CNN: Star-Level Scoring](#starwise-1d-cnn-star-level-scoring)
- [Isolation Forest Attempt](#isolation-forest-attempt)
- [Known Issues / Gotchas](#known-issues--gotchas)
- [Mission-wise classifiers (window=1024, no capping)](#mission-wise-classifiers-window1024-no-capping)
- [Keywords](#keywords-for-discoverability)

---

## How to run it

For the local Phase 2 research-review workflow (existing validation development examples only):

```powershell
.venv\Scripts\python.exe -m streamlit run phase2_review_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`. Search an EPIC, inspect the saved-model prediction and existing evidence, and save a separate reviewer assessment. See [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) for configuration, persistent SQLite history, verification and limitations.

1) Create + activate a virtualenv

-----```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
-------```bash


# How to run it
* Create .venv, activate venv
Run --> python main.py

## Data Sources & Time Systems

## Supported missions / ID types:

Kepler

IDs: KIC (e.g. KIC 7281229)

Time: BKJD = BJD − 2454833

K2 (Kepler extended)

IDs: EPIC (e.g. EPIC 201367065)

Time: BKJD

TESS

IDs: TIC (e.g. TIC 141914082), often referenced via TOI numbers

Time: BTJD = BJD − 2457000

## Ephemeris fields used:

TESS / NEA columns

pl_tranmid (BJD_TDB) – transit midtime

pl_orbper – orbital period (days)

pl_trandurh – transit duration (hours)

Kepler / KOI columns

koi_time0bk (BKJD) – transit midtime

koi_period – orbital period (days)

koi_duration – transit duration (hours)

Time system alignment with Lightkurve:

TESS light curves are BTJD
→ pl_tranmid (BJD) is converted to BTJD via pl_tranmid - 2457000.

Kepler/K2 light curves are BKJD
→ koi_time0bk is already in BKJD, used directly.

## Label Construction (Segment-Level)

For each star:

Fetch & clean light curve

Use Lightkurve to get PDCSAP flux

Apply quality mask, remove NaNs

Optional outlier clipping / flattening

Windowing

Split the flux into overlapping segments:

window length = window

stride ≈ window / 4

For each segment, apply per-segment centering / z-score style normalization

Ephemeris-based labeling

For each segment, check if its time span overlaps a predicted transit window (using midtime, period, duration)

Assign segment label:

1 if overlaps a predicted transit

0 otherwise

Group handling

Maintain a group id per segment (TIC / KIC / EPIC / hostname)

Use grouped train/val/test splits so the same star never appears in multiple splits → prevents leakage

(Earlier versions used per_star_cap to cap segments per star to avoid domination; see mission notes below)

Grouped splits ensure no star-level leakage between train/validation/test.

## Model: 1D Inception-ResNet Style CNN

Core architecture (build_inception_resnet_1d):

Input: shape (window, channels)

channels = number of features per timestep (e.g. 1 = flux, 2 = raw + flattened flux)

Stem:

Conv + BatchNorm with 64 filters, kernel size 7 → captures ingress/bottom/egress-like shapes

MaxPooling1D to downsample time

Inception-ResNet blocks:

Multiple Conv1D branches with different kernel sizes (multi-scale view)

Residual (skip) connections for stable training at depth

Second stack after raising channel depth (e.g. to 96)

Regularization:

SpatialDropout1D to drop entire feature maps and reduce overfitting

Head:

Global Average Pooling over time

Dropout

Dense(1, sigmoid) → segment-level transit probability

Compiled with:

Optimizer: AdamW(lr=1e-3, weight_decay=1e-4)
Loss: binary_crossentropy
Metrics: ROC-AUC (roc_auc), PR-AUC (pr_auc), binary accuracy
NNet Intuition

Channels: per-timestep features (flux variants)

64 filters early: enough to learn diverse transit/noise shapes without exploding size

Kernel size 7: wide enough to see dip shape, not just single spikes

## Training & Metrics

Experiments across different epoch counts (with early stopping):

Epoch 20

PR-AUC

Validation: ~0.635 (vs baseline ~0.493)

Test: ~0.678 (vs baseline ~0.477)

Interpretation: PR-AUC above baseline → ranking is useful

Issue: conservative threshold predicted positive rate ≈ 20% vs true positive ≈ 48%

Segment recall ~0.33 → many positives below chosen threshold

Epoch 40

Overfitting: train loss ↓ while val loss ↑

Val ROC/PR linger around ~0.60 → little generalization gain beyond ~15–20 epochs

TEST ROC-AUC ≈ 0.645, PR-AUC ≈ 0.672 > VAL (~0.604 / 0.612)

Epoch 60

Early stopping kicks in around ~20 epochs

Increasing max epochs further has limited benefit without changing regularization/architecture

AUC Note

AUC is threshold-free and not a probability.
It measures how often true positives score higher than true negatives. Good AUC means the ranking is meaningful, even if the raw scores are not probability-calibrated.

# Starwise 1D CNN: Star-Level Scoring

After training the segment-level CNN, a second stage produces star-level scores:

Astro1DCNN (training stage)

Takes a limited number of positive and negative stars

(Earlier versions) capped segments per star

Trains the segment model efficiently

Starwise1DCnn (inference / survey stage)

Reuses the trained model (e.g. best_ref.keras)

For each star:

Fetch full light curve (possibly multiple sectors/quarters)

Normalize + segment all available data

Predict per-segment probabilities

Aggregate to a single star-level score (e.g. top-k mean, max, etc.)

Outputs:

target_id, mission, num_segments, star_score

Performance & Cost

Starwise can be computationally expensive:

Training sees a small capped subset; Starwise runs across all segments for all stars

Most wall-time is dominated by Lightkurve/MAST I/O, not the CNN

## Caching:

Light curves cached as .npz

Subsequent runs reuse local data

Cache can grow to tens of GB for large surveys

## Isolation Forest Attempt

Earlier attempt used Isolation Forest for anomaly detection:

Precision/recall tradeoffs were poor

Performance hovered around:

Precision/recall ≈ 0.57–0.69

F1 ≈ 0.62

Struggled with:

Highly imbalanced classes

Complex variability patterns

Conclusion: Isolation Forest was not effective here; the 1D CNN approach is more suitable.

Known Issues / Gotchas

Some light curves are empty/too short/fail during download

Recorded and cached as empty to avoid repeated fetch attempts

Download time: fetching thousands of stars is slow → caching is essential

## Calibration:

Segment probabilities are not fully calibrated

Star-level scores are best interpreted as relative ranking, not physical probabilities

Applied the star classifier to all stars

Chose a threshold / top-N to define “positives”

Saved 197 stars to CSV with columns:

star_id, score_raw, p_highclass

This is a model-selected set of strongly transit-like stars, containing a mix of confirmed planets, candidates, and likely false positives

Mission-wise classifiers (window=1024, no capping)

Status: trained mission-specific models for Kepler / K2 / TESS with window length = 1024 and no per-star segment capping.

## TESS runs (sampling experiments)
Run / Sampling setup	Train ROC AUC	Val ROC AUC	Test ROC AUC (segment)	Notes
Base model (tess_window1024.keras, pre-hard-neg)	0.7966	0.5294	0.630538	
Hard-neg only, 1:1 (pos vs hard negatives, balanced)	0.8926	0.4526	0.4789999	
50K cap, 1:1 (balanced, random negs; “Good: 50K cap final”)	—	—	0.6517417	marked good
Epoch 1 snapshot, 1:1 (full ~221k balanced)	0.7198	0.5369	—	marked good
Epoch 1 snapshot, 1:1 (steps 6926)	0.7317	0.4505	—	

## Kepler results log (window=1024)
Run ID	Mission	Window	Stride	Sampling (Neg:Pos)	hard_neg_frac	Stars (train/val/test)	Segs (train/val/test)	Train ROC	Train PR	Val ROC	Val PR	Val Loss	Test ROC	Test PR	Test Loss	Model file	Notes
KEP-BASE-7	kepler	1024	256	7:1	0.00	5933 / 1048 / 1233	378373 / 67031 / 77978	0.7366		0.5117	0.1573	6.5621	0.6393459	0.3117866	0.3392282	kepler_window1024_base.keras	do_hard_neg=False; val_loss high (likely calibration), but PR/ROC signal present

## K2 results
Run	neg_pos_ratio	Val loss	Val ROC AUC	Val PR AUC	Test loss	Test segments (neg/pos)	Test pos frac	Baseline PR (pos frac)	Segment ROC AUC	Segment PR AUC	PR lift vs baseline
A	(unknown)	0.7771	0.3813	0.1234	0.6730	815 / 31	0.03664	0.03664	0.5819	0.05609	1.53×
B	(unknown)	0.8755	0.4492	0.1476	0.6278	815 / 31	0.03664	0.03664	0.5741	0.05824	1.59×
C	(unknown)	0.7608	0.3810	0.1233	0.5187	(not printed)	(not printed)	(not printed)	0.5738	0.05492	—


Above K2 results didnt work had to redo the entire K2 learning
#Reason
Failure: K2 segmentation mismatch

Initially generated K2 segments with (start, end) that did not align with the light curve product used at inference/training time.

Reconstructing windows from metadata produced input tensors with extremely high padding/zeros (often >95%), which made scores collapse and training meaningless.

Root causes:

mixing K2 products/provenances (K2 vs EVEREST/K2SFF/K2SC)

changing cadence indexing via NaN removal / quality masking

assuming start/end were time bounds when they were cadence indices (and vice versa)

Fixes:

added sanity checks: %zeros, mean abs, std, per-window “energy”

filtered junk windows (zero_per_row > 0.5)

enforced consistent EPIC ID normalization (EPIC_... vs digits)

confirmed cache product naming (ktwo<epic>-c##_lc) and provenance

aligned 2-channel input creation with training (raw normalized + flattened channel)

Outcome:

rebuilt K2 dataset + triage after enforcing product/index consistency.

K2 phase fold

Across split seeds (trained per split, same training seed=46)
Split	Val pos frac (baseline PR)	Val PR-AUC	Lift over baseline	Val Top50 precision
101	0.125	0.149	+0.024	0.28
202	0.103	0.176	+0.073	0.40
303	0.125	0.224	+0.099	0.42
## Keywords (for discoverability)

exoplanet, transit, TESS, Kepler, K2, TOI, Lightkurve, MAST, 1D CNN, Inception ResNet, time series, astroinformatics, deep learning, astronomy, exoplanet detection, Python, TensorFlow


