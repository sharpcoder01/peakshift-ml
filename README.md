# PeakShift | Probabilistic bike-share operations

PeakShift helps a bike-share operations planner decide whether to arrange standby coverage for the next hour. Rather than producing a demand point estimate, it estimates **P(300 or more system-wide rentals in the next hour)** and turns that probability into an alert based on the operator's costs.

## Try it

Choose a held-out historical scenario or enter calendar and lagged-demand inputs. Change the cost assumptions and watch the alert threshold and historical strategy costs update. Export a forecast as JSON or the test-set decisions as CSV. No inputs are sent off-device. The hosted release replays historical data; **it is not a live demand feed**.

## Results

Training: 12,591 rows through June 2012. Calibration: 1,488 rows in July–August. Holdout: 2,818 rows in September–December (920 peaks). Lower Brier and log loss are better; higher average precision is better.

| Model | Brier | Log loss | Average precision |
| --- | ---: | ---: | ---: |
| Calibrated gradient-boosted trees | 0.0450 | 0.1491 | 0.9685 |
| Logistic baseline with lag features | 0.0519 | See model card | 0.9739 |
| Hour/weekday-weekend frequency | 0.1405 | See model card | See model card |

Calibration improved log loss over uncalibrated trees (0.1529 → 0.1491) but did not improve Brier (0.04495 → 0.04499). The logistic baseline ranks peaks slightly better by average precision. At costs of 30 for coverage and 100 for a missed peak, the calibrated model missed **49 vs 89** peaks and used **35,110 vs 35,870** cost units, while issuing more false alarms (136 vs 68). These are conditional simulated costs, not actual savings; another cost ratio can favor a different policy.

## Architecture and methods

    UCI source ZIP → timestamp-aligned lag features → train / calibrate / holdout
        → portable tree JSON + holdout predictions → static browser inference
        → cost policy + reliability chart + decision export

The forecast uses target hour, weekend and cyclic month, plus counts at exactly 1, 24 and 168 hours earlier. There is no random shuffle, target-hour weather, target count, or user-segment totals in the feature set. Missing historical lags cause exclusion instead of using nearby rows. The probability is transformed with a sigmoid fitted only on the calibration block. The browser uses float32 feature comparisons like sklearn, checked on every held-out prediction. Statistical calibration here does not imply transfer to another fleet or year.

The policy compares coverage cost to probability × missed-peak cost. It assumes the standby resource removes that loss entirely, so alert if probability meets the ratio of coverage cost to missed-peak cost (if that ratio is below one). To model partial effectiveness, discount the missed-peak cost to the avoidable portion. The 300-rental event is a modeling definition, not an observed operating capacity.

## Run and reproduce

Requires Node 22+ for the build and tests, Python 3.11+ to train.

    npm test
    npm run build
    python -m http.server 8000 --directory dist

Open http://localhost:8000. No API key, server runtime or database is needed. Deploy the dist directory to any static host; it contains no credential. To reproduce training with the public archive:

    python -m venv .venv
    python -m pip install -r requirements.txt
    python ml/train.py
    npm test

Activate the environment first (PowerShell: .venv\Scripts\Activate.ps1; Bash: source .venv/bin/activate). The dataset ZIP SHA-256 is recorded in web/assets/metrics.json. The ZIP is intentionally not committed.

## Live deployment gate

Before using the policy for real staffing: ingest recent, licensed and timestamped counts, establish a source freshness SLA and a predictable missing-data policy, retrain and run rolling out-of-time and prospective shadow tests, measure the effect of standby coverage, monitor calibration and quota/failure rates, and use a simple fallback when counts become stale. State and authentication should be added only when operators need shared alert ownership or audit records; the replay app does not require Supabase or collect userdata. For a live version, treat any DB credentials as server-only (except designated publishable client keys with row policies).

## Data attribution

Hadi Fanaee-T, *Bike Sharing* (2013), UCI Machine Learning Repository. [Dataset and CC BY 4.0 license](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset), [DOI: 10.24432/C5W894](https://doi.org/10.24432/C5W894). The derived replay data adds lag features and model scores to the historical hourly counts. No station or individual trip data is included.

## Résumé draft

Built an end-to-end probabilistic bike-share planning app with calibrated gradient boosting, browser inference, and cost-based alerting. Reduced Brier score from 0.0519 to 0.0450 against a lag-feature logistic baseline across 2,818 chronological holdout hours.
