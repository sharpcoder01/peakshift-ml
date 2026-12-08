"""Train and evaluate PeakShift; export portable, auditable JSON (no pickle)."""
import argparse, csv, hashlib, io, json, math, urllib.request, zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
LIMIT = 300
LAGS = (1, 24, 168)
CUT1, CUT2 = datetime(2012, 7, 1), datetime(2012, 9, 1)
SEED = 37
FEATURES = ["hour", "weekend", "month_sin", "month_cos", "count_1h", "count_24h", "count_168h"]

def features(ts, lags):
    month = 2 * math.pi * (ts.month - 1) / 12
    return [ts.hour, int(ts.weekday() >= 5), math.sin(month), math.cos(month), *lags]

def example_rows(data):
    for t, count in sorted(data.items()):
        previous = [t - timedelta(hours=i) for i in LAGS]
        if all(k in data for k in previous):
            yield t, features(t, [data[k] for k in previous]), int(count >= LIMIT), count

def encode_tree(model):
    t = model.tree_
    return [[int(f), float(bound), int(left), int(right), float(value[0, 0])]
            for f, bound, left, right, value in zip(t.feature, t.threshold, t.children_left, t.children_right, t.value)]

def predict_artifact(artifact, x):
    acc = artifact["bias"]
    for nodes in artifact["trees"]:
        idx = 0
        while nodes[idx][0] >= 0:
            f, bound, left, right, _ = nodes[idx]
            idx = left if np.float32(x[f]) <= bound else right
        acc += artifact["rate"] * nodes[idx][4]
    z = artifact["scale"] * acc + artifact["offset"]
    return 1 / (1 + math.exp(-z))

def stats(y, p):
    buckets = []
    for i in range(10):
        mask = np.minimum(9, np.floor(p * 10)) == i
        if mask.any():
            buckets.append({"bin": i, "n": int(mask.sum()), "predicted": float(p[mask].mean()), "observed": float(y[mask].mean())})
    return {"brier": float(brier_score_loss(y, p)), "logLoss": float(log_loss(y, p, labels=[0,1])),
            "averagePrecision": float(average_precision_score(y, p)), "auc": float(roc_auc_score(y, p)),
            "reliability": buckets}

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/uci-bike.zip"))
    cli.add_argument("--out", type=Path, default=Path("web/assets"))
    args = cli.parse_args()
    if not args.data.exists():
        args.data.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=40) as response:
            args.data.write_bytes(response.read())
    source = args.data.read_bytes()
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        raw = list(csv.DictReader(io.StringIO(z.read("hour.csv").decode("utf-8-sig"))))
    data = {datetime.fromisoformat(r["dteday"]) + timedelta(hours=int(r["hr"])): int(r["cnt"]) for r in raw}
    if len(data) != len(raw):
        raise ValueError("Duplicate timestamps")
    groups = [[row for row in example_rows(data) if comparator(row[0])] for comparator in
              (lambda t:t<CUT1, lambda t:CUT1<=t<CUT2, lambda t:t>=CUT2)]
    train, calibration, test = groups
    def xy(rows):
        return np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    a,b = xy(train); c,d = xy(calibration); x,y = xy(test)
    # Strong recent-demand baseline and simpler calendar-only baseline.
    logistic = LogisticRegression(max_iter=1500)
    def baseline_x(xs):
        h = xs[:, 0].astype(int)
        onehot = np.eye(24)[h]
        return np.column_stack((onehot, onehot*xs[:,1,None], xs[:,1:4], np.log1p(xs[:,4:])/5))
    logistic.fit(baseline_x(a), b)
    calendar = np.empty((2, 24))
    for w in range(2):
        for h in range(24):
            sel = (a[:,0]==h)&(a[:,1]==w)
            calendar[w,h]=(b[sel].sum()+2)/(sel.sum()+4)
    clf = GradientBoostingClassifier(n_estimators=110, max_depth=3, learning_rate=.055, min_samples_leaf=30, random_state=SEED)
    clf.fit(a,b)
    cal = LogisticRegression().fit(clf.decision_function(c).reshape(-1,1),d)
    prior = float(b.mean())
    artifact = {"version":"peakshift-1.0", "limit":LIMIT, "features":FEATURES,
                "bias":math.log(prior/(1-prior)), "rate":clf.learning_rate,
                "scale":float(cal.coef_[0,0]), "offset":float(cal.intercept_[0]),
                "trees":[encode_tree(est[0]) for est in clf.estimators_]}
    p = cal.predict_proba(clf.decision_function(x).reshape(-1,1))[:,1]
    assert max(abs(p[i]-predict_artifact(artifact, xx)) for i,xx in enumerate(x)) < 1e-12
    lr = logistic.predict_proba(baseline_x(x))[:,1]
    h = calendar[x[:,1].astype(int),x[:,0].astype(int)]
    uncal = clf.predict_proba(x)[:,1]
    counts = [{"name":n,"rows":len(g),"first":g[0][0].isoformat(),"last":g[-1][0].isoformat()} for n,g in zip(("Train","Calibration","Holdout"),groups)]
    metrics = {"n":len(test),"positives":int(y.sum()),"rawRows":len(raw),"usableRows":sum(len(g) for g in groups),
               "sourceSHA256":hashlib.sha256(source).hexdigest(),"splits":counts,"model":stats(y,p),"uncalibrated":stats(y,uncal),
               "logistic":stats(y,lr),"calendar":stats(y,h)}
    holdout = [[r[0].isoformat()[:16], *r[1][4:], r[3], *[round(float(q[i]),9) for q in (p,lr,h)]] for i,r in enumerate(test)]
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    for filename, value in [("model.json",artifact),("metrics.json",metrics),("holdout.json",holdout)]:
        (out/filename).write_text(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k:round(metrics[k]["brier"],6) for k in ("model","uncalibrated","logistic","calendar")}))
if __name__ == "__main__":
    main()
