"""Shared helpers: paths, data loading, small statistics functions."""
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
ALPHA = 0.05
SEED = 2026
WEATHER_LEVELS = ("Sunny", "Cloudy", "Foggy", "Snowy")


def validate_metrics(d):
    """Require the full set of paired observations for each benchmark."""
    atr_levels = {
        "altitude": ("[0,120] m", "(120,300] m"),
        "angle": ("[0,30] deg", "(30,75] deg"),
        "illumination": ("Normal", "Dim", "Near Night", "Night"),
        "scenario": ("Construction site", "Factory", "Neighborhood", "Parking lot", "Road"),
        "time": ("Night", "Morning", "Afternoon"),
        "weather": (*WEATHER_LEVELS, "Night"),
    }
    expected = {
        "CODrone": (22, {
            ("altitude_angle", f"{alt}m_{angle}deg", "all", metric, iou)
            for alt in (30, 60, 100) for angle in (30, 90)
            for metric, iou in (("AP50", .5), ("AP75", .75))
        }),
        "ATR-UMOD": (4, {
            (factor, level, "all (11 classes)", "mAP", .5)
            for factor, levels in atr_levels.items() for level in levels
        }),
        "AMVD": (11, {
            ("class", label, label, "mAP" if label == "all" else "AP", .5)
            for label in ("car", "bus", "truck", "all")
        }),
    }
    fields = ["factor", "level", "vehicle_class", "metric", "iou"]
    keys = ["dataset", "model", *fields]
    if d[keys].isna().any().any() or d.duplicated(keys).any():
        raise ValueError("Benchmark rows need complete, unique condition keys.")
    if not d.value.between(0, 100).all():
        raise ValueError("Scores must be percentages between 0 and 100.")
    if set(d.dataset) != set(expected):
        raise ValueError("Expected CODrone, ATR-UMOD and AMVD.")
    for dataset, (count, cells) in expected.items():
        groups = d[d.dataset == dataset].groupby("model")
        if len(groups) != count:
            raise ValueError(f"{dataset} requires {count} matched detectors, found {len(groups)}.")
        for model, group in groups:
            actual = set(group[fields].itertuples(index=False, name=None))
            if actual != cells:
                raise ValueError(f"{dataset} / {model}: missing {cells - actual}, unexpected {actual - cells}")


def load_metrics():
    d = pd.read_csv(DATA / "metrics_long.csv")
    validate_metrics(d)
    c = d.dataset == "CODrone"
    lv = d.loc[c, "level"].str.extract(r"(\d+)m_(\d+)deg").astype(int)
    d.loc[c, "altitude_m"] = lv[0].values
    d.loc[c, "angle_deg"] = lv[1].values
    return d


def rank_biserial(d):
    """Paired Wilcoxon effect size: +1 = all differences positive, -1 = all negative."""
    d = np.asarray(d, float)
    d = d[d != 0]
    r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def holm(pvals):
    p = np.asarray(pvals, float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Holm adjustment requires finite p-values from 0 to 1.")
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def friedman_permutation_test(scores, n_resamples=None):
    """Shuffle the condition labels independently within each detector."""
    if not np.isfinite(scores).all():
        raise ValueError("Every detector needs a finite score for each condition.")
    n, k = scores.shape
    ranks = stats.rankdata(scores, axis=1)
    observed = np.square(ranks.sum(axis=0)).sum()
    # The tie correction is constant across permutations. Squared rank totals
    # therefore give the same ordering as the conventional Friedman statistic.
    if n_resamples is None:
        orders = list(permutations(range(k)))
        extreme = 0
        for choices in product(orders, repeat=n):
            shuffled = np.take_along_axis(ranks, np.asarray(choices), axis=1)
            extreme += np.square(shuffled.sum(axis=0)).sum() >= observed
        p = extreme / len(orders) ** n
    else:
        rng = np.random.default_rng(SEED)
        shuffled = rng.permuted(np.broadcast_to(ranks, (n_resamples, n, k)), axis=2)
        permuted_scores = np.square(shuffled.sum(axis=1)).sum(axis=1)
        p = (np.count_nonzero(permuted_scores >= observed) + 1) / (n_resamples + 1)

    statistic = stats.friedmanchisquare(*scores.T).statistic
    return statistic, p, statistic / (n * (k - 1))


def ols(X, y, names):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    table = pd.DataFrame(dict(term=names, coef=beta))
    return table, dict(n=n, r2=r2, r2_adj=1 - (1 - r2) * (n - 1) / (n - k))


# ---- Fetching ready made tables ----
def get_codrone(metric="AP50"):
    """(long table, detector x (altitude, angle) table) for CODrone."""
    d = load_metrics()
    co = d[(d.dataset == "CODrone") & (d.metric == metric)].copy()
    return co, co.pivot(index="model", columns=["altitude_m", "angle_deg"], values="value")


def get_atrumod():
    d = load_metrics()
    return d[d.dataset == "ATR-UMOD"].copy()


def get_amvd():
    """(long table without the 'all' rows, detector x class table car/bus/truck)."""
    d = load_metrics()
    am = d[(d.dataset == "AMVD") & d.vehicle_class.isin(["car", "bus", "truck"])].copy()
    return am, am.pivot(index="model", columns="vehicle_class", values="value")[["car", "bus", "truck"]]
