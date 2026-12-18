"""STEP 5 - descriptive linear regression and supplementary ridge and quantile fits."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from common import OUT, SEED, WEATHER_LEVELS, get_amvd, get_atrumod, get_codrone, ols

out = [
    "Linear regression describes the benchmark scores. Condition coefficients are in percentage points.",
    "Each OLS model includes a separate baseline for each detector. R2 describes fit to these data.",
    "See hypotheses_summary.txt for the tests that pair scores by detector.",
]


def design(df, terms, inter=()):
    X, names = [np.ones(len(df))], ["intercept"]
    for t, ref in terms:
        for lv in sorted(df[t].unique(), key=str):
            if lv != ref:
                X.append((df[t] == lv).astype(float).values); names.append(f"{t}[{lv}] vs {ref}")
    for (t1, r1), (t2, r2) in inter:
        for l1 in sorted(df[t1].unique(), key=str):
            for l2 in sorted(df[t2].unique(), key=str):
                if l1 != r1 and l2 != r2:
                    X.append(((df[t1] == l1) & (df[t2] == l2)).astype(float).values); names.append(f"{t1}[{l1}] x {t2}[{l2}]")
    return np.column_stack(X), names


def fit(df, terms, name, inter=()):
    X, names = design(df, terms, inter)
    tab, info = ols(X, df.value.values, names)
    tab.to_csv(OUT / f"regression_{name}.csv", index=False)
    out.append(f"--- OLS {name}, {info['n']} rows from {df.model.nunique()} detectors, "
               f"R2={info['r2']:.3f}, adjusted R2={info['r2_adj']:.3f}\n"
               + "Reference levels: " + ", ".join(f"{term}={ref}" for term, ref in terms) + "\n"
               + tab[~tab.term.str.startswith("model[")].round(3).to_string(index=False) + "\n")


co, _ = get_codrone()
co["altitude"] = co.altitude_m.astype(int).astype(str) + " m"
co["angle"] = co.angle_deg.astype(int).astype(str) + " deg"
T = [("model", co.model.iloc[0]), ("altitude", "30 m"), ("angle", "30 deg")]
fit(co, T, "codrone_additive")
fit(co, T, "codrone_interaction", inter=[(("altitude", "30 m"), ("angle", "30 deg"))])
altitude_change = co.groupby(["angle_deg", "altitude_m"]).value.mean().unstack()
altitude_change = altitude_change[100] - altitude_change[30]
out.append(f"From 30 m to 100 m, mean AP50 changed by {altitude_change[30]:+.2f} pp at 30 degrees "
           f"and {altitude_change[90]:+.2f} pp at 90 degrees. The interaction model describes this difference.\n")
atr = get_atrumod()
w = atr[(atr.factor == "weather") & atr.level.isin(WEATHER_LEVELS)]
fit(w, [("model", w.model.iloc[0]), ("level", "Sunny")], "atrumod_weather")
t = atr[atr.factor == "time"]
fit(t, [("model", t.model.iloc[0]), ("level", "Afternoon")], "atrumod_time")
am, _ = get_amvd()
fit(am, [("model", am.model.iloc[0]), ("vehicle_class", "car")], "amvd_class")

# ---- Ridge: penalty on all coefficients except the intercept; lambda = 0 is OLS ----
X, nm = design(co, T)
y = co.value.values
rows = []
for lam in (0, .5, 2, 5, 10, 20):
    Pm = np.eye(X.shape[1]) * lam; Pm[0, 0] = 0
    b = np.linalg.solve(X.T @ X + Pm, X.T @ y)
    # The reference detector has a zero offset from the intercept.
    offsets = [0.0] + [coef for term, coef in zip(nm, b) if term.startswith("model[")]
    rows.append(dict(lambda_=lam, **{n: b[i] for i, n in enumerate(nm) if not n.startswith("model[") and n != "intercept"},
                     detector_effect_sd=float(np.std(offsets))))
Rg = pd.DataFrame(rows)
Rg.to_csv(OUT / "regression_ridge_codrone.csv", index=False)
out.append("--- Supplementary ridge regression, CODrone AP50 (lambda = 0 gives the OLS fit)\n"
           + Rg.round(3).to_string(index=False) + "\n")


# ---- Quantile regression (linear programming), bootstrap standard errors ----
def quantreg(Xq, yq, tau):
    n, k = Xq.shape
    c = np.r_[np.zeros(k), np.full(n, tau), np.full(n, 1 - tau)]
    r = linprog(c, A_eq=np.hstack([Xq, np.eye(n), -np.eye(n)]), b_eq=yq, bounds=[(None, None)] * k + [(0, None)] * (2 * n), method="highs")
    if not r.success:
        raise RuntimeError(f"Quantile fit failed for tau={tau}: {r.message}")
    return r.x[:k]


Xq = np.column_stack([np.ones(len(co)), (co.altitude == "60 m").astype(float), (co.altitude == "100 m").astype(float), (co.angle == "90 deg").astype(float)])
nq = ["intercept", "altitude 60 m vs 30 m", "altitude 100 m vs 30 m", "angle 90 vs 30 deg"]
rng = np.random.default_rng(SEED)
detector_rows = np.stack(list(co.groupby("model").indices.values()))
n_boot = 500
bootstrap_samples = rng.integers(len(detector_rows), size=(n_boot, len(detector_rows)))
rq = []
for tau in (.25, .5, .75):
    b = quantreg(Xq, y, tau)
    boots = []
    for sample in bootstrap_samples:
        indices = detector_rows[sample].ravel()
        boots.append(quantreg(Xq[indices], y[indices], tau))
    boots = np.asarray(boots)
    for j, n_ in enumerate(nq):
        rq.append(dict(quantile=tau, term=n_, coef=b[j], boot_se=boots[:, j].std(ddof=1), ci_low=np.percentile(boots[:, j], 2.5), ci_high=np.percentile(boots[:, j], 97.5)))
Q = pd.DataFrame(rq)
Q.to_csv(OUT / "regression_quantile_codrone.csv", index=False)
out.append(f"--- Supplementary quantile regression, CODrone AP50 ~ altitude + angle\n"
           f"95% percentile intervals from {n_boot} bootstrap samples of whole detectors (seed {SEED}). "
           "Each sampled detector contributes all six scores.\n" + Q.round(3).to_string(index=False) + "\n")
txt = "\n".join(out)
(OUT / "regression_summary.txt").write_text(txt, encoding="utf-8")
print(txt)
