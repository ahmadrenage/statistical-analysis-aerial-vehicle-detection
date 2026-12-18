"""STEP 4 - exploratory Pearson, Spearman, Kendall and partial correlations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import OUT, get_amvd, get_codrone

co, cell = get_codrone()
_, am = get_amvd()
rows = []


def corr(name, x, y, n_detectors):
    pr, sp, kd = stats.pearsonr(x, y), stats.spearmanr(x, y), stats.kendalltau(x, y)
    rows.append(dict(pair=name, n_rows=len(x), n_detectors=n_detectors, pearson_r=pr.statistic,
                     spearman_rho=sp.statistic, kendall_tau=kd.statistic))


corr("CODrone: AP50 vs altitude (all)", co.altitude_m, co.value, len(cell))
for ang in (30, 90):
    s = co[co.angle_deg == ang]
    corr(f"CODrone: AP50 vs altitude, angle {ang} deg", s.altitude_m, s.value, len(cell))
corr("CODrone: AP50 vs camera angle", co.angle_deg, co.value, len(cell))
corr("CODrone: detector scores 30 m vs 100 m (30 deg view)", cell[(30, 30)], cell[(100, 30)], len(cell))
corr("AMVD: car AP vs truck AP across detectors", am.car, am.truck, len(am))

# partial correlation altitude - AP50 controlling for camera angle (residual method)
x, y, z = (co[c].values.astype(float) for c in ("altitude_m", "value", "angle_deg"))
Z = np.column_stack([np.ones(len(z)), z])
rx, ry = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0], y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
r = np.corrcoef(rx, ry)[0, 1]
rows.append(dict(pair="CODrone: partial correlation of altitude and AP50, controlling for angle",
                 n_rows=len(x), n_detectors=len(cell), pearson_r=r))
C = pd.DataFrame(rows)
C.to_csv(OUT / "correlation_tests.csv", index=False)
print("Exploratory coefficients. Individual detectors contribute multiple rows to the pooled correlations.")
print(C.round(4).to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
axs[0].scatter(co.altitude_m + np.where(co.angle_deg == 30, -1.5, 1.5), co.value, c=np.where(co.angle_deg == 30, "#1f77b4", "#d95f02"), alpha=.7)
axs[0].set(xlabel="altitude, m (blue 30°, orange 90°)", ylabel="AP50, %", title="CODrone: AP50 vs altitude", xticks=[30, 60, 100])
axs[1].scatter(am.car, am.truck, color="#2ca02c"); axs[1].set(xlabel="car AP, %", ylabel="truck AP, %", title="AMVD: 11 detectors")
for a in axs: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "fig_scatter.png", dpi=150); plt.close(fig)
