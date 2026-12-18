"""STEP 3 - the five primary hypotheses. alpha = 0.05, Holm correction over the 5 tests.
The same detectors are measured in every condition -> paired / repeated-measures rank tests (no normality assumption)."""
import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, OUT, SEED, WEATHER_LEVELS, friedman_permutation_test, get_amvd, get_atrumod, get_codrone, holm, rank_biserial

lines = []


def log(s=""):
    print(s); lines.append(s)


_, cell = get_codrone()
atr = get_atrumod()
_, am = get_amvd()


def wilcoxon_row(hid, x, y, contrast):
    diff = (x - y).round(8)
    w = stats.wilcoxon(diff)
    return dict(id=hid, dataset="CODrone", test="Wilcoxon signed-rank, two-sided",
                contrast=contrast, n=len(diff), statistic=float(w.statistic), p=float(w.pvalue),
                effect_name="rank-biserial r", effect=float(rank_biserial(diff)), mean_diff=float(diff.mean()))


P = []
# H1 compares the two endpoint altitudes, averaging over camera angles.
P.append(wilcoxon_row("H1", cell[100].mean(axis=1), cell[30].mean(axis=1), "100 m minus 30 m, averaged over angles"))
# H2 averages over the three altitudes.
angle_means = cell.T.groupby(level="angle_deg").mean().T
P.append(wilcoxon_row("H2", angle_means[90], angle_means[30], "90 degrees minus 30 degrees, averaged over altitudes"))
# H3 weather (ATR-UMOD): any difference between 4 weather levels (exact Friedman)
weather = atr[(atr.factor == "weather") & atr.level.isin(WEATHER_LEVELS)]
wx = weather.pivot(index="model", columns="level", values="value")
statistic, p, concordance = friedman_permutation_test(wx.values)
clearer = wx[["Sunny", "Cloudy"]].mean(axis=1)
reduced_visibility = wx[["Foggy", "Snowy"]].mean(axis=1)
P.append(dict(id="H3", dataset="ATR-UMOD", test="Friedman, exact permutation p", n=len(wx),
              statistic=statistic, p=p, effect_name="Kendall W", effect=concordance,
              contrast="mean of sunny/cloudy minus mean of foggy/snowy (descriptive)",
              mean_diff=float((clearer - reduced_visibility).mean())))
# H4 time of day (ATR-UMOD): Night < Morning < Afternoon (exact Page trend test)
tm = atr[atr.factor == "time"].pivot(index="model", columns="level", values="value")[["Night", "Morning", "Afternoon"]]
pg = stats.page_trend_test(tm.values, method="exact")
in_order = (tm.Night < tm.Morning) & (tm.Morning < tm.Afternoon)
P.append(dict(id="H4", dataset="ATR-UMOD", test="Page trend, exact permutation p", n=len(tm),
              statistic=pg.statistic, p=pg.pvalue, effect_name="fraction of detectors in predicted order",
              effect=in_order.mean(), contrast="afternoon minus night", mean_diff=float((tm.Afternoon - tm.Night).mean())))
# H5 vehicle type (AMVD): Friedman + Wilcoxon post-hoc with Holm
resamples = 99_999
statistic, p, concordance = friedman_permutation_test(am.values, n_resamples=resamples)
P.append(dict(id="H5", dataset="AMVD", test="Friedman, Monte Carlo permutation p", n=len(am),
              statistic=statistic, p=p, effect_name="Kendall W", effect=concordance,
              contrast="car minus truck (descriptive)", mean_diff=float((am.car - am.truck).mean())))
post_rows = []
for a, b in (("car", "bus"), ("car", "truck"), ("bus", "truck")):
    diff = (am[a] - am[b]).round(8)
    post_rows.append(dict(pair=f"{a} minus {b}", median_diff_pp=diff.median(), p=stats.wilcoxon(diff).pvalue))
post = pd.DataFrame(post_rows)
post["p_holm"] = holm(post.p)
post.to_csv(OUT / "hypotheses_H5_posthoc.csv", index=False)

R = pd.DataFrame(P)
R["p_holm"] = holm(R.p)
R["decision"] = np.where(R.p_holm <= ALPHA, "reject H0", "do not reject H0")
R.to_csv(OUT / "hypotheses_primary.csv", index=False)
questions = {
    "H1": ("The paired altitude differences are centered at zero.", "AP50 differs between 30 m and 100 m."),
    "H2": ("The paired angle differences are centered at zero.", "AP50 differs between the two camera angles."),
    "H3": ("Weather labels are exchangeable within a detector.", "At least one of the four weather levels differs in mAP."),
    "H4": ("Time labels are exchangeable within a detector.", "mAP tends to increase from night to morning to afternoon."),
    "H5": ("Vehicle class labels are exchangeable within a detector.", "At least one vehicle class differs in AP."),
}
log("PRIMARY TESTS (alpha = 0.05, Holm over 5 tests)")
log("n counts detectors. Each detector contributes scores in every condition being compared.")
log("H3 uses four meteorological levels. H4 handles time of day using the published time rows.")
log(f"H5 uses {resamples:,} shuffles and seed {SEED}. Its smallest reportable raw p is {1 / (resamples + 1):.1g}.")
log("The tests describe patterns in the benchmark tables. Condition groups can also differ in scene or object mix.\n")
for _, r in R.iterrows():
    h0, h1 = questions[r.id]
    log(f"{r.id}  {r.dataset}, {r.test}\n    H0: {h0}\n    H1: {h1}\n"
        f"    n={int(r.n)}  statistic={r.statistic:.3f}  p={r.p:.3g}  p_holm={r.p_holm:.3g}\n"
        f"    {r.effect_name}={r.effect:.3f}. {r.contrast}: {r.mean_diff:+.2f} pp.\n"
        f"    Decision: {r.decision}.\n")
log("H5 follow-up comparisons (paired Wilcoxon, Holm over 3 comparisons)\n" + post.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
(OUT / "hypotheses_summary.txt").write_text("\n".join(lines), encoding="utf-8")
