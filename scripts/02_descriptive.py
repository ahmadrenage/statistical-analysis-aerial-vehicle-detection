"""STEP 2 - descriptive statistics (n, mean, median, variance, SD, quartiles, IQR, range) and figures for the three datasets."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import OUT, WEATHER_LEVELS, get_amvd, get_atrumod, get_codrone

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#1f77b4", "#d95f02", "#2ca02c"

co, cell = get_codrone()
atr = get_atrumod()
am, amw = get_amvd()


def desc(df, by, name):
    g = df.groupby(by).value.agg(n="count", mean="mean", median="median", sd="std", min="min",
                                 q1=lambda v: v.quantile(.25), q3=lambda v: v.quantile(.75), max="max")
    g["variance"] = g.sd ** 2
    g["iqr"] = g.q3 - g.q1
    g["range"] = g["max"] - g["min"]
    g.round(2).to_csv(OUT / f"descriptive_{name}.csv")


desc(co, ["altitude_m", "angle_deg"], "codrone_altitude_angle")
desc(atr[atr.factor.isin(["weather", "time"])], ["factor", "level"], "atrumod_weather_time")
desc(am, "vehicle_class", "amvd_class")


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=150); plt.close(fig)


def boxpts(ax, groups, labels, color):
    ax.boxplot(groups, widths=.5, showfliers=False)
    rng = np.random.default_rng(1)
    for i, g in enumerate(groups, 1):
        ax.scatter(i + rng.uniform(-.12, .12, len(g)), g, s=18, color=color, alpha=.7, zorder=3)
    ax.set_xticks(range(1, len(groups) + 1)); ax.set_xticklabels(labels)


# CODrone: interaction line chart + box plots of the 6 cells
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for ang, col, mk in ((30, C1, "o"), (90, C2, "s")):
    m = [cell.xs(ang, axis=1, level="angle_deg")[a].mean() for a in (30, 60, 100)]
    ax.plot([30, 60, 100], m, marker=mk, color=col, lw=2, label=f"camera angle {ang}°")
    for x, y in zip((30, 60, 100), m): ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", color=col)
ax.set(xlabel="flight altitude, m", ylabel="mean AP50 of 22 detectors, %", title="CODrone: mean AP50 by altitude and camera angle", xticks=[30, 60, 100])
ax.margins(y=.12)
ax.legend(); save(fig, "fig_codrone_altitude_angle.png")

# CODrone: one 100 m minus 30 m AP50 difference per detector at each angle.
fig, axs = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True)
fig.suptitle("CODrone: paired AP50 change from 30 m to 100 m")
rng = np.random.default_rng(1)
for ax, angle, color in zip(axs, (30, 90), (C1, C2)):
    change = cell[(100, angle)] - cell[(30, angle)]
    ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
    ax.scatter(change, rng.uniform(-.12, .12, len(change)), color=color,
               edgecolors="white", linewidths=.5, s=35, zorder=3)
    ax.scatter(change.mean(), -.30, marker="D", color="#242424", s=35, zorder=4)
    ax.set(title=f"{angle}° camera angle · {len(change)} detectors", yticks=[], ylim=(-.48, .25))
    ax.spines["left"].set_visible(False)
axs[1].set_xlabel("AP50 change (percentage points) · diamond = mean")
save(fig, "fig_codrone_paired_altitude_change.png")

fig, ax = plt.subplots(figsize=(8, 4.5))
cells = [(a, g) for g in (30, 90) for a in (30, 60, 100)]
boxpts(ax, [cell[(a, g)] for a, g in cells], [f"{a} m\n{g}°" for a, g in cells], C1)
ax.set(ylabel="AP50, %", title="CODrone: AP50 of 22 detectors by altitude and camera angle")
save(fig, "fig_codrone_box.png")

# ATR-UMOD: weather categories are unordered, time categories are ordered.
fig, (ax_weather, ax_time) = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True,
                                         layout="constrained")
weather = atr[atr.factor == "weather"].pivot(index="model", columns="level", values="value")
weather = weather[list(WEATHER_LEVELS)]
time_levels = ["Night", "Morning", "Afternoon"]
time = atr[atr.factor == "time"].pivot(index="model", columns="level", values="value")[time_levels]
weather_positions = np.arange(len(WEATHER_LEVELS))
for model, color, marker, offset in zip(weather.index, (C1, C2, "#00856a", "#8856a7"),
                                        ("o", "s", "^", "P"), (-.24, -.12, .12, .24)):
    ax_weather.scatter(weather_positions + offset, weather.loc[model], color=color, marker=marker, s=42)
    ax_time.plot(time_levels, time.loc[model], color=color, marker=marker, lw=1.5, label=model)
ax_weather.scatter(weather_positions, weather.mean(), color="#242424", marker="D", s=40)
ax_time.plot(time_levels, time.mean(), color="#242424", marker="D", lw=2.2, label="Mean")
ax_weather.set(title="Weather", xticks=weather_positions, xticklabels=WEATHER_LEVELS, ylabel="mAP@0.5, %")
ax_time.set(title="Time of day")
fig.suptitle("ATR-UMOD: detection performance by condition", fontsize=14)
ax_time.legend(loc="lower right", fontsize=9)
fig.savefig(OUT / "fig_atrumod_weather_time.png", dpi=150)
plt.close(fig)

# AMVD: box + points per vehicle class
fig, ax = plt.subplots(figsize=(6.5, 4.5))
boxpts(ax, [amw[c] for c in amw.columns], list(amw.columns), C3)
ax.set(ylabel="AP@0.5, %", title="AMVD: AP of 11 detectors by vehicle type")
save(fig, "fig_amvd_vehicle_type.png")

# histograms with density curve
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, x, t, c in ((axs[0], co.value, "CODrone AP50 (132 values)", C1), (axs[1], atr[atr.factor.isin(["weather", "time"])].value, "ATR-UMOD mAP (weather and time rows)", C2),
                    (axs[2], am.value, "AMVD AP (33 values)", C3)):
    x = np.asarray(x, float); ax.hist(x, bins=8, density=True, alpha=.6, color=c)
    xs = np.linspace(x.min() - 5, x.max() + 5, 200); ax.plot(xs, stats.gaussian_kde(x)(xs), color="black")
    ax.set(title=t, xlabel="%", ylabel="density")
save(fig, "fig_histograms.png")
print("descriptive tables and figures written to", OUT)
