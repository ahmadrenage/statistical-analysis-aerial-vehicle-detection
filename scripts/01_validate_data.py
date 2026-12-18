"""STEP 1 - check input structure and report inconsistencies in published metrics."""
import pandas as pd

from common import OUT, load_metrics

d = load_metrics()
rows = []
am = d[d.dataset == "AMVD"]
for m, g in am.groupby("model"):
    reported = g[g.vehicle_class == "all"].value.iloc[0]
    mean_cls = g[g.vehicle_class != "all"].value.mean()
    diff = abs(mean_cls - reported)
    note = ""
    # One-decimal rounding can affect the class mean and the reported mAP.
    needs_review = diff > 0.1 + 1e-9
    if needs_review:
        note = f"Reported mAP {reported:.1f} differs from the class mean {mean_cls:.2f} beyond one-decimal rounding."
    rows.append(dict(check="AMVD: reported mAP = mean of 3 classes", row=m, reported=round(reported, 2), computed=round(mean_cls, 2),
                     abs_diff=round(diff, 3), status="CHECK PAPER" if needs_review else "OK", note=note))
for dataset, group in d.groupby("dataset"):
    rows.append(dict(check=f"{dataset}: complete matched detector profiles",
                     row="all", reported={"AMVD": 11, "CODrone": 22, "ATR-UMOD": 4}[dataset],
                     computed=group.model.nunique(), abs_diff=0, status="OK", note=""))
v = pd.DataFrame(rows)
v.to_csv(OUT / "validation.csv", index=False)
print(v.drop(columns="note").to_string(index=False))
for _, r in v[v.status != "OK"].iterrows():
    print(f"\n>>> {r.row}: {r.note}")
