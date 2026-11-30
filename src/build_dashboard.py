"""Builds dashboard/index.html: an interactive what-if dashboard for the type-well economics.

Run from the repository root after executing the notebook:
    python src/build_dashboard.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tc = pd.read_csv(ROOT / "data" / "type_curves_m3d.csv")
fits = pd.read_csv(ROOT / "data" / "well_fits_eur.csv", parse_dates=["first_prod"])
res = json.loads((ROOT / "results.json").read_text())

by_vintage = fits.groupby(fits.first_prod.dt.year)["eur_mbbl"].quantile([0.1, 0.5, 0.9]).unstack()
top_ops = fits.empresa.value_counts().head(8).index
by_op = (fits[fits.empresa.isin(top_ops)].groupby("empresa")["eur_mbbl"]
         .agg(["median", "count"]).sort_values("median"))

data = {
    "tc": {k: tc[k].round(3).tolist() for k in ["P10", "P50", "P90"]},
    "eur_hist": fits.eur_mbbl.round(1).tolist(),
    "vintage": {"years": by_vintage.index.astype(int).tolist(),
                "p90": by_vintage[0.1].round(0).tolist(), "p50": by_vintage[0.5].round(0).tolist(),
                "p10": by_vintage[0.9].round(0).tolist()},
    "operators": {"names": by_op.index.tolist(), "median": by_op["median"].round(0).tolist(),
                  "count": by_op["count"].tolist()},
    "kpi": {"wells": res["wells_fitted"], "eur": res["eur_mbbl"],
            "bt_mape": res["backtest"]["median abs. % error|Arps (fit on 24 months)"],
            "bt_naive": res["backtest"]["median abs. % error|Naive flat rate"]},
}

html = (ROOT / "src" / "dashboard_template.html").read_text().replace("__DATA__", json.dumps(data))
out = ROOT / "dashboard"
out.mkdir(exist_ok=True)
(out / "index.html").write_text(html)
print("wrote", out / "index.html")
