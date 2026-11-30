# %% [markdown]
# # Production Forecasting with Decline Curve Analysis: Vaca Muerta Shale Oil Wells
#
# **Goal:** forecast monthly oil production and estimated ultimate recovery (EUR) for horizontal shale wells,
# test how reliable the forecasts are on data the model has not seen, build P10/P50/P90 type curves and
# turn the type well into a simple economic evaluation (cash flow, NPV, sensitivity).
#
# **Data:** public monthly production by well published by Argentina's Secretaría de Energía (Capítulo IV),
# accessed through the open `petrodb` Parquet mirror. Wells: Vaca Muerta formation (`VMUT`), shale, first oil 2018–2022.
#
# Units: oil in m³ (1 m³ = 6.2898 bbl), gas in thousand m³ (Mm³), time in months since first production.

# %%
import sys, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

sys.path.append("../src")
from dca import (hyperbolic, modified_hyperbolic, fit_hyperbolic, annual_to_monthly_nominal, DAYS_PER_MONTH)

BBL_PER_M3 = 6.2898
RNG = np.random.default_rng(42)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
BLUE, ORANGE, GREY = "#1f5f99", "#d9822b", "#8a8f98"
RESULTS = {}

wells = pd.read_csv("../data/vaca_muerta_wells.csv", parse_dates=["first_prod"])
prod = pd.read_parquet("../data/vaca_muerta_monthly_production.parquet")
prod["fecha"] = pd.to_datetime(prod["fecha"])
print(f"{len(wells)} wells, {len(prod):,} well-months, {prod.fecha.min():%Y-%m} to {prod.fecha.max():%Y-%m}")

# %% [markdown]
# ## 1. Data quality control
#
# Checks before any curve fitting:
# 1. Missing or negative volumes.
# 2. Effective production time (`tef`, days) larger than the days in the month.
# 3. Months before first oil (dropped) and shut-in months (zero oil or `tef` = 0).
# 4. Partial months: wells on line less than half of the month. They are kept for volumes but
#    excluded from the fit, because a low rate caused by downtime is not reservoir decline.
# 5. Fluid window: shale wells range from black oil to gas. Only wells in the oil window
#    (first-year GOR below 1,000 m³/m³) are kept, so the oil decline is comparable across wells.

# %%
qc = {}
p = prod.merge(wells[["idpozo", "first_prod"]], on="idpozo")
qc["rows_raw"] = len(p)
qc["missing_volumes"] = int(p["prod_pet"].isna().sum())
qc["negative_volumes"] = int((p[["prod_pet", "prod_gas", "prod_agua"]] < 0).any(axis=1).sum())
p["days"] = p["fecha"].dt.days_in_month
qc["tef_above_days"] = int((p["tef"] > p["days"] + 0.01).sum())

p = p.dropna(subset=["prod_pet"])
p = p[p["fecha"] >= p["first_prod"]].copy()
qc["rows_before_first_oil_dropped"] = qc["rows_raw"] - qc["missing_volumes"] - len(p)
p["tef"] = p["tef"].clip(upper=p["days"])
p["month"] = ((p["fecha"].dt.year - p["first_prod"].dt.year) * 12
              + (p["fecha"].dt.month - p["first_prod"].dt.month) + 1)
p["shut_in"] = (p["prod_pet"] <= 0) | (p["tef"] <= 0)
p["partial"] = ~p["shut_in"] & (p["tef"] < 0.5 * p["days"])
p["q_cal"] = p["prod_pet"] / p["days"]                       # calendar-day oil rate, m3/d
p["q_on"] = np.where(p["shut_in"], np.nan, p["prod_pet"] / p["tef"])  # on-stream rate
qc["shut_in_months"] = int(p["shut_in"].sum())
qc["partial_months"] = int(p["partial"].sum())

# fluid window from the first 12 producing months
first12 = p[p["month"] <= 12].groupby("idpozo")[["prod_pet", "prod_gas"]].sum()
first12["gor_m3m3"] = first12["prod_gas"] * 1000 / first12["prod_pet"].replace(0, np.nan)
oil_ids = first12.index[first12["gor_m3m3"] < 1000]
history = p.groupby("idpozo")["month"].max()
long_ids = history.index[history >= 36]
keep = sorted(set(oil_ids) & set(long_ids))
qc["wells_total"] = len(wells)
qc["wells_gas_window_dropped"] = int(len(wells) - len(oil_ids))
qc["wells_short_history_dropped"] = int(len(set(oil_ids) - set(long_ids)))
qc["wells_kept"] = len(keep)
p = p[p["idpozo"].isin(keep)].copy()
RESULTS["qc"] = qc
pd.Series(qc).to_frame("count")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(first12["gor_m3m3"].clip(upper=5000), bins=60, color=BLUE)
ax[0].axvline(1000, color=ORANGE, ls="--", label="oil-window cutoff")
ax[0].set(title="First-year GOR by well", xlabel="GOR (m³/m³, clipped at 5,000)", ylabel="wells"); ax[0].legend()
med = p[~p.shut_in].groupby("month")["q_cal"].median()
ax[1].semilogy(med.index, med.values, color=BLUE)
ax[1].set(title="Median calendar-day oil rate, oil-window wells", xlabel="months since first oil", ylabel="m³/d (log)")
plt.tight_layout(); plt.savefig("../figs/fig01_qc_gor_and_median_rate.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 2. Fitting approach
#
# * Shale wells ramp up for one to three months while the well cleans up, so each fit starts at the **peak month**.
# * Arps **hyperbolic** model, fitted by least squares on log-rate (so the first months do not dominate),
#   with `b` bounded to [0.01, 2.0]. Values of `b > 1` are typical of transient linear flow in shale.
# * For long-term forecasts the hyperbolic switches to **exponential at a terminal decline of 8 %/year**
#   (modified hyperbolic). Without this, `b ≥ 1` gives an infinite EUR.
# * Shut-in and partial months are excluded from the fit.

# %%
D_MIN = annual_to_monthly_nominal(0.08)

def fit_well(df, last_month=None):
    d = df[~df["shut_in"] & ~df["partial"]]
    peak_month = int(d.loc[d["q_cal"].idxmax(), "month"]) if len(d) else 1
    d = d[d["month"] >= peak_month]
    if last_month is not None:
        d = d[d["month"] <= last_month]
    params = fit_hyperbolic(d["month"] - peak_month, d["q_cal"])
    return peak_month, params

example_id = p.groupby("idpozo")["month"].max().sort_values().index[len(keep) // 2]
ex = p[p.idpozo == example_id]
pk, (qi, di, b) = fit_well(ex)
t = np.arange(0, 120)
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(ex["month"], ex["q_cal"], "o", ms=3, color=GREY, label="actual (calendar-day rate)")
ax.semilogy(ex.loc[ex.partial | ex.shut_in, "month"], ex.loc[ex.partial | ex.shut_in, "q_cal"].clip(lower=0.1),
            "x", color=ORANGE, label="shut-in / partial month (not fitted)")
ax.semilogy(t + pk, modified_hyperbolic(t, qi, di, b, D_MIN), color=BLUE,
            label=f"modified hyperbolic fit (b = {b:.2f})")
ax.set(title=f"Example well {wells.set_index('idpozo').loc[example_id, 'sigla']}",
       xlabel="months since first oil", ylabel="oil rate, m³/d (log)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("../figs/fig02_example_fit.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 3. Backtest: how good is a 24-month forecast?
#
# A forecast is only useful if it holds on data it has not seen. For every well the model is fitted on
# **months 1–24 only** and asked to predict the cumulative oil of **months 25–36**, which is then compared
# with what the well actually produced. Baseline for comparison: a naive forecast that holds the
# average rate of months 22–24 flat (what a spreadsheet extrapolation often does).

# %%
rows = []
for wid, df in p.groupby("idpozo"):
    pk, params = fit_well(df, last_month=24)
    if params is None:
        continue
    hold = df[(df.month >= 25) & (df.month <= 36)]
    if len(hold) < 12:
        continue
    t_hold = hold["month"].to_numpy() - pk
    pred = float(np.sum(modified_hyperbolic(t_hold, *params, D_MIN) * hold["days"]))
    actual = float(hold["prod_pet"].sum())
    last3 = df[(df.month >= 22) & (df.month <= 24)]
    naive = float(last3["prod_pet"].sum() / last3["days"].sum() * hold["days"].sum())
    rows.append(dict(idpozo=wid, actual=actual, dca=pred, naive=naive, b=params[2]))
bt = pd.DataFrame(rows)
bt = bt[bt.actual > 0]
bt["err_dca"] = (bt.dca - bt.actual) / bt.actual
bt["err_naive"] = (bt.naive - bt.actual) / bt.actual
summary = pd.DataFrame({
    "median abs. % error": [bt.err_dca.abs().median(), bt.err_naive.abs().median()],
    "median bias %": [bt.err_dca.median(), bt.err_naive.median()],
    "wells within ±20 %": [(bt.err_dca.abs() <= 0.2).mean(), (bt.err_naive.abs() <= 0.2).mean()],
    "portfolio error %": [bt.dca.sum() / bt.actual.sum() - 1, bt.naive.sum() / bt.actual.sum() - 1],
}, index=["Arps (fit on 24 months)", "Naive flat rate"])
RESULTS["backtest"] = {"wells": int(len(bt)), **{f"{k}|{i}": float(v) for k, s in summary.items() for i, v in s.items()}}

# A single portfolio number hides how lucky it is: resample the wells to get a 95 % interval
boot = []
for _ in range(2000):
    s = bt.sample(len(bt), replace=True, random_state=int(RNG.integers(1e9)))
    boot.append(s.dca.sum() / s.actual.sum() - 1)
ci_port = np.percentile(boot, [2.5, 97.5])
RESULTS["backtest"]["portfolio_error_ci95"] = [float(ci_port[0]), float(ci_port[1])]
print(f"Portfolio error 95 % bootstrap interval: {100*ci_port[0]:+.1f} % to {100*ci_port[1]:+.1f} %")
(summary * 100).round(1)

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.linspace(-1, 1, 41)
ax.hist(bt.err_naive.clip(-1, 1), bins=bins, alpha=0.6, color=GREY, label="naive flat rate")
ax.hist(bt.err_dca.clip(-1, 1), bins=bins, alpha=0.75, color=BLUE, label="Arps hyperbolic")
ax.axvline(0, color="k", lw=0.8)
ax.set(title="Error in cumulative oil, months 25–36 (forecast made at month 24)",
       xlabel="(forecast − actual) / actual", ylabel="wells"); ax.legend()
plt.tight_layout(); plt.savefig("../figs/fig03_backtest_errors.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 4. Full-history fits and EUR
#
# Each well is refitted on its full history and projected to 30 years of life or an economic limit of
# 1 m³/d, whichever comes first. EUR = produced to date + forecast remaining.
# Industry convention: **P90 = low case** (90 % of wells exceed it), **P10 = high case**.

# %%
T_LIFE = 360
ECON_LIMIT = 1.0
rows = []
for wid, df in p.groupby("idpozo"):
    pk, params = fit_well(df)
    if params is None:
        continue
    last = int(df["month"].max())
    t_fut = np.arange(last + 1, T_LIFE + 1) - pk
    q_fut = modified_hyperbolic(t_fut, *params, D_MIN)
    q_fut = q_fut[q_fut >= ECON_LIMIT]
    remaining = float(q_fut.sum() * DAYS_PER_MONTH)
    cum = float(df["prod_pet"].sum())
    rows.append(dict(idpozo=wid, peak_month=pk, qi=params[0], di=params[1], b=params[2],
                     months_history=last, cum_m3=cum, eur_m3=cum + remaining))
fits = pd.DataFrame(rows).merge(wells[["idpozo", "sigla", "empresa", "area", "first_prod"]], on="idpozo")
fits["eur_mbbl"] = fits["eur_m3"] * BBL_PER_M3 / 1000
fits["vintage"] = fits["first_prod"].dt.year
p_eur = {"P90": fits.eur_mbbl.quantile(0.10), "P50": fits.eur_mbbl.quantile(0.50), "P10": fits.eur_mbbl.quantile(0.90)}
RESULTS["eur_mbbl"] = {k: float(v) for k, v in p_eur.items()}
RESULTS["b_median"] = float(fits.b.median())
RESULTS["wells_fitted"] = int(len(fits))
fits.to_csv("../data/well_fits_eur.csv", index=False)
print(f"{len(fits)} wells fitted · median b = {fits.b.median():.2f}")
print({k: round(v) for k, v in p_eur.items()}, "thousand bbl EUR")
fits.groupby("vintage")["eur_mbbl"].describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]].round(0)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(fits.eur_mbbl, bins=40, color=BLUE)
for k, c in zip(p_eur, [GREY, ORANGE, GREY]):
    ax[0].axvline(p_eur[k], color=c, ls="--"); ax[0].text(p_eur[k], ax[0].get_ylim()[1] * 0.9, f" {k}", color=c)
ax[0].set(title="Oil EUR per well (30-year)", xlabel="thousand bbl", ylabel="wells")
fits.boxplot(column="eur_mbbl", by="vintage", ax=ax[1], grid=False)
ax[1].set(title="EUR by first-oil year", xlabel="", ylabel="thousand bbl"); fig.suptitle("")
plt.tight_layout(); plt.savefig("../figs/fig04_eur_distribution.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 5. P10 / P50 / P90 type curves
#
# Rates are aligned on the peak month. For each month the 10th, 50th and 90th percentiles across wells
# give the type curves; each is then fitted with the same modified hyperbolic to extend it to 30 years.

# %%
aligned = p[~p.shut_in & ~p.partial].merge(fits[["idpozo", "peak_month"]], on="idpozo")
aligned["t"] = aligned["month"] - aligned["peak_month"]
aligned = aligned[(aligned.t >= 0) & (aligned.t <= 47)]
counts = aligned.groupby("t")["idpozo"].nunique()
valid_t = counts.index[counts >= 100]
pct = aligned[aligned.t.isin(valid_t)].groupby("t")["q_cal"].quantile([0.1, 0.5, 0.9]).unstack()
pct.columns = ["P90", "P50", "P10"]
type_curves, tc_params = {}, {}
t_full = np.arange(0, T_LIFE)
for k in ["P90", "P50", "P10"]:
    prm = fit_hyperbolic(pct.index, pct[k])
    tc_params[k] = prm
    q = modified_hyperbolic(t_full, *prm, D_MIN)
    type_curves[k] = np.where(q >= ECON_LIMIT, q, 0.0)
tc = pd.DataFrame(type_curves, index=t_full)
tc_eur = (tc.sum() * DAYS_PER_MONTH * BBL_PER_M3 / 1000)
RESULTS["type_curve_eur_mbbl"] = tc_eur.round(1).to_dict()
RESULTS["type_curve_params"] = {k: dict(zip(["qi_m3d", "di_month", "b"], map(float, v))) for k, v in tc_params.items()}
tc.to_csv("../data/type_curves_m3d.csv", index_label="month_since_peak")

fig, ax = plt.subplots(figsize=(8, 4.2))
for k, c in zip(["P10", "P50", "P90"], [BLUE, ORANGE, GREY]):
    ax.semilogy(pct.index, pct[k], "o", ms=3, color=c)
    ax.semilogy(t_full[:120], tc[k][:120], color=c, label=f"{k}: EUR {tc_eur[k]:,.0f} thousand bbl")
ax.set(title="Type curves (dots: data percentiles; lines: modified hyperbolic)",
       xlabel="months since peak", ylabel="oil rate, m³/d (log)"); ax.legend()
plt.tight_layout(); plt.savefig("../figs/fig05_type_curves.png", bbox_inches="tight"); plt.show()
pd.DataFrame(RESULTS["type_curve_params"]).T.round(3)

# %% [markdown]
# ## 6. Economics of the type well
#
# An after-tax, oil-only cash flow for one new well. Costs are anchored on public industry figures for
# Vaca Muerta: Aleph Energy (cited by El Economista, June 2025) puts a typical horizontal well at about
# **US$ 14 million** and lifting cost at about **US$ 5/bbl**, with a break-even near **US$ 45/bbl** for a
# 15 % return. The other inputs are labelled assumptions. They are the inputs to change first if this
# model is used for a real decision.
#
# | Input | Value | Basis |
# |---|---|---|
# | Realised oil price | US$ 63 / bbl, flat | close to WTI in mid-2025 (same article) |
# | Royalty | 12 % of revenue | standard provincial royalty |
# | Lifting cost | US$ 5 / bbl | Aleph Energy |
# | Transport and treatment | US$ 4 / bbl | assumption (well cost excludes pipelines and plants) |
# | Well cost (drill + complete), month 0 | US$ 14 million | Aleph Energy |
# | Income tax | 35 % on profit, well cost depreciated over 5 years | simplified: no loss carry-forward |
# | Discount rate | 10 % per year | industry convention (NPV10) |
# | Gas and abandonment | not included | |

# %%
BASE = dict(price=63.0, royalty=0.12, opex=5.0, transport=4.0, capex=14.0e6, tax=0.35, rate=0.10)
DEPR_MONTHS = 60

def economics(q_m3d, price, royalty, opex, transport, capex, tax, rate):
    oil_bbl = q_m3d * DAYS_PER_MONTH * BBL_PER_M3
    operating = oil_bbl * (price * (1 - royalty) - opex - transport)
    depreciation = np.where(np.arange(len(oil_bbl)) < DEPR_MONTHS, capex / DEPR_MONTHS, 0.0)
    taxes = tax * np.clip(operating - depreciation, 0, None)
    cf = np.concatenate([[-capex], operating - taxes])
    months = np.arange(len(cf))
    disc = (1 + rate) ** (-months / 12)
    npv = float(np.sum(cf * disc))
    cum = np.cumsum(cf)
    payback = int(np.argmax(cum > 0)) if (cum > 0).any() else None
    # monthly IRR by bisection, annualised
    lo, hi = -0.99, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        f = np.sum(cf / (1 + mid) ** months)
        lo, hi = (mid, hi) if f > 0 else (lo, mid)
    irr = (1 + mid) ** 12 - 1
    return dict(npv_musd=npv / 1e6, irr=irr, payback_months=payback, cf=cf)

eco = {k: economics(tc[k].to_numpy(), **BASE) for k in ["P90", "P50", "P10"]}
eco_table = pd.DataFrame({k: {"EUR (thousand bbl)": tc_eur[k], "NPV10 (US$ million)": v["npv_musd"],
                              "IRR": v["irr"], "Payback (months)": v["payback_months"]} for k, v in eco.items()}).T
RESULTS["economics"] = {k: {"npv10_musd": float(v["npv_musd"]), "irr": float(v["irr"]),
                            "payback_months": v["payback_months"]} for k, v in eco.items()}
eco_table.round(2)

# %%
# Break-even oil price for the P50 well: NPV10 = 0, and the price that gives a 15 % IRR
def breakeven(test):
    lo, hi = 0.0, 200.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if not test(economics(tc["P50"].to_numpy(), **{**BASE, "price": mid})) else (lo, mid)
    return mid
be_npv = breakeven(lambda e: e["npv_musd"] >= 0)
be_15 = breakeven(lambda e: e["irr"] >= 0.15)
RESULTS["breakeven_price_p50"] = float(be_npv)
RESULTS["breakeven_price_p50_irr15"] = float(be_15)
print(f"P50 break-even oil price: US$ {be_npv:.1f}/bbl (NPV10 = 0), US$ {be_15:.1f}/bbl for a 15 % IRR")

# Tornado: one input at a time, ±20 % (EUR swings to the P90 / P10 type curve)
base_npv = eco["P50"]["npv_musd"]
sens = []
for name, key in [("Oil price", "price"), ("Well cost", "capex"), ("Lifting + transport cost", None), ("Discount rate", "rate")]:
    if key is None:
        low = economics(tc["P50"].to_numpy(), **{**BASE, "opex": BASE["opex"] * 0.8, "transport": BASE["transport"] * 0.8})["npv_musd"]
        high = economics(tc["P50"].to_numpy(), **{**BASE, "opex": BASE["opex"] * 1.2, "transport": BASE["transport"] * 1.2})["npv_musd"]
    else:
        low = economics(tc["P50"].to_numpy(), **{**BASE, key: BASE[key] * 0.8})["npv_musd"]
        high = economics(tc["P50"].to_numpy(), **{**BASE, key: BASE[key] * 1.2})["npv_musd"]
    sens.append((name + " ±20 %", low, high))
sens.append(("Type curve P90 / P10", eco["P90"]["npv_musd"], eco["P10"]["npv_musd"]))
sens = pd.DataFrame(sens, columns=["input", "low_input", "high_input"])
sens["swing"] = (sens.high_input - sens.low_input).abs()
sens = sens.sort_values("swing")
RESULTS["tornado"] = sens.drop(columns="swing").round(2).to_dict(orient="records")

fig, ax = plt.subplots(figsize=(8, 3.6))
for i, r in enumerate(sens.itertuples()):
    lo_, hi_ = sorted([r.low_input, r.high_input])
    ax.barh(i, hi_ - lo_, left=lo_, color=BLUE, alpha=0.8)
ax.axvline(base_npv, color=ORANGE, ls="--", label=f"base NPV10 = US$ {base_npv:.1f} M")
ax.set_yticks(range(len(sens)), sens.input); ax.set_xlabel("NPV10, US$ million"); ax.legend(loc="lower right")
ax.set_title("Sensitivity of the P50 well NPV10 (after tax)")
plt.tight_layout(); plt.savefig("../figs/fig06_tornado.png", bbox_inches="tight"); plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, c in zip(["P10", "P50", "P90"], [BLUE, ORANGE, GREY]):
    ax.plot(np.cumsum(eco[k]["cf"])[:121] / 1e6, color=c, label=f"{k}: NPV10 US$ {eco[k]['npv_musd']:.1f} M")
ax.axhline(0, color="k", lw=0.8)
ax.set(title="Cumulative after-tax cash flow, undiscounted (first 10 years)", xlabel="months", ylabel="US$ million"); ax.legend()
plt.tight_layout(); plt.savefig("../figs/fig07_cumulative_cash_flow.png", bbox_inches="tight"); plt.show()

with open("../results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=float)

# %% [markdown]
# ## 7. Takeaways and limitations
#
# * The numbers for the backtest, EUR and economics are printed above and saved to `results.json`;
#   the README summarises them.
# * **Limitations:** calendar-day rates mix reservoir decline with operational effects (choke changes,
#   interference from new wells nearby); no normalisation by lateral length or completion size is
#   possible because the public dataset does not include them; oil-only economics with a flat price and simplified taxes.
# * **Next steps:** normalise by lateral length when completion data is available, model GOR and water
#   to value gas, and compare Arps with a data-driven model (e.g., gradient boosting on early-time features).
