# Production Forecasting with Decline Curve Analysis: Vaca Muerta Shale Oil

Forecast oil production and estimated ultimate recovery (EUR) for **641 horizontal shale oil wells** in Argentina's Vaca Muerta formation, **backtest the forecasts on unseen months**, build **P10/P50/P90 type curves** and turn the type well into an **after-tax economic model** (cash flow, NPV, IRR, break-even) with an interactive sensitivity dashboard.

**Stack:** Python · pandas · NumPy · SciPy (curve fitting) · DuckDB (Parquet extraction) · matplotlib · Plotly.js dashboard

## Key results

| | |
|---|---|
| Data QC | 900 wells and 57,667 well-months checked; 249 gas-window wells removed; 6,890 shut-in and 4,415 partial months excluded from fitting |
| Forecast backtest (fit on months 1–24, predict months 25–36, 593 wells) | Median absolute error **23 %** vs **36 %** for a flat-rate baseline; median bias **0 %** vs **+30 %**; portfolio total within **±3.5 %** (95 % bootstrap interval) |
| EUR per well, 30 years | P90 **411**, P50 **825**, P10 **1,470** thousand bbl |
| Type curves | P50: qi = 167 m³/d, b = 1.30, with an 8 %/year terminal decline |
| P50 type-well economics (after tax, costs anchored on 2025 industry estimates) | NPV10 **US$ 6.6 M**, IRR **28 %**, payback **34 months**; break-even **US$ 44/bbl** (NPV10 = 0) and **US$ 50/bbl** for a 15 % IRR |
| Biggest value driver | Well quality: a P90 well loses money (NPV10 −US$ 4.0 M) while a P10 well makes US$ 21.7 M, a wider swing than ±20 % in price or cost |

![Type curves](figs/fig05_type_curves.png)

## 1. Problem

Planning a drilling program needs three numbers for each new well: how fast it will produce, how much it will produce over its life, and whether it pays back. Decline curve analysis (Arps, 1945) is still the industry's first tool for this. The question this project asks is practical: **how much can you trust a decline forecast made after two years of production?**

## 2. Data

Monthly production by well from Argentina's **Secretaría de Energía** (Capítulo IV open data), read from the public [`petrodb`](https://github.com/oskrgab/volve-db) Parquet mirror with DuckDB. Scope: Vaca Muerta formation (`VMUT`), shale resource, first oil between 2018 and 2022, so every well has at least 36 months of history (data through December 2025).

| File | Content |
|---|---|
| `data/vaca_muerta_wells.csv` | 900 wells: code, operator, area, field, first-oil month |
| `data/vaca_muerta_monthly_production.parquet` | 57,667 well-months: oil (m³), gas (Mm³), water (m³), effective days on production |
| `data/well_fits_eur.csv` | Output: Arps parameters and EUR per well |
| `data/type_curves_m3d.csv` | Output: P10/P50/P90 type curves, 30 years monthly |

## 3. Data quality control

- Checked missing and negative volumes and effective production time above the days in the month.
- Dropped months before first oil; flagged **shut-in months** (no oil) and **partial months** (on line less than half the month). These keep their volumes but are excluded from fitting, because low rates caused by downtime are not reservoir decline.
- Kept only **oil-window wells** (first-year gas-oil ratio below 1,000 m³/m³) so oil declines are comparable.

![QC](figs/fig01_qc_gor_and_median_rate.png)

## 4. Method

1. **Fit from peak.** Shale wells ramp up while they clean up, so each fit starts at the peak month.
2. **Arps hyperbolic** fitted by least squares on log-rate (so the first months do not dominate), with `b` bounded to [0.01, 2]. The median well has b = 1.14, typical of long transient linear flow in shale.
3. **Modified hyperbolic for long-term forecasts:** switch to exponential decline at 8 %/year, because a pure hyperbolic with b ≥ 1 gives an unbounded EUR.
4. **Backtest:** fit on months 1–24 only, predict cumulative oil for months 25–36 and compare with actual production; baseline = holding the month 22–24 rate flat.
5. **EUR:** produced to date + forecast to 30 years or an economic limit of 1 m³/d.
6. **Type curves:** align wells on the peak month, take the 10th/50th/90th percentile rate each month, and fit each percentile curve.
7. **Economics:** monthly after-tax cash flow for one well; NPV10, IRR, payback, break-even price and a one-at-a-time sensitivity (tornado).

![Example fit](figs/fig02_example_fit.png)

## 5. Results

### Backtest

| Forecast made at month 24 | Median abs. error | Median bias | Wells within ±20 % | Portfolio error |
|---|---|---|---|---|
| **Arps hyperbolic** | **23.5 %** | **+0.4 %** | **44 %** | **+0.1 %** (95 % interval −3.5 % to +3.6 %) |
| Naive flat rate | 35.9 % | +29.8 % | 24 % | +30.0 % |

The flat-rate extrapolation systematically over-forecasts because it ignores decline. Arps is unbiased at portfolio level, which is what matters for a field-level plan: the +0.1 % on this sample is partly luck, and resampling the wells puts the realistic portfolio error within about ±3.5 %. Individual wells still carry ±20–25 % error, mostly from operational events (shut-ins, nearby new wells) that no decline model can see.

![Backtest](figs/fig03_backtest_errors.png)

### EUR and type curves

![EUR](figs/fig04_eur_distribution.png)

The well-level EUR percentiles (411 / 825 / 1,470 thousand bbl) and the type-curve EURs (396 / 909 / 1,768) differ slightly because a type curve built from monthly percentiles is not the same as the percentile of each well's EUR; both are reported.

### Economics of a new well

| Input | Value | Basis |
|---|---|---|
| Realised oil price | US$ 63/bbl, flat | close to WTI in mid-2025 |
| Royalty | 12 % | standard provincial royalty |
| Lifting cost | US$ 5/bbl | Aleph Energy estimate, 2025 [1] |
| Transport and treatment | US$ 4/bbl | assumption (well cost excludes pipelines and plants) |
| Well cost | US$ 14 M at month 0 | Aleph Energy estimate, 2025 [1] |
| Income tax | 35 %, well cost depreciated over 5 years | simplified, no loss carry-forward |
| Discount rate | 10 %/year | NPV10 convention |

| Type well | EUR (thousand bbl) | NPV10 (US$ M) | IRR | Payback |
|---|---|---|---|---|
| P90 | 396 | −4.0 | 1 % | 20 years |
| **P50** | **909** | **6.6** | **28 %** | **34 months** |
| P10 | 1,768 | 21.7 | 85 % | 15 months |

The P50 break-even (US$ 50/bbl for a 15 % return) is in line with the roughly US$ 45/bbl that industry analysts publish for a typical Vaca Muerta well [1], which is a useful sanity check on the type curve and the cost inputs.

![Tornado](figs/fig06_tornado.png)

Well quality dominates value: the spread between a P90 and a P10 well is larger than any ±20 % change in price, cost or discount rate, and a P90 well does not pay back its cost. In a development plan, where to drill and how to complete the well matter more than a few dollars per barrel.

## 6. Interactive dashboard

`dashboard/index.html` is a self-contained page: choose the type curve and move oil price, royalty, lifting and transport cost, well cost, income tax and discount rate; NPV, IRR, payback, break-even price and the cash-flow curve update instantly. Open it in a browser after cloning, or rebuild it with `python src/build_dashboard.py`.

![Dashboard](figs/dashboard.png)

## 7. Limitations and next steps

- Calendar-day rates mix reservoir decline with operations (choke changes, shut-ins, interference from new wells nearby).
- The public dataset has no lateral length or completion size, so wells cannot be normalised per meter of lateral; that would narrow the P10–P90 spread.
- Economics are oil-only with a flat price and simplified taxes; gas revenue, export duties and abandonment are not included.
- Next: normalise by lateral length when completion data is available, model GOR and water to value gas, and compare Arps with a machine-learning model trained on early-time features.

## Repository structure

```
├── notebooks/production_forecasting_dca.ipynb   full analysis (also as .py, jupytext percent format)
├── src/dca.py                 Arps models and fitting
├── src/build_dashboard.py     builds dashboard/index.html from the results
├── dashboard/index.html       interactive economics dashboard
├── data/                      extracted inputs and model outputs
├── figs/                      figures used in this README
└── results.json               all reported numbers
```

## Reproduce

```bash
pip install -r requirements.txt
cd notebooks && jupyter nbconvert --to notebook --execute --inplace production_forecasting_dca.ipynb
cd .. && python src/build_dashboard.py
```

## References

- J. J. Arps, "Analysis of Decline Curves," *Transactions of the AIME*, vol. 160, 1945.
- Secretaría de Energía de Argentina, *Producción de pozos de gas y petróleo (Capítulo IV)*, datos abiertos.
- `petrodb` open Parquet mirror: https://github.com/oskrgab/volve-db
- [1] El Economista, "Vaca Muerta bajo la lupa: revelan el precio mínimo para no perder plata" (Aleph Energy estimates), June 2025: https://eleconomista.com.ar/energia/vaca-muerta-lupa-revelan-precio-minimo-perder-plata-n85612

**Author:** Carlos Eduardo López Urbais
