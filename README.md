# Exchange rate pass-through to food prices in Kyrgyzstan

**Amir Erjan** · Working paper · December 2026

[Read the paper (PDF)](paper.pdf) · [Monthly data](replication/data_clean_monthly_final.csv) · [Python code](replication/replicate.py) · [Results for all 23 specifications](replication/nardl_audited_output/summary_all_specs.csv)

Do food prices in Kyrgyzstan rise more when the som weakens than they fall when it strengthens by the same amount?

The estimates show a short-run response in both directions. A 1% depreciation of the som against the US dollar is associated with a **0.18% increase** in the food consumer price index (CPI) in the same month. A 1% appreciation is associated with a **0.21% decrease**. The difference is too imprecisely estimated to conclude that one response is stronger.

## Main findings

| Change in the som against the US dollar | Same-month change in food CPI | Cumulative change by month 12 |
| --- | ---: | ---: |
| 1% depreciation | +0.18% | +0.37% |
| 1% appreciation | −0.21% | −0.42% |

These are approximate conditional associations from the baseline short-run model. USD/KGS measures soms per US dollar, so a rise in the quoted rate means the som has depreciated.

![Figure 2. Cumulative food CPI elasticities for depreciation and appreciation, and the difference between them with a pointwise 90% interval.](replication/fig_multipliers_sr_food.png)

*Figure 2 from the paper. The left panel shows slopes on signed exchange rate changes. A positive appreciation slope multiplied by a negative exchange rate change implies a fall in prices. The right panel shows the depreciation slope minus the appreciation slope.*

- **Asymmetry.** The baseline Wald test gives *p* = 0.830 for equality of the short-run coefficient sums. All 22 asymmetric specifications fail to reject equality at 5%. The baseline 12-month slope difference is −0.055, with a 90% interval of [−0.509, 0.373]. This leaves room for economically meaningful asymmetry in either direction.
- **Long-run relationship.** The baseline bounds statistic (*F* = 1.62) falls below the 5% lower bound of 2.62. The main conclusions therefore rely on a separate short-run model in differences.
- **Food versus non-food goods.** The estimated slopes are larger for food. Neither impact slope in the relative-price model is statistically significant, so the evidence for a difference remains inconclusive.

## Data and research design

The [dataset](replication/data_clean_monthly_final.csv) contains **201 months**, from January 2010 through September 2026. The baseline regressions use **198 observations**, from March 2010 through August 2026. The remittance series ends in August 2026, and differencing and lagging use the first two months.

The nonlinear autoregressive distributed lag (NARDL) model separates cumulative increases and decreases in log USD/KGS. Baseline controls include the ruble exchange rate, net remittances, the FAO Food Price Index, seasonal indicators and four event windows. The analysis covers four main models, 18 robustness checks and one symmetric benchmark.

[Data sources and transformations](replication/sources.md) · [Specification curve](replication/fig_spec_curve.png) · [Diagnostics](replication/checks/diagnostics.csv) · [Conditional bootstrap results](replication/checks/bounds.csv)

## Reproduce the results

Download the repository using **Code → Download ZIP** and extract it, or clone it. Use Python 3.12 in a fresh virtual environment. From the repository root, run the following commands.

```sh
cd replication
python -m pip install -r requirements.txt
python compare.py
```

This checks selected manuscript values, tables and four embedded figures against the supplied results. The [comparison file](replication/checks/comparison.csv) records 1,467 checks. A successful run shows equal counts in the two summary columns and an empty list of mismatches.

To re-estimate all models, regenerate the figures and rerun the comparison, use the same directory.

```sh
python replicate.py
```

For an additional check of 110 Wald restrictions using statsmodels, run `python independent_wald.py`.

The full run overwrites generated outputs. Use a fresh copy if you want to preserve the supplied files. The entry point is `replicate.py`, which applies the RESET and unit-leverage handling described in the paper. The repository includes the outputs needed for the manuscript checks. The full run also generates the individual regression files for the robustness models.

The comparison checks PNG files byte for byte. Different fonts, plotting libraries or renderers can change the image hashes. The reference run used Python 3.12, Matplotlib with the Agg backend, DejaVu Sans and single-threaded OpenBLAS. Some code comments and the detailed console report are in Russian.

## Suggested citation

Amir Erjan (2026). *Is Exchange Rate Pass-Through to Food Prices in Kyrgyzstan Asymmetric? Evidence from a Nonlinear ARDL Model, 2010–2026.* Working paper.
