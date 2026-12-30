# Data sources and transformations

[Paper, Section 3 and Table 1](../paper.pdf) · [Monthly estimation file](data_clean_monthly_final.csv) · [Reproduction instructions](../README.md)

The monthly CSV is the input to the replication code. Each row represents a calendar month. The original agency workbooks and screenshots are held separately. The links below point to source catalogues or series that may have been updated since collection.

| Variables in the CSV | Source and construction |
| --- | --- |
| `cpi_*_mm`, `cpi_*_idx` | [National Statistical Committee of the Kyrgyz Republic](https://stat.gov.kg/ru/statistics/ceny-i-tarify/), operational table 333, worksheet `с 2003_КИПЦ`, rows 10 and 12–15. Monthly ratios use the previous month as 100. Food includes non-alcoholic beverages. Non-food goods exclude services, alcohol and tobacco. |
| `usdkgs_avg`, `usdkgs_eop`, `rubkgs_avg`, `kztkgs_avg` | [National Bank of the Kyrgyz Republic, exchange rates](https://www.nbkr.kg/index1.jsp?item=1562&lang=RUS). Quotes are in soms per unit of foreign currency. Monthly means use calendar days. The month-end rate is the last effective quote. Daily direct RUB and KZT quotes begin in January 2012. |
| `remit_net_musd`, `remit_inflow_musd`, `remit_russia_musd` | [NBKR cross-border remittances](https://www.nbkr.kg/index1.jsp?item=1785&lang=ENG), worksheet `Лист1`, rows 4, 5, 8 and 15. Figures are in millions of US dollars. Net transfers equal inflows less outflows. The archived series ends in August 2026. Coverage expanded in 2022. |
| `fao_food`, `fao_cereals` | [FAO Food Price Index](https://www.fao.org/worldfoodsituation/foodpricesindex/en/), October 2026 workbook, nominal monthly indices, columns B and E of `Indices_Monthly`. The 2014–2016 average equals 100. |
| `brent` | [IMF via FRED, POILBREUSDM](https://fred.stlouisfed.org/series/POILBREUSDM). Monthly Brent crude price in US dollars per barrel, unadjusted, from the 30 October 2026 export. |
| `nbkr_weekly_yield_2010_2014`, `policy_rate` | [NBKR rate schedules](https://www.nbkr.kg/index1.jsp?item=123&lang=ENG). The analysis combines the historical series through February 2014 with the policy rate from March 2014. Daily effective rates are averaged within each month. |

## Details that affect replication

- **Price indices.** Start each chained series at 100 in December 2009. Multiply by each unrounded monthly ratio divided by 100, then round the chained levels to four decimals. Rebuilding the levels from the rounded CSV ratios can introduce small differences.
- **Exchange rates.** The preceding quote is carried forward on 2–3 and 9–10 January 2010 and 10–11 August 2013. The early ruble series divides daily KGS per USD by monthly RUB per USD, rounds each daily ratio to four decimals and averages to six decimals.
- **Ruble archive.** The 2010 inputs match the [2010 Myfin archive](https://myfin.by/currency/cb-rf-archive/usd/2010) with the averaging window shifted one day forward. The 2011 inputs match the calendar-month means in the [2011 Russian archive](https://ru.myfin.by/currency/cb-rf-archive/usd/2011). The original page used for the 2011 entries is uncertain. Section 3.3 reports the sensitivity check.
- **Interest rates.** The first monthly mean uses 13–31 January 2010. No earlier days were filled. The [change in the NBKR rate-setting procedure](https://www.nbkr.kg/newsout.jsp?item=31&lang=ENG&material=46187) took effect on 1 March 2014.
- **Sample.** September 2026 is retained in the monthly data and excluded before baseline lag construction. Differencing and lagging remove January and February 2010. The baseline estimation sample begins in March 2010.

The 2025 import shares in Section 2.1 come from the [NSC foreign trade tables](https://stat.gov.kg/ru/statistics/vneshneekonomicheskaya-deyatelnost/). In table 4.03.00.20, divide cells AI9, AI45 and AI79 by AI5 on sheet RUS. In table 4.03.00.08, divide AE9 by AE7. The first table groups imports by trading partner and the second by product.
