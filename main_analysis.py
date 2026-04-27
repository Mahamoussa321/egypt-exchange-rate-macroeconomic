"""
Main analysis script for the Egypt exchange-rate paper.

Clean GitHub structure:
    data.xlsx
    main_analysis.py
    README.md
    outputs/

This script creates:
    outputs/data/egypt_enhanced_2003_2024.xlsx
    outputs/data/egypt_enhanced_2003_2024.csv
    outputs/tables/descriptive_statistics.csv
    outputs/tables/correlation_matrix.csv
    outputs/tables/top_depreciation_years.csv
    outputs/tables/ols_hac_model_current_variables.csv
    outputs/tables/ols_hac_model_current_variables_summary.txt
    outputs/figures/fig01_exchange_rate.png
    outputs/figures/fig02_depreciation_rate.png
    outputs/figures/fig03_inflation.png
    outputs/figures/fig04_inflation_vs_depreciation.png
    outputs/figures/fig05_reserves_exchange_rate.png
    outputs/figures/fig06_current_account_exchange_rate.png
    outputs/figures/fig07_remittances.png
    outputs/figures/fig08_growth_depreciation.png
"""

from pathlib import Path
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm


# ============================================================
# 0. Paths
# ============================================================

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data.xlsx"
OUT = ROOT / "outputs"
DATA_OUT = OUT / "data"
TABLE_OUT = OUT / "tables"
FIG_OUT = OUT / "figures"

for p in [DATA_OUT, TABLE_OUT, FIG_OUT]:
    p.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(
        f"Cannot find {INPUT}. Put data.xlsx in the same folder as main_analysis.py."
    )


# ============================================================
# 1. Read and clean original Excel data
# ============================================================

base = pd.read_excel(INPUT)

base = base.rename(columns={
    base.columns[0]: "Year",
    "Exchange rate": "exchange_rate",
    "Economic Growth": "gdp_growth",
    "Inflation (cpi)": "inflation",
    "Budget deficit to GDP": "budget_deficit_gdp",
    "Trade (% of GDP)": "trade_gdp",
    "Forein investment inward to gdp": "fdi_gdp",
    "Foreign investment inward to gdp": "fdi_gdp",
    "Lending interest rate (%)": "lending_rate",
})

base["Year"] = pd.to_numeric(base["Year"], errors="coerce").astype("Int64")

for col in base.columns:
    if col != "Year":
        base[col] = pd.to_numeric(base[col], errors="coerce")

base = base[(base["Year"] >= 2003) & (base["Year"] <= 2024)].copy()
base = base.sort_values("Year").reset_index(drop=True)

# Main dependent variable: annual depreciation of the Egyptian pound.
base["depreciation_pct"] = 100 * np.log(base["exchange_rate"] / base["exchange_rate"].shift(1))

# Structural-break / shock dummies.
for year in [2003, 2011, 2016, 2017, 2022, 2023, 2024]:
    base[f"d{year}"] = (base["Year"] == year).astype(int)


# ============================================================
# 2. Add stronger official World Bank variables
# ============================================================

WB_INDICATORS = {
    "remittances_usd": "BX.TRF.PWKR.CD.DT",
    "remittances_gdp": "BX.TRF.PWKR.DT.GD.ZS",
    "current_account_usd": "BN.CAB.XOKA.CD",
    "reserves_usd": "FI.RES.TOTL.CD",
    "broad_money_growth": "FM.LBL.BMNY.ZG",
    "gdp_current_usd": "NY.GDP.MKTP.CD",
}


def fetch_wdi(country: str = "EGY", indicator: str = "PA.NUS.FCRF",
              start: int = 2003, end: int = 2024) -> pd.DataFrame:
    """Fetch one annual World Bank indicator."""
    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
    params = {"format": "json", "per_page": 20000, "date": f"{start}:{end}"}

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
    except Exception as exc:
        print(f"[WARNING] Could not download {indicator}: {exc}")
        return pd.DataFrame({"Year": [], indicator: []})

    out = pd.DataFrame({
        "Year": [int(row["date"]) for row in rows],
        indicator: [row.get("value") for row in rows],
    })
    return out.sort_values("Year")


extra = pd.DataFrame({"Year": base["Year"].astype(int).tolist()})

for name, code in WB_INDICATORS.items():
    series = fetch_wdi(indicator=code).rename(columns={code: name})
    extra = extra.merge(series, on="Year", how="left")

if {"current_account_usd", "gdp_current_usd"}.issubset(extra.columns):
    extra["current_account_gdp"] = 100 * extra["current_account_usd"] / extra["gdp_current_usd"]

if {"reserves_usd", "gdp_current_usd"}.issubset(extra.columns):
    extra["reserves_gdp"] = 100 * extra["reserves_usd"] / extra["gdp_current_usd"]

df = base.merge(extra, on="Year", how="left")

# Backup remittance values from the manuscript appendix, used only when the
# World Bank remittance series is missing in the downloaded file.
remit_billions = {
    2003: 3.6, 2004: 3.9, 2005: 5.4, 2006: 5.5, 2007: 7.0, 2008: 9.3,
    2009: 8.2, 2010: 10.5, 2011: 13.1, 2012: 18.4, 2013: 19.3, 2014: 30.4,
    2015: 21.9, 2016: 16.8, 2017: 21.8, 2018: 26.5, 2019: 25.1, 2020: 27.7,
    2021: 30.9, 2022: 31.4, 2023: 21.8,
}
df["remittances_usd_billion"] = df["Year"].map(remit_billions)

# If World Bank remittance values are available, use them. Otherwise use manuscript values.
df["remittances_usd_billion_final"] = df["remittances_usd"] / 1e9
df["remittances_usd_billion_final"] = df["remittances_usd_billion_final"].fillna(
    df["remittances_usd_billion"]
)

if "gdp_current_usd" in df.columns:
    df["remittances_gdp_final"] = (
        df["remittances_usd_billion_final"] * 1e9 / df["gdp_current_usd"] * 100
    )


# ============================================================
# 3. Save enhanced data and tables
# ============================================================

df.to_excel(DATA_OUT / "egypt_enhanced_2003_2024.xlsx", index=False)
df.to_csv(DATA_OUT / "egypt_enhanced_2003_2024.csv", index=False)

numeric_cols = [
    col for col in df.columns
    if col != "Year" and pd.api.types.is_numeric_dtype(df[col])
]

df[numeric_cols].describe().T.to_csv(TABLE_OUT / "descriptive_statistics.csv")

corr_cols = [
    "depreciation_pct",
    "inflation",
    "lending_rate",
    "gdp_growth",
    "fdi_gdp",
    "trade_gdp",
    "budget_deficit_gdp",
    "remittances_gdp_final",
    "current_account_gdp",
    "reserves_gdp",
    "broad_money_growth",
]
corr_cols = [col for col in corr_cols if col in df.columns]
df[corr_cols].corr().to_csv(TABLE_OUT / "correlation_matrix.csv")

top_dep = (
    df.dropna(subset=["depreciation_pct"])
      .sort_values("depreciation_pct", ascending=False)
      .head(10)
)

top_cols = [
    "Year", "exchange_rate", "depreciation_pct", "inflation", "lending_rate",
    "gdp_growth", "fdi_gdp", "trade_gdp", "budget_deficit_gdp",
    "current_account_gdp", "reserves_gdp",
]
top_cols = [col for col in top_cols if col in top_dep.columns]
top_dep[top_cols].to_csv(TABLE_OUT / "top_depreciation_years.csv", index=False)


# ============================================================
# 4. OLS model with HAC robust standard errors
# ============================================================

model_vars = [
    "inflation",
    "lending_rate",
    "gdp_growth",
    "fdi_gdp",
    "trade_gdp",
    "budget_deficit_gdp",
]

model_data = df.dropna(subset=["depreciation_pct"] + model_vars).copy()

if len(model_data) >= len(model_vars) + 5:
    y = model_data["depreciation_pct"]
    X = sm.add_constant(model_data[model_vars])
    result = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 1})

    reg_table = pd.DataFrame({
        "variable": result.params.index,
        "coefficient": result.params.values,
        "robust_se": result.bse.values,
        "p_value": result.pvalues.values,
    })
    reg_table.to_csv(TABLE_OUT / "ols_hac_model_current_variables.csv", index=False)

    with open(TABLE_OUT / "ols_hac_model_current_variables_summary.txt", "w", encoding="utf-8") as file:
        file.write(str(result.summary()))
else:
    print("[WARNING] Not enough observations for the OLS-HAC model.")


# ============================================================
# 5. Caption-ready publication figures
#    No titles are included because captions will be added in the paper.
#    Only one image format is saved: PNG.
# ============================================================

NAVY = "#17324D"
BLUE = "#1F77B4"
TEAL = "#00A6A6"
ORANGE = "#F28E2B"
RED = "#D64F4F"
PURPLE = "#7B61FF"
GREEN = "#2CA02C"
GRAY = "#6B7280"
EVENT_SHADE = "#F1F5F9"
EVENT_LINE = "#475569"


def clean_axes(ax, xlabel="Year", ylabel=None):
    """Clean academic styling, with no title."""
    ax.set_xlabel(xlabel, fontsize=13, color=NAVY, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=13, color=NAVY, labelpad=8)

    ax.grid(True, axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.5, alpha=0.18)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.tick_params(axis="both", labelsize=11, colors=NAVY)
    return ax


def add_event_bands(ax, years=(2011, 2016, 2022, 2023, 2024), annotate=True):
    """Light event bands for major macroeconomic/devaluation years."""
    ymin, ymax = ax.get_ylim()

    for year in years:
        ax.axvspan(year - 0.15, year + 0.15, color=EVENT_SHADE, alpha=0.9, zorder=0)
        ax.axvline(year, color=EVENT_LINE, linestyle="--", linewidth=0.9, alpha=0.8, zorder=1)

    if annotate:
        labels = {
            2011: "2011",
            2016: "2016",
            2022: "2022",
            2023: "2023",
            2024: "2024",
        }
        for year in years:
            ax.text(
                year,
                ymin + (ymax - ymin) * 0.96,
                labels.get(year, str(year)),
                rotation=90,
                va="top",
                ha="right",
                fontsize=8.8,
                color=EVENT_LINE,
            )


def save_png(name):
    plt.tight_layout()
    plt.savefig(FIG_OUT / name, dpi=450, bbox_inches="tight")
    plt.close()


dep = df.dropna(subset=["depreciation_pct"]).copy()

# Figure 1: Exchange rate
fig, ax = plt.subplots(figsize=(10.5, 6.1))
ax.plot(
    df["Year"], df["exchange_rate"],
    color=BLUE, linewidth=3.0, marker="o", markersize=6.5,
    markerfacecolor="white", markeredgewidth=2.0
)
ax.fill_between(df["Year"], df["exchange_rate"], color=BLUE, alpha=0.10)
clean_axes(ax, ylabel="EGP per U.S. dollar")
ax.set_xlim(2002.7, 2024.4)
ax.set_ylim(bottom=0)
for year in [2016, 2017, 2022, 2023, 2024]:
    row = df[df["Year"] == year]
    if len(row):
        ax.annotate(
            f"{row['exchange_rate'].iloc[0]:.1f}",
            xy=(row["Year"].iloc[0], row["exchange_rate"].iloc[0]),
            xytext=(4, 8),
            textcoords="offset points",
            fontsize=9.5,
            color=NAVY,
            weight="bold",
        )
add_event_bands(ax)
save_png("fig01_exchange_rate.png")

# Figure 2: Depreciation rate
fig, ax = plt.subplots(figsize=(10.5, 6.1))
colors = np.where(dep["depreciation_pct"] >= 0, ORANGE, TEAL)
ax.bar(
    dep["Year"], dep["depreciation_pct"],
    color=colors, width=0.72, alpha=0.92,
    edgecolor="white", linewidth=0.6
)
ax.axhline(0, color=NAVY, linewidth=1.2)
clean_axes(ax, ylabel="Log change (%)")
ax.set_xlim(2003.4, 2024.6)
for year in [2016, 2017, 2022, 2023, 2024]:
    row = dep[dep["Year"] == year]
    if len(row):
        y_value = row["depreciation_pct"].iloc[0]
        ax.annotate(
            f"{y_value:.1f}",
            xy=(row["Year"].iloc[0], y_value),
            xytext=(0, 8 if y_value >= 0 else -14),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=NAVY,
            weight="bold",
        )
add_event_bands(ax)
save_png("fig02_depreciation_rate.png")

# Figure 3: Inflation
fig, ax = plt.subplots(figsize=(10.5, 6.1))
ax.plot(
    df["Year"], df["inflation"],
    color=RED, linewidth=3.0, marker="o", markersize=6.5,
    markerfacecolor="white", markeredgewidth=2.0
)
ax.fill_between(df["Year"], df["inflation"], color=RED, alpha=0.10)
clean_axes(ax, ylabel="Annual CPI inflation (%)")
ax.set_xlim(2002.7, 2024.4)
ax.set_ylim(bottom=0)
for year in [2017, 2023, 2024]:
    row = df[df["Year"] == year]
    if len(row):
        ax.annotate(
            f"{row['inflation'].iloc[0]:.1f}%",
            xy=(row["Year"].iloc[0], row["inflation"].iloc[0]),
            xytext=(5, 8),
            textcoords="offset points",
            fontsize=9.5,
            color=NAVY,
            weight="bold",
        )
add_event_bands(ax)
save_png("fig03_inflation.png")

# Figure 4: Inflation vs depreciation
scatter_data = dep.dropna(subset=["inflation"]).copy()
fig, ax = plt.subplots(figsize=(9.4, 6.2))
major_years = scatter_data["Year"].isin([2016, 2017, 2022, 2023, 2024])

ax.scatter(
    scatter_data.loc[~major_years, "depreciation_pct"],
    scatter_data.loc[~major_years, "inflation"],
    s=75, color=TEAL, alpha=0.78,
    edgecolor="white", linewidth=0.8, label="Other years"
)
ax.scatter(
    scatter_data.loc[major_years, "depreciation_pct"],
    scatter_data.loc[major_years, "inflation"],
    s=125, color=ORANGE, alpha=0.95,
    edgecolor=NAVY, linewidth=0.8, label="Major depreciation years"
)

x = scatter_data["depreciation_pct"].to_numpy()
y = scatter_data["inflation"].to_numpy()
if len(scatter_data) > 2:
    slope, intercept = np.polyfit(x, y, 1)
    x_grid = np.linspace(x.min(), x.max(), 120)
    ax.plot(x_grid, slope * x_grid + intercept, color=NAVY, linewidth=2.2, label="Fitted line")

clean_axes(
    ax,
    xlabel="Exchange-rate depreciation, log change (%)",
    ylabel="Annual CPI inflation (%)",
)

for year in [2016, 2017, 2022, 2023, 2024]:
    row = scatter_data[scatter_data["Year"] == year]
    if len(row):
        ax.annotate(
            str(year),
            xy=(row["depreciation_pct"].iloc[0], row["inflation"].iloc[0]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=10,
            color=NAVY,
            weight="bold",
        )

ax.legend(frameon=False, fontsize=10, loc="upper left")
save_png("fig04_inflation_vs_depreciation.png")

# Figure 5: Reserves and exchange rate
if {"reserves_gdp", "exchange_rate"}.issubset(df.columns):
    fig, ax1 = plt.subplots(figsize=(10.5, 6.1))
    line1, = ax1.plot(
        df["Year"], df["reserves_gdp"],
        color=GREEN, linewidth=2.8, marker="o", markersize=5.8,
        markerfacecolor="white", markeredgewidth=1.8,
        label="Reserves (% of GDP)"
    )
    ax1.fill_between(df["Year"], df["reserves_gdp"], color=GREEN, alpha=0.09)
    clean_axes(ax1, ylabel="International reserves (% of GDP)")
    ax1.set_xlim(2002.7, 2024.4)

    ax2 = ax1.twinx()
    line2, = ax2.plot(
        df["Year"], df["exchange_rate"],
        color=PURPLE, linewidth=2.4, marker="s", markersize=5.3,
        markerfacecolor="white", markeredgewidth=1.6,
        label="Exchange rate"
    )
    ax2.set_ylabel("EGP per U.S. dollar", fontsize=13, color=NAVY, labelpad=8)
    ax2.tick_params(axis="y", labelsize=11, colors=NAVY)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#CBD5E1")

    ax1.legend([line1, line2], [line1.get_label(), line2.get_label()],
               frameon=False, fontsize=10, loc="upper right")
    add_event_bands(ax1)
    save_png("fig05_reserves_exchange_rate.png")

# Figure 6: Current account and exchange rate
if {"current_account_gdp", "exchange_rate"}.issubset(df.columns):
    fig, ax1 = plt.subplots(figsize=(10.5, 6.1))
    line1, = ax1.plot(
        df["Year"], df["current_account_gdp"],
        color=RED, linewidth=2.8, marker="o", markersize=5.8,
        markerfacecolor="white", markeredgewidth=1.8,
        label="Current account (% of GDP)"
    )
    ax1.axhline(0, color=NAVY, linewidth=1.2)
    clean_axes(ax1, ylabel="Current account balance (% of GDP)")
    ax1.set_xlim(2002.7, 2024.4)

    ax2 = ax1.twinx()
    line2, = ax2.plot(
        df["Year"], df["exchange_rate"],
        color=BLUE, linewidth=2.4, marker="s", markersize=5.3,
        markerfacecolor="white", markeredgewidth=1.6,
        label="Exchange rate"
    )
    ax2.set_ylabel("EGP per U.S. dollar", fontsize=13, color=NAVY, labelpad=8)
    ax2.tick_params(axis="y", labelsize=11, colors=NAVY)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#CBD5E1")

    ax1.legend([line1, line2], [line1.get_label(), line2.get_label()],
               frameon=False, fontsize=10, loc="lower left")
    add_event_bands(ax1)
    save_png("fig06_current_account_exchange_rate.png")

# Figure 7: Remittances
rem = df.dropna(subset=["remittances_usd_billion_final"]).copy()
if len(rem):
    fig, ax = plt.subplots(figsize=(10.5, 6.1))
    ax.plot(
        rem["Year"], rem["remittances_usd_billion_final"],
        color=PURPLE, linewidth=3.0, marker="o", markersize=6.5,
        markerfacecolor="white", markeredgewidth=2.0
    )
    ax.fill_between(
        rem["Year"], rem["remittances_usd_billion_final"],
        color=PURPLE, alpha=0.10
    )
    clean_axes(ax, ylabel="USD billion")
    ax.set_xlim(2002.7, 2023.3)
    ax.set_ylim(bottom=0)

    for year in [2014, 2022, 2023]:
        row = rem[rem["Year"] == year]
        if len(row):
            ax.annotate(
                f"{row['remittances_usd_billion_final'].iloc[0]:.1f}",
                xy=(row["Year"].iloc[0], row["remittances_usd_billion_final"].iloc[0]),
                xytext=(5, 8),
                textcoords="offset points",
                fontsize=9.5,
                color=NAVY,
                weight="bold",
            )

    add_event_bands(ax, years=(2011, 2016, 2022, 2023))
    save_png("fig07_remittances.png")

# Figure 8: GDP growth and depreciation
if {"gdp_growth", "depreciation_pct"}.issubset(df.columns):
    fig, ax1 = plt.subplots(figsize=(10.5, 6.1))
    line1, = ax1.plot(
        df["Year"], df["gdp_growth"],
        color=GREEN, linewidth=2.8, marker="o", markersize=5.8,
        markerfacecolor="white", markeredgewidth=1.8,
        label="GDP growth"
    )
    clean_axes(ax1, ylabel="GDP growth (%)")
    ax1.set_xlim(2003.5, 2024.4)

    ax2 = ax1.twinx()
    line2, = ax2.plot(
        dep["Year"], dep["depreciation_pct"],
        color=ORANGE, linewidth=2.4, marker="s", markersize=5.3,
        markerfacecolor="white", markeredgewidth=1.6,
        label="Depreciation"
    )
    ax2.axhline(0, color=NAVY, linewidth=1.0, alpha=0.8)
    ax2.set_ylabel("Exchange-rate depreciation, log change (%)",
                   fontsize=13, color=NAVY, labelpad=8)
    ax2.tick_params(axis="y", labelsize=11, colors=NAVY)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#CBD5E1")

    ax1.legend([line1, line2], [line1.get_label(), line2.get_label()],
               frameon=False, fontsize=10, loc="upper left")
    add_event_bands(ax1)
    save_png("fig08_growth_depreciation.png")


print("DONE.")
print(f"Clean outputs saved to: {OUT}")
print(f"Figures saved to: {FIG_OUT}")
print("Only PNG figures were saved.")
