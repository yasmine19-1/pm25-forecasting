"""Member 1: data checks on the teacher's shared dataset (recommendation steps 1-4).

Development rows only (the final test period stays locked). Descriptive only:
nothing is removed, imputed or changed.

    python -m src.m1_shared_summary

Writes results/<GROUP_CODE>/parts/m1_*.csv, m1_shared_summary_notes.md and
results/<GROUP_CODE>/figures/m1_*.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config, data

VARIABLES = [config.TARGET] + data.PREDICTORS
MEANING = {
    "date": ("Observation day", "temporal"), "station_id": ("Station series (name + id)", "spatial"),
    "sensor_name": ("Station name", "categorical"), "gee_id": ("Earth Engine point id", "categorical"),
    "lat": ("Latitude (degrees)", "spatial"), "lon": ("Longitude (degrees)", "spatial"),
    "pm25": ("Daily surface PM2.5, ug/m3 (target)", "numerical"),
    "temperature_celsius": ("Air temperature, C", "numerical"), "pressure_mb": ("Pressure, hPa", "numerical"),
    "wind_u": ("East-west wind component", "numerical"), "wind_v": ("North-south wind component", "numerical"),
    "no2": ("Sentinel-5P NO2 column", "numerical"), "co": ("Sentinel-5P CO column", "numerical"),
    "o3": ("Sentinel-5P O3 column", "numerical"), "aod": ("Aerosol optical depth", "numerical"),
    "row_id": ("Row position (bookkeeping)", "categorical"), "fold": ("Temporal fold number", "categorical"),
    "set": ("Shared split label", "categorical"),
}


def variables_table(df):
    return pd.DataFrame([{"variable": c, "meaning": MEANING.get(c, ("", ""))[0],
                          "kind": MEANING.get(c, ("", ""))[1], "dtype": str(df[c].dtype),
                          "n_unique": df[c].nunique()} for c in df.columns])


def missing_overall(df):
    n = df[VARIABLES].isna().sum()
    return pd.DataFrame({"variable": n.index, "n_missing": n.values,
                         "pct_missing": (100 * n / len(df)).round(2).values})


def missing_by(df, key):
    """Percentage of missing values of each variable inside each group, with the group size."""
    out = (df[VARIABLES].isna().groupby(key).mean() * 100).round(2)
    out.insert(0, "n_rows", df.groupby(key).size())
    return out.reset_index()


def continuity(df):
    rows = []
    for station, g in df.groupby("station_id", sort=True):
        dates = g["date"].drop_duplicates().sort_values()
        span = (dates.iloc[-1] - dates.iloc[0]).days + 1
        gaps = dates.diff().dt.days.dropna() - 1
        rows.append({"station_id": station, "first": dates.iloc[0].date(), "last": dates.iloc[-1].date(),
                     "observed_days": len(dates), "calendar_days": span,
                     "coverage_pct": round(100 * len(dates) / span, 1),
                     "longest_gap_days": int(gaps.max()) if len(gaps) else 0,
                     "lat": g["lat"].iloc[0], "lon": g["lon"].iloc[0],
                     "n_coordinates": len(g[["lat", "lon"]].drop_duplicates())})
    return pd.DataFrame(rows)


def outlier_flags(df):
    """IQR (1.5 x), |z| > 3 per variable, and Isolation Forest on the complete rows."""
    flags, rows = {}, []
    for c in VARIABLES:
        x = df[c]
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
        z = ((x - x.mean()) / x.std()).abs() > 3
        flags[c] = (iqr, z)
        rows.append({"variable": c, "iqr": int(iqr.sum()), "zscore": int(z.sum()),
                     "both": int((iqr & z).sum())})
    complete = df[VARIABLES].dropna()
    forest = pd.Series(False, index=df.index)
    if len(complete) > 10:
        model = IsolationForest(contamination=0.01, random_state=config.SEED)
        forest.loc[complete.index] = model.fit_predict(complete) == -1
    return pd.DataFrame(rows), flags["pm25"], forest, len(complete)


def station_stats(df):
    out = df.groupby("station_id")[config.TARGET].agg(["size", "mean", "median", "std", "max"])
    med = out["median"]
    mad = (med - med.median()).abs().median()
    out["unusual_median"] = (0.6745 * (med - med.median()).abs() / mad > 3.5) if mad else False
    return out.round(2).reset_index()


def figure(table, label, path):
    values = table.set_index(table.columns[0])[VARIABLES].T
    fig, ax = plt.subplots(figsize=(max(8, 0.18 * values.shape[1]), 4.5))
    image = ax.imshow(values, aspect="auto", vmin=0, vmax=100, cmap="viridis")
    ax.set_yticks(range(len(values)), values.index)
    step = max(1, values.shape[1] // 40)
    ax.set_xticks(range(0, values.shape[1], step), values.columns[::step], rotation=90, fontsize=6)
    ax.set_title(f"Missing values (%) by {label}, development rows")
    fig.colorbar(image, ax=ax, label="%")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def md_table(table):
    head = "| " + " | ".join(map(str, table.columns)) + " |"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in table.itertuples(index=False)]
    return [head, "|" + " --- |" * len(table.columns), *rows]


def consistency(df, parts, figures, iqr, z, forest, flagged):
    """Extra results for steps 1, 3 and 4: environment by station and time, graphs."""
    stations = df.groupby("station_id")[VARIABLES].median()
    mad = (stations - stations.median()).abs().median()
    score = 0.6745 * (stations - stations.median()).abs() / mad.replace(0, np.nan)
    month = df["date"].dt.to_period("M")
    monthly = df.groupby(month)[VARIABLES].median()
    # a month is compared with the same calendar month of the other years
    calendar = monthly.index.month
    centre = monthly.groupby(calendar).transform("median")
    spread = (monthly - centre).abs().median()
    enough = monthly.groupby(calendar).transform("count") >= 3
    period = (0.6745 * (monthly - centre).abs() / spread.replace(0, np.nan)).where(enough)
    summary, periods = [], []
    for c in VARIABLES:
        summary.append({"variable": c, "station_median_min": round(stations[c].min(), 6),
                        "station_median_max": round(stations[c].max(), 6),
                        "unusual_stations": "; ".join(score.index[score[c] > 3.5]) or "none",
                        "unusual_months": int((period[c] > 3.5).sum())})
        periods += [{"variable": c, "year_month": str(m), "median": monthly.loc[m, c],
                     "usual_median": centre.loc[m, c], "robust_z": round(period.loc[m, c], 2)}
                    for m in period.index[period[c] > 3.5]]
    summary = pd.DataFrame(summary)
    summary.to_csv(parts / "m1_environment_summary.csv", index=False)
    stations.reset_index().to_csv(parts / "m1_station_medians.csv", index=False)
    monthly.rename_axis("year_month").reset_index().to_csv(parts / "m1_monthly_medians.csv", index=False)
    pd.DataFrame(periods, columns=["variable", "year_month", "median", "usual_median", "robust_z"]).to_csv(
        parts / "m1_unusual_periods.csv", index=False)

    def grid(draw, name, title):
        fig, axes = plt.subplots(3, 3, figsize=(14, 10))
        for ax, c in zip(axes.flat, VARIABLES):
            draw(ax, c)
            ax.set_title(c)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(figures / name, dpi=150)
        plt.close(fig)

    grid(lambda ax, c: ax.hist(df[c].dropna(), bins=50), "m1_distributions.png", "Distributions")

    def boxes(ax, c):
        ax.boxplot([g[c].dropna() for _, g in df.groupby("station_id")], showfliers=False)
        ax.set_xticks([])
        ax.set_xlabel("station series")

    grid(boxes, "m1_by_station.png", "Differences between stations (outliers hidden)")
    grid(lambda ax, c: ax.plot(monthly.index.to_timestamp(), monthly[c]),
         "m1_monthly_medians.png", "Monthly medians over time")

    share = flagged.loc[z[flagged.index], "share_other_stations_high"].dropna()
    top = pd.Series([m["year_month"] for m in periods if m["variable"] == config.TARGET], dtype=str)
    return [
        "", "### Environmental variables by station and over time",
        "Methods: station medians and monthly medians; robust z-score > 3.5 between stations, and "
        "between the same calendar month of different years (at least 3 years).",
        "Results:", "", *md_table(summary), "",
        "Unusual PM2.5 months: " + (", ".join(top) or "none") + ".",
        "Graphs: m1_distributions.png, m1_by_station.png, m1_monthly_medians.png.",
        "Interpretation: unusual stations or months differ from the rest; this alone does not show "
        "that the measurements are wrong.",
        "Decision: keep them, and look at them again in the error analysis.",
        "", "### Comparison of the outlier methods on PM2.5",
        f"Rows flagged by IQR and Isolation Forest: {int((iqr & forest).sum())}; by z-score and "
        f"Isolation Forest: {int((z & forest).sum())}. The z-score flags are all within the IQR flags: "
        f"{'yes' if not (z & ~iqr).any() else 'no'}.",
        f"Context of the {len(share)} z-score extremes with other stations observed that day: "
        f"{int((share >= 0.5).sum())} had at least half of them also high (consistent with a wider episode), "
        f"{int((share == 0).sum())} had none (isolated, uncertain).",
    ]


def run(df, parts, figures):
    parts.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    def save(table, name):
        table.to_csv(parts / f"m1_{name}.csv", index=False, encoding="utf-8")

    overall = missing_overall(df)
    station = missing_by(df, df["station_id"])
    month = missing_by(df, df["date"].dt.strftime("%Y-%m").rename("year_month"))
    season_map = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                  6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    season = missing_by(df, df["date"].dt.month.map(season_map).rename("season"))
    cont = continuity(df)
    counts, (iqr, z), forest, n_complete = outlier_flags(df)
    stats = station_stats(df)
    flagged = df.loc[iqr | z | forest, ["date", "station_id", config.TARGET, "aod", "no2"]].copy()
    flagged["iqr"], flagged["zscore"], flagged["iforest"] = iqr, z, forest
    # context: share of the other stations that are also high (above their own Q3) that day
    high = df[config.TARGET] > df.groupby("station_id")[config.TARGET].transform("quantile", 0.75)
    day = high.astype(int).groupby(df["date"])
    others = day.transform("count") - 1
    share = ((day.transform("sum") - high.astype(int)) / others.where(others > 0))
    flagged["share_other_stations_high"] = share.loc[flagged.index].round(2)

    for table, name in [(variables_table(df), "variables"), (overall, "missing_overall"),
                        (station, "missing_by_station"), (month, "missing_by_month"),
                        (season, "missing_by_season"), (cont, "continuity"),
                        (counts, "outlier_counts"), (flagged, "pm25_flagged"), (stats, "station_pm25")]:
        save(table, name)
    figure(station, "station", figures / "m1_missing_by_station.png")
    figure(month, "month", figures / "m1_missing_by_month.png")

    dup_full = int(df.drop(columns="row_id").duplicated().sum())
    dup_key = int(df.duplicated(["station_id", "date"]).sum())
    bad_coord = int((~df["lat"].between(-90, 90) | ~df["lon"].between(-180, 180)).sum())
    hit = overall[overall["n_missing"] > 0].sort_values("pct_missing", ascending=False)
    worst = []
    for c in hit["variable"]:
        top = station.nlargest(3, c)
        s = season.loc[season[c].idxmax()]
        worst.append(f"- {c}: highest in season {s['season']} ({s[c]}%); stations " +
                     ", ".join(f"{a} ({b}%)" for a, b in zip(top["station_id"], top[c])))
    lines = [
        "# Shared dataset checks (Member 1, recommendation steps 1-4)",
        "", "Development rows only; the test period was not opened.", "",
        "## 1. Understanding the data",
        "Methods: shape, types, key duplicates, per-station calendar, coordinate ranges.",
        f"Results: {len(df):,} rows x {df.shape[1]} columns; {df['station_id'].nunique()} series, "
        f"{df['sensor_name'].nunique()} station names; {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}. "
        f"Full-row duplicates: {dup_full}; station/date duplicates: {dup_key}. Coordinates out of range: "
        f"{bad_coord}; series with more than one coordinate pair: {int((cont['n_coordinates'] > 1).sum())}. "
        f"Median daily coverage {cont['coverage_pct'].median()}%, longest gap {cont['longest_gap_days'].max()} days.",
        "Interpretation: coverage below 100% means the series are irregular.",
        "Decision: keep a daily calendar per station with missing days left empty; no lag across long gaps.",
        "", "## 2. Missing values",
        "Methods: count and percentage per variable, per station, month and season.",
        "Results:", "", "| variable | missing | % |", "| --- | ---: | ---: |",
        *[f"| {r.variable} | {r.n_missing} | {r.pct_missing} |" for r in overall.itertuples()],
        "", *(worst or ["No missing values."]), "",
        ("Interpretation: the percentages differ between stations and seasons (tables and figures), "
         "so the gaps should not be assumed to be completely random." if worst else
         "Interpretation: nothing to impute in the shared file."),
        "Decision: keep rows and stations; never impute PM2.5; impute predictors with training-fold medians "
        "plus a missingness flag for NO2/CO/O3; no forward or backward fill across days.",
        "", "## 3. Outliers",
        f"Methods: IQR (1.5 x), |z| > 3, Isolation Forest (1%, seed {config.SEED}, {n_complete:,} complete rows).",
        "Results:", "", "| variable | IQR | z-score | both |", "| --- | ---: | ---: | ---: |",
        *[f"| {r.variable} | {r.iqr} | {r.zscore} | {r.both} |" for r in counts.itertuples()],
        "", f"PM2.5: IQR {int(iqr.sum())}, z-score {int(z.sum())}; Isolation Forest (multivariate) "
        f"{int(forest.sum())} rows; PM2.5 flagged by all three: {int((iqr & z & forest).sum())}. "
        "Each flagged row, with date, station and the share of other stations also high that day, "
        "is in m1_pm25_flagged.csv.",
        "Interpretation: a flag is a statistical signal, not proof of a measurement error; high values shared "
        "with other stations are consistent with a real episode, isolated ones remain uncertain.",
        "Decision: delete nothing; PM2.5 is already limited to (0, 500).",
        "", "## 4. Temporal and spatial consistency",
        "Methods: date order and range checks, PM2.5 by station (robust z-score of station medians > 3.5).",
        f"Results: station medians range from {stats['median'].min()} to {stats['median'].max()} ug/m3. "
        "Unusual stations: " + (", ".join(stats.loc[stats["unusual_median"], "station_id"]) or "none") + ".",
        "Interpretation: stations differ in level, which makes unseen-station prediction a separate question.",
        "Decision: exclude no station or observation; keep station_id for spatial folds and error analysis only.",
    ]
    at = lines.index("## 2. Missing values") - 1
    lines[at:at] = ["", "Variables (also in m1_variables.csv):", "", *md_table(variables_table(df))]
    lines += consistency(df, parts, figures, iqr, z, forest, flagged)
    (parts / "m1_shared_summary_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


if __name__ == "__main__":
    print("\n".join(run(data.load_dev(), config.GROUP_PARTS, config.GROUP_FIGURES)))
