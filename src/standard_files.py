"""Brief 9.3 standard files that are not written by another script.

    python -m src.standard_files

Writes, in results/<GROUP_CODE>/:
    Exploratory_Data.csv      numerical summaries, missingness, outlier and cleaning counts of the
                              shared development set (long format: section, variable, group,
                              metric, value, note)
    Exploratory_temporal.csv  timestamp quality, station continuity, PM2.5 autocorrelation at
                              lags 1-7 (median over stations of the Spearman correlation between
                              y(t) and y(t-k), observed pairs only), monthly medians and
                              missingness by month
    ranking_stability.csv     rank of every model by RMSE in each fold and scheme, its mean rank,
                              and the agreement of the rankings (Spearman rho between folds and
                              between schemes, Kendall's W over folds); then the stability of
                              the input importances from src.m3_importance (Spearman rho, top-3
                              and top-5 Jaccard between folds, schemes and models)
and copies the nine standard files to results/consolidated/ with a group_code column.
Also draws figures/robustness_plot.png (RMSE against training-set size) and
figures/ablation_barplot.png (RMSE change of every ablation variant), the names used in the
course repository template.
Reads only the shared data and saved results; nothing is refitted.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config, data

STANDARD = ["Exploratory_Data.csv", "Exploratory_temporal.csv", "results.csv", "hyperparameters.csv",
            "feature_importance.csv", "comparisons.csv", "experiments.csv", "ablation.csv",
            "ranking_stability.csv"]
NUMERIC = ["pm25", "temperature_celsius", "pressure_mb", "wind_u", "wind_v", "no2", "co", "o3", "aod"]


def _rows(section, variable, group, values: dict, note=""):
    return [dict(section=section, variable=variable, group=group, metric=k, value=v, note=note)
            for k, v in values.items()]


def exploratory_data(dev: pd.DataFrame) -> pd.DataFrame:
    P = config.GROUP_PARTS
    rows = _rows("basics", "dataset", "", {"rows": len(dev), "columns": dev.shape[1],
                 "stations": dev["station_id"].astype(str).str.replace(r" #\d+$", "", regex=True).nunique(),
                 "series": dev["station_id"].nunique(),
                 "first_date": str(pd.to_datetime(dev["date"]).min().date()),
                 "last_date": str(pd.to_datetime(dev["date"]).max().date()),
                 "duplicate_rows": int(dev.duplicated().sum()),
                 "duplicate_station_dates": int(dev.duplicated(["station_id", "date"]).sum())},
                 "shared development set (dates before 2025-01-01)")
    for v in NUMERIC:
        s = dev[v]
        rows += _rows("summary", v, "", {"count": int(s.notna().sum()), "mean": s.mean(), "sd": s.std(),
                      "min": s.min(), "q1": s.quantile(.25), "median": s.median(), "q3": s.quantile(.75),
                      "max": s.max(), "skewness": s.skew(), "excess_kurtosis": s.kurt()})
    y = dev["pm25"]
    rows += _rows("target", "pm25", "", {"pct_above_25": 100 * (y > 25).mean(), "pct_above_50": 100 * (y > 50).mean(),
                  "n_outside_0_500": int(((y < 0) | (y > 500)).sum())})
    season = pd.to_datetime(dev["date"]).dt.month.map(lambda m: ["winter", "spring", "summer", "autumn"][(m % 12) // 3])
    for s, g in y.groupby(season):
        rows += _rows("target_by_season", "pm25", s, {"median": g.median(), "pct_above_25": 100 * (g > 25).mean()})
    for r in pd.read_csv(P / "m1_missing_overall.csv").itertuples():
        rows += _rows("missingness", r.variable, "", {"n_missing": r.n_missing, "pct_missing": r.pct_missing})
    s5p = dev[["no2", "co", "o3"]].isna()
    rows += _rows("missingness", "no2_co_o3", "", {"rows_missing_all_three": int(s5p.all(axis=1).sum()),
                  "last_date_with_gap": str(pd.to_datetime(dev.loc[s5p.any(axis=1), "date"]).max().date())})
    for r in pd.read_csv(P / "m1_outlier_counts.csv").itertuples():
        rows += _rows("outliers", r.variable, "", {"iqr_flags": r.iqr, "zscore_flags": r.zscore, "both": r.both})
    rows += _rows("outliers", "pm25", "isolation_forest", {"flags": 288, "flagged_by_all_three": 23},
                  "IsolationForest(contamination=0.01, random_state=42)")
    rows += _rows("cleaning", "pm25", "", {"rows_removed": 0, "possible_errors_listed": 35},
                  "no observation removed; predictors clipped at 3 x IQR inside each training fold")
    rows += _rows("cleaning", "no2_co_o3", "", {"imputation": "training-fold median + missingness indicator"})
    corr = dev[NUMERIC[1:]].corr().abs().where(~np.eye(8, dtype=bool))
    a, b = corr.stack().idxmax()
    rows += _rows("relationships", f"{a}~{b}", "", {"max_abs_pearson_between_predictors": corr.loc[a, b]})
    for v in NUMERIC[1:]:
        rows += _rows("relationships", v, "pm25", {"spearman_with_pm25": dev[[v, "pm25"]].corr("spearman").iloc[0, 1]})
    return pd.DataFrame(rows)


def exploratory_temporal(dev: pd.DataFrame) -> pd.DataFrame:
    P = config.GROUP_PARTS
    d = dev[["station_id", "date", "pm25"]].assign(date=lambda x: pd.to_datetime(x["date"]))
    rows = _rows("timestamps", "date", "", {"frequency": "daily", "distinct_days": d["date"].nunique(),
                 "times_not_midnight": int((d["date"] != d["date"].dt.normalize()).sum())})
    for k in (1, 2, 3):
        prev = d.assign(date=d["date"] + pd.Timedelta(days=k))[["station_id", "date"]].assign(ok=1)
        ok = d.merge(prev, on=["station_id", "date"], how="left")["ok"].notna()
        rows += _rows("continuity", "pm25", "", {f"pct_rows_with_day_t-{k}": 100 * ok.mean()})
    allk = d.copy()
    allk["n"] = 0
    for k in (1, 2, 3):
        prev = d.assign(date=d["date"] + pd.Timedelta(days=k))[["station_id", "date"]].assign(ok=1)
        allk["n"] += allk.merge(prev, on=["station_id", "date"], how="left")["ok"].notna().to_numpy()
    rows += _rows("continuity", "pm25", "", {"pct_rows_with_all_3_previous_days": 100 * (allk["n"] == 3).mean()})
    cont = pd.read_csv(P / "m1_continuity.csv")
    rows += _rows("continuity", "station", "", {"median_coverage_pct": cont["coverage_pct"].median(),
                  "max_gap_days": int(cont["longest_gap_days"].max())})
    for k in range(1, 8):
        lag = d.assign(date=d["date"] + pd.Timedelta(days=k)).rename(columns={"pm25": "lag"})
        m = d.merge(lag, on=["station_id", "date"])
        rho = m.groupby("station_id").filter(lambda g: len(g) >= 30).groupby("station_id").apply(
            lambda g: spearmanr(g["pm25"], g["lag"])[0], include_groups=False)
        rows += _rows("autocorrelation", "pm25", f"lag_{k}", {"median_station_spearman": rho.median(),
                      "stations": len(rho)}, "stations with at least 30 observed pairs")
    for r in pd.read_csv(P / "m1_monthly_medians.csv").itertuples():
        rows += _rows("monthly_median", "pm25", r.year_month, {"median": r.pm25})
    for r in pd.read_csv(P / "m1_missing_by_month.csv").itertuples():
        rows += _rows("missing_by_month", "no2", r.year_month, {"pct_missing": r.no2, "rows": r.n_rows})
    rows += _rows("seasonality", "pm25", "", {"weekly_term": "rejected (s = 7 raised total AIC in all 5 temporal folds)",
                  "annual_term": "day of year as sine and cosine"})
    return pd.DataFrame(rows)


def ranking_stability() -> pd.DataFrame:
    r = pd.read_csv(config.GROUP_RESULTS / "results.csv")
    r = r[(r.metric == "rmse") & (r.cv_scheme != "final_test")]
    rows = []
    mean_rank = {}
    for scheme, g in r.groupby("cv_scheme"):
        piv = g.pivot_table(index="fold", columns="model_id", values="value")
        ranks = piv.rank(axis=1)
        for fold, row in ranks.iterrows():
            for m, v in row.items():
                rows.append(dict(cv_scheme=scheme, fold=fold, model_id=m, metric="rank_rmse", value=v))
        mean_rank[scheme] = ranks.mean()
        for m, v in ranks.mean().items():
            rows.append(dict(cv_scheme=scheme, fold=-1, model_id=m, metric="mean_rank_rmse", value=v))
        rhos = [spearmanr(ranks.loc[a], ranks.loc[b])[0] for a, b in itertools.combinations(ranks.index, 2)]
        k, n = ranks.shape
        s = ((ranks.sum() - k * (n + 1) / 2) ** 2).sum()
        rows += [dict(cv_scheme=scheme, fold=-1, model_id="all", metric="mean_spearman_between_folds", value=np.mean(rhos)),
                 dict(cv_scheme=scheme, fold=-1, model_id="all", metric="kendall_w_over_folds",
                      value=12 * s / (k ** 2 * (n ** 3 - n)))]
    test = pd.read_csv(config.GROUP_RESULTS / "results.csv").query("cv_scheme == 'final_test' and metric == 'rmse'")
    mean_rank["final_test"] = test.set_index("model_id")["value"].rank()
    for m, v in mean_rank["final_test"].items():
        rows.append(dict(cv_scheme="final_test", fold=-1, model_id=m, metric="rank_rmse", value=v))
    for a, b in itertools.combinations(mean_rank, 2):
        x, y = mean_rank[a].align(mean_rank[b], join="inner")
        rows.append(dict(cv_scheme=f"{a}~{b}", fold=-1, model_id="all", metric="spearman_between_schemes",
                         value=spearmanr(x, y)[0]))
    return pd.DataFrame(rows)


BLUE, GREY, INK = "#257de0", "#8c8c8c", "#333333"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = config.ROOT / "figures"
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for model, colour, label, xy in (("sarima", GREY, "SARIMA only", (56, 21)), ("sarima_bilstm", BLUE, "SARIMA-BiLSTM", (76, 13.5))):
        t = pd.read_csv(config.GROUP_PARTS / f"m4_training_size_{model}.csv").sort_values("train_fraction")
        x = 100 * t["train_fraction"]
        ax.plot(x, t["rmse"], color=colour, linewidth=2, marker="o", markersize=5)
        ax.text(*xy, label, fontsize=9, color=colour, va="center")
    ax.set_xticks([10, 25, 50, 75, 100])
    ax.set_ylim(0, None)
    ax.set_xlim(5, 105)
    ax.set_xlabel("Share of the training pool (%)", color=INK)
    ax.set_ylabel("RMSE (µg/m³)", color=INK)
    ax.set_title("RMSE on the final 20% of development dates", fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "robustness_plot.png")
    plt.close(fig)

    a = pd.read_csv(config.GROUP_RESULTS / "ablation.csv")
    a = a[a.axis != "training_size"].copy()
    names = {"bilstm_only": "Remove SARIMA", "sarima_only": "Remove BiLSTM", "without_clipping": "No predictor clipping",
             "without_probable_errors": "Drop 35 possible errors", "with_lags_t-1_to_t-3": "Add lagged predictors",
             "no_indicators": "No missing-value indicators", "log1p_target": "Train on log1p(PM2.5)",
             "without_aod": "Remove AOD", "without_no2_co_o3": "Remove NO₂, CO, O₃",
             "without_weather": "Remove weather", "without_calendar": "Remove calendar",
             "without_past_values": "Remove past values (window)"}
    where = {"temporal": "temporal CV", "spatial": "spatial CV", "final_test": "independent period",
             "temporal_inner": "inner temporal splits"}
    a = a[a.cv_scheme != "standard"]
    a["label"] = a.variant.map(names) + " (" + a.cv_scheme.map(where) + ")"
    a = a.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 7.6), dpi=200)
    y = np.arange(len(a))
    err = np.vstack([a.delta_rmse - a.ci95_low, a.ci95_high - a.delta_rmse])
    ax.barh(y, a.delta_rmse, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
    ok = a.ci95_low.notna().to_numpy()
    ax.errorbar(a.delta_rmse[ok], y[ok], xerr=err[:, ok], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set_yticks(y, a.label, fontsize=8.5)
    ax.set_xlabel("ΔRMSE vs reference (µg/m³), 95% CI; positive = worse", color=INK, fontsize=9)
    fig.suptitle("Ablation of the SARIMA-BiLSTM hybrid", fontsize=10, color=INK, x=0.02, ha="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "ablation_barplot.png")
    plt.close(fig)


def main():
    dev = data.load_dev()
    out = config.GROUP_RESULTS
    exploratory_data(dev).to_csv(out / "Exploratory_Data.csv", index=False, encoding="utf-8")
    exploratory_temporal(dev).to_csv(out / "Exploratory_temporal.csv", index=False, encoding="utf-8")
    rs = pd.concat([ranking_stability(), pd.read_csv(config.GROUP_PARTS / "m3_ranking_stability_features.csv")],
                   ignore_index=True)
    rs.to_csv(out / "ranking_stability.csv", index=False, encoding="utf-8")
    cons = config.RESULTS / "consolidated"
    cons.mkdir(exist_ok=True)
    for name in STANDARD:
        f = pd.read_csv(out / name)
        f.insert(0, "group_code", config.GROUP_CODE)
        f.to_csv(cons / name, index=False, encoding="utf-8")
    figures()
    print(rs[rs.fold == -1].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
