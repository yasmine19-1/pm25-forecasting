"""Final runs (Member 1, Wed 23 Dec): cross-validation on the three schemes, then the final test.

    python -m src.final_run --model sarima_bilstm                 # temporal, spatial, standard CV
    python -m src.final_run --model sarima_bilstm --final-test --unlock final-test

Cross-validation writes the usual part files (see src.evaluate) and refreshes the
consolidated files.

The final test fits the model once on every development row and predicts the test
period (1 Jan 2025 to 6 Apr 2026). It writes:
    parts/results_<model>_final_test.csv     RMSE, MAE, R2, MAPE, RMSE above 25, fold = -1
    final_test_ci_<model>.csv                95% CIs, resampling whole days
    monthly_rmse_<model>.csv + figures/      monthly RMSE with 95% CIs (brief 6.4.3)
    final_test_log.csv                       every time the test was opened, and by which model
A model can be tested once: a second run needs --rerun-reason, which goes in the log.
"""
from __future__ import annotations

import argparse
import getpass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config, consolidate, data, evaluate
from src.registry import MODELS

LOG = "final_test_log.csv"


def run_cross_validation(model_id: str, schemes=None):
    spec = MODELS[model_id]
    dev = data.load_dev()
    for scheme in schemes or spec.schemes:
        if scheme not in spec.schemes:
            print(f"skip {scheme}: {spec.notes or 'not valid for this model'}")
            continue
        res, preds, exp = evaluate.run_cv(lambda: spec.make(dev), dev, scheme, model_id=model_id,
                                          component=spec.component, params=spec.params, notes=spec.notes)
        evaluate.save_run(res, preds, exp, name=f"{model_id}_{scheme}")
        rmse = res.loc[res["metric"] == "rmse", "value"]
        print(f"{model_id} {scheme}: RMSE {rmse.mean():.3f} ± {rmse.std(ddof=1):.3f}")
    consolidate.main()


def evaluate_final(model, train: pd.DataFrame, test: pd.DataFrame, *, model_id: str, component: str,
                   params: dict | None = None, n_boot: int | None = None):
    """Fit on `train`, score on `test`. Pure function: the tests call it on stand-in frames."""
    y_train, y_test = train[config.TARGET], test[config.TARGET]
    chash = evaluate.config_hash({"model_id": model_id, **(params or {})})
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{model_id}-final_test"
    evaluate.set_seed()
    with evaluate.timer() as fit_t:
        model.fit(train, y_train)
    with evaluate.timer() as inf_t:
        pred = np.asarray(model.predict(test), dtype=float)
    scores = evaluate.metrics(y_test.to_numpy(), pred)
    results = pd.DataFrame(evaluate._rows(run_id, model_id, component, "final_test", -1, scores,
                                          len(train), len(test), fit_t(), inf_t(), chash),
                           columns=evaluate.RESULT_COLUMNS)
    days = test["date"].to_numpy()
    ci = [dict(model_id=model_id, metric=m, value=scores[m],
               **dict(zip(("ci95_low", "ci95_high"),
                          evaluate.bootstrap_metric_ci(y_test, pred, groups=days, metric=m, n_boot=n_boot))))
          for m in ("rmse", "mae", "rmse_high")]
    month = test["date"].dt.to_period("M").astype(str).to_numpy()
    monthly = []
    for m in sorted(set(month)):
        rows = month == m
        lo, hi = evaluate.bootstrap_metric_ci(y_test[rows], pred[rows], groups=days[rows], n_boot=n_boot)
        monthly.append(dict(model_id=model_id, month=m, n=int(rows.sum()),
                            rmse=evaluate.metrics(y_test[rows], pred[rows])["rmse"], ci95_low=lo, ci95_high=hi))
    predictions = pd.DataFrame({"row_id": test["row_id"].to_numpy(), "fold": -1,
                                "observed": y_test.to_numpy(), "predicted": pred,
                                "model_id": model_id, "component": component,
                                "cv_scheme": "final_test", "run_id": run_id})
    return results, pd.DataFrame(ci), pd.DataFrame(monthly), predictions


def plot_monthly(monthly: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(monthly))
    ax.errorbar(x, monthly["rmse"], yerr=[monthly["rmse"] - monthly["ci95_low"],
                                         monthly["ci95_high"] - monthly["rmse"]],
                fmt="o-", capsize=3, color="#2f5d8a")
    ax.set_xticks(x, monthly["month"], rotation=45, ha="right")
    ax.set_ylabel("RMSE (µg/m³)")
    ax.set_title(f"{monthly['model_id'].iloc[0]}: monthly RMSE on the final test, 95% CI by day")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_final_test(model_id: str, unlock: str, rerun_reason: str | None = None):
    spec = MODELS[model_id]
    log_path = config.GROUP_RESULTS / LOG
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=["utc", "user", "model_id", "reason"])
    if (log["model_id"] == model_id).any() and not rerun_reason:
        raise SystemExit(f"{model_id} was already evaluated on the final test (see {log_path}). "
                         "Pass --rerun-reason to run it again; the reason is logged.")
    test = data.load_test(unlock=unlock)
    dev = data.load_dev()
    history = pd.concat([dev, test])           # yesterday's value is known at forecast time
    entry = dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), user=getpass.getuser(),
                 model_id=model_id, reason=rerun_reason or "first final-test run")
    config.GROUP_RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat([log, pd.DataFrame([entry])], ignore_index=True).to_csv(log_path, index=False)

    results, ci, monthly, preds = evaluate_final(spec.make(history), dev, test, model_id=model_id,
                                                 component=spec.component, params=spec.params)
    evaluate.save_run(results, preds, None, name=f"{model_id}_final_test")
    ci.to_csv(config.GROUP_RESULTS / f"final_test_ci_{model_id}.csv", index=False)
    monthly.to_csv(config.GROUP_RESULTS / f"monthly_rmse_{model_id}.csv", index=False)
    config.GROUP_FIGURES.mkdir(parents=True, exist_ok=True)
    plot_monthly(monthly, config.GROUP_FIGURES / f"monthly_rmse_{model_id}.png")
    print(ci.round(3).to_string(index=False))
    consolidate.main()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--schemes", nargs="+", choices=config.SHARED_SCHEMES)
    parser.add_argument("--final-test", action="store_true", help="evaluate once on the test period")
    parser.add_argument("--unlock", help="must be 'final-test' together with --final-test")
    parser.add_argument("--rerun-reason", help="required to test the same model a second time")
    args = parser.parse_args(argv)
    if args.final_test:
        run_final_test(args.model, args.unlock, args.rerun_reason)
    else:
        run_cross_validation(args.model, args.schemes)


if __name__ == "__main__":
    main()
