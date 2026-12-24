"""Fit once on the past, then evaluate paired test perturbations."""
from time import perf_counter

import numpy as np
import pandas as pd

from .data import SENSORS, TARGET
from .models import MODELS, Estimator, outage_streak, reliability_flag
from .stress import WEEK, corrupt


def scores(y, prediction, subset):
    use = y.notna().to_numpy() & np.asarray(subset)
    residual = prediction[use] - y.to_numpy()[use]
    if not np.isfinite(residual).all() or not len(residual):
        raise ValueError("No valid residuals")
    return {"n": len(residual), "mae": np.abs(residual).mean(),
                "rmse": np.sqrt(np.mean(residual**2)), "bias": residual.mean(),
                "p95_abs": np.quantile(np.abs(residual), 0.95)}


def scenarios(test, cfg, iqr):
    levels = cfg["levels"]
    maximum = max(l["outage_hours"] for l in levels.values())
    for scenario in cfg["experiment"]["scenarios"]:
        for name, level in levels.items():
            for seed in cfg["experiment"]["seeds"]:
                yield scenario, name, seed, corrupt(test, scenario, level, seed, iqr, maximum)


def slices(x, original, y, high_co):
    return {
        "all": np.ones(len(x), bool),
        "intact": x.notna().all(axis=1),
        "native_gap": original.isna().any(axis=1),
        "added_gap": (x.isna() & original.notna()).any(axis=1),
        "all_channels_missing": x.isna().all(axis=1),
        "high_co": y >= high_co,
        "last_third": np.arange(len(y)) >= 2 * len(y) / 3,
    }


def selective_metrics(y, prediction, flagged, high_co):
    valid = y.notna().to_numpy()
    flagged = np.asarray(flagged, dtype=bool)
    kept = valid & ~flagged
    dropped = valid & flagged
    n_total = int(valid.sum())
    n_kept = int(kept.sum())
    n_flagged = int(dropped.sum())
    if n_total == 0:
        raise ValueError("No labeled observations")

    before = scores(y, prediction, valid)
    if n_kept > 0:
        after = scores(y, prediction, kept)
    else:
        after = {"mae": np.nan, "rmse": np.nan, "bias": np.nan, "p95_abs": np.nan}
    if n_flagged > 0:
        dropped_s = scores(y, prediction, dropped)
    else:
        dropped_s = {"mae": np.nan, "rmse": np.nan}

    is_high = valid & (y.to_numpy() >= high_co)
    high_total = int(is_high.sum())
    high_missed = int((is_high & flagged).sum())
    high_kept = high_total - high_missed
    high_mae_before = scores(y, prediction, is_high)["mae"] if high_total > 0 else np.nan
    high_mae_sel = scores(y, prediction, is_high & ~flagged)["mae"] if high_kept > 0 else np.nan

    return {
        "n_total": n_total,
        "n_kept": n_kept,
        "n_flagged": n_flagged,
        "coverage": n_kept / n_total,
        "flagged_rate": n_flagged / n_total,
        "mae_before": before["mae"],
        "rmse_before": before["rmse"],
        "p95_abs_before": before["p95_abs"],
        "mae_selective": after["mae"],
        "rmse_selective": after["rmse"],
        "bias_selective": after["bias"],
        "p95_abs_selective": after["p95_abs"],
        "mae_change": after["mae"] - before["mae"],
        "rmse_change": after["rmse"] - before["rmse"],
        "mae_flagged": dropped_s["mae"],
        "rmse_flagged": dropped_s["rmse"],
        "high_co_total": high_total,
        "high_co_kept": high_kept,
        "high_co_missed": high_missed,
        "high_co_missed_rate": high_missed / high_total if high_total > 0 else 0.0,
        "high_co_mae_before": high_mae_before,
        "high_co_mae_selective": high_mae_sel,
    }


def trace(x, y, models, predictions, window, max_outage_hours):
    def values(v, digits=3):
        return [round(float(a), digits) if np.isfinite(a) else None for a in np.asarray(v)[window]]
    # Repair and outage-streak tracking run on the full chronological series before slicing a window.
    streaks = outage_streak(x)
    flagged = streaks > max_outage_hours
    return {
        "co": values(y), "input": values(x.iloc[:, 0], 1),
        "filled": values(models["carry"].repair(x).iloc[:, 0], 1),
        "median": values(models["median"].repair(x).iloc[:, 0], 1),
        "missing_channels": [int(v) for v in x.isna().sum(axis=1).to_numpy()[window]],
        "outage_streak": [int(v) for v in streaks[window]],
        "flagged": [bool(v) for v in flagged[window]],
        "predictions": {k: values(p) for k, p in predictions.items()},
        "hours": x.index[window].strftime("%b %d, %H:%M").tolist(),
    }


def run(parts, cfg):
    train = parts["train"]
    models, fit_times = {}, {}
    for method in MODELS:
        start = perf_counter()
        models[method] = Estimator(method, cfg["model"]).fit(train[SENSORS], train[TARGET])
        fit_times[method] = (perf_counter() - start) * 1000
    high_co = train[TARGET].quantile(0.90)
    flag_hours = cfg["model"].get("outage_flag_hours", cfg["model"]["carry_hours"])
    records, rel_records, examples, calendar, worst = [], [], {}, [], []
    test = parts["test"][SENSORS]
    iqr = models["median"].iqr

    def evaluate(part, scenario, level, seed, x):
        y, original = parts[part][TARGET], parts[part][SENSORS]
        groups = slices(x, original, y, high_co)
        flagged = reliability_flag(x, flag_hours)
        predictions = {}
        case = {"split": part, "scenario": scenario, "level": level, "seed": seed}
        for method, model in models.items():
            start = perf_counter()
            prediction = model.predict(x)
            predict_ms = (perf_counter() - start) * 1000
            predictions[method] = prediction
            for label, mask in groups.items():
                if not (mask & y.notna()).any():
                    continue
                records.append(dict(**case, method=method, subset=label,
                                    **scores(y, prediction, mask),
                                    missing_fraction=x.isna().to_numpy().mean(),
                                    predict_ms=predict_ms))
            rel_records.append(dict(**case, method=method,
                                    **selective_metrics(y, prediction, flagged, high_co)))
            if scenario == "observed":
                errors = (y - prediction).abs()
                for stamp in errors.nlargest(5).index:
                    loc = y.index.get_loc(stamp)
                    worst.append(dict(**case, method=method, hour=str(stamp),
                                      actual=y[stamp], prediction=prediction[loc],
                                      abs_error=errors[stamp],
                                      missing_channels=int(x.loc[stamp].isna().sum()),
                                      reliability_flagged=bool(flagged[loc])))
                month = y.index.strftime("%Y-%m")
                for key in month.unique():
                    mask = month == key
                    if y[mask].notna().any():
                        calendar.append(dict(split=part, month=key, method=method,
                                             **scores(y, prediction, mask)))
        if part == "test" and seed in (None, cfg["experiment"]["seeds"][0]):
            examples[scenario + "/" + level] = [
                trace(x, y, models, predictions, w, flag_hours)
                for w in (slice(WEEK), slice(-WEEK, None))
            ]

    for name in ("validation", "test"):
        evaluate(name, "observed", "none", None, parts[name][SENSORS])
    for scenario, level, seed, x in scenarios(test, cfg, iqr):
        evaluate("test", scenario, level, seed, x)
    details = {
        "fit_ms": fit_times, "high_co_threshold": high_co,
        "outage_flag_hours": flag_hours,
        "train_median": models["median"].median.to_dict(),
        "train_iqr": iqr.to_dict(),
    }
    return (
        pd.DataFrame(records).astype({"seed": "Int64"}),
        pd.DataFrame(rel_records).astype({"seed": "Int64"}),
        examples,
        pd.DataFrame(calendar),
        pd.DataFrame(worst),
        details,
    )


def summarize(records):
    # Paired deltas have matched hours and corruption draws. SD is between seeds.
    key = ["split", "scenario", "level", "seed", "subset"]
    baseline = records.loc[records.method == "median", key + ["mae", "rmse"]]
    paired = records.merge(baseline, on=key, suffixes=("", "_baseline"), validate="many_to_one")
    for name in ("mae", "rmse"):
        paired[name + "_delta"] = paired[name] - paired[name + "_baseline"]
    by = ["split", "scenario", "level", "subset", "method"]
    summary = paired.groupby(by, sort=False).agg(
        repetitions=("n", "size"), n_min=("n", "min"), n_max=("n", "max"),
        missing_fraction=("missing_fraction", "mean"),
        mae=("mae", "mean"), mae_sd=("mae", "std"), mae_min=("mae", "min"), mae_max=("mae", "max"),
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), bias=("bias", "mean"),
        p95_abs=("p95_abs", "mean"), predict_ms=("predict_ms", "mean"),
        mae_delta=("mae_delta", "mean"), mae_delta_sd=("mae_delta", "std"),
        rmse_delta=("rmse_delta", "mean"), rmse_delta_sd=("rmse_delta", "std"),
    )
    return summary.reset_index()


def summarize_reliability(rel_records):
    by = ["split", "scenario", "level", "method"]
    summary = rel_records.groupby(by, sort=False).agg(
        repetitions=("n_total", "size"),
        n_total=("n_total", "mean"),
        n_kept=("n_kept", "mean"),
        n_flagged=("n_flagged", "mean"),
        coverage=("coverage", "mean"),
        coverage_sd=("coverage", "std"),
        flagged_rate=("flagged_rate", "mean"),
        mae_before=("mae_before", "mean"),
        mae_before_sd=("mae_before", "std"),
        mae_selective=("mae_selective", "mean"),
        mae_selective_sd=("mae_selective", "std"),
        mae_change=("mae_change", "mean"),
        mae_change_sd=("mae_change", "std"),
        rmse_before=("rmse_before", "mean"),
        rmse_before_sd=("rmse_before", "std"),
        rmse_selective=("rmse_selective", "mean"),
        rmse_selective_sd=("rmse_selective", "std"),
        rmse_change=("rmse_change", "mean"),
        rmse_change_sd=("rmse_change", "std"),
        p95_abs_before=("p95_abs_before", "mean"),
        p95_abs_selective=("p95_abs_selective", "mean"),
        mae_flagged=("mae_flagged", "mean"),
        rmse_flagged=("rmse_flagged", "mean"),
        high_co_total=("high_co_total", "mean"),
        high_co_missed=("high_co_missed", "mean"),
        high_co_missed_sd=("high_co_missed", "std"),
        high_co_missed_rate=("high_co_missed_rate", "mean"),
        high_co_missed_rate_sd=("high_co_missed_rate", "std"),
        high_co_mae_before=("high_co_mae_before", "mean"),
        high_co_mae_selective=("high_co_mae_selective", "mean"),
    )
    return summary.reset_index()
