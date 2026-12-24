"""Run with uv run --locked qualityawareml --config configs/study.toml."""
import argparse
import json
import platform
import sys
import tomllib
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from .data import SENSORS, TARGET, load, split
from .experiment import run, summarize, summarize_reliability
from .plots import TITLES, dashboard, plot_failures, plot_history, plot_reliability, plot_summary


def validate(cfg):
    seeds = cfg["experiment"]["seeds"]
    scenarios = cfg["experiment"]["scenarios"]
    if len(set(seeds)) != len(seeds) or len(seeds) < 2 or min(seeds) < 0:
        raise ValueError("Set at least two distinct nonnegative seeds")
    if not scenarios or not set(scenarios) <= TITLES.keys() or len(set(scenarios)) != len(scenarios):
        raise ValueError("Invalid scenarios")
    if list(cfg["levels"]) != ["low", "medium", "high"]:
        raise ValueError("Set low, medium and high levels in that order")
    for level in cfg["levels"].values():
        if not (0 <= level["dropout"] <= 1 and 0 < level["outage_hours"] <= 168 and level["drift_iqr"] >= 0):
            raise ValueError("Invalid stress parameters")
    model = cfg["model"]
    flag_hours = model.get("outage_flag_hours", model["carry_hours"])
    if not (model["ridge_alpha"] > 0 and model["carry_hours"] > 0 and flag_hours >= 0
            and model["augmentation_copies"] > 0 and 0 <= model["augmentation_dropout"] <= 1
            and model["augmentation_offset_iqr"] >= 0):
        raise ValueError("Invalid model parameters")


def reproduce(config):
    start = perf_counter()
    raw_cfg = config.read_bytes()
    cfg = tomllib.loads(raw_cfg.decode())
    validate(cfg)
    frame, audit = load(cfg["source"])
    parts = split(frame, **cfg["split"])
    audit["splits"] = {
        name: {"first": str(part.index[0]), "last": str(part.index[-1]), "hours": len(part),
                   "labeled": int(part[TARGET].count()), "sensor_gap": int(part[SENSORS].isna().any(axis=1).sum()),
                   "labeled_gap": int((part[SENSORS].isna().any(axis=1) & part[TARGET].notna()).sum())}
        for name, part in parts.items()
    }
    out = Path(cfg["experiment"]["output"])
    out.mkdir(exist_ok=True, parents=True)
    (out / "study.toml").write_bytes(raw_cfg)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    run_start = perf_counter()
    with threadpool_limits(limits=1):
        records, rel_records, examples, calendar, worst, details = run(parts, cfg)
    elapsed = perf_counter() - run_start
    summary = summarize(records)
    rel_summary = summarize_reliability(rel_records)
    for name, df in [
        ("runs", records),
        ("summary", summary),
        ("reliability_runs", rel_records),
        ("reliability", rel_summary),
        ("monthly", calendar),
        ("worst", worst),
    ]:
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.9g")
    plot_summary(out, cfg, summary)
    plot_history(out, parts, calendar)
    plot_failures(out, cfg, summary, records)
    plot_reliability(out, cfg, rel_summary)
    dashboard(
        out, cfg, summary, records, examples, audit,
        calendar=calendar, worst=worst, details=details,
        reliability=rel_summary, reliability_runs=rel_records,
    )
    manifest = dict(
        config_sha256=sha256(raw_cfg).hexdigest(), platform=platform.platform(),
        python=sys.version, packages={k: version(k) for k in ("numpy", "pandas", "scikit-learn", "matplotlib", "threadpoolctl")},
        threads=1, experiment_seconds=elapsed, pipeline_seconds=perf_counter()-start, **details,
    )
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Validated {len(frame):,} hours. Saved {len(records.query('subset == \'all\''))} evaluations in {out}.")
    print(summary.query("subset == 'all' and level in ['none', 'high']")[
        ["split", "scenario", "method", "mae", "mae_sd", "rmse", "rmse_sd"]].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.toml"))
    reproduce(parser.parse_args().config)


if __name__ == "__main__":
    main()
