"""Offline publication figures and data bundle for the dashboard."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .models import MODELS

COLORS = ["#556681", "#ca591c", "#00796e"]
LABELS = ["Median", "Carry + flags", "Augmented"]
TITLES = {"dropout": "Random dropout", "outage": "Shared outages", "drift": "Gradual drift", "mixed": "Dropout + drift"}


def style(ax):
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce4e9")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7, colors="#374b5e")


def plot_summary(out, cfg, summary):
    test = summary.query("split == 'test' and subset == 'all'")
    scenarios = cfg["experiment"]["scenarios"]
    fig, axes = plt.subplots(2, len(scenarios), figsize=(3.7 * len(scenarios), 7.4),
                             sharey="row", squeeze=False)
    levels = ["none", *cfg["levels"]]
    for col, scenario in enumerate(scenarios):
        for row, metric in enumerate(["mae", "rmse"]):
            ax = axes[row, col]
            style(ax)
            for j, (name, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
                d = test[test.scenario.isin(["observed", scenario]) & (test.method == name)]
                d = d.set_index("level").loc[levels]
                ax.errorbar(np.arange(len(d)) + (j - 1) * 0.08, d[metric],
                            yerr=d[metric + "_sd"].fillna(0), color=color, marker="o",
                            markersize=4, capsize=3, label=label, linewidth=1.7)
            ax.set_xticks(range(len(levels)), ["Real", *[x.title() for x in cfg["levels"]]], fontsize=9)
            if row == 0:
                ax.set_title(TITLES[scenario], loc="left", fontweight="bold", pad=14)
            if col == 0:
                ax.set_ylabel(metric.upper() + " (mg/m³)")
    for row, metric in enumerate(["mae", "rmse"]):
        ymax = (test[metric] + test[metric + "_sd"].fillna(0)).max() * 1.08
        axes[row, 0].set_ylim(0, ymax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.955), frameon=False)
    fig.suptitle("Same-hour CO estimation under sensor corruption", fontweight="bold", fontsize=16)
    fig.text(.5, .018, "Real = original test data. Bars show ±1 sample SD across corruption seeds. "
             "Severity scales differ by stress.", ha="center", fontsize=10)
    fig.subplots_adjust(left=.066, right=.98, bottom=.09, top=.81, wspace=.14, hspace=.30)
    fig.savefig(out / "stress.png", dpi=160)
    plt.close(fig)


def plot_history(out, parts, calendar):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0), height_ratios=[1, 1.6])
    import pandas as pd

    from .data import SENSORS, TARGET
    x = pd.concat(parts.values())
    for name, label, col in [(TARGET, "CO label", COLORS[0]), (SENSORS[0], "Sensor S1", COLORS[1])]:
        axes[0].plot(x[name].isna().resample("D").mean() * 100, color=col, lw=1.3, label=label)
    axes[0].set_ylabel("Missing hours (%)")
    axes[0].set_title("Daily missingness across the record", loc="left", fontweight="bold")
    for split in ("validation", "test"):
        t = parts[split].index[0]
        axes[0].axvline(t, ls="--", color="#32455c", lw=1)
        axes[0].text(t, 108, " " + split.title(), color="#32455c", fontsize=9)
    axes[0].set_ylim(-4, 126)
    for name, label, col in zip(MODELS, LABELS, COLORS):
        r = calendar[calendar.method == name]
        axes[1].plot(r.month, r.mae, "o-", color=col, label=label, lw=2)
    axes[1].set_ylabel("MAE (mg/m³)")
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("Monthly error on observed inputs · validation and test", loc="left", fontweight="bold")
    for ax in axes:
        style(ax)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.tight_layout(pad=1.8)
    fig.savefig(out / "history.png", dpi=160)
    plt.close(fig)


def plot_failures(out, cfg, summary, records):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), width_ratios=[1.05, 1.2])

    # Panel 1: Observed test failure-mode slices
    ax = axes[0]
    style(ax)
    slice_order = [("intact", "Intact\nhours"), ("native_gap", "Native\noutages"),
                   ("high_co", "High CO\n(≥P90)"), ("last_third", "Final third\n(Mar–Apr)")]
    obs = summary.query("split == 'test' and scenario == 'observed'")
    x_pos = np.arange(len(slice_order))
    width = 0.25
    for j, (name, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
        vals = [obs[(obs.method == name) & (obs.subset == key)]["mae"].iloc[0] for key, _ in slice_order]
        ax.bar(x_pos + (j - 1) * width, vals, width=width * 0.9, color=color, label=label)
    ax.set_xticks(x_pos, [lbl for _, lbl in slice_order], fontsize=9)
    ax.set_ylabel("MAE (mg/m³)")
    ax.set_ylim(bottom=0)
    ax.set_title("Observed test error by failure slice", loc="left", fontweight="bold", pad=12)

    # Panel 2: Per-seed paired MAE delta vs Median at high severity
    ax = axes[1]
    style(ax)
    scenarios = cfg["experiment"]["scenarios"]
    base = records.query("split == 'test' and subset == 'all' and level == 'high' and method == 'median'")[
        ["scenario", "seed", "mae"]
    ].rename(columns={"mae": "base_mae"})
    high = records.query("split == 'test' and subset == 'all' and level == 'high' and method != 'median'").merge(
        base, on=["scenario", "seed"], validate="many_to_one"
    )
    high["delta"] = high["mae"] - high["base_mae"]
    ax.axhline(0, color="#32455c", lw=1.1, ls="--", zorder=1)
    for j, (name, label, color) in enumerate(zip(MODELS[1:], LABELS[1:], COLORS[1:])):
        offset = -0.16 if j == 0 else 0.16
        for i, sc in enumerate(scenarios):
            pts = high[(high.method == name) & (high.scenario == sc)]["delta"].to_numpy()
            jitter = np.linspace(-0.045, 0.045, len(pts))
            ax.scatter(np.full(len(pts), i + offset) + jitter, pts, color=color, alpha=0.55, s=22, zorder=3)
            ax.errorbar(i + offset, pts.mean(), yerr=pts.std(ddof=1), fmt="D", color=color,
                        markersize=5.5, capsize=3.5, lw=1.6, zorder=4, label=label if i == 0 else None)
    ax.set_xticks(range(len(scenarios)), [TITLES[s].replace(" ", "\n") for s in scenarios], fontsize=9)
    ax.set_ylabel("MAE delta vs Median (mg/m³)")
    ax.set_title("High-severity paired MAE delta across 10 seeds", loc="left", fontweight="bold", pad=12)
    ax.text(0.01, 0.02, "Negative = better than Median baseline", transform=ax.transAxes,
            fontsize=8.5, color="#526578")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99), frameon=False)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.84, wspace=0.22)
    fig.savefig(out / "failures.png", dpi=160)
    plt.close(fig)


def plot_reliability(out, cfg, rel_summary):
    """Plot accuracy-coverage tradeoff and missed high-CO events under outage flagging."""
    test = rel_summary.query("split == 'test'")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), width_ratios=[1.15, 1.1])

    # Panel 1: Before vs After flagging MAE across key test conditions (Augmented + Median)
    ax = axes[0]
    style(ax)
    cases = [
        ("observed", "none", "Observed\n(real)"),
        ("dropout", "high", "Dropout\n(high)"),
        ("outage", "low", "Outage\n(6h/wk)"),
        ("outage", "medium", "Outage\n(24h/wk)"),
        ("outage", "high", "Outage\n(72h/wk)"),
        ("drift", "high", "Drift\n(high)"),
        ("mixed", "high", "Mixed\n(high)"),
    ]
    x_pos = np.arange(len(cases))
    width = 0.25
    for j, (name, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
        before_vals, after_vals = [], []
        for sc, lvl, _ in cases:
            row = test[(test.scenario == sc) & (test.level == lvl) & (test.method == name)].iloc[0]
            before_vals.append(row["mae_before"])
            after_vals.append(row["mae_selective"])
        pos = x_pos + (j - 1) * width
        ax.bar(pos, before_vals, width=width * 0.85, color=color, alpha=0.28,
               edgecolor=color, linewidth=0.9, label=f"{label} (before)" if j == 0 else None)
        ax.bar(pos, after_vals, width=width * 0.85, color=color, alpha=0.92, label=label)
    ax.set_xticks(x_pos, [lbl for _, _, lbl in cases], fontsize=8.8)
    ax.set_ylabel("MAE (mg/m³)")
    ax.set_ylim(bottom=0)
    ax.set_title("MAE before (faded) vs. after >3h outage flag (solid)", loc="left", fontweight="bold", pad=12)

    # Panel 2: Coverage (%) vs Missed High-CO events (%) and Selective RMSE reduction (Augmented)
    ax2 = axes[1]
    style(ax2)
    aug = test[test.method == "augmented"]
    cov_pct, miss_pct, rmse_drop, labels_p2 = [], [], [], []
    for sc, lvl, lbl in cases:
        row = aug[(aug.scenario == sc) & (aug.level == lvl)].iloc[0]
        cov_pct.append(row["coverage"] * 100.0)
        miss_pct.append(row["high_co_missed_rate"] * 100.0)
        rmse_drop.append(-row["rmse_change"])
        labels_p2.append(lbl)

    y_pos = np.arange(len(cases))
    h = 0.36
    ax2.barh(y_pos - h / 2, [100.0 - c for c in cov_pct], height=h, color="#556681", alpha=0.85,
             label="Flagged hours (% of all labeled)")
    ax2.barh(y_pos + h / 2, miss_pct, height=h, color="#b43424", alpha=0.85,
             label="Missed high-CO events (% of ≥P90)")
    for i, (drop, cov) in enumerate(zip(rmse_drop, cov_pct)):
        max_x = max(100.0 - cov, miss_pct[i])
        ax2.text(max_x + 1.0, i, f"cov {cov:.1f}% · ΔRMSE {-drop:+.3f}",
                 va="center", fontsize=8.3, color="#253647")
    ax2.set_yticks(y_pos, [lbl.replace("\n", " ") for lbl in labels_p2], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Abstained / Missed Share (%)")
    ax2.set_xlim(0, max(max(miss_pct), max(100.0 - c for c in cov_pct)) + 26)
    ax2.set_title("Abstention cost & missed high-CO events (Augmented)", loc="left", fontweight="bold", pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#dce4e9", fontsize=8.4)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS] + [
        plt.Rectangle((0, 0), 1, 1, facecolor="#556681", alpha=0.28, edgecolor="#556681")
    ]
    fig.legend(handles, [*LABELS, "Full coverage (before flag)"], loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.99), frameon=False, fontsize=9)
    flag_h = cfg["model"].get("outage_flag_hours", cfg["model"]["carry_hours"])
    fig.text(0.5, 0.015,
             f"Exploratory analysis on existing test split (no test retuning). Flag triggers when all 5 sensors are unavailable >{flag_h} consecutive hours.",
             ha="center", fontsize=9, color="#495b6c")
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.14, top=0.84, wspace=0.26)
    fig.savefig(out / "reliability.png", dpi=160)
    plt.close(fig)


def dashboard(
    out, cfg, summary, records, examples, audit,
    calendar=None, worst=None, details=None, reliability=None, reliability_runs=None,
):
    def rows(df):
        if df is None:
            return []
        sub = df.query("split == 'test'") if "split" in df.columns else df
        return json.loads(sub.to_json(orient="records", double_precision=6))
    rel_run_cols = ["scenario", "level", "seed", "method", "coverage", "mae_selective", "rmse_selective", "bias_selective"]
    rel_runs = (
        rows(reliability_runs[rel_run_cols + ["split"]])
        if reliability_runs is not None else []
    )
    bundle = {
        "summary": rows(summary),
        "validation_summary": json.loads(summary.query("split == 'validation'").to_json(orient="records", double_precision=6)),
        "reliability": rows(reliability),
        "reliability_runs": rel_runs,
        "validation_reliability": json.loads(reliability.query("split == 'validation'").to_json(orient="records", double_precision=6)) if reliability is not None else [],
        "runs": rows(records.query("subset == 'all'")),
        "examples": examples,
        "monthly": json.loads(calendar.to_json(orient="records", double_precision=6)) if calendar is not None else [],
        "worst": rows(worst),
        "details": details or {},
        "levels": cfg["levels"],
        "scenarios": cfg["experiment"]["scenarios"],
        "seeds": cfg["experiment"]["seeds"],
        "carry": cfg["model"]["carry_hours"],
        "flag_hours": cfg["model"].get("outage_flag_hours", cfg["model"]["carry_hours"]),
        "test": audit["splits"]["test"],
        "splits": audit["splits"],
        "titles": TITLES,
    }
    template = Path(__file__).with_name("dashboard.html").read_text()
    data = json.dumps(bundle, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "dashboard.html").write_text(template.replace("__STUDY_DATA__", data))
