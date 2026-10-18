"""Reviewer #3, point 4: training time and peak GPU memory per method, and how they grow with the number of old
classes (and with k, for the E5 runs). Reads the "profile" group and backbone/epoch_time_s from raw_log, which every
ada_gauss run writes. Compare only folders whose runs were made on the same GPU with nothing else running on it.

  python scripts/revision/profile_summary.py --out ../results/revision \
    AdaGauss=../results/cifar100_icarl_ada_gauss_rev-cifar-10x10-adagauss \
    AdaGauss+=../results/cifar100_icarl_ada_gauss_rev-cifar-10x10-adagauss-plus
"""
import argparse
import csv
import os
import warnings

import numpy as np

from runs import load_runs

warnings.filterwarnings("ignore", "Mean of empty slice")  # phases a run did not have (e.g. adapter on task 1)

TRAIN_PHASES = ["backbone", "adapter", "distributions"]  # diagnostics are reported separately
DIAG_PHASES = ["diag_adaptation", "diagnostics"]


def phase_value(run, phase, key):
    """{task: value} of one profiled phase."""
    return {t: rows[-1][1] for t, rows in run.scalars("profile", f"{phase}_{key}").items()}


def run_profile(run):
    n_seen = {t: rows[-1][1] for t, rows in run.scalars("profile", "n_seen_classes").items()}
    tasks = sorted(n_seen)
    epoch = run.scalars("backbone", "epoch_time_s")
    per_task = []
    for t in tasks:
        row = {"task": t + 1, "n_old": n_seen[t - 1] if t > 0 else 0,
               "epoch_time_s": np.median([v for _, v in epoch.get(t, [])]) if epoch.get(t) else np.nan}
        for phase in TRAIN_PHASES + DIAG_PHASES:
            for key in ("time_s", "peak_alloc_gb", "peak_reserved_gb"):
                row[f"{phase}_{key}"] = phase_value(run, phase, key).get(t, np.nan)
        per_task.append(row)
    total = {
        "train_time_h": sum(np.nansum([r[f"{p}_time_s"] for p in TRAIN_PHASES]) for r in per_task) / 3600,
        "diagnostics_time_h": sum(np.nansum([r[f"{p}_time_s"] for p in DIAG_PHASES]) for r in per_task) / 3600,
        "epoch_time_task1_s": per_task[0]["epoch_time_s"],
        "epoch_time_later_s": np.nanmean([r["epoch_time_s"] for r in per_task[1:]]) if len(per_task) > 1 else np.nan,
        "adapter_time_per_task_s": np.nanmean([r["adapter_time_s"] for r in per_task[1:]]) if len(per_task) > 1 else np.nan,
        "peak_alloc_gb": np.nanmax([r[f"{p}_peak_alloc_gb"] for r in per_task for p in TRAIN_PHASES]),
        "peak_reserved_gb": np.nanmax([r[f"{p}_peak_reserved_gb"] for r in per_task for p in TRAIN_PHASES]),
    }
    return total, per_task


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", metavar="LABEL=DIR")
    parser.add_argument("--out", help="folder for the CSV tables and figure")
    args = parser.parse_args()

    summary, scaling = [], {}
    for item in args.folders:
        label, folder = item.split("=", 1) if "=" in item else (os.path.basename(item.rstrip("/")), item)
        runs = load_runs(folder)
        profiles = [run_profile(r) for r in runs.values()]
        totals = {k: np.mean([p[0][k] for p in profiles]) for k in profiles[0][0]}
        first = next(iter(runs.values())).args
        summary.append({"label": label, "k": first.get("samples_per_class"), "supcon": first.get("gamma_supcon", 0) > 0,
                        "seeds": len(runs), **totals})
        per_task = [p[1] for p in profiles]
        scaling[label] = [{key: np.nanmean([pt[i][key] for pt in per_task]) for key in per_task[0][i]}
                          for i in range(min(len(pt) for pt in per_task))]

    base = summary[0]
    print(f"\n## Cost per run (mean over seeds; overhead relative to {base['label']})\n")
    print("| Method | k | Train time (h) | Epoch, task 1 (s) | Epoch, later tasks (s) | Adapter / task (s) "
          "| Peak alloc (GB) | Peak reserved (GB) | Diagnostics (h) | Seeds |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in summary:
        rel = lambda key: f" ({100 * (s[key] / base[key] - 1):+.0f}%)" if s is not base and base[key] else ""
        print(f"| {s['label']} | {s['k']} | {s['train_time_h']:.2f}{rel('train_time_h')} | {s['epoch_time_task1_s']:.1f} "
              f"| {s['epoch_time_later_s']:.1f}{rel('epoch_time_later_s')} | {s['adapter_time_per_task_s']:.1f} "
              f"| {s['peak_alloc_gb']:.2f}{rel('peak_alloc_gb')} | {s['peak_reserved_gb']:.2f} "
              f"| {s['diagnostics_time_h']:.2f} | {s['seeds']} |")

    print("\n## Backbone epoch time (s) and peak memory (GB) by number of old classes\n")
    labels = list(scaling)
    print("| Task | Old classes | " + " | ".join(f"{l} epoch / mem" for l in labels) + " |")
    print("|---|---|" + "---|" * len(labels))
    for i, row in enumerate(scaling[labels[0]]):
        cells = [f"{scaling[l][i]['epoch_time_s']:.1f} / {scaling[l][i]['backbone_peak_alloc_gb']:.2f}"
                 if i < len(scaling[l]) else "" for l in labels]
        print(f"| {row['task']:.0f} | {row['n_old']:.0f} | " + " | ".join(cells) + " |")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "profile_summary.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        with open(os.path.join(args.out, "profile_scaling.csv"), "w", newline="") as f:
            rows = [{"label": l, **r} for l in labels for r in scaling[l]]
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot(summary, scaling, args.out)
        print(f"\nTables and figure written to {args.out}")


def plot(summary, scaling, out_dir):
    from plot_style import SERIES, TEXT_2, plt, save
    measures = (("epoch_time_s", "Backbone time per epoch (s)"), ("backbone_peak_alloc_gb", "Peak GPU memory, backbone (GB)"))
    # two measures with different units: two panels, never a dual axis
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    if len(scaling) <= len(SERIES):
        for color, (label, rows) in zip(SERIES, scaling.items()):
            for ax, (key, _) in zip(axes, measures):
                ax.plot([r["n_old"] for r in rows], [r[key] for r in rows], marker="o", color=color, label=label)
        for ax in axes:
            ax.set_xlabel("Number of old classes")
        axes[0].legend()
    else:
        # k sweep: a single series against k at the last task, runs without pseudo-prototypes as reference lines
        sweep = sorted((s for s in summary if s["supcon"]), key=lambda s: s["k"])
        for ax, (key, _) in zip(axes, measures):
            ax.plot([s["k"] for s in sweep], [scaling[s["label"]][-1][key] for s in sweep], marker="o",
                    color=SERIES[0], label="with pseudo-prototypes")
            for ref in (s for s in summary if not s["supcon"]):
                value = scaling[ref["label"]][-1][key]
                ax.axhline(value, color=TEXT_2, linewidth=0.8, linestyle="--")
                ax.annotate(ref["label"], (sweep[0]["k"], value), xytext=(0, 3), textcoords="offset points",
                            color=TEXT_2, fontsize=8)
            ax.set_xscale("log")
            ax.set_xticks([s["k"] for s in sweep], [str(s["k"]) for s in sweep])
            ax.set_xlabel(f"Pseudo-prototypes per old class k ({scaling[sweep[0]['label']][-1]['n_old']:.0f} old classes)")
    for ax, (_, title) in zip(axes, measures):
        ax.set_title(title, fontsize=9, loc="left")
    save(fig, out_dir, "profile_scaling")


if __name__ == "__main__":
    main()
