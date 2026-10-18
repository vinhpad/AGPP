"""Reviewer #3, points 2 and 3: baseline vs method, paired by seed, on one or more splits.

Per split: A_last, A_inc and forgetting on fixed old tasks (mean ± std over seeds) with the paired difference,
its 95% CI, paired t-test and exact Wilcoxon p-values (Holm-adjusted across splits); the final forgetting of
every old task; and the per-step gaps behind Fig. 2. With --out, also CSV tables and, per split, a figure with
accuracy on all seen classes and on the classes of task 1 after each step (mean ± std).

  python scripts/revision/paired_stats.py --out ../results/revision \
    --pair cifar-10x10 ../results/cifar100_icarl_ada_gauss_rev-cifar-10x10-adagauss \
                       ../results/cifar100_icarl_ada_gauss_rev-cifar-10x10-adagauss-plus
"""
import argparse
import csv
import os

import numpy as np

from runs import fmt, holm, load_runs, paired, paired_test

METRICS = [("A_last", lambda r: r.a_last()), ("A_inc", lambda r: r.a_inc()),
           ("Forgetting", lambda r: r.forgetting())]


def std(values):
    return np.std(values, ddof=1) if len(values) > 1 else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", nargs=3, action="append", required=True, metavar=("SPLIT", "BASELINE_DIR", "METHOD_DIR"))
    parser.add_argument("--labels", nargs=2, default=["AdaGauss", "AdaGauss+"])
    parser.add_argument("--out", help="folder for the CSV tables and figures")
    args = parser.parse_args()
    lab_a, lab_b = args.labels

    rows, per_task, curves = [], [], {}
    for split, dir_a, dir_b in args.pair:
        runs_a, runs_b = load_runs(dir_a), load_runs(dir_b)
        seeds = paired(runs_a, runs_b)
        ra, rb = [runs_a[s] for s in seeds], [runs_b[s] for s in seeds]
        for metric, f in METRICS:
            va, vb = [f(r) for r in ra], [f(r) for r in rb]
            rows.append(dict(split=split, metric=metric, seeds=" ".join(map(str, seeds)),
                             a_mean=np.mean(va), a_std=std(va), b_mean=np.mean(vb), b_std=std(vb),
                             **paired_test(va, vb)))
        fa, fb = np.array([r.forgetting_per_task() for r in ra]), np.array([r.forgetting_per_task() for r in rb])
        for i in range(fa.shape[1]):
            per_task.append(dict(split=split, task=i + 1, a_mean=fa[:, i].mean(), a_std=std(fa[:, i]),
                                 b_mean=fb[:, i].mean(), b_std=std(fb[:, i]), diff_mean=(fb[:, i] - fa[:, i]).mean()))
        curves[split] = {lab: (np.array([r.step_acc() for r in runs]), np.array([100 * r.acc[:, 0] for r in runs]))
                         for lab, runs in ((lab_a, ra), (lab_b, rb))}

    for metric, _ in METRICS:
        idx = [i for i, r in enumerate(rows) if r["metric"] == metric]
        for key in ("p_ttest", "p_wilcoxon"):
            for i, p in zip(idx, holm([rows[i][key] for i in idx])):
                rows[i][key + "_holm"] = p

    print(f"\n## Paired comparison ({lab_b} − {lab_a}); mean ± std over seeds. Lower forgetting is better.\n")
    print(f"| Split | Metric | {lab_a} | {lab_b} | Δ (95% CI) | p t-test (Holm) | p Wilcoxon (Holm) | n |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['split']} | {r['metric']} | {fmt(r['a_mean'], r['a_std'])} | {fmt(r['b_mean'], r['b_std'])} "
              f"| {r['mean_diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
              f"| {r['p_ttest']:.3g} ({r['p_ttest_holm']:.3g}) | {r['p_wilcoxon']:.3g} ({r['p_wilcoxon_holm']:.3g}) | {r['n']} |")

    print("\n## Forgetting of each old task after the last task (max over earlier steps − final accuracy)\n")
    print(f"| Split | Task | {lab_a} | {lab_b} | Δ |")
    print("|---|---|---|---|---|")
    for r in per_task:
        print(f"| {r['split']} | {r['task']} | {fmt(r['a_mean'], r['a_std'])} | {fmt(r['b_mean'], r['b_std'])} | {r['diff_mean']:+.2f} |")

    print(f"\n## Accuracy on all seen classes after each step, and the gap ({lab_b} − {lab_a}) behind Fig. 2\n")
    for split, c in curves.items():
        sa, sb = c[lab_a][0], c[lab_b][0]
        gap = sb - sa
        print(f"{split}:")
        for k in range(sa.shape[1]):
            print(f"  step {k + 1:2d}: {lab_a} {fmt(sa[:, k].mean(), std(sa[:, k]))}  {lab_b} {fmt(sb[:, k].mean(), std(sb[:, k]))}"
                  f"  gap {fmt(gap[:, k].mean(), std(gap[:, k]))}")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for name, table in (("paired_metrics.csv", rows), ("forgetting_per_task.csv", per_task)):
            with open(os.path.join(args.out, name), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        plot_curves(curves, args.out)
        print(f"\nTables and figures written to {args.out}")


def plot_curves(curves, out_dir):
    from plot_style import SERIES, plt, save
    for split, c in curves.items():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
        for ax, which, title in ((axes[0], 0, "All classes seen so far"), (axes[1], 1, "Classes of task 1")):
            for color, (label, data) in zip(SERIES, c.items()):
                values = data[which]
                steps = np.arange(1, values.shape[1] + 1)
                mean = values.mean(0)
                ax.plot(steps, mean, marker="o", color=color, label=label)
                if len(values) > 1:
                    ax.fill_between(steps, mean - values.std(0, ddof=1), mean + values.std(0, ddof=1), color=color,
                                    alpha=0.15, linewidth=0)
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xlabel("Number of tasks")
            ax.set_xticks(steps)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].legend()
        save(fig, out_dir, f"curves_{split}")


if __name__ == "__main__":
    main()
