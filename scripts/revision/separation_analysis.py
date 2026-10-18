"""Reviewer #3, points 1 and 6: what the separation loss does to intra- vs inter-task separation.

Compares two configurations paired by seed (default: full method vs w/o SL, from scripts/revision/e2_separation.sh):
  1. Test errors after each step, split into intra-task (wrong class, right task) and inter-task errors toward a more
     recent task (task-recency bias) or an older one. Needs results/preds-t*.npz (written for every ada_gauss run).
  2. Squared Mahalanobis distances between class means, for intra- and inter-task pairs, with the fraction of pairs
     below the margin m. Needs results/class_stats-t*.npz (--save-class-stats).
  3. During training: fraction of intra/inter pairs violating the margin, share of violating pairs that are
     inter-task, and the Eq. 6 approximation error (the last two need --sep-monitor when gamma_sep is 0).

  python scripts/revision/separation_analysis.py --out ../results/revision \
    ../results/cifar100_icarl_ada_gauss_rev-cifar-10x10-adagauss-plus-sepmon \
    ../results/cifar100_icarl_ada_gauss_rev-cifar-10x10-wo-sl-sepmon
"""
import argparse
import csv
import os

import numpy as np

from runs import fmt, load_runs, paired, paired_test

ERROR_KINDS = ["intra-task", "inter-task, to newer task", "inter-task, to older task"]
TRAIN_STATS = ["sep_active", "sep_active_intra", "sep_active_inter", "sep_viol_inter_share",
               "sep_cov_relerr", "sep_pooled_relerr"]


def error_breakdown(run):
    """(steps x 3) % of test samples per error kind, for every step with saved predictions."""
    out = []
    for t, p in run.arrays("preds").items():
        targets, pred, task = p["targets"], p["tag"], p["task"]
        starts = np.array([targets[task == u].min() for u in range(t + 1)])
        pred_task = np.searchsorted(starts, pred, side="right") - 1
        wrong = pred != targets
        out.append([100 * np.mean(wrong & (pred_task == task)), 100 * np.mean(wrong & (pred_task > task)),
                    100 * np.mean(wrong & (pred_task < task))])
    return np.array(out)


def pair_distances(stats, means_key, cov_key):
    """Squared Mahalanobis distances between class means under the pooled covariance, split by task."""
    means, cov = stats[means_key], stats[cov_key] + 1e-6 * np.eye(stats[cov_key].shape[0])
    offsets = stats["task_offset"]
    task_of = np.searchsorted(offsets, np.arange(len(means)), side="right") - 1
    diff = means[:, None, :] - means[None, :, :]
    d2 = np.einsum("ijk,kl,ijl->ij", diff, np.linalg.inv(cov), diff)
    iu = np.triu_indices(len(means), 1)
    same = task_of[iu[0]] == task_of[iu[1]]
    return d2[iu][same], d2[iu][~same]


def distance_summary(run, means_key, cov_key):
    """Median D2 and fraction of pairs below the margin, intra vs inter, after the last task."""
    stats = run.arrays("class_stats")
    if not stats:
        return None
    last = stats[max(stats)]
    m = float(last["sep_margin"])
    intra, inter = pair_distances(last, means_key, cov_key)
    return {"median_intra": np.median(intra), "median_inter": np.median(inter),
            "below_m_intra": 100 * np.mean(intra < m), "below_m_inter": 100 * np.mean(inter < m)}, (intra, inter, m)


def training_stats(run):
    """Mean over tasks t >= 1 and epochs of each separation statistic logged during backbone training, in %."""
    out = {}
    for name in TRAIN_STATS:
        values = [v for t, rows in run.scalars("backbone", name).items() if t > 0 for _, v in rows]
        if values:
            out[name] = 100 * np.mean(values)
    return out


def std(values):
    return np.std(values, ddof=1) if len(values) > 1 else np.nan


def compare(table, title, name, va, vb):
    table.append(dict(section=title, quantity=name, a_mean=np.mean(va), a_std=std(va), b_mean=np.mean(vb),
                      b_std=std(vb), **paired_test(va, vb)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir_a", help="e.g. full method")
    parser.add_argument("dir_b", help="e.g. w/o SL")
    parser.add_argument("--labels", nargs=2, default=["Full", "w/o SL"])
    parser.add_argument("--out", help="folder for the CSV table and figures")
    args = parser.parse_args()
    lab_a, lab_b = args.labels
    runs_a, runs_b = load_runs(args.dir_a), load_runs(args.dir_b)
    seeds = paired(runs_a, runs_b)
    ra, rb = [runs_a[s] for s in seeds], [runs_b[s] for s in seeds]
    table = []

    errs = {lab: np.array([error_breakdown(r) for r in runs]) for lab, runs in ((lab_a, ra), (lab_b, rb))}
    for k, kind in enumerate(ERROR_KINDS):
        compare(table, "test errors after the last task (% of samples)", kind,
                errs[lab_a][:, -1, k], errs[lab_b][:, -1, k])
    for k, kind in enumerate(ERROR_KINDS):
        compare(table, "test errors averaged over steps 2..T (% of samples)", kind,
                errs[lab_a][:, 1:, k].mean(1), errs[lab_b][:, 1:, k].mean(1))

    ecdf = {}
    for means_key, cov_key, where in (("eval_means", "eval_pooled_cov", "test features"),
                                      ("mem_means", "mem_pooled_cov", "memorized Gaussians")):
        sa = [distance_summary(r, means_key, cov_key) for r in ra]
        sb = [distance_summary(r, means_key, cov_key) for r in rb]
        if any(s is None for s in sa + sb):
            print("  no class_stats for some runs (run with --save-class-stats); skipping distances")
            break
        for q in sa[0][0]:
            compare(table, f"D2 between class means after the last task, {where}", q,
                    [s[0][q] for s in sa], [s[0][q] for s in sb])
        ecdf[where] = {lab_a: [s[1] for s in sa], lab_b: [s[1] for s in sb]}

    ta, tb = [training_stats(r) for r in ra], [training_stats(r) for r in rb]
    for name in TRAIN_STATS:
        if all(name in s for s in ta + tb):
            compare(table, "during training, tasks 2..T (%)", name, [s[name] for s in ta], [s[name] for s in tb])
        elif any(name in s for s in ta + tb):
            for lab, stats in ((lab_a, ta), (lab_b, tb)):
                if all(name in s for s in stats):
                    v = [s[name] for s in stats]
                    print(f"  {lab}: {name} = {fmt(np.mean(v), std(v))} % (missing for the other configuration)")

    print(f"\nSeeds: {seeds}. Δ = {lab_b} − {lab_a}, mean ± std over seeds.\n")
    section = None
    for r in table:
        if r["section"] != section:
            section = r["section"]
            print(f"\n### {section}\n\n| Quantity | {lab_a} | {lab_b} | Δ (95% CI) | p t-test | p Wilcoxon |\n|---|---|---|---|---|---|")
        print(f"| {r['quantity']} | {fmt(r['a_mean'], r['a_std'])} | {fmt(r['b_mean'], r['b_std'])} "
              f"| {r['mean_diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['p_ttest']:.3g} | {r['p_wilcoxon']:.3g} |")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "separation_analysis.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        plot(errs, ecdf, args.out)
        print(f"\nTable and figures written to {args.out}")


def plot(errs, ecdf, out_dir):
    from plot_style import SERIES, TEXT_2, plt, save
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for k, (ax, kind) in enumerate(zip(axes, ERROR_KINDS)):
        for color, (label, e) in zip(SERIES, errs.items()):
            steps = np.arange(1, e.shape[1] + 1)
            mean = e[:, :, k].mean(0)
            ax.plot(steps, mean, marker="o", color=color, label=label)
            if len(e) > 1:
                sd = e[:, :, k].std(0, ddof=1)
                ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
        ax.set_title(kind.capitalize(), fontsize=9, loc="left")
        ax.set_xlabel("Number of tasks")
        ax.set_xticks(steps)
    axes[0].set_ylabel("Test samples (%)")
    axes[0].legend()
    save(fig, out_dir, "errors_intra_inter")

    for where, data in ecdf.items():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
        for p, (ax, title) in enumerate(zip(axes, ("Intra-task pairs", "Inter-task pairs"))):
            m = None
            for color, (label, per_seed) in zip(SERIES, data.items()):
                values = np.sort(np.concatenate([s[p] for s in per_seed]))
                m = per_seed[0][2]
                ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=color, label=label)
            ax.axvline(m, color=TEXT_2, linewidth=0.8, linestyle="--")
            ax.annotate(f"m = {m:g}", (m, 0.95), xytext=(4, 0), textcoords="offset points", color=TEXT_2, fontsize=8)
            ax.set_xscale("log")
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xlabel("D² between class means (log scale)")
        axes[0].set_ylabel("Fraction of pairs")
        axes[0].legend(loc="lower right")
        save(fig, out_dir, "d2_ecdf_" + where.replace(" ", "_"))


if __name__ == "__main__":
    main()
