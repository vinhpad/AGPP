"""Load the runs that src/main_incremental.py writes into an experiment folder.

Every run in a folder shares the folder but has its own timestamp: args-<stamp>.txt, raw_log-<stamp>.txt,
stdout-<stamp>.txt and results/<name>-<stamp>.txt (or results/<name>-t<task>-<stamp>.npz for arrays).
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np


class Run:
    def __init__(self, exp_dir, stamp):
        self.exp_dir, self.stamp = exp_dir, stamp
        with open(os.path.join(exp_dir, f"args-{stamp}.txt")) as f:
            self.args = json.load(f)
        self.seed = self.args["seed"]

    def result(self, name):
        """A matrix or vector written by logger.log_result (e.g. acc_tag, wavg_accs_tag)."""
        path = os.path.join(self.exp_dir, "results", f"{name}-{self.stamp}.txt")
        return np.atleast_2d(np.loadtxt(path)) if os.path.exists(path) else None

    def arrays(self, name):
        """{task: npz} for the arrays written by logger.log_arrays (e.g. preds, class_stats)."""
        out = {}
        for path in glob.glob(os.path.join(self.exp_dir, "results", f"{name}-t*-{self.stamp}.npz")):
            task = int(re.search(r"-t(\d+)-", os.path.basename(path)).group(1))
            out[task] = np.load(path)
        return dict(sorted(out.items()))

    def scalars(self, group, name):
        """{task: [(iter, value), ...]} for one scalar of raw_log."""
        out = defaultdict(list)
        path = os.path.join(self.exp_dir, f"raw_log-{self.stamp}.txt")
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    row = json.loads(line)
                    if row["group"] == group and row["name"] == name:
                        out[row["task"]].append((row["iter"], row["value"]))
        return dict(out)

    @property
    def finished(self):
        path = os.path.join(self.exp_dir, f"stdout-{self.stamp}.txt")
        return os.path.exists(path) and "Done!" in open(path).read()[-2000:]

    # --- standard metrics on the task-agnostic accuracy matrix a[k, i] (accuracy on task i after task k) ---
    @property
    def acc(self):
        return self.result("acc_tag")

    def a_last(self):
        """Final average accuracy over tasks (paper: A_last)."""
        return 100 * self.acc[-1].mean()

    def step_acc(self):
        """Accuracy on all classes seen so far, after each task (class-weighted, as in the paper)."""
        return 100 * self.result("wavg_accs_tag").ravel()

    def a_inc(self):
        return self.step_acc().mean()

    def forgetting_per_task(self):
        """f_i = max_{k<T} a[k, i] - a[T, i] for every old task i < T (Chaudhry et al., 2018)."""
        a = self.acc
        return 100 * (a[:-1, :-1].max(0) - a[-1, :-1])

    def forgetting(self):
        return self.forgetting_per_task().mean()


def load_runs(exp_dir):
    """Finished runs of one experiment folder, one per seed (the latest run wins if a seed was repeated)."""
    if not os.path.isdir(exp_dir):
        sys.exit(f"Not a folder: {exp_dir}")
    by_seed = {}
    for path in sorted(glob.glob(os.path.join(exp_dir, "args-*.txt"))):
        run = Run(exp_dir, os.path.basename(path)[len("args-"):-len(".txt")])
        if not run.finished:
            print(f"  skipping unfinished run {run.stamp} in {exp_dir}", file=sys.stderr)
            continue
        if run.seed in by_seed:
            print(f"  seed {run.seed} appears twice in {exp_dir}; using {run.stamp}", file=sys.stderr)
        by_seed[run.seed] = run
    if not by_seed:
        sys.exit(f"No finished runs in {exp_dir}")
    return dict(sorted(by_seed.items()))


def paired(runs_a, runs_b):
    """Seeds present in both folders, with a warning for the ones that cannot be paired."""
    seeds = sorted(set(runs_a) & set(runs_b))
    unpaired = sorted(set(runs_a) ^ set(runs_b))
    if unpaired:
        print(f"  unpaired seeds left out: {unpaired}", file=sys.stderr)
    if not seeds:
        sys.exit("No seed is present in both folders")
    return seeds


def paired_test(a, b):
    """Paired comparison of b - a over seeds: mean, std, 95% CI, paired t-test and exact Wilcoxon p."""
    from scipy import stats
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    out = {"n": n, "mean_diff": d.mean(), "std_diff": d.std(ddof=1) if n > 1 else np.nan,
           "ci_low": np.nan, "ci_high": np.nan, "p_ttest": np.nan, "p_wilcoxon": np.nan}
    if n > 1 and d.std(ddof=1) > 0:
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        out.update(ci_low=d.mean() - half, ci_high=d.mean() + half, p_ttest=stats.ttest_rel(b, a).pvalue)
        # exact two-sided Wilcoxon: with n=5 its smallest possible p-value is 0.0625
        out["p_wilcoxon"] = stats.wilcoxon(d, method="exact").pvalue if np.any(d != 0) else 1.0
    return out


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (NaNs are kept and ignored)."""
    p = np.asarray(pvalues, float)
    adjusted = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def fmt(mean, std):
    return f"{mean:.2f} ± {std:.2f}"
