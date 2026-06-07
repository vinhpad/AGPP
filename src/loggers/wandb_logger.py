import os
import numpy as np

from loggers.exp_logger import ExperimentLogger


class Logger(ExperimentLogger):
    """Weights & Biases logger.

    Plugs into the existing ``MultiLogger`` framework: enable with ``--log wandb``
    (combinable, e.g. ``--log disk wandb``). Configuration is taken from the standard
    W&B environment variables so nothing is hardcoded:

        WANDB_PROJECT   (default: "adagauss-plus")   target project
        WANDB_ENTITY    (optional)                    team / user
        WANDB_RUN_GROUP (optional)                    group several seeds together
        WANDB_MODE      (optional: online|offline|disabled)

    A single run is created per experiment, named after ``exp_name``. Scalars logged
    via ``log_scalar`` share a monotonic step keyed on (task, iter) so every metric of
    the same epoch lands on the same x; each is also mirrored to a task-agnostic tag so
    you get one continuous curve across the whole incremental run.
    """

    def __init__(self, log_path, exp_name, begin_time=None):
        super(Logger, self).__init__(log_path, exp_name, begin_time)
        try:
            import wandb
        except ImportError as e:
            raise RuntimeError(
                "--log wandb requires the 'wandb' package (pip install wandb)."
            ) from e
        self.wandb = wandb
        self.run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "adagauss-plus"),
            entity=os.environ.get("WANDB_ENTITY"),
            group=os.environ.get("WANDB_RUN_GROUP"),
            name=exp_name,
            dir=log_path,
            reinit=True,
        )
        self._step = 0
        self._last_key = None

    def _bump_step(self, task, iter):
        # keep the W&B step monotonic (epochs reset to 0 each task) while letting all
        # metrics of one (task, iter) accumulate onto the same step.
        key = (task, iter)
        if key != self._last_key:
            self._step += 1
            self._last_key = key
        return self._step

    def log_scalar(self, task, iter, name, value, group=None, curtime=None):
        tag = "{}/{}".format(group, name) if group else name
        step = self._bump_step(task, iter)
        self.wandb.log(
            {
                "t{}/{}".format(task, tag): value,  # per-task curve
                tag: value,                          # continuous curve across tasks
                "task": task,
                "epoch": iter,
            },
            step=step,
        )

    def log_args(self, args):
        self.wandb.config.update(vars(args), allow_val_change=True)

    def log_result(self, array, name, step):
        if array.ndim == 1:
            self.wandb.log({"results/{}".format(name): float(array[step])}, step=self._step)
        elif array.ndim == 2:
            # accuracy matrix: report the running average over tasks seen so far
            row = array[step, :step + 1]
            self.wandb.log(
                {"results/{}_avg".format(name): float(100 * np.mean(row))},
                step=self._step,
            )

    def log_figure(self, name, iter, figure, curtime=None):
        self.wandb.log({name: self.wandb.Image(figure)}, step=self._step)

    def save_model(self, state_dict, task):
        # checkpoints are saved to disk by ada_gauss / disk_logger; skip the upload.
        pass

    def __del__(self):
        try:
            self.run.finish()
        except Exception:
            pass
