from contextlib import contextmanager
import json
import logging
import threading
import torch
import torch.nn as nn
from pathlib import Path
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf


VALID_COMPILE_MODES = frozenset(
    {"none", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"}
)


def _maybe_compile_attr(parent: nn.Module, attr: str, *, mode: str, dynamic: bool) -> bool:
    submod = getattr(parent, attr, None)
    if not isinstance(submod, nn.Module) or isinstance(submod, nn.Identity):
        return False
    if hasattr(submod, "_orig_mod"):
        return False
    # CUDA-graph modes (reduce-overhead / max-autotune) conflict with dynamic sparse shapes.
    effective_mode = "default" if (dynamic and mode in {"reduce-overhead", "max-autotune"}) else mode
    setattr(parent, attr, torch.compile(submod, mode=effective_mode, dynamic=dynamic))
    return True


def compile_hjepa_model(world_model: nn.Module, mode: str = "default") -> int:
    """Compile H-JEPA's compute-heavy leaf modules (encoders, projectors, predictors).

    Compiles the actual `__call__` submodules rather than wrapping `ProjectedEncoder`
    (whose `encode_info` bypasses `forward`) or `HJEPA` (preserving `get_level` and
    clean checkpoint unwrapping via `unwrapped_compiled_modules`).
    """
    mode = str(mode or "none").lower()
    if mode not in VALID_COMPILE_MODES:
        raise ValueError(
            f"Unsupported compile mode '{mode}'. Choose from {sorted(VALID_COMPILE_MODES)}"
        )
    if mode == "none" or not hasattr(torch, "compile"):
        return 0

    compiled = 0
    for jepa in getattr(world_model, "jepas", [world_model]):
        is_level1 = int(getattr(jepa, "level", 1)) == 1
        enc = getattr(jepa, "encoder", None)
        if enc is not None:
            if hasattr(enc, "pixel_encoder") and hasattr(enc, "proprio_encoder"):
                compiled += int(_maybe_compile_attr(enc.pixel_encoder, "encoder", mode=mode, dynamic=is_level1))
                compiled += int(_maybe_compile_attr(enc.pixel_encoder, "projector", mode=mode, dynamic=is_level1))
                compiled += int(_maybe_compile_attr(enc.proprio_encoder, "encoder", mode=mode, dynamic=is_level1))
                compiled += int(_maybe_compile_attr(enc.proprio_encoder, "projector", mode=mode, dynamic=is_level1))
                compiled += int(_maybe_compile_attr(enc, "projector", mode=mode, dynamic=is_level1))
            else:
                compiled += int(_maybe_compile_attr(enc, "encoder", mode=mode, dynamic=is_level1))
                compiled += int(_maybe_compile_attr(enc, "projector", mode=mode, dynamic=is_level1))
        compiled += int(_maybe_compile_attr(jepa, "predictor", mode=mode, dynamic=False))

    logging.info(f"Compiled {compiled} H-JEPA submodules with torch.compile(mode='{mode}')")
    return compiled


@contextmanager
def unwrapped_compiled_modules(root: nn.Module):
    """Temporarily replace any `torch.compile` OptimizedModule children with their
    underlying `_orig_mod` so `torch.save(model, path)` pickles cleanly and eager
    planning eval does not trigger recompilation."""
    swapped: list[tuple[nn.Module, str, nn.Module]] = []

    def _visit(module: nn.Module) -> None:
        for name, child in list(module._modules.items()):
            if child is None:
                continue
            orig = getattr(child, "_orig_mod", None)
            if isinstance(orig, nn.Module):
                module._modules[name] = orig
                swapped.append((module, name, child))
                _visit(orig)
            else:
                _visit(child)

    _visit(root)
    try:
        yield root
    finally:
        for parent, name, compiled_child in reversed(swapped):
            parent._modules[name] = compiled_child


def resolve_model_checkpoint_path(run_name: str, cache_dir: str | None):
    """Resolve a run name/path to an on-disk *_object.ckpt path."""
    run_path = Path(run_name).expanduser()
    if run_path.suffix == '.ckpt':
        if run_path.exists():
            return run_path

        if not run_path.is_absolute():
            import stable_worldmodel as swm

            cached_path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)
            if cached_path.exists():
                return cached_path

        raise FileNotFoundError(
            f'Checkpoint path does not exist: {run_path}. Launch pretraining first.'
        )

    if not run_path.exists():
        import stable_worldmodel as swm

        run_path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)

    if run_path.is_dir():
        ckpt_files = list(run_path.glob('*_object.ckpt'))
        ckpt_files.sort(key=lambda x: x.stat().st_ctime, reverse=True)
        if not ckpt_files:
            raise FileNotFoundError(
                f'No *_object.ckpt found in directory: {run_path}'
            )
        return ckpt_files[0]

    path = Path(f'{run_path}_object.ckpt')
    if not path.exists():
        raise FileNotFoundError(
            f'Checkpoint path does not exist: {path}. Launch pretraining first.'
        )
    return path


def resolve_checkpoint_config_path(
    ckpt_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    """Resolve the training config associated with a model checkpoint."""
    path = (
        Path(config_path).expanduser()
        if config_path is not None
        else Path(ckpt_path).expanduser().parent / "config.yaml"
    )
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    return path


def load_training_config_for_checkpoint(
    ckpt_path: str | Path,
    config_path: str | Path | None = None,
):
    return OmegaConf.load(resolve_checkpoint_config_path(ckpt_path, config_path))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class DebugArtifactCleanupCallback(Callback):
    """Delete environment dump artifacts as soon as they appear."""

    def __init__(self, enabled, run_dir, poll_interval=0.1):
        super().__init__()
        self.enabled = enabled
        self.run_dir = Path(run_dir)
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread = None

    def _cleanup_once(self):
        if not self.enabled:
            return

        candidate_dirs = {
            Path.cwd(),
            Path(__file__).resolve().parent,
            self.run_dir,
        }

        patterns = (
            "environment.json",
            "environment_v*.json",
            "requirements_frozen.txt",
            "requirements_frozen_v*.txt",
        )

        for directory in candidate_dirs:
            if not directory.exists():
                continue
            for pattern in patterns:
                for artifact_path in directory.glob(pattern):
                    if artifact_path.exists():
                        artifact_path.unlink()
                        logging.info(f"Removed debug artifact: {artifact_path}")

    def _watch_loop(self):
        while not self._stop_event.is_set():
            self._cleanup_once()
            self._stop_event.wait(self.poll_interval)

    def setup(self, trainer, pl_module, stage):
        if not self.enabled or stage != "fit":
            return
        self._cleanup_once()
        self._thread = threading.Thread(
            target=self._watch_loop,
            name="debug-artifact-cleaner",
            daemon=True,
        )
        self._thread.start()

    def teardown(self, trainer, pl_module, stage):
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=2)
        self._cleanup_once()

    def on_exception(self, trainer, pl_module, exception):
        self._cleanup_once()


class ModelObjectCallBack(Callback):
    """Save the model object periodically and when training finishes."""

    def __init__(self, dirpath, filename='model_object', epoch_interval=1):
        super().__init__()
        self.dirpath, self.filename, self.epoch_interval = (
            Path(dirpath),
            filename,
            epoch_interval,
        )
        self._saved_final = False

    def _save_final(self, trainer, pl_module):
        if self._saved_final or not trainer.is_global_zero:
            return
        path = self.dirpath / f'{self.filename}_object.ckpt'
        with unwrapped_compiled_modules(pl_module.model):
            torch.save(pl_module.model, path)
        self._saved_final = True
        logging.info(f'Saved final world model to {path}')

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        epoch = trainer.current_epoch + 1
        if epoch % self.epoch_interval == 0:
            path = self.dirpath / f'{self.filename}_epoch_{epoch}_object.ckpt'
            with unwrapped_compiled_modules(pl_module.model):
                torch.save(pl_module.model, path)
            logging.info(f'Saved world model to {path}')
        if epoch == trainer.max_epochs:
            self._save_final(trainer, pl_module)

    def on_train_end(self, trainer, pl_module):
        self._save_final(trainer, pl_module)


def _batches_done(trainer) -> int:
    """Train batches processed so far in this run, restored from a resume checkpoint."""
    return int(trainer.fit_loop.epoch_loop.batch_progress.total.processed)


class ResumeCheckpoint(Callback):
    """Full training state (weights, optimizer, scheduler, loop counters) to `path`.

    Written atomically every `every_n` train batches and at every epoch end, so a preempted
    run resumes mid-epoch (`ResumableManager` in main_hjepa.py loads it). The dataloader is
    not fast-forwarded: the resumed epoch restarts its sample order.
    """

    def __init__(self, path: Path, every_n: int):
        super().__init__()
        self.path, self.every_n = Path(path), int(every_n)

    def _save(self, trainer) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        trainer.save_checkpoint(str(tmp))
        if trainer.is_global_zero:
            tmp.replace(self.path)
            logging.info(f"Resume checkpoint after train batch {_batches_done(trainer)} -> {self.path}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if _batches_done(trainer) % self.every_n == 0:
            self._save(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        self._save(trainer)


class PlanningEvalCallback(Callback):
    """Run the planning eval at the end of training and, if `every_n_epochs` > 0, every
    `every_n_epochs` epochs; planner seed = model seed."""

    def __init__(
        self,
        *,
        enabled,
        eval_cfg,
        run_dir,
        seed,
        output_subdir="planning_eval",
        run_on_train_end=True,
        every_n_epochs=0,
    ):
        super().__init__()
        self.enabled = enabled
        self.eval_cfg = eval_cfg
        self.run_dir = Path(run_dir)
        self.seed = int(seed)
        self.output_subdir = output_subdir
        self.run_on_train_end = run_on_train_end
        self.every_n_epochs = int(every_n_epochs)
        self._last_eval_step = None

    @staticmethod
    def _set_planning_seed(cfg, seed):
        solver_cfg = cfg.solver
        if solver_cfg.get("solvers", None) is not None:
            for level_solver in solver_cfg.solvers.values():
                level_solver.seed = int(seed)
            return

        solver_cfg.seed = int(seed)

    def _log_metrics(self, trainer, metrics, step):
        logger = trainer.logger
        if logger is None:
            return

        prefix = f"planning_eval/{self.eval_cfg.config_name}"
        scalar_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                scalar_metrics[f"{prefix}/{key}"] = float(value)
            elif isinstance(value, (int, float)):
                scalar_metrics[f"{prefix}/{key}"] = value

        if scalar_metrics:
            logger.log_metrics(scalar_metrics, step=step)

    def _run_eval(self, trainer, pl_module, epoch):
        from planning_eval import load_eval_config, run_planning_eval

        cfg = load_eval_config(config_name=self.eval_cfg.config_name)
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        overrides = self.eval_cfg.get("overrides", None)
        if overrides is not None:
            cfg = OmegaConf.merge(cfg, overrides)
        self._set_planning_seed(cfg, self.seed)

        module_states = [
            (module, module.training) for module in pl_module.model.modules()
        ]
        try:
            with unwrapped_compiled_modules(pl_module.model):
                pl_module.model.eval()
                metrics = run_planning_eval(
                    cfg,
                    model=pl_module.model,
                    results_dir=self.run_dir / self.output_subdir / f"epoch_{epoch:04d}",
                )
        finally:
            for module, was_training in module_states:
                module.train(was_training)

        self._log_metrics(trainer, metrics, trainer.global_step)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if not self.enabled or not self.every_n_epochs or epoch % self.every_n_epochs:
            return

        trainer.strategy.barrier("planning_eval_epoch_start")
        if trainer.is_global_zero:
            self._run_eval(trainer, pl_module, epoch)
        trainer.strategy.barrier("planning_eval_epoch_end")
        self._last_eval_step = trainer.global_step

    def on_train_end(self, trainer, pl_module):
        if not self.enabled or not self.run_on_train_end or trainer.global_step <= 0:
            return
        if self._last_eval_step == trainer.global_step:
            return

        trainer.strategy.barrier("planning_eval_final_start")
        if trainer.is_global_zero:
            self._run_eval(trainer, pl_module, trainer.current_epoch + 1)
        trainer.strategy.barrier("planning_eval_final_end")


class EpochMetricsSummaryCallback(Callback):
    """Aggregate scalar batch outputs per epoch and append them to `epoch_metrics.jsonl`.

    Records both train and validation epoch means (losses, effective rank,
    centered energy fraction, SADL supply/demand diagnostics) for downstream
    stability and collapse-rate benchmarking.
    """

    TRACKED_PREFIXES = ("encoder_", "embed_eff_rank", "embed_centered_energy", "sadl_")

    def __init__(self, run_dir: str | Path, filename: str = "epoch_metrics.jsonl"):
        super().__init__()
        self.path = Path(run_dir) / filename
        self._train_sums: dict[str, float] = {}
        self._train_counts: dict[str, int] = {}
        self._val_sums: dict[str, float] = {}
        self._val_counts: dict[str, int] = {}
        self._last_train_summary: dict[str, float] = {}

    @classmethod
    def _is_tracked(cls, key: str, value) -> bool:
        if not (isinstance(value, (int, float)) or (torch.is_tensor(value) and value.ndim == 0)):
            return False
        return "loss" in key or key.startswith(cls.TRACKED_PREFIXES)

    @staticmethod
    def _accumulate(sums: dict[str, float], counts: dict[str, int], outputs) -> None:
        if not isinstance(outputs, dict):
            return
        for key, value in outputs.items():
            if not EpochMetricsSummaryCallback._is_tracked(key, value):
                continue
            scalar = float(value.detach().item()) if torch.is_tensor(value) else float(value)
            sums[key] = sums.get(key, 0.0) + scalar
            counts[key] = counts.get(key, 0) + 1

    @staticmethod
    def _finalize(sums: dict[str, float], counts: dict[str, int], prefix: str) -> dict[str, float]:
        return {f"{prefix}/{k}": sums[k] / counts[k] for k in sorted(sums) if counts.get(k, 0) > 0}

    def on_train_epoch_start(self, trainer, pl_module):
        self._train_sums.clear()
        self._train_counts.clear()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._accumulate(self._train_sums, self._train_counts, outputs)

    def on_train_epoch_end(self, trainer, pl_module):
        self._last_train_summary = self._finalize(self._train_sums, self._train_counts, "train")

    def on_validation_epoch_start(self, trainer, pl_module):
        self._val_sums.clear()
        self._val_counts.clear()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.sanity_checking:
            return
        self._accumulate(self._val_sums, self._val_counts, outputs)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        train_summary = self._finalize(self._train_sums, self._train_counts, "train")
        val_summary = self._finalize(self._val_sums, self._val_counts, "val")
        record = {
            "epoch": int(trainer.current_epoch) + 1,
            "global_step": int(trainer.global_step),
            **train_summary,
            **val_summary,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
