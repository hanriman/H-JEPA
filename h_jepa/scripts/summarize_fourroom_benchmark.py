#!/usr/bin/env python3
"""Aggregate and report the FourRoom Mini 2x2 benchmark (BN/LN x SIGReg/SADL).

Reads per-run `epoch_metrics.jsonl` and planning evaluation `metrics.yaml`
directories (`eval_id` / `planning_eval`, plus any `eval_ood_*`) under
`$HJEPA_HOME/ckpts/<env>/` and produces a Markdown table and JSON report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any


VARIANT_SPECS = (
    ("baseline", "H-JEPA (BN + SIGReg)"),
    ("ln", "H-JEPA + LayerNorm"),
    ("sadl", "H-JEPA + SADL (BN)"),
    ("ln_sadl", "H-JEPA + LayerNorm + SADL"),
)

ENV_DEFAULTS = {
    "fourroom_mini": {
        "model_prefix": "fourroom_mini_hjepa_l2_",
        "ood_suites": ("ood_dark_bg", "ood_tint_bg", "ood_brightness", "ood_d3"),
    },
    "pusht_10k": {
        "model_prefix": "pusht_10k_hjepa_l2_",
        "ood_suites": ("ood_dark_bg", "ood_tint_bg", "ood_brightness"),
    },
}

DEFAULT_OOD_SUITES = ENV_DEFAULTS["fourroom_mini"]["ood_suites"]


def _load_yaml_simple(path: Path) -> dict[str, Any]:
    """Load metrics.yaml using PyYAML/OmegaConf if available, else a minimal parser."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text) or {}
    except ImportError:
        pass
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(OmegaConf.create(text), resolve=True)
    except ImportError:
        pass

    result: dict[str, Any] = {}
    for line in text.splitlines():
        if not line or line.startswith((" ", "-", "#")) or ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        if not v or v in {"null", "~"}:
            result[k.strip()] = None
        else:
            try:
                result[k.strip()] = float(v)
            except ValueError:
                result[k.strip()] = v.strip("'\"")
    return result


def _load_epoch_metrics(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "epoch_metrics.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _find_id_metrics(run_dir: Path) -> dict[str, Any] | None:
    direct = run_dir / "eval_id" / "metrics.yaml"
    if direct.is_file():
        return _load_yaml_simple(direct)
    plan_dir = run_dir / "planning_eval"
    if plan_dir.is_dir():
        candidates = sorted(plan_dir.glob("epoch_*/metrics.yaml"))
        if candidates:
            return _load_yaml_simple(candidates[-1])
    return None


def _find_ood_metrics(run_dir: Path, suite: str) -> dict[str, Any] | None:
    path = run_dir / f"eval_{suite}" / "metrics.yaml"
    if path.is_file():
        return _load_yaml_simple(path)
    return None


def _mean_se(values: list[float]) -> tuple[float | None, float | None]:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None, None
    mean = sum(finite) / len(finite)
    if len(finite) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in finite) / (len(finite) - 1)
    se = math.sqrt(var / len(finite))
    return mean, se


def _fmt_mean_se(values: list[float], decimals: int = 1, suffix: str = "") -> str:
    mean, se = _mean_se(values)
    if mean is None:
        return "—"
    if len([v for v in values if v is not None and math.isfinite(v)]) <= 1:
        return f"{mean:.{decimals}f}{suffix}"
    return f"{mean:.{decimals}f} ± {se:.{decimals}f}{suffix}"


def _extract_run_stats(
    run_dir: Path,
    ood_suites: tuple[str, ...],
    collapse_erank_threshold: float,
) -> dict[str, Any] | None:
    if not run_dir.is_dir():
        return None

    epochs = _load_epoch_metrics(run_dir)
    id_metrics = _find_id_metrics(run_dir)
    ood_sr: dict[str, float | None] = {}
    for suite in ood_suites:
        m = _find_ood_metrics(run_dir, suite)
        ood_sr[suite] = None if m is None else float(m["success_rate"])

    id_sr = None if id_metrics is None else float(id_metrics["success_rate"])

    ep1 = epochs[0] if epochs else {}
    ep_last = epochs[-1] if epochs else {}

    def _get(row: dict[str, Any], *keys: str) -> float | None:
        for k in keys:
            if k in row and row[k] is not None:
                val = float(row[k])
                if math.isfinite(val):
                    return val
        return None

    val_losses = [
        v
        for row in epochs
        if (v := _get(row, "val/loss_level1", "val/loss")) is not None
    ]
    val_spike_ratio = None
    if len(val_losses) >= 2 and min(val_losses) > 0:
        val_spike_ratio = max(val_losses) / min(val_losses)

    ep1_enc_erank = _get(ep1, "val/encoder_eff_rank_level1", "train/encoder_eff_rank_level1")
    final_enc_erank = _get(ep_last, "val/encoder_eff_rank_level1", "train/encoder_eff_rank_level1")
    final_emb_erank = _get(ep_last, "val/embed_eff_rank_level1", "train/embed_eff_rank_level1")
    final_enc_cef = _get(
        ep_last, "val/encoder_centered_energy_level1", "train/encoder_centered_energy_level1"
    )
    final_val_pred_mse = _get(ep_last, "val/mse_loss_level1", "val/pred_loss_level1")
    sadl_active_vals = [
        v
        for row in epochs
        if (v := _get(row, "train/sadl_active_level1")) is not None
    ]
    mean_sadl_active = (
        sum(sadl_active_vals) / len(sadl_active_vals) if sadl_active_vals else None
    )

    collapsed = False
    if final_enc_erank is not None and final_enc_erank < collapse_erank_threshold:
        collapsed = True
    elif epochs and any(
        not math.isfinite(float(row.get("val/loss", 0.0))) for row in epochs
    ):
        collapsed = True

    return {
        "run_dir": str(run_dir),
        "num_epochs": len(epochs),
        "id_sr": id_sr,
        "ood_sr": ood_sr,
        "ep1_enc_erank": ep1_enc_erank,
        "final_enc_erank": final_enc_erank,
        "final_emb_erank": final_emb_erank,
        "final_enc_cef": final_enc_cef,
        "final_val_pred_mse": final_val_pred_mse,
        "val_spike_ratio": val_spike_ratio,
        "mean_sadl_active": mean_sadl_active,
        "collapsed": collapsed,
    }


def summarize_benchmark(
    ckpts_root: Path,
    env: str,
    seeds: list[int],
    ood_suites: tuple[str, ...] | None = None,
    collapse_erank_threshold: float = 2.0,
    model_prefix: str | None = None,
) -> tuple[str, dict[str, Any]]:
    env_defaults = ENV_DEFAULTS.get(env, {})
    if model_prefix is None:
        model_prefix = env_defaults.get("model_prefix", f"{env}_hjepa_l2_")
    if ood_suites is None:
        ood_suites = env_defaults.get("ood_suites", DEFAULT_OOD_SUITES)
    variants = tuple(
        (short_name, f"{model_prefix}{short_name}", display_name)
        for short_name, display_name in VARIANT_SPECS
    )

    summary: dict[str, Any] = {
        "env": env,
        "model_prefix": model_prefix,
        "seeds": seeds,
        "ood_suites": list(ood_suites),
        "collapse_erank_threshold": collapse_erank_threshold,
        "variants": {},
    }

    plan_headers = ["Variant", "Seeds", "ID SR (%)", *[f"{s} (%)" for s in ood_suites], "Avg OOD Drop"]
    plan_rows = []

    rep_headers = [
        "Variant",
        "Ep1 Enc eRank",
        "Final Enc eRank",
        "Final Emb eRank",
        "Enc Var Frac",
        "Val Pred MSE",
        "Val Spike",
        "Collapse Rate",
    ]
    rep_rows = []

    for short_name, model_name, display_name in variants:
        runs = []
        for seed in seeds:
            run_dir = ckpts_root / env / model_name / f"seed{seed}"
            stats = _extract_run_stats(run_dir, ood_suites, collapse_erank_threshold)
            if stats is not None:
                stats["seed"] = seed
                runs.append(stats)

        summary["variants"][short_name] = {
            "model_name": model_name,
            "display_name": display_name,
            "runs": runs,
        }

        id_vals = [r["id_sr"] for r in runs if r["id_sr"] is not None]
        ood_cells = []
        ood_drops = []
        for suite in ood_suites:
            suite_vals = [r["ood_sr"][suite] for r in runs if r["ood_sr"].get(suite) is not None]
            ood_cells.append(_fmt_mean_se(suite_vals, decimals=1))
            for r in runs:
                if r["id_sr"] is not None and r["ood_sr"].get(suite) is not None:
                    ood_drops.append(r["ood_sr"][suite] - r["id_sr"])

        plan_rows.append(
            [
                display_name,
                f"{len(runs)}/{len(seeds)}",
                _fmt_mean_se(id_vals, decimals=1),
                *ood_cells,
                _fmt_mean_se(ood_drops, decimals=1, suffix=" pp"),
            ]
        )

        collapse_str = (
            f"{sum(1 for r in runs if r['collapsed'])}/{len(runs)}" if runs else "—"
        )
        rep_rows.append(
            [
                display_name,
                _fmt_mean_se([r["ep1_enc_erank"] for r in runs if r["ep1_enc_erank"] is not None], 1),
                _fmt_mean_se([r["final_enc_erank"] for r in runs if r["final_enc_erank"] is not None], 1),
                _fmt_mean_se([r["final_emb_erank"] for r in runs if r["final_emb_erank"] is not None], 1),
                _fmt_mean_se([r["final_enc_cef"] for r in runs if r["final_enc_cef"] is not None], 3),
                _fmt_mean_se([r["final_val_pred_mse"] for r in runs if r["final_val_pred_mse"] is not None], 4),
                _fmt_mean_se([r["val_spike_ratio"] for r in runs if r["val_spike_ratio"] is not None], 2, "x"),
                collapse_str,
            ]
        )

    def _md_table(headers: list[str], rows: list[list[str]]) -> str:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    markdown = "\n".join(
        [
            f"# H-JEPA 2x2 Benchmark Summary (`{env}`, seeds={seeds})",
            "",
            "## Planning Success Rate (In-Domain & OOD)",
            "",
            _md_table(plan_headers, plan_rows),
            "",
            "## Representation Health & Training Stability",
            "",
            _md_table(rep_headers, rep_rows),
            "",
        ]
    )
    return markdown, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpts-root",
        type=Path,
        default=Path(os.environ.get("HJEPA_HOME", Path.home() / ".stable_worldmodel")) / "ckpts",
        help="Root directory containing <env>/<model>/seed<seed> runs.",
    )
    parser.add_argument("--env", default="fourroom_mini")
    parser.add_argument(
        "--model-prefix",
        default=None,
        help="Model name prefix before {baseline,ln,sadl,ln_sadl} (auto-inferred from --env).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--ood-suites",
        nargs="*",
        default=None,
        help="OOD eval suite names (matching eval_<suite>/metrics.yaml).",
    )
    parser.add_argument(
        "--collapse-erank-threshold",
        type=float,
        default=2.0,
        help="Final Level-1 encoder effective rank below which a run is flagged as collapsed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write benchmark_summary.md and benchmark_summary.json.",
    )
    args = parser.parse_args()

    markdown, summary = summarize_benchmark(
        ckpts_root=args.ckpts_root,
        env=args.env,
        seeds=args.seeds,
        ood_suites=None if args.ood_suites is None else tuple(args.ood_suites),
        collapse_erank_threshold=args.collapse_erank_threshold,
        model_prefix=args.model_prefix,
    )
    print(markdown)

    out_dir = args.output_dir or (args.ckpts_root / args.env)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_summary.md").write_text(markdown, encoding="utf-8")
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved summary to {out_dir / 'benchmark_summary.md'} and benchmark_summary.json")


if __name__ == "__main__":
    main()
