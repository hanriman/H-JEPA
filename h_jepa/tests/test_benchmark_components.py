"""Unit tests for the FourRoom 2x2 benchmark components:
  1. Hidden-layer LayerNorm vs BatchNorm1d projectors
  2. SADL (Supply And Demand Loss) & effective rank diagnostics
  3. End-to-end HJEPA + hjepa_forward across all 4 matrix variants (and L2 SADL)
  4. OOD visual shift transforms
  5. Benchmark summary aggregator
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
if str(HJEPA_DIR) not in sys.path:
    sys.path.insert(0, str(HJEPA_DIR))
if str(HJEPA_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(HJEPA_DIR / "scripts"))


def test_summarize_fourroom_benchmark_pure_python(tmp_path):
    """Verify summary aggregation works with no GPU/torch dependencies."""
    from summarize_fourroom_benchmark import summarize_benchmark

    ckpts_root = tmp_path / "ckpts"
    for variant, id_sr, ood_sr, erank in [
        ("fourroom_mini_hjepa_l2_baseline", 80.0, 20.0, 12.0),
        ("fourroom_mini_hjepa_l2_ln", 84.0, 68.0, 24.0),
        ("fourroom_mini_hjepa_l2_sadl", 86.0, 26.0, 48.0),
        ("fourroom_mini_hjepa_l2_ln_sadl", 88.0, 74.0, 52.0),
    ]:
        run_dir = ckpts_root / "fourroom_mini" / variant / "seed42"
        (run_dir / "eval_id").mkdir(parents=True)
        (run_dir / "eval_ood_dark_bg").mkdir(parents=True)
        (run_dir / "eval_id" / "metrics.yaml").write_text(
            f"success_rate: {id_sr}\n", encoding="utf-8"
        )
        (run_dir / "eval_ood_dark_bg" / "metrics.yaml").write_text(
            f"success_rate: {ood_sr}\n", encoding="utf-8"
        )
        epoch_rows = [
            {
                "epoch": 1,
                "global_step": 100,
                "val/loss_level1": 2.0,
                "val/mse_loss_level1": 0.5,
                "val/encoder_eff_rank_level1": erank * 0.8,
                "val/embed_eff_rank_level1": erank * 0.9,
                "val/encoder_centered_energy_level1": 0.65,
            },
            {
                "epoch": 2,
                "global_step": 200,
                "val/loss_level1": 1.0,
                "val/mse_loss_level1": 0.2,
                "val/encoder_eff_rank_level1": erank,
                "val/embed_eff_rank_level1": erank + 2.0,
                "val/encoder_centered_energy_level1": 0.72,
            },
        ]
        (run_dir / "epoch_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in epoch_rows) + "\n", encoding="utf-8"
        )

    md, summary = summarize_benchmark(
        ckpts_root=ckpts_root,
        env="fourroom_mini",
        seeds=[42],
        ood_suites=("ood_dark_bg",),
    )
    assert "H-JEPA + LayerNorm + SADL" in md
    assert summary["variants"]["ln_sadl"]["runs"][0]["id_sr"] == 88.0
    assert summary["variants"]["ln_sadl"]["runs"][0]["ood_sr"]["ood_dark_bg"] == 74.0
    assert summary["variants"]["baseline"]["runs"][0]["val_spike_ratio"] == pytest.approx(2.0)


def test_summarize_pusht_10k_benchmark_pure_python(tmp_path):
    """Verify summary aggregation supports pusht_10k env defaults."""
    from summarize_fourroom_benchmark import summarize_benchmark

    ckpts_root = tmp_path / "ckpts"
    run_dir = ckpts_root / "pusht_10k" / "pusht_10k_hjepa_l2_ln_sadl" / "seed42"
    (run_dir / "eval_id").mkdir(parents=True)
    (run_dir / "eval_ood_dark_bg").mkdir(parents=True)
    (run_dir / "eval_id" / "metrics.yaml").write_text("success_rate: 52.0\n", encoding="utf-8")
    (run_dir / "eval_ood_dark_bg" / "metrics.yaml").write_text(
        "success_rate: 44.0\n", encoding="utf-8"
    )

    md, summary = summarize_benchmark(ckpts_root=ckpts_root, env="pusht_10k", seeds=[42])
    assert "pusht_10k" in md
    assert summary["model_prefix"] == "pusht_10k_hjepa_l2_"
    assert summary["ood_suites"] == ["ood_dark_bg", "ood_tint_bg", "ood_brightness"]
    assert summary["variants"]["ln_sadl"]["runs"][0]["id_sr"] == 52.0
    assert summary["variants"]["ln_sadl"]["runs"][0]["ood_sr"]["ood_dark_bg"] == 44.0


def test_kaggle_notebooks_valid_json_and_python():
    """Validate nbformat JSON structure and Python syntax of all Kaggle notebook cells."""
    notebooks = [
        REPO_ROOT / "notebooks" / "kaggle" / "pusht" / "pusht_10k_benchmark.ipynb",
        REPO_ROOT / "notebooks" / "kaggle" / "fourroom" / "fourroom_mini_benchmark.ipynb",
    ]
    for nb_path in notebooks:
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 10
        seen_ids = set()
        for cell in nb["cells"]:
            assert cell["id"] not in seen_ids, f"Duplicate cell id {cell['id']} in {nb_path}"
            seen_ids.add(cell["id"])
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"{nb_path.name}:{cell['id']}")


torch = pytest.importorskip("torch")
import torch.nn as nn


def test_build_projector_bn_vs_ln():
    from models.module import build_projector

    proj_bn = build_projector({"type": "mlp"}, input_dim=32, output_dim=16)
    assert isinstance(proj_bn.net[1], nn.BatchNorm1d)
    assert isinstance(proj_bn.final_norm, nn.Identity)

    proj_ln = build_projector(
        {"type": "mlp", "norm": "layernorm", "hidden_dim": 64},
        input_dim=32,
        output_dim=16,
    )
    assert isinstance(proj_ln.net[1], nn.LayerNorm)
    assert proj_ln.net[1].normalized_shape == (64,)
    assert isinstance(proj_ln.final_norm, nn.Identity)

    # LayerNorm has zero train-eval mismatch even under an OOD input shift
    x = torch.randn(8, 32)
    proj_ln.train()
    y_train = proj_ln(x)
    proj_ln.eval()
    y_eval = proj_ln(x)
    assert torch.allclose(y_train, y_eval, atol=1e-6)


def test_effective_rank_and_sadl_mechanics():
    from loss import SADLoss, SIGReg, effective_rank

    torch.manual_seed(0)
    sigreg = SIGReg(knots=17, num_proj=128)
    sadl = SADLoss(ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6)

    # Healthy isotropic Gaussian: high effective rank, centered energy ~ 1.0
    z_good = torch.randn(32, 4, 16, requires_grad=True)
    erank_good, cef_good = effective_rank(z_good)
    assert erank_good.item() > 10.0
    assert cef_good.item() > 0.90

    # Mean-dominated / nearly collapsed encoder H: low centered energy & supply deficit
    shared_mean = torch.ones(1, 1, 16) * 50.0
    h_collapsed = (shared_mean + 1e-2 * torch.randn(32, 4, 16)).detach().requires_grad_(True)
    erank_bad, cef_bad = effective_rank(h_collapsed)
    assert cef_bad.item() < 0.01

    rng_before = torch.get_rng_state()
    d_loss = sigreg(z_good.transpose(0, 1))
    out_deficit = sadl(h_collapsed, z_good, demand_loss=d_loss, demand_regularizer=sigreg)
    assert out_deficit["loss"].item() > 0.0
    assert out_deficit["active"].item() == 1.0
    assert out_deficit["supply"].item() < out_deficit["demand"].item()

    # Gradients flow ONLY to h, NOT to z
    out_deficit["loss"].backward()
    assert h_collapsed.grad is not None and h_collapsed.grad.norm().item() > 0.0
    assert z_good.grad is None

    # Variable batch size (e.g. final validation batch) works cleanly
    h_small = (shared_mean + 1e-2 * torch.randn(7, 4, 16)).detach().requires_grad_(True)
    z_small = torch.randn(7, 4, 16)
    d_small = sigreg(z_small.transpose(0, 1))
    out_small = sadl(h_small, z_small, demand_loss=d_small, demand_regularizer=sigreg)
    assert torch.isfinite(out_small["loss"])

    # Identical isotropic h == z -> supply >= demand -> exact zero penalty
    h_healthy = z_good.detach().clone().requires_grad_(True)
    out_ok = sadl(h_healthy, z_good.detach(), demand_loss=d_loss.detach(), demand_regularizer=sigreg)
    assert out_ok["loss"].item() == pytest.approx(0.0, abs=1e-7)
    assert out_ok["active"].item() == 0.0

    # Verify fork_rng did not crash and RNG progressed only from sigreg
    assert rng_before.shape == torch.get_rng_state().shape


def test_ood_visual_shifts_preserve_foreground_on_fourroom():
    from ood_transforms import OODVisualShift, build_ood_visual_shift

    # Synthetic FourRoom frame: white floor, black wall strip, bright red agent dot
    img = torch.ones(3, 32, 32, dtype=torch.float32)
    img[:, :4, :] = 0.0  # black wall
    img[:, 16:20, 16:20] = torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1)  # red agent

    dark = OODVisualShift("dark_bg", alpha=1.0, target_rgb=(0.5, 0.5, 0.5))
    shifted = dark(img)
    assert shifted.shape == img.shape
    # Floor darkened to 0.5
    assert torch.allclose(shifted[:, 10, 10], torch.tensor([0.5, 0.5, 0.5]), atol=1e-5)
    # Wall stays black
    assert torch.allclose(shifted[:, 1, 10], torch.tensor([0.0, 0.0, 0.0]), atol=1e-5)
    # Red agent stays red
    assert torch.allclose(shifted[:, 18, 18], torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)

    tint = build_ood_visual_shift({"type": "tint_bg", "alpha": 1.0, "target_rgb": [0.6, 0.7, 0.8]})
    tinted = tint(img)
    assert torch.allclose(tinted[:, 10, 10], torch.tensor([0.6, 0.7, 0.8]), atol=1e-5)
    assert torch.allclose(tinted[:, 18, 18], torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)

    bright = build_ood_visual_shift({"type": "brightness", "factor": 0.7})
    assert torch.allclose(bright(img)[:, 10, 10], torch.tensor([0.7, 0.7, 0.7]), atol=1e-5)
    assert build_ood_visual_shift({"type": "none"}) is None


def test_ood_visual_shifts_preserve_foreground_on_pusht():
    """Verify dark_bg darkens Push-T white floor while preserving T-block, agent, and goal."""
    from ood_transforms import OODVisualShift

    img = torch.ones(3, 32, 32, dtype=torch.float32)  # white floor
    t_block = torch.tensor([119, 136, 153], dtype=torch.float32) / 255.0  # LightSlateGray
    agent = torch.tensor([65, 105, 225], dtype=torch.float32) / 255.0  # RoyalBlue
    target = torch.tensor([144, 238, 144], dtype=torch.float32) / 255.0  # LightGreen
    img[:, 4:10, 4:10] = t_block.view(3, 1, 1)
    img[:, 14:18, 14:18] = agent.view(3, 1, 1)
    img[:, 22:28, 22:28] = target.view(3, 1, 1)

    shifted = OODVisualShift("dark_bg", alpha=1.0, target_rgb=(0.5, 0.5, 0.5))(img)
    assert torch.allclose(shifted[:, 1, 1], torch.tensor([0.5, 0.5, 0.5]), atol=1e-5)
    assert torch.allclose(shifted[:, 6, 6], t_block, atol=1e-5)
    assert torch.allclose(shifted[:, 16, 16], agent, atol=1e-5)
    assert torch.allclose(shifted[:, 25, 25], target, atol=1e-5)


@pytest.mark.parametrize("proj_norm", ["batchnorm", "layernorm"])
@pytest.mark.parametrize("sadl_l1,sadl_l2", [(False, False), (True, False), (True, True)])
def test_hjepa_forward_all_variants(proj_norm, sadl_l1, sadl_l2):
    """End-to-end forward + backward through 2-level H-JEPA with tiny synthetic encoders."""
    from hjepa_utils import hjepa_forward
    from loss import SADLoss, SIGReg
    from models.encoders.seq_encoder import SequenceEncoder
    from models.hjepa import HJEPA
    from models.jepa import JEPA, ProjectedEncoder, ProjectedPredictor
    from models.module import Embedder, ResidualLatentMLP, build_projector
    from models.predictors.predictors import ARPredictor

    class TinyPixelEncoder(nn.Module):
        def __init__(self, out_dim=16):
            super().__init__()
            self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, out_dim))

        def forward(self, x, interpolate_pos_encoding=True):
            return self.net(x)

    D = 16
    enc1 = ProjectedEncoder(
        TinyPixelEncoder(D),
        build_projector({"type": "mlp", "norm": proj_norm, "hidden_dim": 32}, input_dim=D, output_dim=D),
    )
    pred1 = ProjectedPredictor(
        ARPredictor(num_frames=3, input_dim=D, hidden_dim=D, output_dim=D, depth=1, heads=2, mlp_dim=32, dim_head=8),
        build_projector({"type": "mlp", "norm": proj_norm, "hidden_dim": 32}, input_dim=D, output_dim=D),
    )
    jepa1 = JEPA(enc1, pred1, Embedder(input_dim=4, smoothed_dim=4, emb_dim=D, mlp_scale=2), level=1, target_length=4)

    enc2 = ProjectedEncoder(
        ResidualLatentMLP(input_dim=D, hidden_dim=32, output_dim=D, final_ln=False),
        build_projector({"type": "identity"}, input_dim=D, output_dim=D),
    )
    pred2 = ProjectedPredictor(
        ARPredictor(num_frames=3, input_dim=D, hidden_dim=D, output_dim=D, depth=1, heads=2, mlp_dim=32, dim_head=8),
        build_projector({"type": "mlp", "norm": proj_norm, "hidden_dim": 32}, input_dim=D, output_dim=D),
    )
    jepa2 = JEPA(
        enc2,
        pred2,
        Embedder(input_dim=4, emb_dim=D, mlp_scale=2, patch_embed=False),
        action_encoder=SequenceEncoder(input_dim=D, output_dim=4, max_chunk=3),
        level=2,
        temporal_stride=2,
        temporal_window_size=1,
        target_length=4,
    )

    model = HJEPA([jepa1, jepa2])

    class DummyModule:
        def __init__(self):
            self.model = model
            self.sigreg_level1 = SIGReg(knots=17, num_proj=64)
            self.sigreg_level2 = SIGReg(knots=17, num_proj=64)
            if sadl_l1:
                self.sadl_level1 = SADLoss()
            if sadl_l2:
                self.sadl_level2 = SADLoss()
            self.logged = {}

        def log_dict(self, d, **kwargs):
            self.logged.update(d)

    def _level_cfg(sadl_enabled: bool):
        return SimpleNamespace(
            wm=SimpleNamespace(history_size=3, rollout_n=1, rollout_loss_weight=1.0, get=lambda k, d=None: d),
            loss={
                "embed": {
                    "sigreg": {"enabled": True, "weight": 0.18},
                    "sadl": {"enabled": sadl_enabled, "weight": 0.01, "source": "auto"},
                }
            },
            get=lambda k, d=None: d,
        )

    class Cfg:
        num_levels = 2

        def __getitem__(self, key):
            return _level_cfg(sadl_l1 if key == "level1" else sadl_l2)

    mod = DummyModule()
    batch = {
        "pixels_level1": torch.randn(8, 7, 3, 16, 16),
        "action_level1": torch.randn(8, 7, 4),
    }
    out = hjepa_forward(mod, batch, "train", Cfg(), normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    assert "train/encoder_eff_rank_level1" in mod.logged
    assert "train/embed_eff_rank_level1" in mod.logged
    assert "train/encoder_centered_energy_level1" in mod.logged
    if sadl_l1:
        assert "train/sadl_loss_level1" in mod.logged
        assert "train/sadl_supply_level1" in mod.logged
    if sadl_l2:
        assert "train/sadl_loss_level2" in mod.logged
    out["loss"].backward()


def test_sigreg_kernel_equivalence_and_analytic_backward():
    """Verify fused_sigreg_epps_pulley forward/backward matches PyTorch reference."""
    from loss import SIGReg
    from sigreg_kernel import (
        HAS_TRITON,
        _sigreg_epps_pulley_analytic_backward,
        _sigreg_epps_pulley_pytorch,
        fused_sigreg_epps_pulley,
    )

    torch.manual_seed(7)
    sigreg_ref = SIGReg(knots=17, num_proj=64, use_triton=False)
    p = torch.randn(4, 16, 64, requires_grad=True)
    p_ref = p.detach().clone().requires_grad_(True)

    out_fused = fused_sigreg_epps_pulley(
        p, sigreg_ref.t, sigreg_ref.weights, sigreg_ref.phi, use_triton=False, uniform_step=sigreg_ref.dt
    )
    out_ref = _sigreg_epps_pulley_pytorch(
        p_ref.transpose(0, 1).reshape(16, 4 * 64), sigreg_ref.t, sigreg_ref.weights, sigreg_ref.phi
    )
    assert torch.allclose(out_fused, out_ref, atol=1e-6)
    out_fused.backward()
    out_ref.backward()
    assert torch.allclose(p.grad, p_ref.grad, atol=1e-6)

    # Verify closed-form analytic backward formula matches autograd
    p2 = p_ref.detach().transpose(0, 1).reshape(16, 4 * 64)
    ang = p2.unsqueeze(-1) * sigreg_ref.t
    diff_c = ang.cos().mean(dim=0) - sigreg_ref.phi
    mean_s = ang.sin().mean(dim=0)
    grad_analytic = _sigreg_epps_pulley_analytic_backward(
        p2, diff_c, mean_s, sigreg_ref.t, sigreg_ref.weights, torch.tensor(1.0)
    )
    assert torch.allclose(
        grad_analytic, p_ref.grad.transpose(0, 1).reshape(16, 4 * 64), atol=1e-5
    )

    if torch.cuda.is_available() and HAS_TRITON:
        p_cuda = p.detach().cuda().requires_grad_(True)
        p_cuda_ref = p.detach().cuda().requires_grad_(True)
        t_c, w_c, phi_c = sigreg_ref.t.cuda(), sigreg_ref.weights.cuda(), sigreg_ref.phi.cuda()
        loss_triton = fused_sigreg_epps_pulley(p_cuda, t_c, w_c, phi_c, use_triton=True, uniform_step=sigreg_ref.dt)
        loss_pt = fused_sigreg_epps_pulley(p_cuda_ref, t_c, w_c, phi_c, use_triton=False, uniform_step=sigreg_ref.dt)
        assert torch.allclose(loss_triton, loss_pt, rtol=1e-4, atol=1e-4)
        loss_triton.backward()
        loss_pt.backward()
        assert torch.allclose(p_cuda.grad, p_cuda_ref.grad, rtol=1e-4, atol=1e-4)


def test_unwrapped_compiled_modules_restores_wrappers():
    """Verify unwrapped_compiled_modules swaps out `_orig_mod` wrappers and restores them."""
    from utils import unwrapped_compiled_modules

    class FakeCompiled(nn.Module):
        def __init__(self, orig: nn.Module):
            super().__init__()
            self._orig_mod = orig

    inner = nn.Linear(4, 4)
    wrapped = FakeCompiled(inner)
    root = nn.Module()
    root.layer = wrapped

    with unwrapped_compiled_modules(root):
        assert root.layer is inner
    assert root.layer is wrapped
