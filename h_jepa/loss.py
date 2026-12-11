import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def init_module_weights(m, std=0.02):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=std)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (ECF means averaged across DDP ranks).

    Uses the fused Triton Euler-phasor Epps-Pulley kernel on single-GPU CUDA when
    Triton is available (`use_triton=True`), falling back to exact FP32 PyTorch
    on CPU, without Triton, or in multi-GPU DDP (where ECF means are all-reduced).
    """

    def __init__(self, knots=17, num_proj=1024, use_triton=True):
        super().__init__()
        self.num_proj = int(num_proj)
        self.use_triton = bool(use_triton)
        self.dt = 3.0 / (knots - 1)
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        weights = torch.full((knots,), 2 * self.dt, dtype=torch.float32)
        weights[[0, -1]] = self.dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        from sigreg_kernel import HAS_TRITON, fused_sigreg_epps_pulley

        with torch.autocast(device_type=proj.device.type, enabled=False):
            proj_f = proj.float()
            A = torch.randn(proj_f.size(-1), self.num_proj, device=proj_f.device, dtype=torch.float32)
            A = A.div_(A.norm(p=2, dim=0))
            projected = proj_f @ A  # (T, B, M)

            is_ddp = (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            )
            if self.use_triton and HAS_TRITON and projected.is_cuda and not is_ddp:
                return fused_sigreg_epps_pulley(
                    projected,
                    self.t,
                    self.weights,
                    self.phi,
                    use_triton=True,
                    uniform_step=self.dt,
                )

            x_t = projected.unsqueeze(-1) * self.t
            cos, sin = x_t.cos().mean(-3), x_t.sin().mean(-3)
            n = proj_f.size(-2)
            if is_ddp:
                # untracked by autograd: each rank backprops its local ECF, DDP's grad average
                # then yields the gradient of the global statistic
                world_size = torch.distributed.get_world_size()
                for ecf in (cos, sin):
                    torch.distributed.all_reduce(ecf)
                    ecf.data.div_(world_size)
                n = n * world_size
            err = (cos - self.phi).square() + sin.square()
            statistic = (err @ self.weights) * n
            return statistic.mean()


class InverseDynamicsModel(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.apply(init_module_weights)

    def forward(self, state_t, state_t_plus_1):
        return self.model(torch.cat([state_t, state_t_plus_1], dim=1))


class InverseDynamicsLoss(nn.Module):
    """MSE between the IDM action predicted from (z_t, z_t+1) and the raw action a_t."""

    def __init__(self, idm):
        super().__init__()
        self.idm = idm

    def forward(self, emb, action):
        """
        emb: (B, T, D), action: (B, T, A) or (B, T-1, A)
        """
        pred = self.idm(emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1))  # [B*(T-1), A]
        target = action[:, : emb.size(1) - 1].flatten(0, 1)  # [B*(T-1), A]
        return F.mse_loss(pred, target.detach())


def effective_rank(values: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute effective rank (exp Shannon entropy of covariance spectrum) and
    centered energy fraction E[||x - mean(x)||^2] / E[||x||^2] under no_grad.

    Args:
        values: Tensor of shape (B, T, D) or (N, D).

    Returns:
        (eff_rank, centered_energy_fraction) as scalar float32 tensors.
    """
    with torch.no_grad(), torch.autocast(device_type=values.device.type, enabled=False):
        flat = values.reshape(-1, values.size(-1)).float()
        n, d = flat.shape
        if n < 2:
            zero = flat.new_zeros(())
            return zero, zero
        centered = flat - flat.mean(dim=0, keepdim=True)
        total_energy = flat.square().mean().clamp_min(eps)
        centered_energy = centered.square().mean()
        centered_energy_fraction = (centered_energy / total_energy).clamp(0.0, 1.0)
        if d <= n:
            gram = centered.T @ centered / float(n)
        else:
            gram = centered @ centered.T / float(n)
        eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        eig_sum = eigvals.sum()
        if eig_sum <= eps:
            return flat.new_zeros(()), centered_energy_fraction
        probs = eigvals / eig_sum
        entropy = -(probs * probs.clamp_min(eps).log()).sum()
        return entropy.exp(), centered_energy_fraction


def relative_excitation_capacity(
    values: torch.Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-SNR capacity relative to total uncentered feature energy (SADL).

    Computes A = Cov(X) / E[X^2] and returns:
      - normalized log-det capacity: logdet(I + snr * A) / (D * log(1 + snr)) in [0, 1]
      - centered_energy_fraction: trace(Cov(X)) / (D * E[X^2]) in [0, 1]
    """
    if snr <= 0 or eps <= 0:
        raise ValueError("snr and eps must be positive")
    if values.ndim != 3:
        raise ValueError(
            f"relative_excitation_capacity expects rank-3 tensor (B, T, D), got {tuple(values.shape)}"
        )
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = values.reshape(-1, values.size(-1)).float()
        if flat.size(0) < 2:
            raise ValueError("relative_excitation_capacity requires at least two samples")
        centered = flat - flat.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / float(flat.size(0))
        total_energy = flat.square().mean().clamp_min(eps)
        relative_covariance = covariance / total_energy
        d = relative_covariance.size(0)
        eye = torch.eye(d, device=relative_covariance.device, dtype=relative_covariance.dtype)
        sign, logdet = torch.linalg.slogdet(eye + snr * relative_covariance)
        if not bool((sign > 0).detach()):
            raise FloatingPointError("Relative-excitation capacity matrix is not positive definite")
        maximum = d * math.log1p(snr)
        capacity = (logdet / maximum).clamp(0.0, 1.0)
        centered_energy_fraction = (covariance.diagonal().mean() / total_energy).clamp(0.0, 1.0)
    return capacity, centered_energy_fraction


def canonical_capacity(
    h: torch.Tensor,
    z: torch.Tensor,
    *,
    ridge: float = 1e-3,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Regularized finite-SNR CCA transmission capacity of the aligned h -> z channel (SADL).

    Both h and z have shape (B, T, D_*). Callers should detach z to route
    gradients exclusively into the upstream encoder representation h.
    """
    if not 0 < ridge < 1 or snr <= 0 or eps <= 0:
        raise ValueError("Invalid canonical_capacity parameters")
    if h.ndim != 3 or z.ndim != 3:
        raise ValueError(
            f"canonical_capacity expects rank-3 tensors (B, T, D), got {tuple(h.shape)} and {tuple(z.shape)}"
        )
    if h.shape[:2] != z.shape[:2]:
        raise ValueError(
            f"h and z must share (B, T) dimensions, got {tuple(h.shape)} and {tuple(z.shape)}"
        )
    with torch.autocast(device_type=h.device.type, enabled=False):
        h_flat = h.reshape(-1, h.size(-1)).float()
        z_flat = z.reshape(-1, z.size(-1)).float()
        if h_flat.size(0) < 2:
            raise ValueError("canonical_capacity requires at least two samples")
        h_flat = h_flat - h_flat.mean(dim=0, keepdim=True)
        z_flat = z_flat - z_flat.mean(dim=0, keepdim=True)
        denom = float(h_flat.size(0))
        cov_h = h_flat.T @ h_flat / denom
        cov_z = z_flat.T @ z_flat / denom
        cov_hz = h_flat.T @ z_flat / denom
        # Keep scale_h in autograd so the relative ridge does not introduce a false
        # radial gradient rewarding ||H|| inflation.
        scale_h = cov_h.diagonal().mean().clamp_min(eps)
        scale_z = cov_z.diagonal().mean().clamp_min(eps)
        eye_h = torch.eye(h_flat.size(1), device=h_flat.device, dtype=h_flat.dtype)
        eye_z = torch.eye(z_flat.size(1), device=z_flat.device, dtype=z_flat.dtype)
        chol_h = torch.linalg.cholesky(cov_h + ridge * scale_h * eye_h)
        chol_z = torch.linalg.cholesky(cov_z + ridge * scale_z * eye_z)
        left_whitened = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
        canonical = torch.linalg.solve_triangular(chol_z, left_whitened.T, upper=False).T
        if canonical.size(0) <= canonical.size(1):
            gram = canonical @ canonical.T
        else:
            gram = canonical.T @ canonical
        rank = gram.size(0)
        eye_r = torch.eye(rank, device=gram.device, dtype=gram.dtype)
        sign, logdet = torch.linalg.slogdet(eye_r + snr * gram)
        if not bool((sign > 0).detach()):
            raise FloatingPointError("Canonical-capacity matrix is not positive definite")
        maximum = rank * math.log1p(snr)
        return (logdet / maximum).clamp(0.0, 1.0)


class SADLoss(nn.Module):
    """Supply And Demand Loss (SADL, reference_excitation_free_energy mode).

    Reads detached demand capacity q from the projected endpoint Z (combining
    demand-regularizer satisfaction q_reg and endpoint excitation q_exc),
    measures encoder supply capacity k = min(k_exc, k_tr) from upstream
    representation H -> sg(Z), and penalizes H only when supply falls short:

        S(H, sg(Z)) = [log(q + eps) - log(k + eps)]_+^2

    Reference: https://zju3dv.github.io/SADL/
    """

    def __init__(
        self,
        ridge: float = 1e-3,
        snr: float = 9.0,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not 0 < ridge < 1:
            raise ValueError(f"ridge must be in (0, 1), got {ridge}")
        if snr <= 0:
            raise ValueError(f"snr must be positive, got {snr}")
        if not 0.0 <= demand_alpha <= 1.0:
            raise ValueError(f"demand_alpha must be in [0, 1], got {demand_alpha}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self._collapse_ref_cache: dict[tuple[int, int, int], torch.Tensor] = {}

    def _apply(self, fn, recurse=True):
        self._collapse_ref_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _collapse_reference(
        self,
        demand_regularizer: nn.Module,
        z_tbd: torch.Tensor,
    ) -> torch.Tensor:
        """Compute and cache complete-collapse energy D(0) keyed by (T, B, D)
        without perturbing the training RNG stream."""
        shape_key = (int(z_tbd.size(0)), int(z_tbd.size(1)), int(z_tbd.size(2)))
        cached = self._collapse_ref_cache.get(shape_key)
        if cached is not None and cached.device == z_tbd.device:
            return cached

        devices = (
            [z_tbd.device.index]
            if z_tbd.device.type == "cuda" and z_tbd.device.index is not None
            else []
        )
        with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=True):
            collapsed = torch.zeros(
                z_tbd.shape,
                device=z_tbd.device,
                dtype=torch.float32,
            )
            reference = demand_regularizer(collapsed)
            if isinstance(reference, dict):
                reference = reference["loss"]
            reference = reference.float().reshape(()).detach()
        if not bool(torch.isfinite(reference)) or not bool(reference > self.eps):
            raise ValueError(
                f"SADLoss requires a finite positive complete-collapse energy D(0), got {reference.item():.6g}"
            )
        self._collapse_ref_cache[shape_key] = reference
        return reference

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        *,
        demand_loss: torch.Tensor | None = None,
        demand_regularizer: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute SADL supply penalty and diagnostics.

        Args:
            h: Upstream encoder representation (B, T, D_h). Receives gradients.
            z: Projected endpoint representation (B, T, D_z). Detached internally.
            demand_loss: Scalar Demand Regularizer loss D(Z) (e.g., SIGReg loss).
            demand_regularizer: Demand Regularizer module accepting (T, B, D_z),
                used to compute the complete-collapse reference D(0) (and D(Z) if
                demand_loss is None).
        """
        if h.ndim != 3 or z.ndim != 3:
            raise ValueError(
                f"SADLoss expects rank-3 (B, T, D) tensors, got h={tuple(h.shape)}, z={tuple(z.shape)}"
            )
        z_detached = z.detach()
        z_tbd = z_detached.transpose(0, 1)

        if demand_regularizer is not None:
            if demand_loss is None:
                demand_loss = demand_regularizer(z_tbd)
            collapse_ref = self._collapse_reference(demand_regularizer, z_tbd)
            output_free_energy = (demand_loss.float().detach() / collapse_ref).clamp_min(0.0)
            q_reg = (1.0 - output_free_energy).clamp(0.0, 1.0)
        else:
            q_reg = h.new_ones((), dtype=torch.float32)

        with torch.no_grad():
            q_exc, z_centered_energy = relative_excitation_capacity(
                z_detached, snr=self.snr, eps=self.eps
            )

        if demand_regularizer is not None:
            q = q_reg.pow(1.0 - self.demand_alpha) * q_exc.pow(self.demand_alpha)
        else:
            q = q_exc

        k_exc, h_centered_energy = relative_excitation_capacity(
            h, snr=self.snr, eps=self.eps
        )
        k_tr = canonical_capacity(
            h, z_detached, ridge=self.ridge, snr=self.snr, eps=self.eps
        )
        k = torch.minimum(k_exc, k_tr)

        capacity_gap = F.relu(torch.log(q + self.eps) - torch.log(k + self.eps))
        loss = capacity_gap.square()

        return {
            "loss": loss,
            "demand": q.detach(),
            "demand_reg": q_reg.detach(),
            "demand_exc": q_exc.detach(),
            "supply": k.detach(),
            "supply_exc": k_exc.detach(),
            "supply_tr": k_tr.detach(),
            "capacity_gap": capacity_gap.detach(),
            "active": (capacity_gap > 0).to(capacity_gap.dtype).detach(),
            "h_centered_energy": h_centered_energy.detach(),
            "z_centered_energy": z_centered_energy.detach(),
        }
