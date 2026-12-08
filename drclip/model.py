"""Core DR-CLIP architecture uniting Sections 3.1–3.4 and Eqs. (1)–(18)."""

from typing import Callable, Dict, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import OrthogonalityConstrainedMemory
from .spectral import DualDomainResidualDisentanglement
from .gating import UncertaintyAwareAdaptiveInference
from .prompts import DecoupledPromptModule


class DRCLIPCore(nn.Module):
    """DR-CLIP core modules operating on extracted frozen VLM visual features.

    Expects frozen backbone outputs:
      - f_g: Global image embedding [B, D] (e.g., CLIP [CLS] token, SigLIP2 MAP output, or TIPSv2 primary [CLS]).
      - patch_features: Dict mapping selected layer l in L -> F^l of shape [B, N, D].
    """

    def __init__(
        self,
        selected_layers: Sequence[int] = (12, 18, 24),
        embed_dim: int = 768,
        num_prototypes: int = 128,
        context_length: int = 12,
        cutoff_radius: float = 5.0,
        tau_attn_init: float = 1.0,
        lambda_init: float = 5.0,
        beta_init: float = 0.12,
        gamma_s_init: float = 0.02,
        gamma_f_init: float = 0.02,
        tau_init: float = 0.07,
        peak_percentile: float = 1.0,
        omega_1: float = 0.5,
        omega_2: float = 0.5,
        fusion_ratio: float = 0.8,
    ) -> None:
        super().__init__()
        self.selected_layers = tuple(selected_layers)
        self.D = embed_dim
        self.K = num_prototypes
        self.M = context_length
        self.r_c = cutoff_radius

        # Fixed inference hyperparameters (Section 4.1.3)
        self.p = peak_percentile
        self.omega_1 = omega_1
        self.omega_2 = omega_2
        self.r = fusion_ratio

        # Section 3.1: Layer-wise orthogonality-constrained diverse memory banks B^l
        self.memories = nn.ModuleDict(
            {
                str(l): OrthogonalityConstrainedMemory(
                    embed_dim=embed_dim,
                    num_prototypes=num_prototypes,
                    tau_attn_init=tau_attn_init,
                )
                for l in self.selected_layers
            }
        )

        # Section 3.2: Layer-wise spatial-spectral dual-domain residual modules
        self.residuals = nn.ModuleDict(
            {
                str(l): DualDomainResidualDisentanglement(
                    cutoff_radius=cutoff_radius,
                    gamma_s_init=gamma_s_init,
                    gamma_f_init=gamma_f_init,
                )
                for l in self.selected_layers
            }
        )

        # Section 3.3: Layer-wise epistemic uncertainty-aware adaptive inference modules
        self.gates = nn.ModuleDict(
            {
                str(l): UncertaintyAwareAdaptiveInference(
                    lambda_init=lambda_init,
                    beta_init=beta_init,
                )
                for l in self.selected_layers
            }
        )

        # Section 3.4: Decoupled hierarchical & global prompts with shared prompt adapter
        self.prompts = DecoupledPromptModule(
            selected_layers=self.selected_layers,
            embed_dim=embed_dim,
            context_length=context_length,
        )

        # Learnable layer fusion weights alpha_l (uniformly initialized) and temperature tau
        self.alpha_logits = nn.Parameter(torch.zeros(len(self.selected_layers), dtype=torch.float32))
        self.tau = nn.Parameter(torch.tensor(tau_init, dtype=torch.float32))

    @staticmethod
    def _default_anchor_pool(ctx_nrm: torch.Tensor, ctx_anm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fallback mean-pool anchor encoder when running standalone without a CLIP text tower."""
        return ctx_nrm.mean(dim=1), ctx_anm.mean(dim=1)

    def compute_orthogonal_loss(self) -> torch.Tensor:
        """Aggregate Eq. (2) orthogonal regularization across all selected layers l in L."""
        return sum(self.memories[str(l)].orthogonal_loss() for l in self.selected_layers)

    def compute_global_score(
        self,
        f_g: torch.Tensor,
        t_nrm_g: torch.Tensor,
        t_anm_g: torch.Tensor,
    ) -> torch.Tensor:
        """Compute global semantic anomaly probability S_glb (Eq. 13)."""
        f_norm = F.normalize(f_g.float(), p=2, dim=-1)
        t_nrm = F.normalize(t_nrm_g.float(), p=2, dim=-1)
        t_anm = F.normalize(t_anm_g.float(), p=2, dim=-1)
        tau = self.tau.float().clamp(min=1e-3)
        logits = torch.stack([(f_norm * t_nrm).sum(dim=-1), (f_norm * t_anm).sum(dim=-1)], dim=-1) / tau
        return F.softmax(logits, dim=-1)[:, 1]  # [B]

    def compute_local_score(self, M_fused: torch.Tensor) -> torch.Tensor:
        """Compute peak-aggregated local anomaly score S_loc (Eq. 17)."""
        flat = M_fused.float().flatten(1)  # [B, H*W]
        peak = flat.max(dim=1).values
        k = max(1, int(round(flat.shape[1] * (self.p / 100.0))))
        top_mean = flat.topk(k, dim=1).values.mean(dim=1)
        return self.omega_1 * peak + self.omega_2 * top_mean

    def forward(
        self,
        f_g: torch.Tensor,
        patch_features: Dict[int, torch.Tensor],
        image_size: Tuple[int, int] = (518, 518),
        grid_size: Optional[Tuple[int, int]] = None,
        encode_text_fn: Optional[Callable[[torch.Tensor, torch.Tensor, Optional[int]], Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Dict[str, object]:
        """Run DR-CLIP dual-domain residual refinement and zero-shot anomaly scoring (Algorithm 1).

        Args:
            f_g: Global image feature [B, D] (bypasses prototype memory banks).
            patch_features: Mapping l -> F^l of shape [B, N, D] for l in selected_layers.
            image_size: Target spatial resolution (H, W) for upsampled anomaly maps.
            grid_size: Optional patch grid (H_p, W_p); inferred as square grid if omitted.
            encode_text_fn: Optional callable `(ctx_nrm, ctx_anm, layer_idx) -> (t_nrm, t_anm)`
                invoking the frozen VLM text encoder; defaults to standalone mean pooling if None.
        """
        hier_ctx, glb_ctx = self.prompts.build_context_embeddings(f_g)
        tau = self.tau.float().clamp(min=1e-3)

        # Global branch (Eq. 13): f_g bypasses memory modules -> L_cls sends no gradients to B^l
        if encode_text_fn is not None:
            t_nrm_g, t_anm_g = encode_text_fn(glb_ctx[0], glb_ctx[1], None)
        else:
            t_nrm_g, t_anm_g = self._default_anchor_pool(glb_ctx[0], glb_ctx[1])
        S_glb = self.compute_global_score(f_g, t_nrm_g, t_anm_g)

        # Hierarchical localization branch across l in L (Eqs. 1–11)
        layer_maps: Dict[int, torch.Tensor] = {}
        uncertainties: Dict[int, torch.Tensor] = {}
        injection_weights: Dict[int, torch.Tensor] = {}

        for l in self.selected_layers:
            key = str(l)
            F_l = patch_features[l]  # [B, N, D]
            H_p, W_p = grid_size if grid_size is not None else (int(round(F_l.shape[1] ** 0.5)),) * 2

            # Step 1: Prototype memory reconstruction (Eq. 1)
            F_rec_l = self.memories[key](F_l)

            # Step 2: Spatial-spectral dual-domain residual disentanglement (Eqs. 3–6)
            R_total_l, _, _ = self.residuals[key](F_l, F_rec_l, grid_size=(H_p, W_p))

            # Step 3: Epistemic uncertainty-aware adaptive injection (Eqs. 7–9)
            F_final_l, W_inj_l, d_l = self.gates[key](F_l, F_rec_l, R_total_l)
            uncertainties[l] = d_l
            injection_weights[l] = W_inj_l

            # Step 4: Layer-wise anomaly map M^l via decoupled text anchors t^l (Eq. 10)
            c_nrm_l, c_anm_l = hier_ctx[l]
            if encode_text_fn is not None:
                t_nrm_l, t_anm_l = encode_text_fn(c_nrm_l, c_anm_l, l)
            else:
                t_nrm_l, t_anm_l = self._default_anchor_pool(c_nrm_l, c_anm_l)

            f_norm = F.normalize(F_final_l.float(), p=2, dim=-1)  # [B, N, D]
            t_nrm = F.normalize(t_nrm_l.float(), p=2, dim=-1).unsqueeze(1)  # [B, 1, D]
            t_anm = F.normalize(t_anm_l.float(), p=2, dim=-1).unsqueeze(1)  # [B, 1, D]

            sim_nrm = (f_norm * t_nrm).sum(dim=-1)
            sim_anm = (f_norm * t_anm).sum(dim=-1)
            prob_l = F.softmax(torch.stack([sim_nrm, sim_anm], dim=-1) / tau, dim=-1)[..., 1]  # [B, N]

            prob_grid = prob_l.view(F_l.shape[0], 1, H_p, W_p)
            M_l = F.interpolate(prob_grid, size=image_size, mode="bilinear", align_corners=False).squeeze(1)
            layer_maps[l] = M_l

        # Eq. (11): Learnable softmax-normalized hierarchical fusion
        alphas = F.softmax(self.alpha_logits.float(), dim=0)
        M_fused = sum(alphas[idx] * layer_maps[l] for idx, l in enumerate(self.selected_layers))

        # Eqs. (17)–(18): Zero-shot image-level score fusion
        S_loc = self.compute_local_score(M_fused)
        S_image = self.r * S_glb + (1.0 - self.r) * S_loc
        L_ortho = self.compute_orthogonal_loss()

        return {
            "M_fused": M_fused,
            "layer_maps": layer_maps,
            "S_glb": S_glb,
            "S_loc": S_loc,
            "S_image": S_image,
            "L_ortho": L_ortho,
            "uncertainties": uncertainties,
            "injection_weights": injection_weights,
        }
