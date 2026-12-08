"""Section 3.3: Epistemic Uncertainty-Aware Adaptive Inference (Eqs. 7–9)."""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyAwareAdaptiveInference(nn.Module):
    """Modulates dual-domain residual injection using patch-level reconstruction reliability.

    Implements:
      - Eq. (7): Cosine discrepancy d_i^l in [0, 2] between F^l and F_rec^l.
      - Eq. (8): Adaptive injection weight w_{inj, i}^l = beta^l + (1 - beta^l) exp(-lambda^l d_i^l).
      - Eq. (9): Final anomaly-refined feature F_final^l = F^l + W_inj^l o R_total^l.
    """

    def __init__(
        self,
        lambda_init: float = 5.0,
        beta_init: float = 0.12,
    ) -> None:
        super().__init__()
        # Positive layer-specific decay sensitivity lambda^l > 0
        inv_sp = math.log(math.expm1(max(lambda_init, 1e-4)))
        self.lambda_raw = nn.Parameter(torch.tensor(inv_sp, dtype=torch.float32))

        # Bounded layer-specific retention floor beta^l in (0, 1)
        clipped_beta = min(max(beta_init, 1e-4), 1.0 - 1e-4)
        logit_beta = math.log(clipped_beta / (1.0 - clipped_beta))
        self.beta_raw = nn.Parameter(torch.tensor(logit_beta, dtype=torch.float32))

    @property
    def lambda_l(self) -> torch.Tensor:
        return F.softplus(self.lambda_raw)

    @property
    def beta_l(self) -> torch.Tensor:
        return torch.sigmoid(self.beta_raw)

    @staticmethod
    def compute_uncertainty(F_l: torch.Tensor, F_rec_l: torch.Tensor) -> torch.Tensor:
        """Compute patch-wise cosine discrepancy d_i^l in [0, 2] (Eq. 7)."""
        cos_sim = F.cosine_similarity(F_l.float(), F_rec_l.float(), dim=-1)
        d_l = 1.0 - cos_sim  # [B, N]
        return d_l.clamp(min=0.0, max=2.0)

    def compute_injection_weight(self, d_l: torch.Tensor) -> torch.Tensor:
        """Compute adaptive injection weight W_inj^l in (0, 1] (Eq. 8)."""
        beta = self.beta_l
        decay = torch.exp(-self.lambda_l * d_l)
        W_inj_l = beta + (1.0 - beta) * decay  # [B, N]
        return W_inj_l.unsqueeze(-1)  # [B, N, 1]

    def forward(
        self,
        F_l: torch.Tensor,
        F_rec_l: torch.Tensor,
        R_total_l: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inject uncertainty-calibrated dual-domain residual into F^l (Eqs. 7–9)."""
        d_l = self.compute_uncertainty(F_l, F_rec_l)
        W_inj_l = self.compute_injection_weight(d_l).to(F_l.dtype)
        F_final_l = F_l + W_inj_l * R_total_l
        return F_final_l, W_inj_l, d_l
