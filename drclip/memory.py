"""Section 3.1: Orthogonality-Constrained Diverse Memory (Eqs. 1–2)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class OrthogonalityConstrainedMemory(nn.Module):
    """Layer-wise prototype memory bank with orthogonal diversity regularization.

    Implements:
      - Eq. (1): Scaled dot-product attention reconstruction F_rec^l from prototype bank B^l.
      - Eq. (2): Pairwise cosine-squared orthogonal regularization L_ortho^l.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_prototypes: int = 128,
        tau_attn_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.D = embed_dim
        self.K = num_prototypes

        # Learnable prototype memory bank B^l in R^{K x D}
        self.B = nn.Parameter(torch.empty(num_prototypes, embed_dim))
        nn.init.normal_(self.B, mean=0.0, std=0.02)

        # Normalization layers applied before affinity computation (Eq. 1)
        self.ln_feat = nn.LayerNorm(embed_dim)
        self.ln_bank = nn.LayerNorm(embed_dim)

        # Positive layer-specific attention temperature tau_attn^l via softplus
        inv_sp = math.log(math.expm1(max(tau_attn_init, 1e-4)))
        self.tau_attn_raw = nn.Parameter(torch.tensor(inv_sp, dtype=torch.float32))

    @property
    def tau_attn(self) -> torch.Tensor:
        return F.softplus(self.tau_attn_raw)

    def forward(self, F_l: torch.Tensor) -> torch.Tensor:
        """Reconstruct normal reference features F_rec^l from B^l (Eq. 1).

        Args:
            F_l: Patch features of shape [B, N, D].

        Returns:
            F_rec_l: Reconstructed normal features of shape [B, N, D].
        """
        orig_dtype = F_l.dtype
        F_fp32 = F_l.float()
        B_fp32 = self.B.float()

        q = self.ln_feat(F_fp32)  # [B, N, D]
        k = self.ln_bank(B_fp32)  # [K, D]

        logits = torch.matmul(q, k.transpose(0, 1)) * (self.tau_attn / math.sqrt(self.D))
        attn = F.softmax(logits, dim=-1)  # [B, N, K]
        F_rec_l = torch.matmul(attn, B_fp32)  # [B, N, D]
        return F_rec_l.to(orig_dtype)

    def orthogonal_loss(self) -> torch.Tensor:
        """Compute layer-wise orthogonal prototype regularization loss (Eq. 2)."""
        B_norm = F.normalize(self.B.float(), p=2, dim=-1)  # [K, D]
        gram = torch.matmul(B_norm, B_norm.transpose(0, 1))  # [K, K]
        eye = torch.eye(self.K, device=gram.device, dtype=gram.dtype)
        off_diag = gram * (1.0 - eye)
        return off_diag.pow(2).sum() / (self.K * (self.K - 1))
