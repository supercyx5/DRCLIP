"""Section 3.2: Spatial-Spectral Dual-Domain Residual Disentanglement (Eqs. 3–6)."""

from typing import Tuple
import torch
import torch.nn as nn


class DualDomainResidualDisentanglement(nn.Module):
    """Extracts spatial and radial high-pass spectral residuals and fuses them adaptively.

    Implements:
      - Eq. (3): Spatial residual R_spa^l = F^l - F_rec^l.
      - Eq. (4): Channel-wise 2D FFT with zero-frequency shifting Z_spa^l = F(R_spa^l).
      - Eq. (5): Radial high-pass masking Z_freq^l = H o Z_spa^l and inverse FFT recovery R_freq^l.
      - Eq. (6): Adaptive dual-domain fusion R_total^l = tanh(gamma_s^l) R_spa^l + tanh(gamma_f^l) R_freq^l.
    """

    def __init__(
        self,
        cutoff_radius: float = 5.0,
        gamma_s_init: float = 0.02,
        gamma_f_init: float = 0.02,
    ) -> None:
        super().__init__()
        self.r_c = float(cutoff_radius)
        self.gamma_s = nn.Parameter(torch.tensor(gamma_s_init, dtype=torch.float32))
        self.gamma_f = nn.Parameter(torch.tensor(gamma_f_init, dtype=torch.float32))

    def build_high_pass_mask(
        self,
        H_p: int,
        W_p: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Construct binary radial high-pass mask H(u, v) = I(r(u, v) > r_c) (Section 3.2.2)."""
        u0 = H_p // 2
        v0 = W_p // 2
        u = torch.arange(H_p, device=device, dtype=dtype) - u0
        v = torch.arange(W_p, device=device, dtype=dtype) - v0
        uu, vv = torch.meshgrid(u, v, indexing="ij")
        r_uv = torch.sqrt(uu.pow(2) + vv.pow(2))
        H = (r_uv > self.r_c).to(dtype)  # [H_p, W_p]
        return H

    def extract_spectral_residual(
        self,
        R_spa_l: torch.Tensor,
        H_p: int,
        W_p: int,
    ) -> torch.Tensor:
        """Compute spectral residual R_freq^l via centered 2D FFT, radial masking, and IFFT (Eqs. 4–5)."""
        batch_size, num_patches, embed_dim = R_spa_l.shape
        assert H_p * W_p == num_patches, f"Expected H_p * W_p == {num_patches}, got {H_p} x {W_p}."

        # Reshape patch sequence [B, N, D] -> [B, D, H_p, W_p]
        R_grid = R_spa_l.float().transpose(1, 2).reshape(batch_size, embed_dim, H_p, W_p)

        # Eq. (4): Channel-wise 2D FFT with zero-frequency shifting
        Z_spa = torch.fft.fftshift(torch.fft.fft2(R_grid, dim=(-2, -1)), dim=(-2, -1))

        # Eq. (5): Radial high-pass filtering broadcast across all D channels
        H = self.build_high_pass_mask(H_p, W_p, device=R_grid.device, dtype=torch.float32)
        Z_freq = Z_spa * H.view(1, 1, H_p, W_p)

        # Inverse shifting, inverse 2D FFT, real-part extraction, and flattening
        R_freq_grid = torch.fft.ifft2(torch.fft.ifftshift(Z_freq, dim=(-2, -1)), dim=(-2, -1)).real
        R_freq_l = R_freq_grid.reshape(batch_size, embed_dim, num_patches).transpose(1, 2)
        return R_freq_l.to(R_spa_l.dtype)

    def forward(
        self,
        F_l: torch.Tensor,
        F_rec_l: torch.Tensor,
        grid_size: Tuple[int, int] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute dual-domain residual R_total^l alongside R_spa^l and R_freq^l (Eqs. 3–6)."""
        # Eq. (3): Spatial residual
        R_spa_l = F_l - F_rec_l

        if grid_size is None:
            side = int(round(R_spa_l.shape[1] ** 0.5))
            H_p, W_p = side, side
        else:
            H_p, W_p = grid_size

        # Eqs. (4)–(5): Spectral residual
        R_freq_l = self.extract_spectral_residual(R_spa_l, H_p, W_p)

        # Eq. (6): Bounded adaptive dual-domain synergy
        R_total_l = torch.tanh(self.gamma_s) * R_spa_l + torch.tanh(self.gamma_f) * R_freq_l
        return R_total_l, R_spa_l, R_freq_l
