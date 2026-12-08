"""Section 3.4.2: Multi-Objective Optimization Losses (Eqs. 12, 14–16)."""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss on anomaly probability maps."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps

    def forward(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = prob.float().clamp(self.eps, 1.0 - self.eps)
        y = target.float()
        pt = torch.where(y > 0.5, p, 1.0 - p)
        alpha_t = torch.where(y > 0.5, self.alpha, 1.0 - self.alpha)
        loss = -alpha_t * (1.0 - pt).pow(self.gamma) * torch.log(pt)
        return loss.mean()


class DiceLoss(nn.Module):
    """Soft Dice loss for imbalanced binary anomaly masks."""

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = prob.float().flatten(1)
        y = target.float().flatten(1)
        intersection = (p * y).sum(dim=1)
        denom = p.sum(dim=1) + y.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class LovaszBinaryLoss(nn.Module):
    """Lovasz-Softmax surrogate for binary anomaly probability maps (Berman et al., 2018)."""

    @staticmethod
    def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.cumsum(0)
        union = gts + (1.0 - gt_sorted).cumsum(0)
        jaccard = 1.0 - intersection / union.clamp(min=1e-6)
        if gt_sorted.numel() > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard

    def forward(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = prob.float()
        y = target.float()
        losses = []
        for b in range(p.shape[0]):
            pb = p[b].reshape(-1)
            yb = y[b].reshape(-1)
            errors = (yb - pb).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            gt_sorted = yb[perm]
            grad = self._lovasz_grad(gt_sorted)
            losses.append(torch.dot(errors_sorted, grad))
        return torch.stack(losses).mean()


class SegmentationLoss(nn.Module):
    """Combined segmentation objective L_seg (Eq. 16)."""

    def __init__(
        self,
        lambda_focal: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_lovasz: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_focal = lambda_focal
        self.lambda_dice = lambda_dice
        self.lambda_lovasz = lambda_lovasz
        self.focal = FocalLoss()
        self.dice = DiceLoss()
        self.lovasz = LovaszBinaryLoss()

    def forward(self, M: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        return (
            self.lambda_focal * self.focal(M, Y)
            + self.lambda_dice * self.dice(M, Y)
            + self.lambda_lovasz * self.lovasz(M, Y)
        )


class DRCLIPLoss(nn.Module):
    """Total training objective L_total = L_loc + lambda_cls L_cls + lambda_ortho L_ortho (Eqs. 12, 14–16)."""

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_ortho: float = 0.1,
        lambda_focal: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_lovasz: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_ortho = lambda_ortho
        self.seg_loss = SegmentationLoss(lambda_focal, lambda_dice, lambda_lovasz)

    def forward(
        self,
        M_fused: torch.Tensor,
        layer_maps: Dict[int, torch.Tensor],
        S_glb: torch.Tensor,
        L_ortho: torch.Tensor,
        y: torch.Tensor,
        Y: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # Eq. (14): Global image-level classification loss (no gradients to B^l)
        L_cls = F.binary_cross_entropy(S_glb.float().clamp(1e-6, 1.0 - 1e-6), y.float())

        # Eq. (15): Fused + uniform hierarchical localization loss
        w_l = 1.0 / max(len(layer_maps), 1)
        L_loc = self.seg_loss(M_fused, Y) + sum(w_l * self.seg_loss(M_l, Y) for M_l in layer_maps.values())

        # Eq. (12): Joint multi-objective loss
        L_total = L_loc + self.lambda_cls * L_cls + self.lambda_ortho * L_ortho
        return {
            "L_total": L_total,
            "L_loc": L_loc,
            "L_cls": L_cls,
            "L_ortho": L_ortho,
        }
