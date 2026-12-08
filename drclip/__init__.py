"""Core PyTorch modules for DR-CLIP (Dual-Domain Residual Disentanglement for ZSAD)."""

from .memory import OrthogonalityConstrainedMemory
from .spectral import DualDomainResidualDisentanglement
from .gating import UncertaintyAwareAdaptiveInference
from .prompts import SharedPromptAdapter, DecoupledPromptModule
from .losses import FocalLoss, DiceLoss, LovaszBinaryLoss, SegmentationLoss, DRCLIPLoss
from .model import DRCLIPCore

__all__ = [
    "OrthogonalityConstrainedMemory",
    "DualDomainResidualDisentanglement",
    "UncertaintyAwareAdaptiveInference",
    "SharedPromptAdapter",
    "DecoupledPromptModule",
    "FocalLoss",
    "DiceLoss",
    "LovaszBinaryLoss",
    "SegmentationLoss",
    "DRCLIPLoss",
    "DRCLIPCore",
]
