"""Section 3.4: Decoupled Hierarchical & Global Prompts with Shared Bottleneck Adapter."""

from typing import Dict, Sequence, Tuple
import torch
import torch.nn as nn


class SharedPromptAdapter(nn.Module):
    """Shared two-layer bottleneck adapter conditioned on global visual feature f_g.

    Generates instance-specific normal/anomalous context offsets prior to frozen text encoding.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        context_length: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.D = embed_dim
        self.M = context_length
        hidden_dim = embed_dim // 2

        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 2 * context_length * embed_dim),
        )
        # Zero-initialize the projection so dynamic offsets start at zero
        nn.init.kaiming_uniform_(self.net[0].weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f_g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return instance-specific offsets (delta_nrm, delta_anm), each [B, M, D]."""
        delta = self.net(f_g)  # [B, 2 * M * D]
        delta = delta.view(f_g.shape[0], 2, self.M, self.D)
        return delta[:, 0], delta[:, 1]


class DecoupledPromptModule(nn.Module):
    """Decoupled learnable static context vectors for hierarchical t^l and global t^g anchors.

    Each selected layer l in L maintains an independent pair of M learnable static context
    vectors, separate from the dedicated global pair for t^g, while sharing a single
    SharedPromptAdapter conditioned on f_g.
    """

    def __init__(
        self,
        selected_layers: Sequence[int] = (12, 18, 24),
        embed_dim: int = 768,
        context_length: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.selected_layers = tuple(selected_layers)
        self.D = embed_dim
        self.M = context_length

        # Independent hierarchical static context pairs per selected layer l in L
        self.ctx_hier_nrm = nn.ParameterDict(
            {str(l): nn.Parameter(torch.empty(context_length, embed_dim)) for l in self.selected_layers}
        )
        self.ctx_hier_anm = nn.ParameterDict(
            {str(l): nn.Parameter(torch.empty(context_length, embed_dim)) for l in self.selected_layers}
        )

        # Dedicated global static context pair for image-level classification
        self.ctx_glb_nrm = nn.Parameter(torch.empty(context_length, embed_dim))
        self.ctx_glb_anm = nn.Parameter(torch.empty(context_length, embed_dim))

        for param in (
            list(self.ctx_hier_nrm.values())
            + list(self.ctx_hier_anm.values())
            + [self.ctx_glb_nrm, self.ctx_glb_anm]
        ):
            nn.init.normal_(param, mean=0.0, std=0.02)

        self.prompt_adapter = SharedPromptAdapter(
            embed_dim=embed_dim,
            context_length=context_length,
            dropout=dropout,
        )

    def build_context_embeddings(
        self,
        f_g: torch.Tensor,
    ) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]:
        """Compose dynamic context embeddings for each layer l in L and the global branch.

        Returns:
            hier_ctx: dict mapping layer l -> (ctx_nrm_l, ctx_anm_l), each [B, M, D].
            glb_ctx: tuple (ctx_nrm_g, ctx_anm_g), each [B, M, D].
        """
        delta_nrm, delta_anm = self.prompt_adapter(f_g)  # [B, M, D]

        hier_ctx: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for l in self.selected_layers:
            c_nrm = self.ctx_hier_nrm[str(l)].unsqueeze(0) + delta_nrm
            c_anm = self.ctx_hier_anm[str(l)].unsqueeze(0) + delta_anm
            hier_ctx[l] = (c_nrm, c_anm)

        glb_ctx = (
            self.ctx_glb_nrm.unsqueeze(0) + delta_nrm,
            self.ctx_glb_anm.unsqueeze(0) + delta_anm,
        )
        return hier_ctx, glb_ctx
