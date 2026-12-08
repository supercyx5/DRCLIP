# DR-CLIP: Dual-Domain Residual Disentanglement for Cross-Domain Zero-Shot Anomaly Detection

Official core PyTorch implementation of **DR-CLIP**, a vision-language zero-shot anomaly detection (ZSAD) framework designed to handle cross-domain distribution shifts across industrial and medical benchmarks.

## Highlights

- **Dual-Domain Residual Disentanglement:** Combines spatial prototype-reconstruction residuals with centered 2D FFT radial high-pass filtering to suppress low-frequency domain style shifts while retaining localized anomalies.
- **Epistemic Uncertainty-Aware Adaptive Inference:** Dynamically modulates residual injection based on patch-level reconstruction reliability with a learnable retention floor, safeguarding cross-domain transfer from industrial training data to unseen medical modalities.
- **Lightweight & Backbone-Agnostic:** Operates on frozen vision-language patch embeddings (CLIP ViT-L/14, SigLIP2-L/16, TIPSv2-L/14) with **7.77 M** trainable parameters and only **2.6 ms** per-image overhead from the memory, spectral, and gating modules on an RTX 3090 GPU.

---

## Paradigm & Architecture Overview

Existing CLIP-based ZSAD methods match raw spatial features directly against textual prompts, entangling low-frequency domain style variations (illumination, staining, background texture) with true anomalies. **DR-CLIP** combines an orthogonality-constrained diverse prototype memory, spatial–spectral dual-domain residual disentanglement, and epistemic uncertainty-aware adaptive inference.

<p align="center">
  <img src="assets/compare.png" width="95%" alt="Comparison of ZSAD paradigms"/>
</p>
<p align="center">
  <em><b>Figure 1. Paradigm comparison.</b> Unlike spatial-only matching that entangles domain styles with anomalies (left), DR-CLIP filters low-frequency style interference in the spectral domain and calibrates residual injection via reconstruction uncertainty (right).</em>
</p>

<p align="center">
  <img src="assets/framework_overview.png" width="98%" alt="Overview of DR-CLIP"/>
</p>
<p align="center">
  <em><b>Figure 2. Architecture overview of DR-CLIP.</b> Blue solid boxes mark the shared forward modules across frozen CLIP layers, the orange dashed box isolates auxiliary-domain training supervision, and the teal dashed box denotes target-domain zero-shot image scoring.</em>
</p>

---

## Core Modules & Paper Alignment

All module and variable names strictly follow the notation in the paper (CLIP ViT-L/14 default configuration: $D = 768$, $\mathcal{L} = \{12, 18, 24\}$, $K = 128$, $M = 12$, $r_c = 5$, total trainable parameters **7.77 M** = **7.47 M** prompts/adapter + **0.30 M** memory/gating):

| File | Class / Component | Paper Section & Equations |
| :--- | :--- | :--- |
| `drclip/memory.py` | `OrthogonalityConstrainedMemory` ($\mathbf{B}^l, \mathbf{F}_{rec}^l, \mathcal{L}_{ortho}$) | Section 3.1, Eqs. (1)–(2) |
| `drclip/spectral.py` | `DualDomainResidualDisentanglement` ($\mathbf{R}_{spa}^l, \mathbf{Z}_{spa}^l, \mathbf{H}, \mathbf{R}_{freq}^l, \mathbf{R}_{total}^l$) | Section 3.2, Eqs. (3)–(6) |
| `drclip/gating.py` | `UncertaintyAwareAdaptiveInference` ($d_i^l, w_{inj, i}^l, \mathbf{F}_{final}^l$) | Section 3.3, Eqs. (7)–(9) |
| `drclip/prompts.py` | `DecoupledPromptModule`, `SharedPromptAdapter` ($\mathbf{t}^l, \mathbf{t}^g$) | Section 3.4 |
| `drclip/losses.py` | `DRCLIPLoss`, `SegmentationLoss` ($\mathcal{L}_{total}, \mathcal{L}_{cls}, \mathcal{L}_{loc}, \mathcal{L}_{seg}$) | Section 3.4.2, Eqs. (12), (14)–(16) |
| `drclip/model.py` | `DRCLIPCore` ($\mathbf{M}^l, \mathbf{M}_{fused}, S_{glb}, S_{loc}, S_{image}$) | Sections 3.1–3.4, Eqs. (1)–(18), Algorithm 1 |

---

## Visual & Mechanistic Verification

### Qualitative Cross-Domain Localization (Industrial & Medical)
<p align="center">
  <img src="assets/qualitative_results.png" width="90%" alt="Qualitative localization results"/>
</p>
<p align="center">
  <em><b>Figure 3. Qualitative anomaly localization.</b> Representative triplets (input, predicted anomaly map overlay, and ground-truth mask) across industrial benchmarks (MVTec-AD, VisA, KSDD) and unseen medical benchmarks (ISIC, ClinicDB, TN3K) trained solely on a single industrial auxiliary dataset.</em>
</p>

### Prototype Diversity under Orthogonal Regularization (Layer 18, $K = 128$)
<p align="center">
  <img src="assets/prototype_tsne.png" width="92%" alt="Prototype t-SNE visualization"/>
</p>
<p align="center">
  <em><b>Figure 4. Prototype diversity visualization.</b> Under consistent t-SNE visualization settings (cosine metric), orthogonal regularization mitigates prototype clustering (a and b) and drives pairwise cosine similarities close to zero (c).</em>
</p>

### Spectral Verification of Memory-Reconstructed Residuals (Layer 18, $r_c = 5$)
<p align="center">
  <img src="assets/spectral_verification.png" width="92%" alt="Spectral residual verification"/>
</p>
<p align="center">
  <em><b>Figure 5. Spectral verification of memory-reconstructed spatial residuals.</b> Radial high-pass filtering at r<sub>c</sub> = 5 removes 70.3% of pure low-frequency domain-shift energy (a) while retaining 61.9% of localized anomaly energy (b), preserving up to 16% higher high-frequency spectral power (r &ge; 8) under combined domain shift and anomaly (c–e).</em>
</p>

---

## Minimal Core Usage Example

```python
import torch
from drclip import DRCLIPCore, DRCLIPLoss

model = DRCLIPCore(
    selected_layers=(12, 18, 24),
    embed_dim=768,
    num_prototypes=128,
    context_length=12,
    cutoff_radius=5.0,
)

# Extracted frozen VLM features (518x518 input -> 37x37 = 1369 patches)
B, N, D = 2, 37 * 37, 768
f_g = torch.randn(B, D)
patch_features = {l: torch.randn(B, N, D) for l in (12, 18, 24)}

outputs = model(f_g, patch_features, image_size=(518, 518), grid_size=(37, 37))
M_fused, S_image = outputs["M_fused"], outputs["S_image"]
```

---

## Release Status

- [x] Paradigm comparison, framework architecture, and cross-domain qualitative visualization figures (`assets/compare.png`, `assets/framework_overview.png`, `assets/qualitative_results.png`)
- [x] Mechanistic verification figures for prototype orthogonality t-SNE and pre-/post-filtering residual spectra (`assets/prototype_tsne.png`, `assets/spectral_verification.png`)
- [x] Orthogonality-Constrained Diverse Memory module with attention reconstruction and orthogonal regularization (`drclip/memory.py`, Eqs. 1–2)
- [x] Spatial–Spectral Dual-Domain Residual Disentanglement module with centered 2D FFT, radial high-pass masking, and bounded fusion (`drclip/spectral.py`, Eqs. 3–6)
- [x] Epistemic Uncertainty-Aware Adaptive Inference module with cosine-discrepancy gating and learnable retention floor (`drclip/gating.py`, Eqs. 7–9)
- [x] Decoupled Hierarchical & Global Prompts with the shared bottleneck prompt adapter (`drclip/prompts.py`, Section 3.4)
- [x] Multi-objective optimization losses (`Focal`, `Dice`, `Lovasz`, `BCE`, and orthogonal regularization) (`drclip/losses.py`, Eqs. 12, 14–16)
- [x] End-to-end `DRCLIPCore` hierarchical map fusion and global–local image scoring (`drclip/model.py`, Eqs. 10–11, 13, 17–18, Algorithm 1)
- [x] Minimal standalone usage example and core environment requirements (`README.md`, `requirements.txt`)
- [ ] Full training/evaluation scripts and 14-dataset benchmark loaders *(upon acceptance)*
- [ ] Pretrained checkpoints *(upon acceptance)*

---

## Acknowledgement

This codebase builds upon standard PyTorch vision-language interfaces (CLIP, SigLIP 2, and TIPSv2). Full training and evaluation scripts will be released upon paper acceptance.
