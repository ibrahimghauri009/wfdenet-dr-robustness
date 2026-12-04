"""
WFDENet-Plus (Adaptive Frequency-Gated & Boundary-Aware WFDENet).

Technical improvements over Baseline WFDENet (Li et al., Pattern Recognition 2026)
designed specifically to overcome failure modes identified under illumination shifts,
sensor noise, defocus blur, low resolution, and tiny Microaneurysm (MA) imbalance:

1. AdaptiveCCFAM (Noise-Aware Spectral Shrinkage + Residual LayerScale):
   - Dynamically estimates per-channel spectral shrinkage thresholds from the Fourier
     magnitude statistics (adaptive complex soft-thresholding preserving phase) to
     suppress high-frequency noise spikes before complex attention.
   - Adds a learnable residual skip connection (x + gamma * irfft2(...)) so faint
     small-lesion signals (MA) are never washed out by spectral filtering.

2. Multi-Scale Dilated Context Block (MSDC) on Low-Frequency Booster (LFB+):
   - Enriches deep low-frequency wavelet approximations (LL at scales 4 & 5) with
     parallel dilated convolutions (rates 1, 2, 4) to capture large diffuse
     Hemorrhages (HE) and Hard/Soft Exudates (EX/SE) under blur & low resolution.

3. Focal-Tversky + Sobel Boundary-Aware Loss (FTBLoss):
   - Replaces uniform Binary Dice Loss with recall-biased, class-weighted Focal-Tversky
     loss (alpha=0.3, beta=0.7, gamma=1.33, up-weighting MA) + Sobel edge-weighted BCE
     to sharply improve small-lesion sensitivity and boundary fidelity.

Every modification can be toggled independently for clean ablation studies.
"""

from typing import Dict, List, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline.wfdenet import (
    ConvBNReLU,
    DWT,
    IDWT,
    CCFAM,
    ComplexConvLayer,
    ComplexCA,
    ComplexSA,
    FPNHead,
    NeighborFuse,
    EfficientNetB1Backbone,
    pad_to_even,
    unpad,
)


# ---------------------------------------------------------------------------
# Improvement 1: Adaptive Noise-Suppressed CCFAM with Residual Gating
# ---------------------------------------------------------------------------

class AdaptiveCCFAM(nn.Module):
    """
    Complex Convolutional Frequency Attention Module with:
      (a) Dynamic magnitude soft-thresholding (complex shrinkage preserving phase)
      (b) Learnable residual skip connection (LayerScale)
    """

    def __init__(self, channels: int, reduction: int = 4, init_scale: float = 0.5):
        super().__init__()
        self.channels = channels
        # Dynamic noise threshold predictor from global avg + std of Fourier magnitude
        hidden = max(channels // reduction, 16)
        self.thresh_net = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )
        # Learnable upper bound on shrinkage strength (initialized small for stability)
        self.shrink_alpha = nn.Parameter(torch.full((1, channels, 1, 1), 0.15))

        self.cconv = ComplexConvLayer(channels=channels)
        self.ccam = ComplexCA()
        self.csam = ComplexSA(channels=channels)

        # Residual layer scale
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))

    def _spectral_shrinkage(self, z_complex: torch.Tensor) -> torch.Tensor:
        """Phase-preserving adaptive soft thresholding in the 2D Fourier domain."""
        mag = torch.sqrt(z_complex.real ** 2 + z_complex.imag ** 2 + 1e-8)
        b, c, _, _ = mag.shape
        mag_flat = mag.view(b, c, -1)
        mean_m = mag_flat.mean(dim=-1)
        std_m = mag_flat.std(dim=-1)
        stats = torch.cat([mean_m, std_m], dim=-1)  # (B, 2C)

        # Threshold scaled relative to channel mean magnitude
        gate = self.thresh_net(stats).view(b, c, 1, 1)
        tau = F.softplus(self.shrink_alpha) * gate * mean_m.view(b, c, 1, 1)

        # Complex soft-thresholding: max(|z| - tau, 0) / (|z| + eps) * z
        scale = F.relu(mag - tau) / (mag + 1e-8)
        return torch.complex(z_complex.real * scale, z_complex.imag * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        identity = x
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            xf = x.to(torch.float32)
            z = torch.fft.rfft2(xf, dim=(2, 3), norm="ortho")
            z = self._spectral_shrinkage(z)
            z_ri = torch.stack((z.real, z.imag), dim=-1)
            z_ri = self.cconv(z_ri)
            z_ri = self.ccam(z_ri)
            z_ri = self.csam(z_ri)
            z_out = torch.view_as_complex(z_ri.contiguous())
            out = torch.fft.irfft2(z_out, s=(h, w), dim=(2, 3), norm="ortho")
            out = identity.to(torch.float32) + self.gamma * out
            return out.to(x.dtype)


# ---------------------------------------------------------------------------
# Improvement 2: Multi-Scale Dilated Context Block for Low-Frequency Booster
# ---------------------------------------------------------------------------

class MultiScaleDilatedContext(nn.Module):
    """Lightweight ASPP-like dilated context enrichment for deep LL wavelet maps."""

    def __init__(self, channels: int):
        super().__init__()
        mid = channels // 2
        self.b1 = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return x + self.fuse(out)


# ---------------------------------------------------------------------------
# Improved WFDENet-Plus Network
# ---------------------------------------------------------------------------

class WFDENetPlus(nn.Module):
    """
    Improved WFDENet with configurable ablation toggles:
      - use_adaptive_ccfam: replaces baseline CCFAM with AdaptiveCCFAM
      - use_multiscale_lfb: adds MultiScaleDilatedContext on deep LFB levels (lf3, lf4)
    """

    def __init__(
        self,
        num_classes: int = 4,
        channels: int = 64,
        pretrained_backbone: bool = True,
        align_corners: bool = False,
        use_adaptive_ccfam: bool = True,
        use_multiscale_lfb: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.channels = channels
        self.align_corners = align_corners
        self.use_adaptive_ccfam = use_adaptive_ccfam
        self.use_multiscale_lfb = use_multiscale_lfb

        self.backbone = EfficientNetB1Backbone(pretrained=pretrained_backbone)
        in_channels = self.backbone.OUT_CHANNELS

        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, channels, kernel_size=1, bias=True),
                ConvBNReLU(channels, channels, kernel_size=3, padding=1, bias=True),
            )
            for in_ch in in_channels
        ])

        self.dwts = nn.ModuleList([DWT() for _ in range(5)])
        self.idwts = nn.ModuleList([IDWT() for _ in range(5)])

        ccfam_cls = AdaptiveCCFAM if use_adaptive_ccfam else CCFAM
        self.ccfams = nn.ModuleList([ccfam_cls(channels=channels * 3) for _ in range(5)])

        if use_multiscale_lfb:
            self.msdc3 = MultiScaleDilatedContext(channels)
            self.msdc4 = MultiScaleDilatedContext(channels)
        else:
            self.msdc3 = nn.Identity()
            self.msdc4 = nn.Identity()

        self.nfs = nn.ModuleList([
            NeighborFuse(channels, align_corners=align_corners, top=True),
            NeighborFuse(channels, align_corners=align_corners),
            NeighborFuse(channels, align_corners=align_corners),
            NeighborFuse(channels, align_corners=align_corners),
            NeighborFuse(channels, align_corners=align_corners, bottom=True),
        ])

        self.fpn_h = FPNHead(channels=channels * 3, align_corners=align_corners)
        self.fpn_l = FPNHead(channels=channels, align_corners=align_corners)
        self.fpn_main = FPNHead(channels=channels, align_corners=align_corners)

        self.spv_l = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.spv_h = nn.Conv2d(channels * 3, num_classes, kernel_size=1)
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        orig_size = x.shape[2:]
        feats = self.backbone(x)
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, feats)]

        lfs, hfs, pads = [], [], []
        for i, lat in enumerate(laterals):
            lat_pad, ph, pw = pad_to_even(lat)
            lf, hf = self.dwts[i](lat_pad)
            lfs.append(lf)
            hfs.append(hf)
            pads.append((ph, pw))

        # Low-Frequency Booster (LFB+) with multi-scale dilated context on deep scales
        lfs_enriched = [lfs[0], lfs[1], lfs[2], self.msdc3(lfs[3]), self.msdc4(lfs[4])]
        out_lfb = self.fpn_l(lfs_enriched)

        # High-Frequency Booster (HFB+) with AdaptiveCCFAM
        hfs_att = [self.ccfams[i](hfs[i]) for i in range(5)]
        out_hfb = self.fpn_h(hfs_att)

        # Inverse DWT reconstruction
        out_fs = []
        for i in range(5):
            rec = self.idwts[i](torch.cat([out_lfb[i], out_hfb[i]], dim=1))
            rec = unpad(rec, pads[i][0], pads[i][1])
            out_fs.append(rec)

        # NeighborFuse + Segmentation Decoder (SD)
        sd_inputs = [
            self.nfs[0](laterals[0], None, laterals[1]) + out_fs[0],
            self.nfs[1](laterals[1], lfs[0], laterals[2]) + out_fs[1],
            self.nfs[2](laterals[2], lfs[1], laterals[3]) + out_fs[2],
            self.nfs[3](laterals[3], lfs[2], laterals[4]) + out_fs[3],
            self.nfs[4](laterals[4], lfs[3], None) + out_fs[4],
        ]
        out_sd = self.fpn_main(sd_inputs)

        main_logits = F.interpolate(
            self.conv_seg(out_sd[0]), size=orig_size, mode="bilinear", align_corners=self.align_corners
        )

        if not (self.training or return_aux):
            return main_logits

        lfb_logits = F.interpolate(
            self.spv_l(out_lfb[0]), size=orig_size, mode="bilinear", align_corners=self.align_corners
        )
        hfb_logits = F.interpolate(
            self.spv_h(out_hfb[0]), size=orig_size, mode="bilinear", align_corners=self.align_corners
        )
        return {"main": main_logits, "hfb": hfb_logits, "lfb": lfb_logits}


# ---------------------------------------------------------------------------
# Improvement 3: Class-Weighted Focal-Tversky + Sobel Boundary-Aware Loss
# ---------------------------------------------------------------------------

class FocalTverskyBoundaryLoss(nn.Module):
    """
    Combines:
      1. Class-weighted Focal-Tversky Loss (alpha=0.3, beta=0.7, gamma=1.33)
         to prioritize recall on tiny Microaneurysms (MA) and imbalanced lesions.
      2. Sobel Edge-Weighted Binary Cross-Entropy to sharpen blurred/low-res boundaries.
    """

    def __init__(
        self,
        alpha: float = 0.35,
        beta: float = 0.65,
        gamma: float = 1.25,
        class_weights: Sequence[float] = (1.0, 1.2, 1.2, 2.0),  # EX, HE, SE, MA
        boundary_weight: float = 0.25,
        aux_weight: float = 0.4,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.boundary_weight = boundary_weight
        self.aux_weight = aux_weight
        self.eps = eps

        w = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", w / w.mean())

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _edge_map(self, target: torch.Tensor) -> torch.Tensor:
        """Compute binary-like boundary emphasis map per class using Sobel filters."""
        b, c, h, w = target.shape
        t = target.float().reshape(b * c, 1, h, w)
        gx = F.conv2d(t, self.sobel_x, padding=1)
        gy = F.conv2d(t, self.sobel_y, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        edge = (mag > 0.1).float().reshape(b, c, h, w)
        return edge

    def _single_loss(self, logits: torch.Tensor, target: torch.Tensor, use_boundary: bool = True) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        target_f = target.float()
        num_classes = probs.shape[1]

        # 1. Balanced Class-weighted Binary Dice + Focal-Tversky loss
        ft_total = 0.0
        for i in range(num_classes):
            p = probs[:, i].flatten(1)
            t = target_f[:, i].flatten(1)
            tp = torch.sum(p * t, dim=1)
            fp = torch.sum(p * (1.0 - t), dim=1)
            fn = torch.sum((1.0 - p) * t, dim=1)
            dice = (2.0 * tp + self.eps) / (torch.sum(p * p, dim=1) + torch.sum(t * t, dim=1) + self.eps)
            tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
            ft = 0.5 * (1.0 - dice).mean() + 0.5 * torch.pow(1.0 - tversky, self.gamma).mean()
            cw = self.class_weights[i] if i < len(self.class_weights) else 1.0
            ft_total = ft_total + cw * ft
        ft_loss = ft_total / num_classes

        if not use_boundary or self.boundary_weight <= 0:
            return ft_loss

        # 2. Boundary-weighted BCE (gives 5x weight to pixels along lesion contours + positive pixels)
        with torch.no_grad():
            edge = self._edge_map(target_f)
            pixel_w = 1.0 + 4.0 * edge + 2.0 * target_f
        bce = F.binary_cross_entropy_with_logits(logits, target_f, weight=pixel_w, reduction="mean")
        return ft_loss + self.boundary_weight * bce

    def forward(self, outputs, target: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, dict):
            loss_main = self._single_loss(outputs["main"], target, use_boundary=True)
            loss_hfb = self._single_loss(outputs["hfb"], target, use_boundary=True)
            loss_lfb = self._single_loss(outputs["lfb"], target, use_boundary=False)
            return loss_main + self.aux_weight * (loss_hfb + loss_lfb)
        return self._single_loss(outputs, target, use_boundary=True)
