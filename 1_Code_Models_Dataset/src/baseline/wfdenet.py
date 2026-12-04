"""
Baseline WFDENet implementation in standalone PyTorch.

Faithfully reproduced from:
    Xuan Li, Ding Ma, Xiangqian Wu,
    "WFDENet: Wavelet-based frequency decomposition and enhancement network for
    diabetic retinopathy lesion segmentation", Pattern Recognition, Vol. 172, 2026.
    Official repository: https://github.com/xuanli01/WFDENet

Adapted to standalone PyTorch + torchvision (removing OpenMMLab mmcv/mmseg runtime
dependencies while preserving exact module architecture, channel dimensions,
2D Haar DWT/IDWT, CCFAM complex spectral attention, NeighborFuse, FPNHeads,
auxiliary LFB/HFB supervision, and Binary Dice Loss).
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
    _HAS_TORCHVISION = True
except ImportError:  # torch-only environment: fall back to an identical pure-PyTorch encoder
    from src.baseline.efficientnet_b1_fallback import efficientnet_b1_features
    _HAS_TORCHVISION = False


# ---------------------------------------------------------------------------
# Basic building blocks matching mmseg ConvModule & WFDENet utilities
# ---------------------------------------------------------------------------

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 padding: int = 1, bias: bool = True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=bias),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def pad_to_even(x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    _, _, h, w = x.size()
    pad_h = 1 if h % 2 != 0 else 0
    pad_w = 1 if w % 2 != 0 else 0
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, pad_h, pad_w


def unpad(x: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    if pad_h > 0:
        x = x[:, :, :-pad_h, :]
    if pad_w > 0:
        x = x[:, :, :, :-pad_w]
    return x


# ---------------------------------------------------------------------------
# Discrete Haar Wavelet Transform & Inverse Transform (exact official equations)
# ---------------------------------------------------------------------------

class DWT(nn.Module):
    """2D Haar Discrete Wavelet Transform."""

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x01 = x[:, :, 0::2, :] / 2.0
        x02 = x[:, :, 1::2, :] / 2.0
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        ll = x1 + x2 + x3 + x4
        lh = -x1 + x2 - x3 + x4
        hl = -x1 - x2 + x3 + x4
        hh = x1 - x2 - x3 + x4
        return ll, torch.cat([lh, hl, hh], dim=1)


class IDWT(nn.Module):
    """2D Inverse Haar Discrete Wavelet Transform."""

    def forward(self, inputx: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh = torch.chunk(inputx, chunks=4, dim=1)
        x1 = (ll - lh - hl + hh) / 2.0
        x2 = (ll + lh - hl - hh) / 2.0
        x3 = (ll - lh + hl - hh) / 2.0
        x4 = (ll + lh + hl + hh) / 2.0

        b, c, h, w = ll.shape
        out = torch.zeros((b, c, h * 2, w * 2), dtype=ll.dtype, device=ll.device)
        out[:, :, 0::2, 0::2] = x1
        out[:, :, 0::2, 1::2] = x3
        out[:, :, 1::2, 0::2] = x2
        out[:, :, 1::2, 1::2] = x4
        return out


# ---------------------------------------------------------------------------
# Complex Convolutional Frequency Attention Module (CCFAM)
# ---------------------------------------------------------------------------

class ComplexConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.real_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.imag_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        real = self.real_conv(x[..., 0]) - self.imag_conv(x[..., 1])
        imag = self.real_conv(x[..., 1]) + self.imag_conv(x[..., 0])
        return torch.stack((real, imag), dim=-1)


class ComplexConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.real_conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.imag_conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)

    def forward(self, x_real: torch.Tensor, x_imag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        real = self.real_conv(x_real) - self.imag_conv(x_imag)
        imag = self.real_conv(x_imag) + self.imag_conv(x_real)
        return real, imag


class ComplexBatchNorm(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.num_features = num_features // 2
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if self.affine:
            self.Wrr = nn.Parameter(torch.Tensor(self.num_features))
            self.Wri = nn.Parameter(torch.Tensor(self.num_features))
            self.Wii = nn.Parameter(torch.Tensor(self.num_features))
            self.Br = nn.Parameter(torch.Tensor(self.num_features))
            self.Bi = nn.Parameter(torch.Tensor(self.num_features))
        else:
            self.register_parameter("Wrr", None)
            self.register_parameter("Wri", None)
            self.register_parameter("Wii", None)
            self.register_parameter("Br", None)
            self.register_parameter("Bi", None)

        if self.track_running_stats:
            self.register_buffer("RMr", torch.zeros(self.num_features))
            self.register_buffer("RMi", torch.zeros(self.num_features))
            self.register_buffer("RVrr", torch.ones(self.num_features))
            self.register_buffer("RVri", torch.zeros(self.num_features))
            self.register_buffer("RVii", torch.ones(self.num_features))
            self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        else:
            self.register_parameter("RMr", None)
            self.register_parameter("RMi", None)
            self.register_parameter("RVrr", None)
            self.register_parameter("RVri", None)
            self.register_parameter("RVii", None)
            self.register_parameter("num_batches_tracked", None)
        self.reset_parameters()

    def reset_running_stats(self):
        if self.track_running_stats:
            self.RMr.zero_()
            self.RMi.zero_()
            self.RVrr.fill_(1)
            self.RVri.zero_()
            self.RVii.fill_(1)
            self.num_batches_tracked.zero_()

    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            self.Br.data.zero_()
            self.Bi.data.zero_()
            self.Wrr.data.fill_(1)
            self.Wri.data.uniform_(-0.9, 0.9)
            self.Wii.data.fill_(1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        xr, xi = inputs[..., 0], inputs[..., 1]
        exp_factor = 0.0
        if self.training and self.track_running_stats:
            self.num_batches_tracked += 1
            exp_factor = 1.0 / self.num_batches_tracked.item() if self.momentum is None else self.momentum

        training = self.training or not self.track_running_stats
        redux = [i for i in reversed(range(xr.dim())) if i != 1]
        vdim = [1] * xr.dim()
        vdim[1] = xr.size(1)

        if training:
            Mr, Mi = xr, xi
            for d in redux:
                Mr = Mr.mean(d, keepdim=True)
                Mi = Mi.mean(d, keepdim=True)
            if self.track_running_stats:
                self.RMr.lerp_(Mr.reshape(-1).detach(), exp_factor)
                self.RMi.lerp_(Mi.reshape(-1).detach(), exp_factor)
        else:
            Mr = self.RMr.view(vdim)
            Mi = self.RMi.view(vdim)

        xr, xi = xr - Mr, xi - Mi

        if training:
            Vrr = xr * xr
            Vri = xr * xi
            Vii = xi * xi
            for d in redux:
                Vrr = Vrr.mean(d, keepdim=True)
                Vri = Vri.mean(d, keepdim=True)
                Vii = Vii.mean(d, keepdim=True)
            if self.track_running_stats:
                self.RVrr.lerp_(Vrr.reshape(-1).detach(), exp_factor)
                self.RVri.lerp_(Vri.reshape(-1).detach(), exp_factor)
                self.RVii.lerp_(Vii.reshape(-1).detach(), exp_factor)
        else:
            Vrr = self.RVrr.view(vdim)
            Vri = self.RVri.view(vdim)
            Vii = self.RVii.view(vdim)

        Vrr = Vrr + self.eps
        Vii = Vii + self.eps
        tau = Vrr + Vii
        delta = torch.clamp(torch.addcmul(Vrr * Vii, Vri, Vri, value=-1), min=self.eps ** 2)
        s = delta.sqrt()
        t = (tau + 2 * s).sqrt()
        rst = (s * t + 1e-12).reciprocal()
        Urr = (s + Vii) * rst
        Uii = (s + Vrr) * rst
        Uri = (-Vri) * rst

        if self.affine:
            Wrr, Wri, Wii = self.Wrr.view(vdim), self.Wri.view(vdim), self.Wii.view(vdim)
            Zrr = (Wrr * Urr) + (Wri * Uri)
            Zri = (Wrr * Uri) + (Wri * Uii)
            Zir = (Wri * Urr) + (Wii * Uri)
            Zii = (Wri * Uri) + (Wii * Uii)
        else:
            Zrr, Zri, Zir, Zii = Urr, Uri, Uri, Uii

        yr = (Zrr * xr) + (Zri * xi)
        yi = (Zir * xr) + (Zii * xi)

        if self.affine:
            yr = yr + self.Br.view(vdim)
            yi = yi + self.Bi.view(vdim)
        return torch.stack((yr, yi), dim=-1)


class ComplexConvLayer(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.ccl = nn.Sequential(
            ComplexConv2d(in_channels=channels, out_channels=channels, kernel_size=1, padding=0, stride=1),
            ComplexBatchNorm(channels * 2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ccl(x)


class ComplexCA(nn.Module):
    def __init__(self):
        super().__init__()
        self.avg_pool_real = nn.AdaptiveAvgPool2d(1)
        self.max_pool_real = nn.AdaptiveMaxPool2d(1)
        self.avg_pool_imag = nn.AdaptiveAvgPool2d(1)
        self.max_pool_imag = nn.AdaptiveMaxPool2d(1)
        self.conv = ComplexConv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_real = x[..., 0]
        x_imag = x[..., 1]
        real = self.avg_pool_real(x_real) + self.max_pool_real(x_real)
        imag = self.avg_pool_imag(x_imag) + self.max_pool_imag(x_imag)
        real, imag = self.conv(
            real.squeeze(-1).transpose(-1, -2),
            imag.squeeze(-1).transpose(-1, -2),
        )
        real = real.transpose(-1, -2).unsqueeze(-1)
        imag = imag.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(torch.stack((real, imag), dim=-1))
        return x * y.expand_as(x)


class ComplexSA(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.sa = nn.Sequential(
            ComplexConv2d(in_channels=channels, out_channels=channels // 4, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            ComplexConv2d(in_channels=channels // 4, out_channels=1, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sa(x)


class CCFAM(nn.Module):
    """Complex Convolutional Frequency Attention Module (Baseline WFDENet)."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.cconv = ComplexConvLayer(channels=channels)
        self.ccam = ComplexCA()
        self.csam = ComplexSA(channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x = x.to(torch.float32)
            x = torch.fft.rfft2(x, dim=(2, 3), norm="ortho")
            x = self.cconv(torch.stack((x.real, x.imag), dim=-1))
            x = self.ccam(x)
            x = self.csam(x)
            x = torch.view_as_complex(x.contiguous())
            x = torch.fft.irfft2(x, s=(h, w), dim=(2, 3), norm="ortho")
            return x


# ---------------------------------------------------------------------------
# FPNHead & NeighborFuse (exact official WFDENet modules)
# ---------------------------------------------------------------------------

class FPNHead(nn.Module):
    def __init__(self, channels: int, align_corners: bool = False, bias: bool = True, in_nums: int = 5):
        super().__init__()
        self.channels = channels
        self.in_nums = in_nums
        self.align_corners = align_corners
        self.scale_heads = nn.ModuleList([
            ConvBNReLU(channels, channels, kernel_size=3, padding=1, bias=bias)
            for _ in range(in_nums)
        ])

    def forward(self, laterals: List[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        laterals = list(laterals)
        output = []
        for i in range(self.in_nums - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            output_i = self.scale_heads[i](laterals[i])
            output.append(output_i)
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                output_i, size=prev_shape, mode="bilinear", align_corners=self.align_corners
            )
        output.append(self.scale_heads[0](laterals[0]))
        return tuple(reversed(output))


class NeighborFuse(nn.Module):
    def __init__(self, channels: int, align_corners: bool = False, bias: bool = True,
                 bottom: bool = False, top: bool = False):
        super().__init__()
        self.align_corners = align_corners
        if not bottom:
            self.upconv = nn.Conv2d(channels, channels, kernel_size=1)
        if not top:
            self.downconv = nn.Conv2d(channels, channels, kernel_size=1)
        self.fuse = ConvBNReLU(channels, channels, kernel_size=3, padding=1, bias=bias)

    def forward(self, x: torch.Tensor, down_f: Optional[torch.Tensor],
                up_f: Optional[torch.Tensor]) -> torch.Tensor:
        acc = x
        if down_f is not None:
            if down_f.shape[2:] != x.shape[2:]:
                down_f = F.interpolate(down_f, size=x.shape[2:], mode="bilinear", align_corners=self.align_corners)
            acc = acc + self.downconv(down_f)
        if up_f is not None:
            up_resized = F.interpolate(up_f, size=x.shape[2:], mode="bilinear", align_corners=self.align_corners)
            acc = acc + self.upconv(up_resized)
        return x + self.fuse(acc)


# ---------------------------------------------------------------------------
# EfficientNet-B1 Multi-Scale Encoder matching mmpretrain out_indices=(1,2,3,4,6)
# ---------------------------------------------------------------------------

class EfficientNetB1Backbone(nn.Module):
    """Extracts 5 feature maps with channels [16, 24, 40, 112, 1280] at strides [2, 4, 8, 16, 32]."""

    OUT_CHANNELS = [16, 24, 40, 112, 1280]

    def __init__(self, pretrained: bool = True):
        super().__init__()
        if _HAS_TORCHVISION:
            weights = EfficientNet_B1_Weights.IMAGENET1K_V1 if pretrained else None
            self.features = efficientnet_b1(weights=weights).features
        else:
            if pretrained:
                raise ImportError(
                    "ImageNet-pretrained EfficientNet-B1 needs torchvision (pip install torchvision). "
                    "The torchvision-free fallback can only load trained WFDENet checkpoints."
                )
            self.features = efficientnet_b1_features()
        # torchvision EfficientNet-B1 features indices:
        # 0: stem (32, /2), 1: stage1 (16, /2), 2: stage2 (24, /4), 3: stage3 (40, /8),
        # 4: stage4a (80, /16), 5: stage4b (112, /16), 6: stage5a (192, /32),
        # 7: stage5b (320, /32), 8: conv_head (1280, /32)
        self.tap_indices = {1, 2, 3, 5, 8}

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs = []
        for idx, block in enumerate(self.features):
            x = block(x)
            if idx in self.tap_indices:
                outs.append(x)
        return outs


# ---------------------------------------------------------------------------
# Complete Baseline WFDENet
# ---------------------------------------------------------------------------

class WFDENet(nn.Module):
    """
    Complete Baseline WFDENet (Li et al., Pattern Recognition 2026).

    Outputs:
        During training (or when return_aux=True): dict with keys 'main', 'hfb', 'lfb'
        each upsampled to input spatial resolution (B, num_classes, H, W).
        During eval (return_aux=False): tensor (B, num_classes, H, W).
    """

    def __init__(self, num_classes: int = 4, channels: int = 64,
                 pretrained_backbone: bool = True, align_corners: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.channels = channels
        self.align_corners = align_corners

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
        self.ccfams = nn.ModuleList([CCFAM(channels=channels * 3) for _ in range(5)])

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

        # Pad any odd spatial dimensions before 2D Haar DWT
        lfs, hfs, pads = [], [], []
        for i, lat in enumerate(laterals):
            lat_pad, ph, pw = pad_to_even(lat)
            lf, hf = self.dwts[i](lat_pad)
            lfs.append(lf)
            hfs.append(hf)
            pads.append((ph, pw))

        # Low-Frequency Booster (LFB)
        out_lfb = self.fpn_l(lfs)

        # High-Frequency Booster (HFB)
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
# Baseline Binary Dice Loss (exact match to mmseg/models/losses/loss.py)
# ---------------------------------------------------------------------------

class BinaryDiceLoss(nn.Module):
    """Per-class Binary Dice Loss with sigmoid activation (official WFDENet loss)."""

    def __init__(self, eps: float = 1e-5, aux_weight: float = 0.4):
        super().__init__()
        self.eps = eps
        self.aux_weight = aux_weight

    def _single_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        num_classes = probs.shape[1]
        total = 0.0
        for i in range(num_classes):
            p = probs[:, i].flatten(1)
            t = target[:, i].flatten(1).float()
            inter = torch.sum(p * t, dim=1)
            denom = torch.sum(p * p, dim=1) + torch.sum(t * t, dim=1)
            dice = (2.0 * inter + self.eps) / (denom + self.eps)
            total = total + (1.0 - dice).mean()
        return total / num_classes

    def forward(self, outputs, target: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, dict):
            loss_main = self._single_loss(outputs["main"], target)
            loss_hfb = self._single_loss(outputs["hfb"], target)
            loss_lfb = self._single_loss(outputs["lfb"], target)
            return loss_main + self.aux_weight * (loss_hfb + loss_lfb)
        return self._single_loss(outputs, target)
