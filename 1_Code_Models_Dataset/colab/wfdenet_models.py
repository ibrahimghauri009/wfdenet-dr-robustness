import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=bias),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)

def pad_to_even(x):
    _, _, h, w = x.size()
    ph, pw = h % 2, w % 2
    if ph or pw: x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, ph, pw

def unpad(x, ph, pw):
    if ph: x = x[:, :, :-ph, :]
    if pw: x = x[:, :, :, :-pw]
    return x

class DWT(nn.Module):
    def forward(self, x):
        x01, x02 = x[:, :, 0::2, :] / 2.0, x[:, :, 1::2, :] / 2.0
        x1, x2, x3, x4 = x01[:, :, :, 0::2], x02[:, :, :, 0::2], x01[:, :, :, 1::2], x02[:, :, :, 1::2]
        return x1+x2+x3+x4, torch.cat([-x1+x2-x3+x4, -x1-x2+x3+x4, x1-x2-x3+x4], dim=1)

class IDWT(nn.Module):
    def forward(self, inp):
        ll, lh, hl, hh = torch.chunk(inp, 4, dim=1)
        b, c, h, w = ll.shape
        out = torch.zeros((b, c, h*2, w*2), dtype=ll.dtype, device=ll.device)
        out[:, :, 0::2, 0::2] = (ll - lh - hl + hh) / 2.0
        out[:, :, 0::2, 1::2] = (ll - lh + hl - hh) / 2.0
        out[:, :, 1::2, 0::2] = (ll + lh - hl - hh) / 2.0
        out[:, :, 1::2, 1::2] = (ll + lh + hl + hh) / 2.0
        return out

class ComplexConv2d(nn.Module):
    def __init__(self, ic, oc, ks, stride=1, padding=0, bias=False):
        super().__init__()
        self.real_conv = nn.Conv2d(ic, oc, ks, stride, padding, bias=bias)
        self.imag_conv = nn.Conv2d(ic, oc, ks, stride, padding, bias=bias)
    def forward(self, x):
        r = self.real_conv(x[..., 0]) - self.imag_conv(x[..., 1])
        i = self.real_conv(x[..., 1]) + self.imag_conv(x[..., 0])
        return torch.stack((r, i), dim=-1)

class ComplexConv1d(nn.Module):
    def __init__(self, ic, oc, ks, stride=1, padding=0, bias=False):
        super().__init__()
        self.real_conv = nn.Conv1d(ic, oc, ks, stride, padding, bias=bias)
        self.imag_conv = nn.Conv1d(ic, oc, ks, stride, padding, bias=bias)
    def forward(self, xr, xi):
        return self.real_conv(xr) - self.imag_conv(xi), self.real_conv(xi) + self.imag_conv(xr)

class ComplexBatchNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        nf = num_features // 2
        self.num_features, self.eps, self.momentum = nf, eps, momentum
        self.Wrr = nn.Parameter(torch.ones(nf))
        self.Wri = nn.Parameter(torch.empty(nf).uniform_(-0.9, 0.9))
        self.Wii = nn.Parameter(torch.ones(nf))
        self.Br = nn.Parameter(torch.zeros(nf))
        self.Bi = nn.Parameter(torch.zeros(nf))
        self.register_buffer("RMr", torch.zeros(nf))
        self.register_buffer("RMi", torch.zeros(nf))
        self.register_buffer("RVrr", torch.ones(nf))
        self.register_buffer("RVri", torch.zeros(nf))
        self.register_buffer("RVii", torch.ones(nf))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
    def forward(self, inp):
        xr, xi = inp[..., 0], inp[..., 1]
        vdim = [1, xr.size(1), 1, 1]
        if self.training:
            self.num_batches_tracked += 1
            Mr, Mi = xr.mean((0, 2, 3), keepdim=True), xi.mean((0, 2, 3), keepdim=True)
            self.RMr.lerp_(Mr.reshape(-1).detach(), self.momentum)
            self.RMi.lerp_(Mi.reshape(-1).detach(), self.momentum)
        else:
            Mr, Mi = self.RMr.view(vdim), self.RMi.view(vdim)
        xr, xi = xr - Mr, xi - Mi
        if self.training:
            Vrr = (xr*xr).mean((0, 2, 3), keepdim=True)
            Vri = (xr*xi).mean((0, 2, 3), keepdim=True)
            Vii = (xi*xi).mean((0, 2, 3), keepdim=True)
            self.RVrr.lerp_(Vrr.reshape(-1).detach(), self.momentum)
            self.RVri.lerp_(Vri.reshape(-1).detach(), self.momentum)
            self.RVii.lerp_(Vii.reshape(-1).detach(), self.momentum)
        else:
            Vrr, Vri, Vii = self.RVrr.view(vdim), self.RVri.view(vdim), self.RVii.view(vdim)
        Vrr, Vii = Vrr + self.eps, Vii + self.eps
        delta = torch.clamp(Vrr*Vii - Vri*Vri, min=self.eps**2)
        s = delta.sqrt()
        t = (Vrr + Vii + 2*s).sqrt()
        rst = (s * t + 1e-12).reciprocal()
        Urr, Uii, Uri = (s + Vii)*rst, (s + Vrr)*rst, (-Vri)*rst
        Wrr, Wri, Wii = self.Wrr.view(vdim), self.Wri.view(vdim), self.Wii.view(vdim)
        yr = (Wrr*Urr + Wri*Uri)*xr + (Wrr*Uri + Wri*Uii)*xi + self.Br.view(vdim)
        yi = (Wri*Urr + Wii*Uri)*xr + (Wri*Uri + Wii*Uii)*xi + self.Bi.view(vdim)
        return torch.stack((yr, yi), dim=-1)

class ComplexConvLayer(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.ccl = nn.Sequential(ComplexConv2d(ch, ch, 1), ComplexBatchNorm(ch*2), nn.ReLU(inplace=True))
    def forward(self, x): return self.ccl(x)

class ComplexCA(nn.Module):
    def __init__(self):
        super().__init__()
        self.avg_pool_real, self.max_pool_real = nn.AdaptiveAvgPool2d(1), nn.AdaptiveMaxPool2d(1)
        self.avg_pool_imag, self.max_pool_imag = nn.AdaptiveAvgPool2d(1), nn.AdaptiveMaxPool2d(1)
        self.conv = ComplexConv1d(1, 1, 3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        xr, xi = x[..., 0], x[..., 1]
        r = self.avg_pool_real(xr) + self.max_pool_real(xr)
        i = self.avg_pool_imag(xi) + self.max_pool_imag(xi)
        r, i = self.conv(r.squeeze(-1).transpose(-1, -2), i.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(torch.stack((r.transpose(-1, -2).unsqueeze(-1), i.transpose(-1, -2).unsqueeze(-1)), dim=-1))
        return x * y.expand_as(x)

class ComplexSA(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.sa = nn.Sequential(
            ComplexConv2d(ch, ch//4, 1, bias=True), nn.ReLU(inplace=True),
            ComplexConv2d(ch//4, 1, 1, bias=True), nn.Sigmoid(),
        )
    def forward(self, x): return x * self.sa(x)

class CCFAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cconv, self.ccam, self.csam = ComplexConvLayer(channels), ComplexCA(), ComplexSA(channels)
    def forward(self, x):
        _, _, h, w = x.shape
        with torch.amp.autocast("cuda" if x.is_cuda else "cpu", enabled=False):
            z = torch.fft.rfft2(x.float(), dim=(2, 3), norm="ortho")
            z = self.csam(self.ccam(self.cconv(torch.stack((z.real, z.imag), dim=-1))))
            return torch.fft.irfft2(torch.view_as_complex(z.contiguous()), s=(h, w), dim=(2, 3), norm="ortho")

class AdaptiveCCFAM(nn.Module):
    def __init__(self, channels, reduction=4, init_scale=0.5):
        super().__init__()
        hid = max(channels // reduction, 16)
        self.thresh_net = nn.Sequential(nn.Linear(channels*2, hid), nn.ReLU(inplace=True), nn.Linear(hid, channels), nn.Sigmoid())
        self.shrink_alpha = nn.Parameter(torch.full((1, channels, 1, 1), 0.15))
        self.cconv, self.ccam, self.csam = ComplexConvLayer(channels), ComplexCA(), ComplexSA(channels)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))
    def forward(self, x):
        _, _, h, w = x.shape
        ident = x
        with torch.amp.autocast("cuda" if x.is_cuda else "cpu", enabled=False):
            z = torch.fft.rfft2(x.float(), dim=(2, 3), norm="ortho")
            mag = torch.sqrt(z.real**2 + z.imag**2 + 1e-8)
            b, c = mag.shape[:2]
            mf = mag.view(b, c, -1)
            mm, ms = mf.mean(-1), mf.std(-1)
            tau = F.softplus(self.shrink_alpha) * self.thresh_net(torch.cat([mm, ms], -1)).view(b, c, 1, 1) * mm.view(b, c, 1, 1)
            sc = F.relu(mag - tau) / (mag + 1e-8)
            z = torch.complex(z.real * sc, z.imag * sc)
            z_ri = self.csam(self.ccam(self.cconv(torch.stack((z.real, z.imag), dim=-1))))
            out = torch.fft.irfft2(torch.view_as_complex(z_ri.contiguous()), s=(h, w), dim=(2, 3), norm="ortho")
            return (ident.float() + self.gamma * out).to(x.dtype)

class MultiScaleDilatedContext(nn.Module):
    def __init__(self, ch):
        super().__init__()
        m = ch // 2
        self.b1 = nn.Sequential(nn.Conv2d(ch, m, 3, padding=1, dilation=1, bias=False), nn.BatchNorm2d(m), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(ch, m, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(m), nn.ReLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(ch, m, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(m), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(m*3, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
    def forward(self, x): return x + self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1))

class FPNHead(nn.Module):
    def __init__(self, channels, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        self.scale_heads = nn.ModuleList([ConvBNReLU(channels, channels, 3, 1) for _ in range(5)])
    def forward(self, lats):
        lats = list(lats); out = []
        for i in range(4, 0, -1):
            oi = self.scale_heads[i](lats[i]); out.append(oi)
            lats[i-1] = lats[i-1] + F.interpolate(oi, size=lats[i-1].shape[2:], mode="bilinear", align_corners=self.align_corners)
        out.append(self.scale_heads[0](lats[0]))
        return tuple(reversed(out))

class NeighborFuse(nn.Module):
    def __init__(self, channels, align_corners=False, bottom=False, top=False):
        super().__init__()
        self.align_corners = align_corners
        if not bottom: self.upconv = nn.Conv2d(channels, channels, 1)
        if not top: self.downconv = nn.Conv2d(channels, channels, 1)
        self.fuse = ConvBNReLU(channels, channels, 3, 1)
    def forward(self, x, down_f, up_f):
        acc = x
        if down_f is not None:
            if down_f.shape[2:] != x.shape[2:]:
                down_f = F.interpolate(down_f, size=x.shape[2:], mode="bilinear", align_corners=self.align_corners)
            acc = acc + self.downconv(down_f)
        if up_f is not None:
            acc = acc + self.upconv(F.interpolate(up_f, size=x.shape[2:], mode="bilinear", align_corners=self.align_corners))
        return x + self.fuse(acc)

class EfficientNetB1Backbone(nn.Module):
    OUT_CHANNELS = [16, 24, 40, 112, 1280]
    def __init__(self, pretrained=True):
        super().__init__()
        net = efficientnet_b1(weights=EfficientNet_B1_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = net.features
        self.tap_indices = {1, 2, 3, 5, 8}
    def forward(self, x):
        outs = []
        for idx, blk in enumerate(self.features):
            x = blk(x)
            if idx in self.tap_indices: outs.append(x)
        return outs

class WFDENet(nn.Module):
    def __init__(self, num_classes=4, channels=64, pretrained_backbone=True):
        super().__init__()
        self.backbone = EfficientNetB1Backbone(pretrained_backbone)
        self.lateral_convs = nn.ModuleList([nn.Sequential(nn.Conv2d(c, channels, 1), ConvBNReLU(channels, channels, 3, 1)) for c in self.backbone.OUT_CHANNELS])
        self.dwts, self.idwts = nn.ModuleList([DWT() for _ in range(5)]), nn.ModuleList([IDWT() for _ in range(5)])
        self.ccfams = nn.ModuleList([CCFAM(channels*3) for _ in range(5)])
        self.nfs = nn.ModuleList([NeighborFuse(channels, top=True), NeighborFuse(channels), NeighborFuse(channels), NeighborFuse(channels), NeighborFuse(channels, bottom=True)])
        self.fpn_h, self.fpn_l, self.fpn_main = FPNHead(channels*3), FPNHead(channels), FPNHead(channels)
        self.spv_l, self.spv_h, self.conv_seg = nn.Conv2d(channels, num_classes, 1), nn.Conv2d(channels*3, num_classes, 1), nn.Conv2d(channels, num_classes, 1)
    def forward(self, x, return_aux=False):
        sz = x.shape[2:]
        lats = [c(f) for c, f in zip(self.lateral_convs, self.backbone(x))]
        lfs, hfs, pads = [], [], []
        for i, lat in enumerate(lats):
            lp, ph, pw = pad_to_even(lat); lf, hf = self.dwts[i](lp)
            lfs.append(lf); hfs.append(hf); pads.append((ph, pw))
        ol = self.fpn_l(lfs)
        oh = self.fpn_h([self.ccfams[i](hfs[i]) for i in range(5)])
        ofs = [unpad(self.idwts[i](torch.cat([ol[i], oh[i]], 1)), *pads[i]) for i in range(5)]
        sd = self.fpn_main([
            self.nfs[0](lats[0], None, lats[1]) + ofs[0], self.nfs[1](lats[1], lfs[0], lats[2]) + ofs[1],
            self.nfs[2](lats[2], lfs[1], lats[3]) + ofs[2], self.nfs[3](lats[3], lfs[2], lats[4]) + ofs[3],
            self.nfs[4](lats[4], lfs[3], None) + ofs[4],
        ])
        m = F.interpolate(self.conv_seg(sd[0]), size=sz, mode="bilinear", align_corners=False)
        if not (self.training or return_aux): return m
        return {"main": m, "hfb": F.interpolate(self.spv_h(oh[0]), size=sz, mode="bilinear", align_corners=False), "lfb": F.interpolate(self.spv_l(ol[0]), size=sz, mode="bilinear", align_corners=False)}

class WFDENetPlus(nn.Module):
    def __init__(self, num_classes=4, channels=64, pretrained_backbone=True, use_adaptive_ccfam=True, use_multiscale_lfb=True):
        super().__init__()
        self.backbone = EfficientNetB1Backbone(pretrained_backbone)
        self.lateral_convs = nn.ModuleList([nn.Sequential(nn.Conv2d(c, channels, 1), ConvBNReLU(channels, channels, 3, 1)) for c in self.backbone.OUT_CHANNELS])
        self.dwts, self.idwts = nn.ModuleList([DWT() for _ in range(5)]), nn.ModuleList([IDWT() for _ in range(5)])
        cls = AdaptiveCCFAM if use_adaptive_ccfam else CCFAM
        self.ccfams = nn.ModuleList([cls(channels*3) for _ in range(5)])
        self.msdc3 = MultiScaleDilatedContext(channels) if use_multiscale_lfb else nn.Identity()
        self.msdc4 = MultiScaleDilatedContext(channels) if use_multiscale_lfb else nn.Identity()
        self.nfs = nn.ModuleList([NeighborFuse(channels, top=True), NeighborFuse(channels), NeighborFuse(channels), NeighborFuse(channels), NeighborFuse(channels, bottom=True)])
        self.fpn_h, self.fpn_l, self.fpn_main = FPNHead(channels*3), FPNHead(channels), FPNHead(channels)
        self.spv_l, self.spv_h, self.conv_seg = nn.Conv2d(channels, num_classes, 1), nn.Conv2d(channels*3, num_classes, 1), nn.Conv2d(channels, num_classes, 1)
    def forward(self, x, return_aux=False):
        sz = x.shape[2:]
        lats = [c(f) for c, f in zip(self.lateral_convs, self.backbone(x))]
        lfs, hfs, pads = [], [], []
        for i, lat in enumerate(lats):
            lp, ph, pw = pad_to_even(lat); lf, hf = self.dwts[i](lp)
            lfs.append(lf); hfs.append(hf); pads.append((ph, pw))
        ol = self.fpn_l([lfs[0], lfs[1], lfs[2], self.msdc3(lfs[3]), self.msdc4(lfs[4])])
        oh = self.fpn_h([self.ccfams[i](hfs[i]) for i in range(5)])
        ofs = [unpad(self.idwts[i](torch.cat([ol[i], oh[i]], 1)), *pads[i]) for i in range(5)]
        sd = self.fpn_main([
            self.nfs[0](lats[0], None, lats[1]) + ofs[0], self.nfs[1](lats[1], lfs[0], lats[2]) + ofs[1],
            self.nfs[2](lats[2], lfs[1], lats[3]) + ofs[2], self.nfs[3](lats[3], lfs[2], lats[4]) + ofs[3],
            self.nfs[4](lats[4], lfs[3], None) + ofs[4],
        ])
        m = F.interpolate(self.conv_seg(sd[0]), size=sz, mode="bilinear", align_corners=False)
        if not (self.training or return_aux): return m
        return {"main": m, "hfb": F.interpolate(self.spv_h(oh[0]), size=sz, mode="bilinear", align_corners=False), "lfb": F.interpolate(self.spv_l(ol[0]), size=sz, mode="bilinear", align_corners=False)}

class BinaryDiceLoss(nn.Module):
    def __init__(self, eps=1e-5, aux_weight=0.4):
        super().__init__(); self.eps, self.aux_weight = eps, aux_weight
    def _s(self, logits, target):
        probs = torch.sigmoid(logits); tot = 0.0
        for i in range(probs.shape[1]):
            p, t = probs[:, i].flatten(1), target[:, i].flatten(1).float()
            tot = tot + (1.0 - (2*(p*t).sum(1) + self.eps)/((p*p).sum(1) + (t*t).sum(1) + self.eps)).mean()
        return tot / probs.shape[1]
    def forward(self, out, target):
        if isinstance(out, dict): return self._s(out["main"], target) + self.aux_weight*(self._s(out["hfb"], target) + self._s(out["lfb"], target))
        return self._s(out, target)

class FocalTverskyBoundaryLoss(nn.Module):
    def __init__(self, alpha=0.35, beta=0.65, gamma=1.25, class_weights=(1.0, 1.2, 1.2, 2.0), boundary_weight=0.25, aux_weight=0.4, eps=1e-5):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.bw, self.aw, self.eps = alpha, beta, gamma, boundary_weight, aux_weight, eps
        w = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("cw", w / w.mean())
        self.register_buffer("sx", torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]]).view(1,1,3,3))
        self.register_buffer("sy", torch.tensor([[-1.,-2.,-1.],[0.,0.,0.],[1.,2.,1.]]).view(1,1,3,3))
    def _s(self, logits, target, use_b=True):
        probs, tf = torch.sigmoid(logits), target.float(); tot = 0.0
        for i in range(probs.shape[1]):
            p, t = probs[:, i].flatten(1), tf[:, i].flatten(1)
            tp, fp, fn = (p*t).sum(1), (p*(1-t)).sum(1), ((1-p)*t).sum(1)
            dice = (2*tp + self.eps) / ((p*p).sum(1) + (t*t).sum(1) + self.eps)
            tv = (tp + self.eps) / (tp + self.alpha*fp + self.beta*fn + self.eps)
            tot = tot + self.cw[i] * (0.5*(1-dice).mean() + 0.5*torch.pow(1-tv, self.gamma).mean())
        loss = tot / probs.shape[1]
        if use_b and self.bw > 0:
            with torch.no_grad():
                b, c, h, w = tf.shape
                tr = tf.reshape(b*c, 1, h, w)
                edge = (torch.sqrt(F.conv2d(tr, self.sx, padding=1)**2 + F.conv2d(tr, self.sy, padding=1)**2 + 1e-8) > 0.1).float().reshape(b, c, h, w)
                pw = 1.0 + 4.0*edge + 2.0*tf
            loss = loss + self.bw * F.binary_cross_entropy_with_logits(logits, tf, weight=pw, reduction="mean")
        return loss
    def forward(self, out, target):
        if isinstance(out, dict): return self._s(out["main"], target, True) + self.aw*(self._s(out["hfb"], target, True) + self._s(out["lfb"], target, False))
        return self._s(out, target, True)
