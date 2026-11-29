from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexConv1d(nn.Module):
    def __init__(self, in_complex_ch: int, out_complex_ch: int, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        super().__init__()
        self.conv_r = nn.Conv1d(in_complex_ch, out_complex_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.conv_i = nn.Conv1d(in_complex_ch, out_complex_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn_r = nn.BatchNorm1d(out_complex_ch)
        self.bn_i = nn.BatchNorm1d(out_complex_ch)

    def forward(self, x_r: torch.Tensor, x_i: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y_r = self.bn_r(self.conv_r(x_r) - self.conv_i(x_i))
        y_i = self.bn_i(self.conv_r(x_i) + self.conv_i(x_r))
        return F.silu(y_r), F.silu(y_i)


class MultiScaleComplexStem(nn.Module):
    def __init__(self, out_per_scale: int = 12) -> None:
        super().__init__()
        self.short_c = ComplexConv1d(1, out_per_scale, kernel_size=5, stride=2, padding=2)
        self.long_c = ComplexConv1d(1, out_per_scale, kernel_size=13, stride=2, padding=6)

    def forward(self, x_r: torch.Tensor, x_i: torch.Tensor) -> torch.Tensor:
        r1, i1 = self.short_c(x_r, x_i)
        r2, i2 = self.long_c(x_r, x_i)
        yr = torch.cat([r1, r2], dim=1)
        yi = torch.cat([i1, i2], dim=1)
        ymod = torch.sqrt(yr * yr + yi * yi + 1e-6)
        return torch.cat([yr, yi, ymod], dim=1)


class DWConvBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size, stride=stride, padding=pad, dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        mid = max(out_ch // 4, 8)
        self.se = nn.Sequential(nn.Linear(out_ch, mid), nn.SiLU(), nn.Linear(mid, out_ch), nn.Sigmoid())
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn(self.pw(self.dw(x))))
        w = self.se(h.mean(dim=-1)).unsqueeze(-1)
        return F.silu(h * w + self.skip(x))


class SpecBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride_f: int = 2, stride_t: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=(stride_f, stride_t), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        mid = max(out_ch // 4, 8)
        self.se = nn.Sequential(nn.Linear(out_ch, mid), nn.SiLU(), nn.Linear(mid, out_ch), nn.Sigmoid())
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(stride_f, stride_t), bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride_f != 1 or stride_t != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        w = self.se(h.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return F.silu(h * w + self.skip(x))


class FixedComplexSTFT1D(nn.Module):
    def __init__(self, n_fft: int, hop_length: int = 16, out_frames: int = 64) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.out_frames = out_frames
        self.pad = n_fft // 2

        n = torch.arange(n_fft, dtype=torch.float32)
        win = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / float(n_fft))
        win_norm = win / (win.sum() + 1e-12)
        k = torch.arange(-n_fft // 2, n_fft // 2, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * n.unsqueeze(0) / float(n_fft)
        cos_k = torch.cos(angles) * win_norm.unsqueeze(0)
        sin_k = torch.sin(angles) * win_norm.unsqueeze(0)

        w_re = torch.stack([cos_k, sin_k], dim=1)
        w_im = torch.stack([-sin_k, cos_k], dim=1)
        self.register_buffer("dft_weight", torch.cat([w_re, w_im], dim=0))

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        z = F.conv1d(iq.float(), self.dft_weight.float(), bias=None, stride=self.hop_length, padding=self.pad)
        z = z[:, :, : self.out_frames]
        zr = z[:, : self.n_fft, :]
        zi = z[:, self.n_fft :, :]

        pow_stft = zr * zr + zi * zi
        mag = torch.sqrt(pow_stft + 1e-6)
        log_pow = torch.log1p(pow_stft * 25.0)
        lp_mean = log_pow.mean(dim=(1, 2), keepdim=True)
        lp_std = torch.sqrt(torch.mean((log_pow - lp_mean) ** 2, dim=(1, 2), keepdim=True) + 1e-6) + 1e-5
        log_pow = (log_pow - lp_mean) / lp_std

        cross_r = zr[:, :, 1:] * zr[:, :, :-1] + zi[:, :, 1:] * zi[:, :, :-1]
        cross_i = zi[:, :, 1:] * zr[:, :, :-1] - zr[:, :, 1:] * zi[:, :, :-1]
        cross_mag = torch.sqrt(cross_r * cross_r + cross_i * cross_i + 1e-6)
        sin_dphi = cross_i / cross_mag
        max_mag = mag.amax(dim=(1, 2), keepdim=True) + 1e-5
        w_dphi = sin_dphi * (mag[:, :, 1:] / max_mag)
        phase_diff = torch.cat([torch.zeros_like(w_dphi[:, :, :1]), w_dphi], dim=2)
        pd_mean = phase_diff.mean(dim=(1, 2), keepdim=True)
        pd_std = torch.sqrt(torch.mean((phase_diff - pd_mean) ** 2, dim=(1, 2), keepdim=True) + 1e-6) + 1e-5
        phase_diff = (phase_diff - pd_mean) / pd_std

        return torch.stack([log_pow, phase_diff], dim=1)


class PhysicsHOCAndCycloBranch(nn.Module):
    CYCLO_LAGS: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192)
    FEAT_DIM: int = 76

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(self.FEAT_DIM),
            nn.Linear(self.FEAT_DIM, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    @staticmethod
    def _cmul(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return ar * br - ai * bi, ar * bi + ai * br

    def compute_physics_features(self, iq: torch.Tensor) -> torch.Tensor:
        eps = 1e-5
        xr_raw = iq[:, 0, :].float()
        xi_raw = iq[:, 1, :].float()
        # Radial clamping preserves rotational & phase-step invariance under arbitrary CFO
        r_raw = torch.sqrt(xr_raw * xr_raw + xi_raw * xi_raw + eps)
        r_scale = torch.clamp(r_raw, max=6.0) / (r_raw + eps)
        xr = xr_raw * r_scale
        xi = xi_raw * r_scale
        p = xr * xr + xi * xi
        amp = torch.sqrt(p + eps)

        # Higher-order magnitude moments (strictly invariant to phi_0 and CFO)
        m21 = p.mean(dim=-1) + eps
        m42 = (p * p).mean(dim=-1)
        m63 = (p * p * p).mean(dim=-1)
        m84 = (p * p * p * p).mean(dim=-1)
        m21_sq = m21 * m21 + eps
        m21_cu = m21_sq * m21 + eps
        m21_q4 = m21_sq * m21_sq + eps

        c42_circ = torch.abs(m42 - 2.0 * m21_sq) / m21_sq
        c63_circ = torch.abs(m63 - 9.0 * m42 * m21 + 12.0 * m21_cu) / m21_cu

        amp_mean = amp.mean(dim=-1)
        amp_centered = amp - amp_mean.unsqueeze(-1)
        amp_var = (amp_centered * amp_centered).mean(dim=-1)
        amp_std = torch.sqrt(amp_var + eps)
        amp_z = torch.clamp(amp_centered / (amp_std.unsqueeze(-1) + 1e-3), -8.0, 8.0)
        amp_skew = torch.clamp((amp_z * amp_z * amp_z).mean(dim=-1), -15.0, 15.0)
        amp_kurt = torch.log1p(torch.clamp((amp_z * amp_z * amp_z * amp_z).mean(dim=-1), 0.0, 100.0))
        papr = torch.log1p(torch.clamp(p.amax(dim=-1) / m21, 0.0, 100.0))
        p_norm = p / m21.unsqueeze(-1)
        duty_05 = torch.sigmoid(4.0 * (p_norm - 0.5)).mean(dim=-1)
        duty_15 = torch.sigmoid(4.0 * (p_norm - 1.5)).mean(dim=-1)
        duty_25 = torch.sigmoid(4.0 * (p_norm - 2.5)).mean(dim=-1)
        env_feats = [amp_mean, amp_std, amp_skew, amp_kurt, papr, duty_05, duty_15, duty_25]

        # Lag-1 differential phase d_1[n] = x[n]x*[n-1]/|...| rotates by e^{j2pi*df} under CFO
        c1r = xr[:, 1:] * xr[:, :-1] + xi[:, 1:] * xi[:, :-1]
        c1i = xi[:, 1:] * xr[:, :-1] - xr[:, 1:] * xi[:, :-1]
        c1_mag = torch.sqrt(c1r * c1r + c1i * c1i + eps)
        cos_d1 = c1r / c1_mag
        sin_d1 = c1i / c1_mag

        w = p[:, 1:] / (p[:, 1:].sum(dim=-1, keepdim=True) + eps)
        w_cos1 = (w * cos_d1).sum(dim=-1)
        w_sin1 = (w * sin_d1).sum(dim=-1)
        coh_d1 = torch.sqrt(w_cos1 * w_cos1 + w_sin1 * w_sin1 + eps)

        # De-rotate d_1 by its estimated mean frequency phasor u_bar => strictly CFO-invariant residual phase
        u_bar_r = w_cos1 / (coh_d1 + eps)
        u_bar_i = w_sin1 / (coh_d1 + eps)
        res_cos = cos_d1 * u_bar_r.unsqueeze(-1) + sin_d1 * u_bar_i.unsqueeze(-1)
        res_sin = sin_d1 * u_bar_r.unsqueeze(-1) - cos_d1 * u_bar_i.unsqueeze(-1)
        res_sin_std = torch.sqrt(((res_sin - res_sin.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1) + eps)
        res_cos_std = torch.sqrt(((res_cos - res_cos.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1) + eps)
        res_cos_neg_frac = torch.sigmoid(-6.0 * res_cos).mean(dim=-1)
        res_sin_abs = torch.abs(res_sin).mean(dim=-1)

        # Second-difference phasor d_2[n] = d_1[n]d_1*[n-1] cancels constant CFO algebraically
        c2r = cos_d1[:, 1:] * cos_d1[:, :-1] + sin_d1[:, 1:] * sin_d1[:, :-1]
        c2i = sin_d1[:, 1:] * cos_d1[:, :-1] - cos_d1[:, 1:] * sin_d1[:, :-1]
        w2 = p[:, 2:] / (p[:, 2:].sum(dim=-1, keepdim=True) + eps)
        w_c2r = (w2 * c2r).sum(dim=-1)
        w_c2i = (w2 * c2i).sum(dim=-1)
        chirp_coh = torch.sqrt(w_c2r * w_c2r + w_c2i * w_c2i + eps)
        c2i_abs = torch.abs(c2i).mean(dim=-1)
        c2r_neg_frac = torch.sigmoid(-6.0 * c2r).mean(dim=-1)

        # Differential-domain cumulant & phase harmonics on CFO-invariant d_2
        c2_2r, c2_2i = self._cmul(c2r, c2i, c2r, c2i)
        c2_4r, c2_4i = self._cmul(c2_2r, c2_2i, c2_2r, c2_2i)
        d2_h2 = torch.sqrt(c2_2r.mean(dim=-1) ** 2 + c2_2i.mean(dim=-1) ** 2 + eps)
        d2_h4 = torch.sqrt(c2_4r.mean(dim=-1) ** 2 + c2_4i.mean(dim=-1) ** 2 + eps)

        amp_d2 = amp[:, 2:]
        zd_r, zd_i = amp_d2 * c2r, amp_d2 * c2i
        pz = zd_r * zd_r + zd_i * zd_i
        m21_z = pz.mean(dim=-1) + eps
        m20_zr = (zd_r * zd_r - zd_i * zd_i).mean(dim=-1)
        m20_zi = (2.0 * zd_r * zd_i).mean(dim=-1)
        m42_z = (pz * pz).mean(dim=-1)
        c42_diff = torch.abs(m42_z - (m20_zr * m20_zr + m20_zi * m20_zi) - 2.0 * m21_z * m21_z) / (m21_z * m21_z + eps)

        hoc_feats = [
            torch.log1p(torch.clamp(c42_circ, 0.0, 50.0)),
            torch.log1p(torch.clamp(c63_circ, 0.0, 100.0)),
            torch.log1p(torch.clamp(m42 / m21_sq, 0.0, 50.0)),
            torch.log1p(torch.clamp(m63 / m21_cu, 0.0, 100.0)),
            torch.log1p(torch.clamp(m84 / m21_q4, 0.0, 100.0)),
            d2_h2,
            d2_h4,
            torch.log1p(torch.clamp(c42_diff, 0.0, 50.0)),
        ]
        inst_feats = [
            coh_d1, res_sin_std, res_cos_std, res_cos_neg_frac, res_sin_abs,
            w_c2r, w_c2i, chirp_coh, c2i_abs, c2r_neg_frac,
        ]

        p_cent = p - m21.unsqueeze(-1)
        p_cent_var = (p_cent * p_cent).mean(dim=-1) + eps
        ac_c_list = []
        ac_e_list = []
        for lag in self.CYCLO_LAGS:
            rr = (xr[:, lag:] * xr[:, :-lag] + xi[:, lag:] * xi[:, :-lag]).mean(dim=-1)
            ri = (xi[:, lag:] * xr[:, :-lag] - xr[:, lag:] * xi[:, :-lag]).mean(dim=-1)
            ac_c_list.append(torch.sqrt(rr * rr + ri * ri + eps) / m21)
            ac_e = (p_cent[:, lag:] * p_cent[:, :-lag]).mean(dim=-1) / p_cent_var
            ac_e_list.append(torch.clamp(ac_e, -1.0, 1.0))

        # CFO-de-rotated differential phase harmonics |E[(d_1 * conj(u_bar))^k]| (k=1,2,4,8)
        u2r, u2i = self._cmul(res_cos, res_sin, res_cos, res_sin)
        u4r, u4i = self._cmul(u2r, u2i, u2r, u2i)
        u8r, u8i = self._cmul(u4r, u4i, u4r, u4i)
        d1_circ_1 = torch.sqrt(res_cos.mean(dim=-1) ** 2 + res_sin.mean(dim=-1) ** 2 + eps)
        d1_circ_2 = torch.sqrt(u2r.mean(dim=-1) ** 2 + u2i.mean(dim=-1) ** 2 + eps)
        d1_circ_4 = torch.sqrt(u4r.mean(dim=-1) ** 2 + u4i.mean(dim=-1) ** 2 + eps)
        d1_circ_8 = torch.sqrt(u8r.mean(dim=-1) ** 2 + u8i.mean(dim=-1) ** 2 + eps)

        amp_m3 = (amp * amp * amp).mean(dim=-1) / (torch.pow(m21, 1.5) + eps)
        amp_cv = amp_std / (amp_mean + 1e-3)
        amp_crest = torch.log1p(torch.clamp(amp.amax(dim=-1) / (amp_mean + 1e-3), 0.0, 50.0))
        env_flatness = torch.clamp(torch.log(p + 1e-3).mean(dim=-1) - torch.log(m21), -10.0, 2.0)

        b = xr.shape[0]
        p_seg = p.reshape(b, 8, -1).mean(dim=-1)
        p_seg_mean = p_seg.mean(dim=-1, keepdim=True) + eps
        p_seg_cv = torch.sqrt(((p_seg - p_seg_mean) ** 2).mean(dim=-1) + eps) / p_seg_mean.squeeze(-1)
        p_seg_ratio = torch.log1p(torch.clamp(p_seg.amax(dim=-1) / (p_seg.amin(dim=-1) + 1e-3), 0.0, 100.0))

        c1r_seg = c1r[:, :1016].reshape(b, 8, 127).mean(dim=-1)
        c1i_seg = c1i[:, :1016].reshape(b, 8, 127).mean(dim=-1)
        p_seg_norm = p[:, :1016].reshape(b, 8, 127).mean(dim=-1) + eps
        zr = c1r_seg / p_seg_norm
        zi = c1i_seg / p_seg_norm
        r_coh = torch.sqrt(zr * zr + zi * zi + eps)
        dr = zr[:, 1:] * zr[:, :-1] + zi[:, 1:] * zi[:, :-1]
        di = zi[:, 1:] * zr[:, :-1] - zr[:, 1:] * zi[:, :-1]
        d_mag = torch.sqrt(dr * dr + di * di + eps)
        step_sin = di / d_mag
        step_cos = dr / d_mag
        step_sin_rms = torch.sqrt((step_sin * step_sin).mean(dim=-1) + eps)
        step_sin_max = torch.abs(step_sin).amax(dim=-1)
        step_cos_drop = (1.0 - step_cos).mean(dim=-1)
        seg_coh_std = torch.sqrt(((r_coh - r_coh.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1) + eps)

        extra_v4 = [
            d1_circ_1, d1_circ_2, d1_circ_4, d1_circ_8,
            torch.clamp(amp_m3, 0.0, 10.0), torch.clamp(amp_cv, 0.0, 10.0), amp_crest, env_flatness,
            torch.clamp(p_seg_cv, 0.0, 10.0), p_seg_ratio,
            step_sin_rms, step_sin_max, step_cos_drop, seg_coh_std,
        ]

        return torch.stack(hoc_feats + env_feats + inst_feats + ac_c_list + ac_e_list + extra_v4, dim=-1)

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        return self.net(self.compute_physics_features(iq))


class ConformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, conv_kernel: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        self.norm_conv = nn.LayerNorm(dim)
        self.pw_in = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=dim)
        self.conv_bn = nn.BatchNorm1d(dim)
        self.pw_out = nn.Conv1d(dim, dim, kernel_size=1)

        self.norm_ffn = nn.LayerNorm(dim)
        ffn_hidden = int(dim * 2)
        self.w_gate = nn.Linear(dim, ffn_hidden)
        self.w_val = nn.Linear(dim, ffn_hidden)
        self.w_out = nn.Linear(ffn_hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(self.drop(attn), v).transpose(1, 2).reshape(b, n, c)
        x = x + self.drop(self.attn_proj(out))

        hc = self.norm_conv(x).transpose(1, 2)
        u, v_g = self.pw_in(hc).chunk(2, dim=1)
        hc = u * torch.sigmoid(v_g)
        hc = F.silu(self.conv_bn(self.dw_conv(hc)))
        hc = self.pw_out(hc).transpose(1, 2)
        x = x + self.drop(hc)

        hf = self.norm_ffn(x)
        ffn_out = self.w_out(F.silu(self.w_gate(hf)) * self.w_val(hf))
        return x + self.drop(ffn_out)


class AegisWaveFormer(nn.Module):
    name = "AegisWaveFormer"
    input_type = "dual"
    architecture_version = "q1"

    def __init__(
        self,
        num_classes: int = 6,
        dim: int = 96,
        depth: int = 3,
        num_heads: int = 4,
        spec_augment: bool = False,
        use_hoc_branch: bool = True,
        use_multires_stft: bool = True,
        use_psd_branch: bool = True,
        use_multiscale_stem: bool = True,
        use_tf_nonstat: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.spec_augment = spec_augment
        self.use_hoc_branch = bool(use_hoc_branch)
        self.use_multires_stft = bool(use_multires_stft)
        self.use_psd_branch = bool(use_psd_branch)
        self.use_multiscale_stem = bool(use_multiscale_stem)
        self.use_tf_nonstat = bool(use_tf_nonstat)

        if self.use_multiscale_stem:
            self.ms_stem = MultiScaleComplexStem(out_per_scale=10)
            stem_out = 60
        else:
            self.c_stem = ComplexConv1d(1, 20, kernel_size=9, stride=2, padding=4)
            stem_out = 60

        self.iq_b1 = DWConvBlock1D(stem_out, 64, stride=2, kernel_size=7, dilation=1)
        self.iq_b2 = DWConvBlock1D(64, 80, stride=4, kernel_size=5, dilation=2)
        self.iq_b3 = DWConvBlock1D(80, dim, stride=4, kernel_size=5, dilation=2)
        self.constell_proj = nn.Sequential(
            nn.Linear(64 * 3 + 80 * 2, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )

        self.stft_32 = FixedComplexSTFT1D(n_fft=32, hop_length=16, out_frames=64)
        self.stft_128 = FixedComplexSTFT1D(n_fft=128, hop_length=16, out_frames=64)
        self.sp_stem = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.sp_b1 = SpecBlock2D(24, 48, stride_f=2, stride_t=2)
        self.sp_b2 = SpecBlock2D(48, 72, stride_f=2, stride_t=2)
        self.sp_b3 = SpecBlock2D(72, dim, stride_f=4, stride_t=1)
        self.sp_freq_proj = nn.Linear(dim * 2, dim)

        psd_in_dim = 768 if self.use_tf_nonstat else 576
        self.psd_encoder = nn.Sequential(
            nn.Linear(psd_in_dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )

        self.physics_branch = PhysicsHOCAndCycloBranch(out_dim=dim)

        self.gate_net = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )
        self.global_film = nn.Linear(dim * 2, dim * 2)
        self.pos_embed = nn.Parameter(torch.randn(1, 16, dim) * 0.02)

        self.conformer = nn.ModuleList([ConformerBlock(dim=dim, num_heads=num_heads, dropout=0.1) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim)

        self.attn_pool = nn.Linear(dim, 1)
        self.embed_proj = nn.Sequential(
            nn.Linear(dim * 5, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )
        self.head = nn.Linear(dim, num_classes)

    def _apply_spec_augment(self, spec_mr: torch.Tensor) -> torch.Tensor:
        _, _, f_bins, t_frames = spec_mr.shape
        out = spec_mr.clone()
        for _ in range(2):
            fw = int(torch.randint(3, 9, (1,)).item())
            f0 = int(torch.randint(0, max(1, f_bins - fw), (1,)).item())
            out[:, :, f0 : f0 + fw, :] = 0.0
            tw = int(torch.randint(3, 9, (1,)).item())
            t0 = int(torch.randint(0, max(1, t_frames - tw), (1,)).item())
            out[:, :, :, t0 : t0 + tw] = 0.0
        return out

    def extract_embedding(self, iq: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
        if self.use_multiscale_stem:
            h_iq = self.ms_stem(iq[:, 0:1, :], iq[:, 1:2, :])
        else:
            yr, yi = self.c_stem(iq[:, 0:1, :], iq[:, 1:2, :])
            ymod = torch.sqrt(yr * yr + yi * yi + 1e-6)
            h_iq = torch.cat([yr, yi, ymod], dim=1)

        h_iq_hi = self.iq_b1(h_iq)
        h_iq_mid = self.iq_b2(h_iq_hi)
        hi_mean = h_iq_hi.mean(dim=-1)
        hi_std = torch.sqrt(((h_iq_hi - hi_mean.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-6)
        h_constell = self.constell_proj(
            torch.cat([hi_mean, hi_std, h_iq_hi.amax(dim=-1), h_iq_mid.mean(dim=-1), h_iq_mid.amax(dim=-1)], dim=-1)
        )
        t_iq = self.iq_b3(h_iq_mid).transpose(1, 2)

        if self.use_multires_stft:
            sp32_raw = self.stft_32(iq)
            sp32 = sp32_raw.unsqueeze(3).expand(-1, -1, -1, 2, -1).reshape(iq.shape[0], 2, 64, 64)
            sp128_raw = self.stft_128(iq)
            sp128 = F.avg_pool2d(sp128_raw, kernel_size=(2, 1), stride=(2, 1))
        else:
            sp32 = spec
            sp128 = spec

        spec_mr = torch.cat([sp32, spec, sp128], dim=1)
        if self.training and self.spec_augment:
            spec_mr = self._apply_spec_augment(spec_mr)

        h_sp = self.sp_b3(self.sp_b2(self.sp_b1(self.sp_stem(spec_mr))))
        t_sp = self.sp_freq_proj(torch.cat([h_sp.mean(dim=2), h_sp.amax(dim=2)], dim=1).transpose(1, 2))

        if self.use_psd_branch:
            lp32 = sp32[:, 0, :, :]
            lp64 = spec[:, 0, :, :]
            lp128 = sp128[:, 0, :, :]
            psd_parts = [
                lp32.mean(dim=2), lp32.amax(dim=2), lp32.mean(dim=1),
                lp64.mean(dim=2), lp64.amax(dim=2), lp64.mean(dim=1),
                lp128.mean(dim=2), lp128.amax(dim=2), lp128.mean(dim=1),
            ]
            if self.use_tf_nonstat:
                std32 = torch.sqrt(((lp32 - lp32.mean(dim=2, keepdim=True)) ** 2).mean(dim=2) + 1e-6)
                std64 = torch.sqrt(((lp64 - lp64.mean(dim=2, keepdim=True)) ** 2).mean(dim=2) + 1e-6)
                std128 = torch.sqrt(((lp128 - lp128.mean(dim=2, keepdim=True)) ** 2).mean(dim=2) + 1e-6)
                psd_parts.extend([std32, std64, std128])
            h_psd = self.psd_encoder(torch.cat(psd_parts, dim=-1))
        else:
            h_psd = torch.zeros_like(h_constell)

        h_phys = self.physics_branch(iq) if self.use_hoc_branch else torch.zeros_like(h_constell)

        gate = self.gate_net(torch.cat([t_iq, t_sp, torch.abs(t_iq - t_sp)], dim=-1))
        fused = gate * t_iq + (1.0 - gate) * t_sp + 0.35 * self.fuse_proj(torch.cat([t_iq, t_sp], dim=-1))
        film_gamma, film_beta = self.global_film(torch.cat([h_psd, h_phys], dim=-1)).chunk(2, dim=-1)
        x = fused * (1.0 + 0.25 * torch.tanh(film_gamma).unsqueeze(1)) + 0.25 * film_beta.unsqueeze(1) + self.pos_embed

        for blk in self.conformer:
            x = blk(x)
        x = self.final_norm(x)

        w = F.softmax(self.attn_pool(x), dim=1)
        att_mean = torch.sum(w * x, dim=1)
        tok_max = x.amax(dim=1)
        return self.embed_proj(torch.cat([att_mean, tok_max, h_psd, h_phys, h_constell], dim=-1))

    def forward(self, iq: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_embedding(iq, spec))
