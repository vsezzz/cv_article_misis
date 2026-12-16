# C:\Users\CifronPro\Desktop\cv\cv_article3\src\models\op_moe.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, groups=channels, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OpticalPriorMoE(nn.Module):
    """Остаточный двухэкспертный блок с сохранением резких границ."""

    def __init__(self, feat_channels: int, prior_channels: int = 4, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

        self.prior_proj = nn.Sequential(
            nn.Conv2d(prior_channels, feat_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, feat_channels // 4),
            nn.GELU(),
            nn.Conv2d(feat_channels // 4, feat_channels, kernel_size=1, bias=False),
        )

        # Эксперт 0: поглощение (тёмная нефть), Эксперт 1: интерференция (радужная плёнка)
        self.expert_abs = ExpertBlock(feat_channels, dilation=2)
        self.expert_int = ExpertBlock(feat_channels, dilation=1)

        self.feat_squeeze = nn.Conv2d(feat_channels, 16, kernel_size=1, bias=False)
        self.gate_net = nn.Sequential(
            nn.Conv2d(prior_channels + 16, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 2, kernel_size=1),
        )
        # Масштабируемая остаточная поправка: сохраняет резкие границы базовых признаков
        self.res_scale = nn.Parameter(torch.tensor(0.30))

    def forward(self, feat: torch.Tensor, priors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        priors_ds = F.interpolate(priors, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        feat_cond = feat + 0.15 * self.prior_proj(priors_ds)

        delta_abs = self.expert_abs(feat_cond)
        delta_int = self.expert_int(feat_cond)

        gate_in = torch.cat([priors_ds, self.feat_squeeze(feat)], dim=1)
        gates = F.softmax(self.gate_net(gate_in) / self.temperature, dim=1)

        moe_delta = gates[:, 0:1] * delta_abs + gates[:, 1:2] * delta_int
        out = F.gelu(feat + self.res_scale * moe_delta)
        return out, gates


def routing_alignment_loss(
    gates: torch.Tensor,
    priors: torch.Tensor,
    gt_mask: torch.Tensor,
) -> torch.Tensor:
    h, w = gates.shape[-2:]
    priors_ds = F.interpolate(priors, size=(h, w), mode="bilinear", align_corners=False)
    mask_ds = F.interpolate(gt_mask.float(), size=(h, w), mode="nearest")

    fg = (mask_ds > 0.5).float()
    fg_sum = fg.sum()
    if fg_sum < 1.0:
        mean_g = gates.mean(dim=(0, 2, 3))
        return ((mean_g - 0.5) ** 2).sum()

    p_int = priors_ds[:, 0:1]
    sat = priors_ds[:, 1:2]
    p_abs = priors_ds[:, 2:3]

    int_score = (0.65 * p_int + 0.35 * sat).clamp(0.0, 1.0)
    abs_score = p_abs.clamp(0.0, 1.0)
    target_g_int = (int_score / (int_score + abs_score + 1e-4)).detach()

    g_int = gates[:, 1:2]
    return (((g_int - target_g_int) ** 2) * fg).sum() / (fg_sum + 1e-6)