# C:\Users\CifronPro\Desktop\cv\cv_article3\src\models\evidential_head.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialDirichletHead(nn.Module):
    """Голова попиксельного доказательного вывода на базе распределения Дирихле."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout2d(0.10),
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, in_channels // 2),
            nn.GELU(),
            nn.Conv2d(in_channels // 2, 2, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor, out_size: tuple[int, int] | None = None) -> dict[str, torch.Tensor]:
        raw = self.proj(feat).float()
        if out_size is not None and raw.shape[-2:] != out_size:
            raw = F.interpolate(raw, size=out_size, mode="bilinear", align_corners=False)
        # Каноническая экспоненциальная активация (Sensoy et al.): сильный градиент и u_min ~ 0.005
        raw = raw.clamp(-6.0, 6.0)
        evidence = torch.exp(raw)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=1, keepdim=True)
        probs = alpha / strength
        uncertainty = 2.0 / strength
        belief_oil = evidence[:, 1:2] / strength
        return {
            "evidence": evidence,
            "alpha": alpha,
            "strength": strength,
            "prob_oil": probs[:, 1:2],
            "uncertainty": uncertainty,
            "belief_oil": belief_oil,
        }


def dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    s_alpha = alpha.sum(dim=1, keepdim=True)
    ones = torch.ones_like(alpha)
    s_ones = ones.sum(dim=1, keepdim=True)

    ln_b_alpha = torch.lgamma(s_alpha) - torch.lgamma(alpha).sum(dim=1, keepdim=True)
    ln_b_ones = torch.lgamma(s_ones) - torch.lgamma(ones).sum(dim=1, keepdim=True)
    digamma_term = ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(s_alpha))).sum(dim=1, keepdim=True)
    return (ln_b_alpha - ln_b_ones + digamma_term).clamp(min=0.0)


def soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = probs.reshape(probs.shape[0], -1)
    t = targets.reshape(targets.shape[0], -1)
    inter = (p * t).sum()
    denom = p.sum() + t.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


class EvidentialSegmentationLoss(nn.Module):
    """
    Ожидаемая кросс-энтропия Дирихле (Digamma EDL-CE) + annealed KL + Soft-Dice
    + Top-K Hard Negative Evidence Mining строго на кадрах EMPTY.
    """

    def __init__(
        self,
        kl_weight: float = 0.04,
        dice_weight: float = 0.75,
        empty_ohem_weight: float = 0.15,
        pos_pixel_weight: float = 1.6,
        anneal_epochs: int = 5,
        ohem_topk_ratio: float = 0.03,
    ):
        super().__init__()
        self.kl_weight = kl_weight
        self.dice_weight = dice_weight
        self.empty_ohem_weight = empty_ohem_weight
        self.pos_pixel_weight = pos_pixel_weight
        self.anneal_epochs = max(1, anneal_epochs)
        self.ohem_topk_ratio = ohem_topk_ratio

    def forward(
        self,
        edl_out: dict[str, torch.Tensor],
        gt_mask: torch.Tensor,
        priors: torch.Tensor,
        epoch: int,
    ) -> dict[str, torch.Tensor]:
        alpha = edl_out["alpha"].float()
        evidence = edl_out["evidence"].float()
        strength = edl_out["strength"].float()
        prob_oil = edl_out["prob_oil"].float()

        y1 = gt_mask.float()
        y0 = 1.0 - y1
        y_oh = torch.cat([y0, y1], dim=1)

        edl_ce_map = (y_oh * (torch.digamma(strength) - torch.digamma(alpha))).sum(dim=1, keepdim=True)
        pixel_w = 1.0 + (self.pos_pixel_weight - 1.0) * y1
        ce_loss = (edl_ce_map * pixel_w).mean()

        anneal = min(1.0, float(epoch + 1) / float(self.anneal_epochs))
        alpha_tilde = y_oh + (1.0 - y_oh) * alpha
        kl_loss = dirichlet_kl_to_uniform(alpha_tilde).mean()

        d_loss = soft_dice_loss(prob_oil, y1)

        e_oil = evidence[:, 1:2]
        p_spec = F.interpolate(priors[:, 3:4], size=y1.shape[-2:], mode="bilinear", align_corners=False)
        n_pix = y1.shape[-2] * y1.shape[-1]
        k_top = max(64, int(self.ohem_topk_ratio * n_pix))

        empty_terms = []
        for b in range(y1.shape[0]):
            if y1[b].sum() < 1.0:
                e_flat = (e_oil[b] * (1.0 + p_spec[b])).reshape(-1)
                topk_vals = torch.topk(e_flat, k=k_top, largest=True).values
                empty_terms.append(torch.log1p(topk_vals).mean())

        ohem_loss = torch.stack(empty_terms).mean() if empty_terms else torch.zeros((), device=alpha.device)

        total = (
            ce_loss
            + self.kl_weight * anneal * kl_loss
            + self.dice_weight * d_loss
            + self.empty_ohem_weight * ohem_loss
        )
        return {
            "loss": total,
            "edl_ce": ce_loss.detach(),
            "edl_kl": kl_loss.detach(),
            "dice": d_loss.detach(),
            "empty_ohem": ohem_loss.detach(),
        }