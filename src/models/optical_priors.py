# C:\Users\CifronPro\Desktop\cv\cv_article3\src\models\optical_priors.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class OpticalPriorsModule(nn.Module):
    """Дифференцируемый модуль физических оптических априоров для разливов нефти."""

    def __init__(self, disp_kernels: tuple[int, ...] = (9, 21), bg_kernel: int = 31):
        super().__init__()
        self.disp_kernels = disp_kernels
        self.bg_kernel = bg_kernel
        self.eps = 1e-6

    @staticmethod
    def _avg_pool_replicate(t: torch.Tensor, k: int) -> torch.Tensor:
        pad = k // 2
        return F.avg_pool2d(
            F.pad(t, (pad, pad, pad, pad), mode="replicate"),
            kernel_size=k,
            stride=1,
            padding=0,
        )

    def forward(self, img_rgb_01: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_rgb_01: тензор (B, 3, H, W) в диапазоне [0, 1].
        Returns:
            priors: тензор (B, 4, H, W) = [P_int, S, P_abs, P_spec] в [0, 1].
        """
        x = img_rgb_01.float().clamp(0.0, 1.0)
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]

        c_max = x.max(dim=1, keepdim=True).values
        c_min = x.min(dim=1, keepdim=True).values

        sat = (c_max - c_min) / (c_max + self.eps)

        u1 = r - 0.5 * g - 0.5 * b
        u2 = (math.sqrt(3.0) * 0.5) * (g - b)
        chroma = torch.sqrt(u1 * u1 + u2 * u2 + self.eps)
        cos_h = u1 / chroma
        sin_h = u2 / chroma

        disp_maps = []
        w_cos = sat * cos_h
        w_sin = sat * sin_h
        for k in self.disp_kernels:
            m_cos = self._avg_pool_replicate(w_cos, k)
            m_sin = self._avg_pool_replicate(w_sin, k)
            m_sat = self._avg_pool_replicate(sat, k) + self.eps
            r_len = torch.sqrt(m_cos * m_cos + m_sin * m_sin + self.eps) / m_sat
            circ_var = (1.0 - r_len).clamp(0.0, 1.0)
            disp_maps.append((m_sat * circ_var * 4.0).clamp(0.0, 1.0))
        p_int = torch.stack(disp_maps, dim=0).mean(dim=0)

        local_bg_dark = self._avg_pool_replicate(c_min, self.bg_kernel)
        dark_deficit = F.relu(local_bg_dark - c_min)
        p_abs = (0.55 * (1.0 - c_min) * (1.0 - 0.5 * sat) + 1.35 * dark_deficit).clamp(0.0, 1.0)

        p_spec = (F.relu(c_max - 0.65) / 0.35 * (1.0 - sat)).clamp(0.0, 1.0)

        return torch.cat([p_int, sat, p_abs, p_spec], dim=1)