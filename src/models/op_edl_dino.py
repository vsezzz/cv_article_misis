# C:\Users\CifronPro\Desktop\cv\cv_article3\src\models\op_edl_dino.py
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.optical_priors import OpticalPriorsModule
from src.models.op_moe import OpticalPriorMoE
from src.models.evidential_head import EvidentialDirichletHead


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class OPEDLDinoSegmenter(nn.Module):
    """
    DINOv2-Small-Reg4 + Multi-Layer Dense Decoder
    + [optional] Optical-Prior MoE + [optional] Evidential Dirichlet Head.
    """

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        img_size: int = 504,
        decoder_dim: int = 192,
        unfreeze_last_n: int = 4,
        use_op_moe: bool = True,
        use_evidential: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.img_size = img_size
        self.use_op_moe = use_op_moe
        self.use_evidential = use_evidential
        self.feat_indices = (2, 5, 8, 11)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            dynamic_img_size=True,
        )
        embed_dim = self.backbone.embed_dim

        for p in self.backbone.parameters():
            p.requires_grad = False
        total_blocks = len(self.backbone.blocks)
        for idx in range(max(0, total_blocks - unfreeze_last_n), total_blocks):
            for p in self.backbone.blocks[idx].parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm") and self.backbone.norm is not None:
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

        self.optical_priors = OpticalPriorsModule()

        self.lat_projs = nn.ModuleList(
            [nn.Conv2d(embed_dim, decoder_dim // 2, kernel_size=1, bias=False) for _ in self.feat_indices]
        )
        self.fuse_conv = nn.Sequential(
            ConvGNAct(decoder_dim * 2, decoder_dim, k=3),
            ConvGNAct(decoder_dim, decoder_dim, k=3),
        )

        self.stem_hr = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.hr_fuse = ConvGNAct(decoder_dim + 64, decoder_dim, k=3)

        self.op_moe = OpticalPriorMoE(feat_channels=decoder_dim, prior_channels=4) if use_op_moe else None

        if use_evidential:
            self.edl_head = EvidentialDirichletHead(decoder_dim)
            self.std_head = None
        else:
            self.edl_head = None
            self.std_head = nn.Sequential(
                nn.Dropout2d(0.10),
                ConvGNAct(decoder_dim, decoder_dim // 2, k=3),
                nn.Conv2d(decoder_dim // 2, 1, kernel_size=1),
            )

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def get_param_groups(self, lr_backbone: float = 2e-5, lr_head: float = 1.5e-4, weight_decay: float = 3e-2):
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for n, p in self.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        return [
            {"params": bb_params, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]

    def forward(self, img_rgb_01: torch.Tensor) -> dict[str, torch.Tensor]:
        h_in, w_in = img_rgb_01.shape[-2:]
        priors = self.optical_priors(img_rgb_01)
        x_norm = (img_rgb_01 - self.mean) / self.std

        feats = self.backbone.forward_intermediates(
            x_norm,
            indices=list(self.feat_indices),
            intermediates_only=True,
        )
        proj_feats = [proj(f) for proj, f in zip(self.lat_projs, feats)]
        dec = self.fuse_conv(torch.cat(proj_feats, dim=1))

        hr = self.stem_hr(x_norm)
        dec_up = F.interpolate(dec, size=hr.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.hr_fuse(torch.cat([dec_up, hr], dim=1))

        gates = None
        if self.op_moe is not None:
            feat, gates = self.op_moe(feat, priors)

        out: dict[str, torch.Tensor] = {"priors": priors}
        if gates is not None:
            out["gates"] = F.interpolate(gates, size=(h_in, w_in), mode="bilinear", align_corners=False)

        if self.use_evidential:
            edl = self.edl_head(feat, out_size=(h_in, w_in))
            out.update(edl)
        else:
            logits = self.std_head(feat)
            logits_full = F.interpolate(logits, size=(h_in, w_in), mode="bilinear", align_corners=False)
            out["logits"] = logits_full
            out["prob_oil"] = torch.sigmoid(logits_full)
            out["uncertainty"] = torch.zeros_like(out["prob_oil"])

        return out