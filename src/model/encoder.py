import math

import torch
from torch import Tensor, nn

""" 
------------------------------------------------------------------------
CoMER STYLE ENCODER 
------------------------------------------------------------------------
"""

class Bottleneck(nn.Module):
    """DenseNet-B layer: BN-ReLU-1x1 conv (4*growth) -> BN-ReLU-3x3 conv (growth), concat onto input."""

    def __init__(self, in_ch: int, growth_rate: int, dropout: float = 0.0):
        super().__init__()
        inter = 4 * growth_rate
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, inter, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(inter)
        self.conv2 = nn.Conv2d(inter, growth_rate, 3, padding=1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.dropout(self.conv2(self.relu(self.bn2(out))))
        return torch.cat([x, out], dim=1)  # channels grow by growth_rate


class DenseBlock(nn.Sequential):
    def __init__(self, in_ch: int, num_layers: int, growth_rate: int, dropout: float = 0.0):
        super().__init__(*[Bottleneck(in_ch + i * growth_rate, growth_rate, dropout) for i in range(num_layers)])
        self.out_ch = in_ch + num_layers * growth_rate


class Transition(nn.Module):
    """BN-ReLU-1x1 conv (compress channels) -> 2x2 avg pool (halve H, W)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.Dropout(dropout),
            nn.AvgPool2d(2, ceil_mode=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DenseNet(nn.Module):
    """Stem (/4) -> block -> trans (/8) -> block -> trans (/16) -> block. 684 channels at default settings."""

    def __init__(self, growth_rate=24, num_layers=16, reduction=0.5, dropout=0.2):
        super().__init__()
        ch = 2 * growth_rate
        self.stem = nn.Sequential(
            nn.Conv2d(1, ch, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, ceil_mode=True),
        )
        self.block1 = DenseBlock(ch, num_layers, growth_rate, dropout)
        ch_out = int(self.block1.out_ch * reduction)
        self.trans1 = Transition(self.block1.out_ch, ch_out, dropout)
        self.block2 = DenseBlock(ch_out, num_layers, growth_rate, dropout)
        ch_out = int(self.block2.out_ch * reduction)
        self.trans2 = Transition(self.block2.out_ch, ch_out, dropout)
        self.block3 = DenseBlock(ch_out, num_layers, growth_rate, dropout)
        self.out_channels = self.block3.out_ch
        self.post = nn.Sequential(nn.BatchNorm2d(self.out_channels), nn.ReLU(inplace=True))

    def forward(self, x: Tensor, mask: Tensor):
        # ceil_mode everywhere => each stage maps n -> ceil(n/2), so mask[:, ::2, ::2] stays aligned
        out = self.stem(x)
        mask = mask[:, ::2, ::2][:, ::2, ::2]
        out = self.trans1(self.block1(out)); mask = mask[:, ::2, ::2]
        out = self.trans2(self.block2(out)); mask = mask[:, ::2, ::2]
        out = self.post(self.block3(out))
        return out, mask  # (B, C, H/16, W/16), (B, H/16, W/16)


class ImgPosEnc(nn.Module):
    """2D sinusoidal pos enc: half of d_model for y, half for x. Positions skip padding (cumsum over ~mask)."""

    def __init__(self, d_model=256, temperature=10000.0, normalize=True, scale=2 * math.pi):
        super().__init__()
        assert d_model % 4 == 0
        self.half = d_model // 2
        self.temperature, self.normalize, self.scale = temperature, normalize, scale

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:  # x: (B, h, w, d)
        not_mask = ~mask
        y = not_mask.cumsum(1, dtype=torch.float32)
        xx = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            y = y / (y[:, -1:, :] + 1e-6) * self.scale
            xx = xx / (xx[:, :, -1:] + 1e-6) * self.scale
        dim_t = torch.arange(0, self.half, 2, dtype=torch.float32, device=x.device)
        inv_freq = 1.0 / (self.temperature ** (dim_t / self.half))
        px, py = xx[..., None] * inv_freq, y[..., None] * inv_freq
        pos = torch.cat([px.sin(), px.cos(), py.sin(), py.cos()], dim=-1)  # (B, h, w, d)
        return x + pos


""" 
------------------------------------------------------------------------
CUSTOM ENCODER BLOCKS
------------------------------------------------------------------------
"""
class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=3, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(d_model))

    def forward(self, x, mask):  # x: (B, C, H, W), mask: (B, H, W), True = padding
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x = self.encoder(x, src_key_padding_mask=mask.flatten(1))
        return x.transpose(1, 2).reshape(B, C, H, W)


""" 
------------------------------------------------------------------------
ENCODER CLASSES
------------------------------------------------------------------------
"""

class CoMEREncoder(nn.Module):
    """DenseNet -> 1x1 proj to d_model -> 2D pos enc -> LayerNorm."""
    def __init__(self, d_model=256, growth_rate=24, num_layers=16, reduction=0.5, dropout=0.2):
        super().__init__()
        self.backbone = DenseNet(growth_rate, num_layers, reduction, dropout)
        self.proj = nn.Conv2d(self.backbone.out_channels, d_model, 1)
        self.pos_enc = ImgPosEnc(d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, images: Tensor, image_mask: Tensor):
        feat, mask = self.backbone(images, image_mask)
        feat = self.proj(feat).permute(0, 2, 3, 1)  # (B, h, w, d_model)
        feat = self.norm(self.pos_enc(feat, mask))
        return feat, mask



class EncoderWithTransformer(nn.Module):
    """DenseNet -> 1x1 proj to d_model -> 2D pos enc -> LayerNorm -> Transformer encoder."""
    def __init__(self, d_model=256, growth_rate=24, num_layers=16, reduction=0.5, dropout=0.2, nhead=8, num_transformer_layers=3):
        super().__init__()
        self.backbone = DenseNet(growth_rate, num_layers, reduction, dropout)
        self.proj = nn.Conv2d(self.backbone.out_channels, d_model, 1)
        self.pos_enc = ImgPosEnc(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.transformer = TransformerEncoderBlock(d_model, nhead, num_transformer_layers, dropout)

    def forward(self, images: Tensor, image_mask: Tensor):
        feat, mask = self.backbone(images, image_mask)
        feat = self.proj(feat).permute(0, 2, 3, 1)  # (B, h, w, d_model)
        feat = self.norm(self.pos_enc(feat, mask))
        feat = self.transformer(feat.permute(0, 3, 1, 2), mask)  # (B, d_model, h, w)
        return feat.permute(0, 2, 3, 1), mask
