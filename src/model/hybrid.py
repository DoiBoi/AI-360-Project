import torch
from torch import nn

from configs import config as cfg

from .decoder import TransformerTokenDecoder
from .encoder import CNNTransformerEncoder


class HybridCNNTransformer(nn.Module):
    def __init__(self, vocab_size, pad_idx):
        super().__init__()
        self.encoder = CNNTransformerEncoder(
            d_model=cfg.D_MODEL,
            growth_rate=cfg.GROWTH_RATE,
            num_layers=cfg.DENSE_LAYERS,
            reduction=cfg.REDUCTION,
            dropout=cfg.ENC_DROPOUT,
            nhead=cfg.ENC_HEADS,
            num_transformer_layers=cfg.ENC_LAYERS,
        )
        self.decoder = TransformerTokenDecoder(
            vocab_size,
            pad_idx=pad_idx,
            d_model=cfg.D_MODEL,
            nhead=cfg.DEC_HEADS,
            num_layers=cfg.DEC_LAYERS,
            dropout=cfg.DEC_DROPOUT,
            max_len=cfg.MAX_LEN,
        )

    def forward(self, images, image_mask, tgt_in):
        feat, mask = self.encoder(images, image_mask)
        return self.decoder(feat, mask, tgt_in)

    @torch.no_grad()
    def greedy_decode(self, images, image_mask, max_len=200):
        feat, mask = self.encoder(images, image_mask)
        return self.decoder.greedy_decode(feat, mask, max_len)
