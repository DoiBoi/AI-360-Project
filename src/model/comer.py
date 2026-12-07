from torch import nn

from .decoder import CoMERDecoder
from .encoder import CoMEREncoder


class CoMER(nn.Module):
    def __init__(self, vocab_size, pad_idx):
        super().__init__()
        self.encoder = CoMEREncoder()
        self.decoder = CoMERDecoder(vocab_size, pad_idx=pad_idx)

    def forward(self, images, image_mask, tgt_in):
        feat, mask = self.encoder(images, image_mask)
        return self.decoder(feat, mask, tgt_in)