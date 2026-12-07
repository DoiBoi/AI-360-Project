import torch
from torch import Tensor, nn

""" 
------------------------------------------------------------------------
CoMER STYLE DECODER 
------------------------------------------------------------------------
"""

class WordPosEnc(nn.Module):
    """1D sinusoidal pos enc over token positions, added to (B, L, d) embeddings."""

    def __init__(self, d_model=256, max_len=512, temperature=10000.0):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        inv_freq = 1.0 / (temperature ** (torch.arange(0, d_model, 2, dtype=torch.float32) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = (pos * inv_freq).sin(), (pos * inv_freq).cos()
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: Tensor) -> Tensor:  # x: (B, L, d)
        return x + self.pe[: x.size(1)]


class WordEmbedding(nn.Module):
    """Token embedding -> LayerNorm -> 1D pos enc -> LayerNorm (same order as CoMER)."""

    def __init__(self, vocab_size: int, d_model=256, pad_idx=0, max_len=512):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.embed_norm = nn.LayerNorm(d_model)
        self.pos_enc = WordPosEnc(d_model, max_len)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: Tensor) -> Tensor:  # tokens: (B, L)
        return self.norm(self.pos_enc(self.embed_norm(self.embed(tokens))))


""" 
------------------------------------------------------------------------
CUSTOM DECODER BLOCKS
------------------------------------------------------------------------
"""
class TransformerDecoderBlock(nn.Module):
    """Stack of pre-norm decoder layers: causal self-attn -> cross-attn over image feat -> FFN."""

    def __init__(self, d_model=256, nhead=8, num_layers=3, dropout=0.1):
        super().__init__()
        layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))

    def forward(self, tgt, memory, tgt_pad_mask, memory_pad_mask):  # True = padding in both masks
        L = tgt.size(1)
        causal = torch.ones(L, L, dtype=torch.bool, device=tgt.device).triu(1)  # True = can't attend (future)
        return self.decoder(
            tgt, memory, tgt_mask=causal, tgt_is_causal=True,
            tgt_key_padding_mask=tgt_pad_mask, memory_key_padding_mask=memory_pad_mask,
        )


# CoMER: Attention Refinement Module (ARM) / coverage attention.
# CoMER replaces the plain cross-attn with one that subtracts a coverage term built from the
# cumulative sum of past attention weights (conv over the (h, w) map). nn.TransformerDecoderLayer
# doesn't expose its attention weights, so this needs a custom decoder layer with its own
# nn.MultiheadAttention for cross-attn.


""" 
------------------------------------------------------------------------
DECODERS
------------------------------------------------------------------------
"""

class CoMERDecoder(nn.Module):
    """Token embed + 1D pos enc -> Transformer decoder over flattened image feat -> vocab logits."""

    def __init__(self, vocab_size: int, pad_idx=0, bos_idx=1, eos_idx=2, d_model=256, nhead=8, num_layers=3, dropout=0.1, max_len=512):
        super().__init__()
        self.pad_idx, self.bos_idx, self.eos_idx = pad_idx, bos_idx, eos_idx
        self.word_embed = WordEmbedding(vocab_size, d_model, pad_idx, max_len)
        self.decoder = TransformerDecoderBlock(d_model, nhead, num_layers, dropout)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, feat: Tensor, mask: Tensor, tokens: Tensor) -> Tensor:
        """feat: (B, h, w, d), mask: (B, h, w) True = padding, tokens: (B, L) -> logits (B, L, vocab)."""
        memory, memory_pad_mask = feat.flatten(1, 2), mask.flatten(1)  # (B, h*w, d), (B, h*w)
        tgt = self.word_embed(tokens)
        out = self.decoder(tgt, memory, tokens == self.pad_idx, memory_pad_mask)
        return self.proj(out)

    # TO BE REPLACED WITH BEAM SEARCH DECODER, WHICH IS WHAT CoMER ACTUALLY USES. THIS IS JUST A TEMPORARY GREEDY DECODER FOR TESTING.
    @torch.no_grad()
    def greedy_decode(self, feat: Tensor, mask: Tensor, max_len=200) -> Tensor:
        """Feeds back the argmax token each step. Returns (B, <=max_len+1) ids starting with bos."""
        B = feat.size(0)
        tokens = torch.full((B, 1), self.bos_idx, dtype=torch.long, device=feat.device)
        done = torch.zeros(B, dtype=torch.bool, device=feat.device)
        for _ in range(max_len):
            next_tok = self(feat, mask, tokens)[:, -1].argmax(-1)
            next_tok = next_tok.masked_fill(done, self.pad_idx)  # finished rows just pad
            tokens = torch.cat([tokens, next_tok[:, None]], dim=1)
            done |= next_tok == self.eos_idx
            if done.all():
                break
        return tokens

