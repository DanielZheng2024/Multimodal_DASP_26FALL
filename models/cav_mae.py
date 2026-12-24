"""CAV-MAE fine-tuning model (Yuan Gong), adapted from he4cs/DASP."""

from dataclasses import dataclass

import torch
from timm.layers import Attention, Mlp
from torch import nn


class PatchEmbed(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels, 768, kernel_size=16, stride=16)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768)
        self.attn = Attention(768, num_heads=12, qkv_bias=True)
        self.norm2 = nn.LayerNorm(768)
        self.mlp = Mlp(768, hidden_features=3072)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


@dataclass(frozen=True)
class Encoding:
    tokens: torch.Tensor
    embedding: torch.Tensor
    prefix: torch.Tensor


class CAVMAE(nn.Module):
    """Frozen audio and video encoders followed by a shared fusion block."""

    def __init__(self, classes):
        super().__init__()
        self.patch_embed_a = PatchEmbed(1)
        self.patch_embed_v = PatchEmbed(3)
        self.modality_a = nn.Parameter(torch.empty(1, 1, 768))
        self.modality_v = nn.Parameter(torch.empty(1, 1, 768))
        self.pos_embed_a = nn.Parameter(torch.empty(1, 512, 768))
        self.pos_embed_v = nn.Parameter(torch.empty(1, 196, 768))
        self.blocks_a = nn.ModuleList(Block() for _ in range(11))
        self.blocks_v = nn.ModuleList(Block() for _ in range(11))
        self.blocks_u = nn.Sequential(Block())
        self.norm = nn.LayerNorm(768)
        self.mlp_head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, classes))

        # Preserve the upstream initialization order for seeded DASP adapters.
        for patch in (self.patch_embed_a, self.patch_embed_v):
            nn.init.xavier_uniform_(patch.proj.weight.flatten(1))
        for modality in (self.modality_a, self.modality_v):
            nn.init.normal_(modality, std=0.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)

    @classmethod
    def load(cls, path, classes):
        model = cls(classes)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        # The checkpoints also contain heads and norms for unimodal fine-tuning.
        model.load_state_dict({k: weights["module." + k] for k in model.state_dict()})
        return model.eval().requires_grad_(False).cuda()

    def embed(self, tokens):
        return self.norm(self.blocks_u(tokens)).mean(dim=1)

    def decode(self, tokens):
        return self.mlp_head(self.embed(tokens))

    def patches(self, audio, video):
        a = self.patch_embed_a(audio.unsqueeze(1).transpose(2, 3))
        v = self.patch_embed_v(video)
        return a + self.pos_embed_a + self.modality_a, v + self.pos_embed_v + self.modality_v

    @staticmethod
    def run_blocks(tokens, blocks):
        for block in blocks:
            tokens = block(tokens)
        return tokens

    def forward(self, audio, video):
        a, v = self.patches(audio, video)
        a = self.run_blocks(a, self.blocks_a)
        v = self.run_blocks(v, self.blocks_v)
        return self.decode(torch.cat((a, v), dim=1))

    @torch.no_grad()
    def encode(self, audio, video, depth=0):
        """Cache each tail's input so adaptation leaves routing features frozen."""
        a, v = self.patches(audio, video)
        features = {}
        for side, x, blocks in (("a", a, self.blocks_a), ("v", v, self.blocks_v)):
            cut = len(blocks) - depth
            prefix = self.run_blocks(x, blocks[:cut])
            tokens = self.run_blocks(prefix, blocks[cut:])
            features[side] = Encoding(tokens, self.embed(tokens), prefix)
        return features
