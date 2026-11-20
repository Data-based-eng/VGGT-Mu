import torch
import torch.nn as nn

from .layers import Block, RopeEmbedding


class PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch_size: int = 16) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DINOv3(nn.Module):
    """DINOv3 ViT-B/16."""

    def __init__(self, dim: int = 768, depth: int = 12, num_heads: int = 12, num_storage_tokens: int = 4) -> None:
        super().__init__()
        self.embed_dim = dim
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, num_storage_tokens, dim))
        self.rope_embed = RopeEmbedding(dim, num_heads)
        self.blocks = nn.ModuleList(Block(dim, num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.grad_checkpointing = False

    def forward(self, x: torch.Tensor, cls: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Normalized patch tokens, and with ``cls`` the normalized class token."""
        H, W = x.shape[-2] // 16, x.shape[-1] // 16
        x = self.patch_embed(x)
        prefix = torch.cat([self.cls_token, self.storage_tokens], dim=1).expand(len(x), -1, -1)
        x = torch.cat([prefix, x], dim=1)
        rope = self.rope_embed(H, W)
        for block in self.blocks:
            if self.grad_checkpointing and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, rope, use_reentrant=False)
            else:
                x = block(x, rope)
        x = self.norm(x)
        return (x[:, prefix.shape[1] :], x[:, 0]) if cls else x[:, prefix.shape[1] :]

    @classmethod
    def from_checkpoint(cls, path: str) -> "DINOv3":
        """``path``: ``dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`` from https://github.com/facebookresearch/dinov3."""
        state = torch.load(path, map_location="cpu")
        state.pop("mask_token")  # for masked image modelling only
        model = cls()
        model.load_state_dict(state)
        return model
