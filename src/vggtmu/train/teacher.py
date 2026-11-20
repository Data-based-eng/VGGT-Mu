"""Frozen VGGT-Omega (https://github.com/facebookresearch/vggt-omega) at 256 px as the distillation teacher.

In a sequence that mixes scenes, every frame attends only to the frames of its own scene and the first
frame of each scene gets the first-frame tokens, so each scene is processed as if it were alone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Teacher:
    def __init__(self, checkpoint: str, device: torch.device) -> None:
        from vggt_omega.models import VGGTOmega, aggregator

        model = VGGTOmega(patch_size=16, embed_dim=1024, enable_camera=True, enable_depth=False, enable_alignment=False)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
        self.model = model.to(device).eval().requires_grad_(False)
        self.group: torch.Tensor | None = None
        for block in [*model.aggregator.inter_frame_blocks, *model.camera_head.trunk]:
            block.attn.compute_attention = self._masked(block.attn)
        expand = aggregator.slice_expand_and_flatten
        aggregator.slice_expand_and_flatten = lambda t, b, n: expand(t, b, n) if self.group is None else self._first_frame_tokens(t)

    def _masked(self, attn: nn.Module):
        unmasked = attn.compute_attention

        def compute_attention(qkv: torch.Tensor, attn_bias=None, rope=None) -> torch.Tensor:
            if self.group is None:
                return unmasked(qkv, attn_bias=attn_bias, rope=rope)
            B, L, _ = qkv.shape
            C = attn.qkv.in_features
            q, k, v = (t.transpose(1, 2) for t in qkv.reshape(B, L, 3, attn.num_heads, C // attn.num_heads).unbind(2))
            if attn.use_qk_norm:
                q, k = attn.q_norm(q), attn.k_norm(k)
            scene = self.group.repeat_interleave(L // self.group.shape[1], dim=1)
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=(scene[:, :, None] == scene[:, None, :])[:, None])
            return x.transpose(1, 2).reshape(B, L, C)

        return compute_attention

    def _first_frame_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        B, N = self.group.shape
        same = self.group[:, :, None] == self.group[:, None, :]
        first = ~(same & torch.ones(N, N, dtype=torch.bool, device=same.device).tril(-1)).any(-1)
        return torch.where(first[:, :, None, None], tokens[:, 0:1], tokens[:, 1:2]).reshape(B * N, *tokens.shape[2:])

    @torch.no_grad()
    def features(self, images: torch.Tensor, group: torch.Tensor) -> list[torch.Tensor]:
        """The [frame, global] features of the layers the student matches, (B, N, P, 2048) each."""
        mixed = group.amax(1) != group.amin(1)
        out = [None] * len(images)
        for select, masked in ((~mixed, False), (mixed, True)):
            idx = select.nonzero().flatten()
            if len(idx) == 0:
                continue
            self.group = group[idx] if masked else None
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tokens, _ = self.model.aggregator(images[idx])
            finally:
                self.group = None
            feats = [t.float() for t in tokens if t is not None]
            for j, i in enumerate(idx.tolist()):
                out[i] = [f[j] for f in feats]
        return [torch.stack(layer) for layer in zip(*out)]
