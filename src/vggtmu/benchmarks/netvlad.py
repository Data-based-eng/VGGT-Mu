"""NetVLAD (VGG16, Pitts30K) for image retrieval, adapted from hloc (Apache-2.0)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.io import loadmat

URL = "https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat"


class NetVLAD(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        path = Path(torch.hub.get_dir()) / "netvlad" / "VGG16-NetVLAD-Pitts30K.mat"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(URL, str(path))
        layers = loadmat(path, struct_as_record=False, squeeze_me=True)["net"]
        self.backbone = nn.Sequential(*list(torchvision.models.vgg16().features.children())[:-2])
        for layer, mat in zip(self.backbone, layers.layers):
            if isinstance(layer, nn.Conv2d):
                layer.weight = nn.Parameter(torch.tensor(mat.weights[0]).float().permute(3, 2, 0, 1))
                layer.bias = nn.Parameter(torch.tensor(mat.weights[1]).float())
        vlad = layers.layers[30].weights
        self.score = nn.Parameter(torch.tensor(vlad[0]).float().T[..., None])  # (K, D, 1)
        self.centers = nn.Parameter(-torch.tensor(vlad[1]).float())  # (D, K)
        white = layers.layers[33].weights
        self.whiten = nn.Linear(512 * 64, 4096)
        self.whiten.weight = nn.Parameter(torch.tensor(white[0]).float().squeeze().T)
        self.whiten.bias = nn.Parameter(torch.tensor(white[1].squeeze()).float())
        self.register_buffer("mean", torch.tensor(np.asarray(layers.meta.normalization.averageImage[0, 0])).float().view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [0, 1] -> (B, 4096) unit descriptors."""
        x = F.normalize(self.backbone(image.clamp(0, 1) * 255 - self.mean).flatten(2), dim=1)
        scores = F.softmax(F.conv1d(x, self.score), dim=1)
        desc = (scores[:, None] * (x[:, :, None] - self.centers[None, :, :, None])).sum(-1)
        desc = F.normalize(F.normalize(desc, dim=1).flatten(1), dim=1)
        return F.normalize(self.whiten(desc), dim=1)
