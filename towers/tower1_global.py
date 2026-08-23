import torch.nn as nn
import torchvision.models as tv

class Tower1Global(nn.Module):
    """64×64 EfficientNet‑B0 → 1280‑dim feature."""
    def __init__(self):
        super().__init__()
        self.backbone = tv.efficientnet_b0(weights=None)
        # tweak first conv stride to handle 64‑px input cleanly
        self.backbone.features[0][0].stride = (1, 1)
        # drop the final classifier; we just want the penultimate feature
        self.backbone.classifier = nn.Identity()

    def forward(self, x):            # x: [B,3,64,64]
        return self.backbone(x)      # [B,1280]