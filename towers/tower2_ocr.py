# tower2_ocr.py
import torch.nn as nn
import torchvision.models as tv

class Tower2OCR(nn.Module):
    """224×224 EfficientNet‑V2‑S → 1280‑dim feature."""
    def __init__(self):
        super().__init__()
        self.backbone = tv.efficientnet_v2_s(weights=None)
        self.backbone.classifier = nn.Identity()    # output 1280 vec

    def forward(self, x):            # x: [B,3,224,224]
        return self.backbone(x)      # [B,1280]
