"""Run the COCO pet detector on photos and print detection features as JSON.

The dashboard calls this in a separate process: torch and scikit-learn's
gradient boosting each ship their own OpenMP runtime, and loading both in one
process crashes or hangs on macOS.

    python dashboard/detect_pet.py photo1.jpg [photo2.jpg ...]
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.models import detection as td
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(paths: list[str]) -> None:
    from utils import detection_features  # after torch, per the repo's import-order rule
    det = td.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=td.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT).eval()
    out = []
    with torch.inference_mode():
        for p in paths:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            d = det([to_tensor(img)])[0]
            out.append(detection_features(d["boxes"].numpy(), d["labels"].numpy(),
                                          d["scores"].numpy(), *img.size))
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
