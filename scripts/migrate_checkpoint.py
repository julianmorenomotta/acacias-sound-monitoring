import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "src"))

from sbcnn_sed.model.models import SBCNNSed

cktp = torch.load("models/checkpoints/best_sed_model.pth", map_location="cpu", weights_only=True)
sd = cktp["model_state_dict"]

MAPPING = [
    ("conv1.", "encoder.0."),
    ("conv2.", "encoder.1."),
    ("conv3.0.", "encoder.2.0."),
    ("conv3.2.", "encoder.2.3."),
]

new_sd = {}
for k, v in sd.items():
    for old, new in MAPPING:
        if k.startswith(old):
            k = new + k[len(old):]
            break
    new_sd[k] = v

# verification
model = SBCNNSed()
model.load_state_dict(new_sd)

torch.save({**cktp, "model_state_dict": new_sd}, "models/checkpoints/best_sed_model_v2.pth")
print("Checkpoint migrated:", len(new_sd), "tensors")