"""Write the CLIP text encoder for YOLO-World from the YOLO-World checkpoint.

YOLO-World builds the frozen encoder of openai/clip-vit-large-patch14-336 with
from_pretrained() and then loads its own checkpoint, which contains the same weights.
Taking them from the checkpoint avoids a 1.7 GB download.

  python3 docker/prepare_clip.py <YOLO-World checkpoint> <CLIP folder>
"""
import os
import sys

import torch
from safetensors.torch import save_file

PREFIX = "backbone.text_model.model."


def main():
    checkpoint, folder = sys.argv[1:3]
    target = os.path.join(folder, "model.safetensors")
    if os.path.exists(target):
        return
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("state_dict", state)
    clip = {k[len(PREFIX):]: v.contiguous().clone() for k, v in state.items() if k.startswith(PREFIX)}
    if not clip:
        raise SystemExit("the checkpoint has no CLIP text encoder")
    save_file(clip, target, metadata={"format": "pt"})
    os.chmod(target, 0o644)
    print(f"CLIP text encoder: {len(clip)} tensors")


if __name__ == "__main__":
    main()
