"""Fetch the public pretrained weights (about 1.6 GB): python3 docker/fetch_weights.py <weights>

tap_vit_l_03f8ec.pkl, the name in openvox.py, was renamed to tap_vit_l_v1_0.pkl on Hugging
Face (same SHA-256). The CLIP text encoder needs only its configuration and tokenizer files:
its weights are part of the YOLO-World checkpoint, see docker/prepare_clip.py.
"""
import hashlib
import os
import sys
import time

import requests

HF = "https://huggingface.co"
YOLO = "yolo_world_v2_l_clip_large_o365v1_goldg_pretrain_800ft-9df82e55.pth"
SBERT = "all-MiniLM-L6-v2"
CLIP = "clip-vit-large-patch14-336"
FILES = [
    (f"wondervictor/YOLO-World/resolve/main/{YOLO}", YOLO, "9df82e55c5d9fca6c1706226b467bcc493c3330781e3828fe6ce55575d7951f6"),
    ("BAAI/tokenize-anything/resolve/main/models/tap_vit_l_v1_0.pkl", "tap_vit_l_03f8ec.pkl",
     "d63a5aba993c34bf29c0466026136e18e25d2bd4ac9e51b8fc407b76c431707d"),
    ("BAAI/tokenize-anything/resolve/main/concepts/merged_2560.pkl", "merged_2560.pkl",
     "f7a17403190a7a44669136d0ab278b1bb1e095bb68eff178c3e2617b2744bbb7"),
]
for item in ("config.json", "config_sentence_transformers.json", "modules.json", "sentence_bert_config.json",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
             "model.safetensors", "1_Pooling/config.json"):
    FILES.append((f"sentence-transformers/{SBERT}/resolve/main/{item}", f"{SBERT}/{item}", None))
for item in ("config.json", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json"):
    FILES.append((f"openai/{CLIP}/resolve/main/{item}", f"{CLIP}/{item}", None))


def fetch(url, path):
    """Download with resume."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    part = path + ".part"
    for attempt in range(20):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=60) as reply:
                if reply.status_code == 416:
                    break
                reply.raise_for_status()
                with open(part, "ab" if reply.status_code == 206 else "wb") as handle:
                    for block in reply.iter_content(1 << 20):
                        handle.write(block)
            break
        except requests.HTTPError:
            raise
        except requests.RequestException as exc:
            print(f"retry {attempt + 1}: {exc}", flush=True)
            time.sleep(5)
    else:
        raise SystemExit(f"download failed: {url}")
    os.replace(part, path)


def sha256(path):
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    out = sys.argv[1]
    for url, name, digest in FILES:
        path = os.path.join(out, name)
        if not os.path.exists(path):
            fetch(f"{HF}/{url}", path)
        if digest and sha256(path) != digest:
            raise SystemExit(f"wrong checksum: {path}")
        print("ok", name, flush=True)


if __name__ == "__main__":
    main()
