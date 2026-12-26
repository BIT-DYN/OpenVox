# Running OpenVox in Docker

The image contains the unmodified repository, YOLO-World, TAP and the CUDA TSDF kernel built from
source. Weights and data are mounted. The absolute paths of the original scripts are symbolic links
inside the image.

```bash
docker build -t openvox:demo .
pip install requests                       # for the two download scripts
python3 docker/fetch_weights.py <weights>  # 1.6 GB, checked with SHA-256
python3 docker/fetch_replica.py <data> --scenes room_0      # 2.7 GB out of the 45 GB archive

# once: take the CLIP text encoder out of the YOLO-World checkpoint
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --user "$(id -u):$(id -g)" -v <weights>:/weights openvox:demo \
  python3 docker/prepare_clip.py /weights/yolo_world_v2_l_clip_large_o365v1_goldg_pretrain_800ft-9df82e55.pth \
  /weights/clip-vit-large-patch14-336

docker run --rm --gpus all --memory=24g --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v <weights>:/weights:ro -v <data>:/data/dyn/object/vmap:ro -v <out>:/out openvox:demo
```

| Variable | Meaning |
| --- | --- |
| `SCENES` | scenes to map and score, default `room_0`; e.g. `-e SCENES="room_0 office_1"` |
| `LENGTH` | number of frames, default all 2000 |
| `MAP_ONLY=1`, `EVAL_ONLY=1` | only one of the two steps; the evaluation needs no GPU |

`docker/evaluate.py` is **not** the evaluation of the paper, whose script is not public. It follows the
public evaluators of ConceptGraphs (semantic) and ScanNet/MaskClustering (instances). The variants "rule of
issue #2" follow the short description that the authors give in that issue; their distance threshold is not
known, so three values are printed. PASS or FAIL depends only on the first table, not on the variants.

We tested on a 24 GB GPU (RTX 3090). PyTorch keeps the memory it has used, so a run of room_0 takes up to
23.8 GB. With only about 13.5 GB available, office_2 and office_4 stopped with an out-of-memory error.

The weights and the Replica data are not part of this
repository or of the image. They keep their own licences (YOLO-World: GPL-3.0; TAP and all-MiniLM-L6-v2:
Apache-2.0; Replica: its own terms). The image contains YOLO-World code, so please build it yourself and do
not redistribute it without checking these licences.
