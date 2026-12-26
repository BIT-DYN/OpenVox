---
venue: IROS
year: 2025
repo: BIT-DYN__OpenVox
url: https://github.com/BIT-DYN/OpenVox
commit: 772381c
paper: "OpenVox: Real-time Instance-level Open-vocabulary Probabilistic Voxel Representation"
languages: Python, CUDA/C++
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/README.md, docker/run_demo.sh, docker/evaluate.py, docker/fetch_replica.py, docker/fetch_weights.py, docker/prepare_clip.py
base_image: nvidia/cuda:11.8.0-devel-ubuntu22.04
gpu_required: "yes"
data: "downloaded: the 8 Replica scenes in vMAP format (7 GB taken with range requests out of the 45 GB vmap.zip), weights 1.6 GB"
demo: unmodified main.py maps a Replica scene (2000 RGB-D frames) on a virtual display, then a stand-in evaluation scores the map against the ground-truth mesh
run_command: "docker build -t osrr/bit-dyn__openvox:demo . && docker run --rm --gpus all --memory=24g --cpus=2 -v <weights>:/weights:ro -v <data>:/data/dyn/object/vmap:ro -v <out>:/out osrr/bit-dyn__openvox:demo"
result: partial
result_detail: "All 8 Replica scenes of Tables II/III mapped with the authors' code and weights; mean over 8 scenes with our stand-in evaluation (paper): AP50 38.92 (27.29), AP25 54.09 (38.46), mIoU 38.14 (27.30), mAcc 48.65 (43.42), criterion PASS; partial because the authors' evaluation is not released; ScanNet, retrieval and robot tests not run"
fixes: "authors' absolute paths satisfied with symbolic links; TAP pinned to 9d31431 (before v1.1) because openvox.py expects the older sem_tokens shape; YOLO-World pinned to b1b09f2 (master has a syntax error); flash-attn 2.5.8 wheel; mmcv 2.1.0 version limit raised in mmdet and mmyolo; packages missing in environment.yaml added; TSDF kernel built from source; Xvfb for --vis_gui; renamed TAP weight file; CLIP text encoder taken from the YOLO-World checkpoint"
image_size: 16.1 GB
build_minutes: 15
work_minutes: 325 (mostly waiting for the shared GPU)
date: "2026-12-26"
---

## Summary

OpenVox builds an instance-level voxel map from posed RGB-D images. Every 10th frame goes through YOLO-World
(boxes), TAP (masks and captions) and SBERT (caption features), and the masks are fused into voxels that hold
counts per instance. No training is needed.

The unmodified code, with the weights it names, mapped **all eight Replica scenes** of the paper's Tables II and
III. The authors' evaluation script is not public. In issue #2 they describe it in a few words (no floor, ceiling and
wall; only associated points), without the threshold and the class list. So we scored the maps with
our own evaluation, a **stand-in** that follows the public evaluators of ConceptGraphs and
ScanNet/MaskClustering. The criterion, written before the first run (each eight-scene mean at least 80 % of the
paper's), is met: **PASS**. Our judged means are 12 % (mAcc) to 43 % (AP50) higher than the paper's. Whether this comes
from the different metric or from something else is not known. For that reason the result is **partial**.

## Repository

- HEAD `772381c`. `main.py`, `openvox.py`, a CUDA TSDF kernel (`thirdparty/tsdf-cuda`), a viewer (`vis/`).
- No evaluation code, here or in the authors' OpenGraph, OpenObj and OmniMap repositories (OmniMap has only
  rendering metrics). In issue #2 the owner answered (2025-10-14) that floor, ceiling and wall were removed, and that the
  metrics use only points of the predicted and the ground-truth map that are closer than a threshold. The threshold is not
  given. Issue #3 (dataset) has no answer. *(Corrected on 2026-12-26: the first version of this log said that issue #2 had no
  answer. The criterion and the judged metric were fixed without knowing this rule and stay unchanged.)*
- All paths are absolute paths of the authors (`main.py:116`, `openvox.py:91-116`, `vis/vis_interaction.py:57`).
- Compiled `.so` files are committed for Python 3.8 and 3.9. We did not use them.

## Steps

1. **Criterion** (before the first run; unchanged since). Means over the eight Replica scenes, stand-in evaluation:
   mIoU >= 21.84, mAcc >= 34.74, AP50 >= 21.83, AP25 >= 30.77 (80 % of the paper); all scenes run to the end; the
   ground truth given as prediction scores >= 99. It also said that a PASS gives at most `partial`, since the metric is ours.
2. **Data.** The demo archive holds only room_0 (6.5 GB). The server of the complete archive (45 GB) accepts range
   requests, so `docker/fetch_replica.py` takes single files out of it and checks their CRC. We took 7 GB: all depth
   images and poses of `imap/00` of the eight scenes, the ground-truth meshes, all colour images of room_0, and for the
   other seven scenes every 10th colour image. The missing ones are links to the preceding keyframe.
   *Check:* on room_0 the map with all colour images and the map with keyframes only have identical voxels, ids and
   features (difference 0.0); only the voxel colours differ. The room_0 files of the two archives have equal CRCs.
   Replica sequences already on the machine were in another format and were not used.
3. **Weights** (public, not gated): YOLO-World v2-L (GPL-3.0), TAP ViT-L (Apache-2.0), all-MiniLM-L6-v2 (Apache-2.0).
   `tap_vit_l_03f8ec.pkl` no longer exists under that name; `tap_vit_l_v1_0.pkl` has the same SHA-256 as the old file.
   The CLIP text encoder (1.7 GB at OpenAI's page) is contained in the YOLO-World checkpoint; `docker/prepare_clip.py`
   takes it from there (197 tensors, no missing key).
4. **Image.** Python 3.10, torch 2.1.2 + CUDA 11.8. `environment.yaml` lacks several imported packages (spacy, natsort,
   distinctipy, supervision, scikit-image and the YOLO-World and TAP stacks). mmdet 3.0.0 and mmyolo 0.6.0 refuse mmcv 2.1.0;
   we raised the limit, as the authors' OmniMap README advises. The TSDF kernel is built from source.
5. **YOLO-World version.** Current master has `self.text_feats, None = ...` (`yolo_world.py:61`), a syntax error.
   We use `b1b09f2`, the last commit before that change.
6. **TAP version.** The first run stopped in the captioning:
   `RuntimeError: Tensors must have same number of dimensions: got 4 and 3`. TAP v1.1 (April 2024) changed the shape of
   `sem_tokens`; `openvox.py:596` expects the older one. TAP `9d31431`, the last commit before v1.1, fits the code and
   the v1.0 weights. The caption decoder also needs flash-attn (2.5.8, release wheel).
7. **Runs.** Eight scenes with `main.py --dataset replica --scene <s> --vis_gui` on Xvfb. The first run of office_4 stopped
   with a CUDA out-of-memory error because other jobs had joined on the shared GPU (about 10 GiB used by them, 12.4 GiB by our run); it was repeated
   unchanged.

## Result

Judged evaluation (`logs/eval_all.log`), ours / paper (Table II and III, "Ours"):

| Scene | AP | AP50 | AP25 | mIoU | mAcc |
| --- | --- | --- | --- | --- | --- |
| room_0 | 27.79 / 17.55 | 44.27 / 35.82 | 56.98 / 52.53 | 48.22 / 48.15 | 57.13 / 62.16 |
| room_1 | 22.52 / 11.94 | 49.25 / 36.01 | 57.64 / 54.11 | 46.65 / 35.86 | 58.78 / 57.66 |
| room_2 | 20.76 / 16.37 | 36.94 / 37.56 | 50.65 / 52.36 | 33.69 / 26.94 | 44.17 / 42.74 |
| office_0 | 18.45 / 6.36 | 34.87 / 12.40 | 57.35 / 20.01 | 30.30 / 19.27 | 46.87 / 36.32 |
| office_1 | 20.37 / 9.47 | 41.67 / 22.38 | 53.57 / 32.33 | 19.82 / 15.66 | 33.29 / 26.76 |
| office_2 | 13.98 / 10.43 | 28.57 / 25.94 | 47.70 / 32.44 | 43.12 / 26.07 | 53.21 / 43.19 |
| office_3 | 16.56 / 9.53 | 34.20 / 22.72 | 50.43 / 32.75 | 34.79 / 22.14 | 42.48 / 38.39 |
| office_4 | 24.18 / 12.21 | 41.56 / 25.46 | 58.38 / 31.13 | 48.55 / 24.31 | 53.27 / 40.16 |
| **mean** | 20.58 / 11.73 | **38.92 / 27.29** | **54.09 / 38.46** | **38.14 / 27.30** | **48.65 / 43.42** |

```
ground truth as prediction: AP 100.00, AP50 100.00, AP25 100.00, mIoU 100.00, mAcc 100.00
shuffled labels: AP 20.58, AP50 38.92, AP25 54.09, mIoU 1.70, mAcc 2.79
variant, no wall/floor/ceiling: AP 23.39, AP50 45.30, AP25 63.33, mIoU 42.22, mAcc 50.56
variant, all seen vertices, nearest voxel: mIoU 23.83, mAcc 45.08
variant, class-aware AP: AP 21.51, AP50 34.33, AP25 43.83
[demo] 8 scene(s), stand-in evaluation: AP50 38.92 (paper 27.29, needs 21.83), AP25 54.09 (paper 38.46, needs 30.77), mIoU 38.14 (paper 27.30, needs 21.84), mAcc 48.65 (paper 43.42, needs 34.74); evaluator check ok
[demo] RESULT: PASS
```

- **How the stand-in works.** Semantic: every saved voxel takes the label of the nearest ground-truth vertex; an instance gets
  the class whose SBERT name embedding is closest; classes are those of the scene, without "other". Instances:
  class-agnostic AP, confidence 1, on the mesh vertices seen by the camera.
- **The metric matters.** Unmapped surfaces do not count in the main semantic variant. If every seen vertex takes the label
  of its nearest voxel, the means are mIoU 23.83 and mAcc 45.08, with the paper's 27.30 between the two variants. Per scene
  neither variant follows the paper closely, so we could not find the authors' protocol from the numbers (see also "Test of this branch").
- **Resolution limit.** The ground truth itself at 0.04 m voxels scores AP50 79.3 and mIoU 87.3 on room_0 (`logs/oracle.log`).
- **Repeatability.** A second room_0 run with the default `docker run` command gave the same voxels, ids, colours and
  features bit for bit, and the same scores (`logs/final_room_0.log`, `logs/cmp_final.log`).
- **Speed, as information only.** 5.2 to 26.4 frames/s over a whole scene, with the display on, 2 CPUs and an RTX 3090
  shared with other jobs (paper: RTX 4090). This does not test the real-time claim.

### Observations in the code

- **Old voxels can shift when the volume grows.** `incremental_tsdfs` (`openvox.py:197-199`) computes the offset of the old
  volume as `(old - new) / voxel_size` in float32 and cuts it with `.long()`, so 25.999994 becomes 25 and all earlier
  content moves by one voxel (0.04 m). We put a marked voxel in the volume and ran the original methods on the CPU with the
  real depth and poses (`logs/marker.log`): its position moved by 0.08 m in office_0 (frames 125, 151), by 0.04 m and
  0.12 m along x and y in office_2 (frames 652 to 676), and not at all in room_0. A NumPy copy of the arithmetic
  (`logs/shift.log`) finds wrong offsets in six of the eight scenes. With `.round().long()` instead, office_0 scores
  AP 23.66 (from 18.45), AP50 42.10 (34.87), AP25 59.07 (57.35), mIoU 32.92 (30.30), mAcc 47.59 (46.87). This is one run
  of one scene, information only; the results above use the original code. A run of office_2 stopped for lack of memory on
  the shared GPU and was not repeated.
- Without `--vis_gui` the program stops at the very end: `AttributeError: 'OpenVox' object has no attribute 'images_vis'`
  (`openvox.py:455`, called from `save_eval`; the attribute is created only in `set_gui`). The map files are already
  written by then, `offline_vis/` is empty.
- `integrate_kernel.cu` tests `voxel_idx > N` where `N` is the number of voxels; `>=` seems meant. The effect is at most one
  element past the end of the volume. In none of the 16,000 frames is this element in view (`marker_released.log`), so nothing was written there.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BIT-DYN__OpenVox.git
cd BIT-DYN__OpenVox
docker build -t osrr/bit-dyn__openvox:demo .
pip install requests
python3 docker/fetch_weights.py <weights>
python3 docker/fetch_replica.py <data> --scenes room_0
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --user "$(id -u):$(id -g)" -v <weights>:/weights \
  osrr/bit-dyn__openvox:demo python3 docker/prepare_clip.py \
  /weights/yolo_world_v2_l_clip_large_o365v1_goldg_pretrain_800ft-9df82e55.pth /weights/clip-vit-large-patch14-336
docker run --rm --gpus all --cpus=2 --memory=24g --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v <weights>:/weights:ro -v <data>:/data/dyn/object/vmap:ro -v <out>:/out osrr/bit-dyn__openvox:demo
```

All eight scenes: fetch the others with `--keyframe-rgb` and add `-e SCENES="room_0 room_1 room_2 office_0 office_1
office_2 office_3 office_4"`. The GPU needs about 14 GB free (24 GB for the larger scenes, see the last section); there is no CPU path (`.cuda()` throughout).

## Limitations / notes

- The evaluation is ours. The paper's numbers cannot be checked exactly until the authors publish theirs.
- **ScanNet** (six scenes) needs a signed agreement: not run. **Retrieval** (Table IV): the 63 queries are not published.
  **Robot experiment** and the baselines (ConceptFusion, ConceptGraphs, Open-Fusion): not run.
- Colour images between keyframes were replaced in seven scenes (step 2); the voxel colours there are not original.
- Containers ran with 2 CPUs and 24 GB, builds with at most 2 jobs. Highest GPU temperature 68 C. No network was trained.

## Reviewer note (2026-12-26)

The scores were computed again from the saved maps with a separate script that keeps all vertices of the ground-truth mesh, not only those seen by the
camera: mIoU 37.29, mAcc 47.48, AP50 32.46 (here 38.14, 48.65, 38.92). So the exact numbers depend on the choices of the evaluation, but both versions are above
the 80 % limits. The shift of old voxels (`.long()` at `openvox.py:197-199`) was read in the source and agrees with `logs/marker.log`; the end of the run without
`--vis_gui` agrees with `logs/nogui.log`. `partial` stays: the metric is ours, so higher numbers than the paper's do not mean a better result.

## Test of this branch

Done on 2026-12-26 on the same computer as the replication (RTX 3090, 2 CPUs, 24 GB of memory), with an image built from a
fresh clone of this branch.

- **Difference from the tested replication files:** `docker/evaluate.py` prints three more variants (rule of issue #2) and reads
  the features with `weights_only=True`; `docker/README.md` and one comment of the `Dockerfile` were corrected (GPU memory).
  The judged metric, the limits and the mapping are the same.
  The memory statements and this log were written after the test; they change no code.
- **Mapping, room_0 on the GPU** (all 2000 frames, 364 s with other jobs on the GPU): voxels, ids, colours and features are
  identical bit for bit to those of the replication. The highest GPU temperature was 67 C.
- **Evaluation of the eight saved maps on the CPU:** all numbers of the table above again, `RESULT: PASS`.
- **Rule of issue #2** (no floor, ceiling and wall; only points closer than a threshold; the threshold is our choice), as
  information, means over the eight scenes:

  | Threshold | AP | AP50 | AP25 | mIoU | mAcc |
  | --- | --- | --- | --- | --- | --- |
  | 0.04 m | 40.65 | 62.15 | 75.79 | 43.31 | 50.84 |
  | 0.08 m | 34.83 | 56.90 | 73.17 | 42.96 | 50.77 |
  | 0.16 m | 28.05 | 51.57 | 72.54 | 42.23 | 50.54 |
  | paper | 11.73 | 27.29 | 38.46 | 27.30 | 43.42 |

  This is further from the paper than our judged metric. So at least one more part of our metric or of our setup differs from
  the authors', and we do not know which.
- **Shift of old voxels.** The marker test was repeated on the CPU with the released methods and all eight scenes. The marked
  voxel moves in the same six scenes as before: room_1, office_0, office_1, office_2, office_3 (0.04 to 0.12 m along one axis)
  and office_4 (0.08 m). With `.round().long()` it does not move in the three scenes tested (office_0, office_2, office_4).
  Nothing else in `openvox.py` corrects the shift: `vol_origin` is set from the new bounds, and all later look-ups use it. The
  margin of 1 m is 25 voxels of 0.04 m, so the exact offset is always a whole number and rounding gives the right one.
  Full runs with rounding, one per scene, our metric (information only):

  | Scene | Code | AP | AP50 | AP25 | mIoU | mAcc |
  | --- | --- | --- | --- | --- | --- | --- |
  | office_0 | released | 18.45 | 34.87 | 57.35 | 30.30 | 46.87 |
  | office_0 | rounding | 23.66 | 42.10 | 59.07 | 32.92 | 47.59 |
  | office_4 | released | 24.18 | 41.56 | 58.38 | 48.55 | 53.27 |
  | office_4 | rounding | 25.67 | 41.15 | 60.79 | 50.30 | 54.45 |

  So nine of ten values are higher and one (AP50 of office_4) is slightly lower. The office_0 run is the one described above;
  office_4 is new. Two runs of office_2 with rounding ended out of memory, because other jobs used the GPU at the same time.
  The effect on the mean of all scenes is not known.
- **Run without `--vis_gui`** (room_0, 60 frames, GPU): the released file stops with the `AttributeError` above. With
  `self.images_vis = [None] * 5` after `self.vis_h = None` in `__init__`, tested in a copy, the run ends normally, writes the
  six images of `offline_vis/`, and the map is identical.
- **`voxel_idx > N` in `integrate_kernel.cu`:** we calculated for all 16,000 frames whether the element after the last voxel is
  in view and near the measured depth. This never happens, so nothing was written past the end in these scenes.
- **GPU memory.** With a free GPU our process took up to 23.8 GB (room_0), because PyTorch keeps what it has used. The two runs
  that ended out of memory during the replication had about 13.5 GB for themselves and other jobs about 10 GB. So the
  "about 14 GB" above are not enough for the larger scenes; we recommend 24 GB.
