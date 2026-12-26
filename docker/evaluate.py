"""Score the OpenVox maps of Replica scenes against the ground-truth mesh.

The authors' evaluation script is not public. This is a STAND-IN that follows public code:
  semantic  ConceptGraphs, eval_replica_semseg.py: every map voxel takes the label of the
            nearest ground-truth vertex; mIoU and mAcc over the classes of the scene;
  instance  ScanNet benchmark / MaskClustering, class-agnostic AP with confidence 1 on the
            mesh vertices seen by the camera.
The variants are information only. "rule of issue #2" follows the answer of the authors there:
no floor, ceiling and wall, and only points of the two maps that are closer than a threshold.
They do not give the threshold; 0.04, 0.08 and 0.16 m are our choice.

  python3 docker/evaluate.py <data> <out> --scenes room_0 room_1 --json scores.json
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree

THRESHOLDS = np.append(np.arange(0.5, 0.95, 0.05), 0.25)
MIN_REGION = 100     # vertices, as in the ScanNet evaluator
SEEN = 0.04          # m, vertex counts as seen by the camera
REACH = 0.08         # m, two voxels: vertex takes the instance of the nearest map voxel
ASSOCIATED = (0.04, 0.08, 0.16)  # m, thresholds for the rule of issue #2
STRUCTURE = ("wall", "floor", "ceiling")
PAPER = {  # Tables II and III, row "Ours": AP, AP50, AP25, mIoU, mAcc
    "room_0": (17.55, 35.82, 52.53, 48.15, 62.16),
    "room_1": (11.94, 36.01, 54.11, 35.86, 57.66),
    "room_2": (16.37, 37.56, 52.36, 26.94, 42.74),
    "office_0": (6.36, 12.40, 20.01, 19.27, 36.32),
    "office_1": (9.47, 22.38, 32.33, 15.66, 26.76),
    "office_2": (10.43, 25.94, 32.44, 26.07, 43.19),
    "office_3": (9.53, 22.72, 32.75, 22.14, 38.39),
    "office_4": (12.21, 25.46, 31.13, 24.31, 40.16),
}
NAMES = ("AP", "AP50", "AP25", "mIoU", "mAcc")


def load_ground_truth(scene_dir):
    """Return the seen vertices, their object ids, their class ids and the class names."""
    ply = PlyData.read(os.path.join(scene_dir, "habitat/mesh_semantic.ply"))
    vertex = ply["vertex"]
    points = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    faces = np.stack(ply["face"]["vertex_indices"])
    objects = np.zeros(len(points), dtype=np.int64)
    for corner in range(faces.shape[1]):
        objects[faces[:, corner]] = ply["face"]["object_id"]
    with open(os.path.join(scene_dir, "habitat/info_semantic.json"), encoding="utf-8") as handle:
        info = json.load(handle)
    classes = np.asarray(info["id_to_label"])[objects]
    classes[classes < 0] = 0
    names = {c["id"]: c["name"] for c in info["classes"]}

    distance, _ = cKDTree(camera_points(scene_dir)).query(points, distance_upper_bound=SEEN, workers=2)
    seen = np.isfinite(distance)
    return points[seen], objects[seen], classes[seen], names, float(seen.mean())


def camera_points(scene_dir, step=10, stride=4):
    """World points of the keyframe depth images, thinned to 2 cm."""
    poses = np.loadtxt(os.path.join(scene_dir, "imap/00/traj_w_c.txt")).reshape(-1, 4, 4)
    chunks = []
    for index in range(0, len(poses), step):
        depth = cv2.imread(os.path.join(scene_dir, f"imap/00/depth/depth_{index}.png"), cv2.IMREAD_UNCHANGED)
        rows, cols = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        z = depth[rows, cols].ravel() / 1000.0
        x = (cols.ravel() - 599.5) * z / 600.0
        y = (rows.ravel() - 339.5) * z / 600.0
        cam = np.stack([x, y, z], axis=1)[(z > 0) & (z <= 8.0)]
        world = cam @ poses[index, :3, :3].T + poses[index, :3, 3]
        chunks.append(thin(world))
    return thin(np.concatenate(chunks))


def thin(points, size=0.02):
    """Keep one point per cell."""
    _, index = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    return points[index]


def semantic_scores(truth, guess, keep):
    """mIoU and mAcc in percent over the classes in keep."""
    mask = np.isin(truth, keep)
    truth, guess = truth[mask], guess[mask]
    iou, acc = [], []
    for label in keep:
        hit = np.sum((truth == label) & (guess == label))
        iou.append(hit / max(1, np.sum((truth == label) | (guess == label))))
        acc.append(hit / max(1, np.sum(truth == label)))
    return 100 * float(np.mean(iou)), 100 * float(np.mean(acc))


def average_precision(truth, guess, valid):
    """Class-agnostic AP, AP50 and AP25 in percent, all predictions with confidence 1.

    truth and guess are instance ids per vertex (guess < 0: none), valid marks the vertices
    with a defined class. With one confidence value the ScanNet integration of the
    precision-recall curve reduces to recall * (precision + 1) / 2.
    """
    gt_ids, gt_size = np.unique(truth[valid], return_counts=True)
    big = gt_size >= MIN_REGION
    masks = [guess == p for p in np.unique(guess[guess >= 0])]
    masks = [m for m in masks if m.sum() >= MIN_REGION]
    if not masks or not big.any():
        return 0.0, 0.0, 0.0
    sizes = np.array([m.sum() for m in masks])
    void = np.array([np.sum(m & ~valid) for m in masks])
    inter = np.array([[np.sum(m & valid & (truth == g)) for g in gt_ids] for m in masks])
    iou = inter / (sizes[:, None] + gt_size[None] - inter)
    result = []
    for threshold in THRESHOLDS:
        match = iou > threshold
        visited = np.zeros(len(masks), dtype=bool)
        hits, misses, false = 0, 0, 0
        for column in np.flatnonzero(big):
            found = False
            for row in np.flatnonzero(match[:, column]):
                if visited[row]:
                    continue
                if found:
                    false += 1
                else:
                    found = True
                    visited[row] = True
            hits += found
            misses += not found
        for row in np.flatnonzero(~match.any(axis=1)):
            ignored = void[row] + inter[row, ~big].sum()
            false += ignored / sizes[row] <= threshold
        precision = hits / max(1, hits + false)
        recall = hits / max(1, hits + misses)
        result.append(100 * recall * (precision + 1) / 2)
    return float(np.mean(result[:-1])), float(result[0]), float(result[-1])


def evaluate_scene(scene_dir, out_dir, encoder):
    """All scores of one scene."""
    points, objects, classes, names, seen = load_ground_truth(scene_dir)
    present = np.array([c for c in np.unique(classes) if c > 0])
    text = encoder.encode([names[c].replace("-", " ") for c in present], normalize_embeddings=True)
    tree = cKDTree(points)

    saved = np.load(os.path.join(out_dir, "instance_ids.npy"))
    voxels, ids = saved[:, :3], saved[:, 3].astype(np.int64)
    feature = torch.load(os.path.join(out_dir, "instance_feature.pt"), map_location="cpu", weights_only=True).float().numpy()
    feature = feature / np.maximum(np.linalg.norm(feature, axis=1, keepdims=True), 1e-9)
    label = present[np.argmax(feature @ text.T, axis=1)]

    def score(voxels, ids, label, present=present):
        gap, nearest = tree.query(voxels, workers=2)
        near, back = cKDTree(voxels).query(points, workers=2)
        guess = np.where(near <= REACH, ids[back], -1)
        out = dict(zip(NAMES[:3], average_precision(objects, guess, classes > 0)))
        out.update(zip(NAMES[3:], semantic_scores(classes[nearest], label[ids], present)))
        return out, gap, nearest, near, back, guess

    main_scores, gap, nearest, near, back, guess = score(voxels, ids, label)
    truth_label = np.zeros(objects.max() + 1, dtype=np.int64)
    truth_label[objects] = classes
    check = score(points, objects, truth_label)[0]
    shuffled = np.random.default_rng(0).permutation(label)
    random_label = score(voxels, ids, shuffled)[0]

    thing = np.array([c for c in present if names[c] not in STRUCTURE])
    valid = np.isin(classes, thing)
    extra = {
        "no wall/floor/ceiling": dict(
            zip(NAMES, (*average_precision(objects, guess, valid),
                        *semantic_scores(classes[nearest], label[ids], thing)))),
        "all seen vertices, nearest voxel": dict(
            zip(NAMES[3:], semantic_scores(classes, label[ids[back]], present))),
    }
    for reach in ASSOCIATED:
        pair, voxel = near < reach, gap < reach
        extra[f"rule of issue #2, {reach} m"] = dict(
            zip(NAMES, (*average_precision(objects, np.where(pair, ids[back], -1), valid & pair),
                        *semantic_scores(classes[nearest][voxel], label[ids][voxel], thing))))
    per_class = [average_precision(np.where(classes == c, objects, -1),
                                   np.where((guess >= 0) & (label[np.maximum(guess, 0)] == c), guess, -1),
                                   classes == c)
                 for c in present if np.sum(classes == c) >= MIN_REGION]
    extra["class-aware AP"] = dict(zip(NAMES[:3], np.mean(per_class, axis=0).tolist()))
    return {
        "scores": main_scores, "ground truth as prediction": check, "shuffled labels": random_label, "variants": extra,
        "voxels": len(voxels), "instances": len(np.unique(ids)), "gt_instances": len(np.unique(objects[classes > 0])),
        "gt_classes": len(present), "seen_fraction": seen, "voxel_to_mesh_median_m": float(np.median(gap)),
        "vertices_covered": float(np.mean(near <= REACH)),
        "class_iou": {names[c]: semantic_scores_one(classes[nearest], label[ids], c, present) for c in present},
    }


def semantic_scores_one(truth, guess, label, keep):
    """IoU in percent of one class."""
    mask = np.isin(truth, keep)
    truth, guess = truth[mask] == label, guess[mask] == label
    return 100 * float(np.sum(truth & guess) / max(1, np.sum(truth | guess)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--scenes", nargs="+", default=["room_0"], choices=list(PAPER))
    parser.add_argument("--sbert", default="/weights/all-MiniLM-L6-v2")
    parser.add_argument("--json", default=None)
    parser.add_argument("--share", type=float, default=0.8, help="required share of the paper's mean")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(args.sbert, device="cpu")
    report = {}
    print("ours / paper    " + "".join(f"{n:>16}" for n in NAMES))
    for scene in args.scenes:
        report[scene] = evaluate_scene(os.path.join(args.data, scene), os.path.join(args.out, scene), encoder)
        ours = report[scene]["scores"]
        print(f"{scene:<16}" + "".join(f"{ours[n]:8.2f} /{p:6.2f}" for n, p in zip(NAMES, PAPER[scene])), flush=True)
    mean = {n: float(np.mean([report[s]["scores"][n] for s in args.scenes])) for n in NAMES}
    paper = dict(zip(NAMES, np.mean([PAPER[s] for s in args.scenes], axis=0).tolist()))
    print(f"{'mean':<16}" + "".join(f"{mean[n]:8.2f} /{paper[n]:6.2f}" for n in NAMES))
    for title in ("ground truth as prediction", "shuffled labels"):
        values = {n: np.mean([report[s][title][n] for s in args.scenes]) for n in NAMES}
        print(f"{title}: " + ", ".join(f"{n} {v:.2f}" for n, v in values.items()))
    for title in report[args.scenes[0]]["variants"]:
        rows = [report[s]["variants"][title] for s in args.scenes]
        print(f"variant, {title}: " + ", ".join(f"{n} {np.mean([r[n] for r in rows]):.2f}" for n in rows[0]))
    sound = all(v >= 99 for s in args.scenes for v in report[s]["ground truth as prediction"].values())
    judged = ("AP50", "AP25", "mIoU", "mAcc")
    good = all(mean[n] >= args.share * paper[n] for n in judged)
    report["mean"] = mean
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    text = ", ".join(f"{n} {mean[n]:.2f} (paper {paper[n]:.2f}, needs {args.share * paper[n]:.2f})" for n in judged)
    print(f"[demo] {len(args.scenes)} scene(s), stand-in evaluation: {text}; evaluator check {'ok' if sound else 'FAILED'}")
    print(f"[demo] RESULT: {'PASS' if good and sound else 'FAIL'}")


if __name__ == "__main__":
    main()
