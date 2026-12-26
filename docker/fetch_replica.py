"""Fetch single Replica scenes (vMAP format) out of the 45 GB vmap.zip.

Only the needed members are read, with HTTP range requests, and every file is
checked against the CRC of the archive. The download can be repeated: files that
are already complete are skipped.

  python3 docker/fetch_replica.py <data> --scenes room_0            (about 2.7 GB)
  python3 docker/fetch_replica.py <data> --scenes room_1 --keyframe-rgb  (0.7 GB)

With --keyframe-rgb only every 10th colour image is original. The others are links
to the preceding keyframe. OpenVox segments only every 10th frame, so this changes
the voxel colours but not the instances (checked on room_0).
"""
import argparse
import io
import os
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

URL = "https://huggingface.co/datasets/kxic/vMAP/resolve/main/vmap.zip"
SCENES = ["room_0", "room_1", "room_2", "office_0", "office_1", "office_2", "office_3", "office_4"]
SINGLE = {
    "habitat/info_semantic.json",
    "habitat/mesh_semantic.ply",
    "imap/00/traj_w_c.txt",
    "imap/00/render_config.yaml",
}
FRAME = re.compile(r"imap/00/(rgb|depth|semantic_class|semantic_instance)/\1_(\d+)\.png$")
SKIP = 10  # instance_skip in config/replica_config.yaml


def get_range(first, last, tries=10):
    """Return the bytes first..last of the archive."""
    error = None
    for attempt in range(tries):
        try:
            reply = requests.get(URL, headers={"Range": f"bytes={first}-{last}"}, timeout=60)
            if reply.status_code in (401, 403):
                raise SystemExit(f"the server refused the request: {reply.status_code}")
            if reply.status_code == 206:
                return reply.content
            error = reply.status_code
        except requests.RequestException as exc:
            error = exc
        time.sleep(3 * (attempt + 1))
    raise SystemExit(f"download failed: {error}")


class RemoteFile(io.RawIOBase):
    """Read-only seekable view of the archive, for its table of contents."""

    def __init__(self):
        super().__init__()
        reply = requests.get(URL, headers={"Range": "bytes=0-0"}, timeout=60)
        reply.raise_for_status()
        self.size = int(reply.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        data = get_range(self.pos, min(self.size, self.pos + len(buffer)) - 1)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def wanted(name, keyframe_rgb):
    """Tell whether a scene member (path without the scene folder) is needed."""
    if name in SINGLE:
        return True
    match = FRAME.match(name)
    if not match:
        return False
    keyframe = int(match[2]) % SKIP == 0
    return keyframe or match[1] == "depth" or (match[1] == "rgb" and not keyframe_rgb)


def fetch_group(group, out):
    """Fetch neighbouring members with one request and unpack them."""
    first, last, members = group
    data = get_range(first, last)
    for info, target in members:
        start = info.header_offset - first
        name_len, extra_len = struct.unpack("<HH", data[start + 26:start + 30])
        start += 30 + name_len + extra_len
        raw = data[start:start + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(raw, -15)
        if zlib.crc32(raw) != info.CRC:
            raise SystemExit(f"bad checksum: {info.filename}")
        path = os.path.join(out, target)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "wb") as handle:
            handle.write(raw)
        os.replace(path + ".part", path)
    return last - first


def fill_rgb(folder):
    """Link the colour images that were not fetched to the preceding keyframe."""
    for index in range(2000):
        path = os.path.join(folder, f"rgb_{index}.png")
        if not os.path.lexists(path):
            os.symlink(f"rgb_{index // SKIP * SKIP}.png", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--scenes", nargs="+", default=["room_0"], choices=SCENES)
    parser.add_argument("--keyframe-rgb", action="store_true")
    args = parser.parse_args()

    with zipfile.ZipFile(io.BufferedReader(RemoteFile(), 1 << 20)) as archive:
        infos = archive.infolist()
    groups = []
    for info in sorted(infos, key=lambda i: i.header_offset):
        parts = info.filename.split("/", 2)
        if len(parts) < 3 or parts[1] not in args.scenes or not wanted(parts[2], args.keyframe_rgb):
            continue
        target = f"{parts[1]}/{parts[2]}"
        path = os.path.join(args.out, target)
        if os.path.isfile(path) and not os.path.islink(path) and os.path.getsize(path) == info.file_size:
            continue
        end = info.header_offset + info.compress_size + len(info.filename) + 400
        if groups and info.header_offset - groups[-1][1] < 150000 and end - groups[-1][0] < 24e6:
            groups[-1][1] = end
            groups[-1][2].append((info, target))
        else:
            groups.append([info.header_offset, end, [(info, target)]])
    print(f"{sum(len(g[2]) for g in groups)} files, {sum(g[1] - g[0] for g in groups) / 1e6:.0f} MB", flush=True)
    done = 0
    with ThreadPoolExecutor(4) as pool:
        for number, size in enumerate(pool.map(lambda g: fetch_group(g, args.out), groups), 1):
            done += size
            if number % 50 == 0:
                print(f"{done / 1e6:.0f} MB", flush=True)
    if args.keyframe_rgb:
        for scene in args.scenes:
            fill_rgb(os.path.join(args.out, scene, "imap/00/rgb"))
    print("done")


if __name__ == "__main__":
    main()
