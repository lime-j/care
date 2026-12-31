#!/usr/bin/env python3
"""Download and pack HuggingFace ImageNet-1K parquet splits into indexed binary blobs.

Produces zero-inode-overhead sequential containers:
  <out_dir>/<split>.bin          - concatenated raw image bytes
  <out_dir>/<split>_offsets.npy  - int64 array of length N+1 (byte offsets)
  <out_dir>/<split>_labels.npy   - int32 array of length N (class ids 0..999)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def list_parquet_files(repo: str, split: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/data"
    items = json.loads(urllib.request.urlopen(url, timeout=30).read().decode())
    files = sorted(
        x["path"]
        for x in items
        if x.get("type") == "file"
        and x["path"].startswith(f"data/{split}-")
        and x["path"].endswith(".parquet")
    )
    return files


def download_file(repo: str, rel_path: str, dst: Path, retries: int = 5) -> Path:
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}"
    tmp = dst.with_suffix(".tmp")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "carenet-data/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dst)
            return dst
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
            print(f"Retry {attempt+1} for {rel_path}: {e}", flush=True)
    return dst


def pack_val_raw(
    repo: str,
    split: str,
    out_dir: Path,
    raw_path: Path,
    img_size: int = 224,
    crop_pct: float = 0.9,
    workers: int = 8,
):
    """Download validation parquets and bake exact PIL BICUBIC-248 CenterCrop-224 uint8 RGB."""
    import io
    from PIL import Image
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as tvF

    lbl_path = out_dir / "val_labels.npy"
    link_path = out_dir / f"val_{img_size}.raw"
    done_marker = out_dir / "val_raw.DONE"
    resize_size = int(math.floor(img_size / crop_pct))

    if done_marker.exists() and raw_path.exists() and lbl_path.exists():
        labels = np.load(lbl_path)
        if raw_path.stat().st_size == len(labels) * img_size * img_size * 3:
            if link_path != raw_path and not link_path.exists():
                link_path.symlink_to(raw_path)
            print(f"[val_raw] Already baked ({len(labels)} samples), skipping.", flush=True)
            return

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_val"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    files = list_parquet_files(repo, split)
    print(f"[val_raw] Downloading & baking {len(files)} shards -> {raw_path}...", flush=True)

    def _bake_one(raw_bytes: bytes) -> bytes:
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        im = tvF.resize(im, resize_size, interpolation=InterpolationMode.BICUBIC)
        im = tvF.center_crop(im, [img_size, img_size])
        return np.asarray(im, dtype=np.uint8).tobytes()

    labels_all: list[np.ndarray] = []
    t0 = time.perf_counter()
    n_done = 0

    with open(raw_path, "wb", buffering=16 * 1024 * 1024) as fraw:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {}
            next_idx = 0
            window = min(len(files), max(workers, 4))
            while next_idx < window:
                rel = files[next_idx]
                futures[next_idx] = ex.submit(download_file, repo, rel, tmp_dir / Path(rel).name)
                next_idx += 1

            for idx in range(len(files)):
                pq_path = futures.pop(idx).result()
                if next_idx < len(files):
                    rel = files[next_idx]
                    futures[next_idx] = ex.submit(download_file, repo, rel, tmp_dir / Path(rel).name)
                    next_idx += 1

                table = pq.read_table(pq_path, columns=["image", "label"])
                lbl_np = table["label"].to_numpy(zero_copy_only=False).astype(np.int32)
                raw_list = []
                for chunk in table["image"].chunks:
                    raw_list.extend(chunk.field("bytes").to_pylist())
                baked = list(ex.map(_bake_one, raw_list))
                for b in baked:
                    fraw.write(b)
                labels_all.append(lbl_np)
                n_done += len(lbl_np)
                pq_path.unlink(missing_ok=True)
                print(f"[val_raw] {idx+1:2d}/{len(files)} shards | {n_done} imgs | {time.perf_counter()-t0:.1f}s", flush=True)

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    labels_np = np.concatenate(labels_all, axis=0).astype(np.int32)
    np.save(lbl_path, labels_np)
    if link_path != raw_path:
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(raw_path)
    done_marker.write_text(json.dumps({"count": int(len(labels_np)), "raw_path": str(raw_path)}, indent=2))
    print(f"[val_raw] DONE: {len(labels_np)} images -> {raw_path}", flush=True)


def pack_split(
    repo: str,
    split: str,
    out_name: str,
    out_dir: Path,
    workers: int = 6,
    part_specs: list[tuple[Path, int]] | None = None,
):
    bin_path = out_dir / f"{out_name}.bin"
    parts_json = out_dir / f"{out_name}_parts.json"
    off_path = out_dir / f"{out_name}_offsets.npy"
    lbl_path = out_dir / f"{out_name}_labels.npy"
    done_marker = out_dir / f"{out_name}.DONE"

    if done_marker.exists() and off_path.exists() and lbl_path.exists() and (bin_path.exists() or parts_json.exists()):
        labels = np.load(lbl_path)
        print(f"[{out_name}] Already packed ({len(labels)} samples), skipping.", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / f"_tmp_{out_name}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if part_specs:
        for p, _ in part_specs:
            p.parent.mkdir(parents=True, exist_ok=True)
    else:
        part_specs = [(bin_path, 1 << 60)]

    files = list_parquet_files(repo, split)
    print(f"[{out_name}] Downloading & packing {len(files)} shards from {repo} ({split}) across {len(part_specs)} part(s)...", flush=True)

    offsets = [0]
    labels_all: list[np.ndarray] = []
    cur_offset = 0
    t0 = time.perf_counter()
    first_magic = None

    part_idx = 0
    part_start = 0
    part_written = 0
    part_records: list[dict] = []
    fbin = open(part_specs[0][0], "wb", buffering=16 * 1024 * 1024)

    def _ensure_part_space(nbytes: int):
        nonlocal part_idx, part_start, part_written, fbin
        cap = part_specs[part_idx][1]
        if part_written > 0 and part_written + nbytes > cap and (part_idx + 1) < len(part_specs):
            fbin.close()
            part_records.append(
                {"path": str(part_specs[part_idx][0]), "start": int(part_start), "end": int(cur_offset)}
            )
            part_idx += 1
            part_start = cur_offset
            part_written = 0
            fbin = open(part_specs[part_idx][0], "wb", buffering=16 * 1024 * 1024)
            print(f"[{out_name}] Switched to part {part_idx}: {part_specs[part_idx][0]} at offset {cur_offset/1e9:.2f} GB", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {}
            next_idx = 0
            window = min(len(files), max(workers + 2, 6))
            while next_idx < window:
                rel = files[next_idx]
                dst = tmp_dir / Path(rel).name
                futures[next_idx] = ex.submit(download_file, repo, rel, dst)
                next_idx += 1

            for idx in range(len(files)):
                pq_path = futures.pop(idx).result()
                if next_idx < len(files):
                    rel = files[next_idx]
                    dst = tmp_dir / Path(rel).name
                    futures[next_idx] = ex.submit(download_file, repo, rel, dst)
                    next_idx += 1

                table = pq.read_table(pq_path, columns=["image", "label"])
                img_col = table["image"]
                lbl_np = table["label"].to_numpy(zero_copy_only=False).astype(np.int32)
                if lbl_np.min() < 0 or lbl_np.max() >= 1000:
                    raise ValueError(f"Unexpected label range in {pq_path}: [{lbl_np.min()}, {lbl_np.max()}]")

                for chunk in img_col.chunks:
                    bytes_arr = chunk.field("bytes")
                    for b in bytes_arr.to_pylist():
                        if first_magic is None:
                            first_magic = b[:4]
                        nb = len(b)
                        _ensure_part_space(nb)
                        fbin.write(b)
                        cur_offset += nb
                        part_written += nb
                        offsets.append(cur_offset)

                labels_all.append(lbl_np)
                pq_path.unlink(missing_ok=True)

                if (idx + 1) % 5 == 0 or idx + 1 == len(files):
                    elapsed = time.perf_counter() - t0
                    gb = cur_offset / 1e9
                    n_so_far = len(offsets) - 1
                    print(
                        f"[{out_name}] {idx+1:3d}/{len(files)} shards | {n_so_far:7d} imgs | "
                        f"{gb:6.2f} GB | {elapsed:5.1f}s ({gb*1000/max(elapsed,1e-3):.1f} MB/s)",
                        flush=True,
                    )
    finally:
        fbin.close()

    part_records.append(
        {"path": str(part_specs[part_idx][0]), "start": int(part_start), "end": int(cur_offset)}
    )
    if len(part_specs) > 1 or part_specs[0][0] != bin_path:
        parts_json.write_text(json.dumps(part_records, indent=2))

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    offsets_np = np.asarray(offsets, dtype=np.int64)
    labels_np = np.concatenate(labels_all, axis=0).astype(np.int32)
    assert len(offsets_np) == len(labels_np) + 1
    np.save(off_path, offsets_np)
    np.save(lbl_path, labels_np)
    done_marker.write_text(
        json.dumps(
            {
                "repo": repo,
                "split": split,
                "count": int(len(labels_np)),
                "bytes": int(cur_offset),
                "magic_hex": first_magic.hex() if first_magic else "",
                "parts": part_records,
            },
            indent=2,
        )
    )
    print(
        f"[{out_name}] DONE: {len(labels_np)} images, {cur_offset/1e9:.2f} GB, "
        f"magic={first_magic.hex() if first_magic else 'none'}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/imagenet_data"))
    parser.add_argument("--train-repo", default="benjamin-paine/imagenet-1k-256x256")
    parser.add_argument("--val-repo", default="benjamin-paine/imagenet-1k")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--train-part",
        action="append",
        default=None,
        help="Repeatable PATH:MAX_BYTES spec for multi-part train.bin across disks/tmpfs",
    )
    parser.add_argument(
        "--val-raw-path",
        type=Path,
        default=None,
        help="Bake exact BICUBIC-248 CenterCrop-224 val_224.raw directly instead of val.bin",
    )
    args = parser.parse_args()

    if args.val_raw_path is not None:
        pack_val_raw(args.val_repo, "validation", args.out_dir, args.val_raw_path, workers=max(args.workers, 8))
    else:
        pack_split(args.val_repo, "validation", "val", args.out_dir, workers=args.workers)

    part_specs = None
    if args.train_part:
        part_specs = []
        for spec in args.train_part:
            p_str, cap_str = spec.rsplit(":", 1)
            part_specs.append((Path(p_str), int(cap_str)))
    pack_split(args.train_repo, "train", "train", args.out_dir, workers=args.workers, part_specs=part_specs)


if __name__ == "__main__":
    main()
