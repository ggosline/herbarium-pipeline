"""
pack_shards.py — pack filtered herbarium sheets into WebDataset tar shards.

Millions of loose JPEGs are slow to upload, slow to copy onto a cloud machine and
slow on network volumes, where every file is a separate request. A few thousand
tar shards of ~1,000 sheets each move at close to full bandwidth. NVIDIA DALI
reads them directly (`fn.readers.webdataset`), using the .idx file written next to
each shard.

Each sample in a shard has three members sharing one key:

  <key>.jpg   the sheet, resized so its longer side is <= --max-side (sheets that
              are already small enough are stored byte-for-byte, not re-encoded)
  <key>.id    the sample's row number in manifest.csv, as one little-endian int64,
              so DALI can return it as a number (dtypes=[UINT8, INT64]). Labels are
              NOT baked in: the trainer maps id -> species/genus/family from the
              manifest, so one pack serves any label level, taxon list or split.
  <key>.json  the specsin row (fname, names, institution, country, coordinates,
              flags), for humans and for tools that don't use the manifest

Alongside the shards:

  manifest.csv     one row per packed sheet: id, key, shard, source, then the
                   specsin columns. The trainer filters on it (indet, outlier,
                   invalid, low_material, splits by fname) without unpacking.
  skipped.csv      rows not packed, with the reason (missing file, not an image,
                   decode failure, flagged and --training-only)
  pack_info.json   the settings used

Rows are shuffled (seeded) before packing, so each shard is a mix of taxa and
herbaria. DALI's reader only shuffles within a buffer, so shards packed in
specsin order would feed the model one genus at a time.

Usage:
  python pack_shards.py --sources specsin.csv:images_cropped/ --output-dir shards/

  # several sources, sheets usable for training only, 500 per shard
  python pack_shards.py --sources a/specsin.csv:a/images_cropped b/specsin.csv:b/images_cropped \\
      --output-dir shards/ --training-only --per-shard 500

  # quick test
  python pack_shards.py --sources specsin.csv:images_cropped/ --output-dir /tmp/t --limit 200
"""

import argparse
import hashlib
import io
import json
import struct
import sys
import tarfile
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from image_checks import image_defect

Image.MAX_IMAGE_PIXELS = None  # herbarium scans are legitimately large

FLAG_COLS = ("indet", "outlier", "invalid")


def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _key(fname: str, used: set) -> str:
    """WebDataset key: the file stem with dots removed (a dot starts the extension).

    Plain tar headers hold names of up to 100 characters, so a long stem is cut to
    80 plus a hash of the full name. The key is only a handle: the real file name
    is in the manifest and the .json.
    """
    k = Path(fname).stem.replace(".", "_")
    if len(k) > 80:
        k = f"{k[:80]}_{hashlib.sha1(fname.encode()).hexdigest()[:10]}"
    base, n = k, 1
    while k in used:
        n += 1
        k = f"{base}__{n}"
    used.add(k)
    return k


def _prepare(args) -> tuple[bytes | None, str | None]:
    """Worker: bytes in, sheet JPEG out. Pure compute; the main process does all disk I/O."""
    data, max_side, quality = args
    try:
        im = Image.open(io.BytesIO(data))
        w, h = im.size
        is_jpeg = im.format == "JPEG"
        has_rotation = (im.getexif() or {}).get(0x0112, 1) not in (1, None)
        if is_jpeg and max(w, h) <= max_side and not has_rotation:
            return data, None
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=quality)
        return out.getvalue(), None
    except Exception as exc:  # noqa: BLE001 — any decode failure means "don't pack it"
        return None, f"decode failed: {exc.__class__.__name__}: {exc}"[:200]


class ShardWriter:
    """Writes tar shards and their DALI index files (format v1.2, as wds2idx writes it)."""

    def __init__(self, out_dir: Path, per_shard: int):
        self.out_dir, self.per_shard = out_dir, per_shard
        self.n_shard, self.in_shard = -1, 0
        self.tar = None
        self.idx_lines: list[str] = []

    def _open(self):
        self.close()
        self.n_shard += 1
        self.in_shard = 0
        self.tar = tarfile.open(self.out_dir / f"shard-{self.n_shard:06d}.tar", "w",
                                format=tarfile.USTAR_FORMAT)

    @property
    def shard_name(self) -> str:
        return f"shard-{self.n_shard:06d}.tar"

    def add(self, key: str, members: list[tuple[str, bytes]]):
        if self.tar is None or self.in_shard >= self.per_shard:
            self._open()
        parts = []
        for ext, data in members:
            ti = tarfile.TarInfo(f"{key}.{ext}")
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            self.tar.addfile(ti, io.BytesIO(data))
            # The index records where the member's bytes start. tarfile leaves
            # TarInfo.offset_data unset when writing, so work back from the archive
            # position: the data ends there, padded to a 512-byte block.
            start = self.tar.offset - -(-len(data) // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
            parts.append(f"{ext} {start} {len(data)} {key}.{ext}")
        self.idx_lines.append(" ".join(parts))
        self.in_shard += 1

    def close(self):
        if self.tar is None:
            return
        self.tar.close()
        idx = self.out_dir / f"shard-{self.n_shard:06d}.idx"
        idx.write_text(f"v1.2 {len(self.idx_lines)}\n" + "\n".join(self.idx_lines) + "\n")
        self.tar, self.idx_lines = None, []


def load_rows(sources, training_only: bool) -> tuple[pd.DataFrame, list[dict]]:
    frames, skipped = [], []
    for i, spec in enumerate(sources):
        csv, _, img_dir = spec.rpartition(":")
        if not csv:
            sys.exit(f"--sources entry {spec!r} is not CSV:DIR")
        df = pd.read_csv(csv, dtype=str, keep_default_na=False)
        if "fname" not in df.columns:
            sys.exit(f"{csv} has no fname column")
        df = df[df.fname != ""].drop_duplicates("fname")
        if "hasfile" in df.columns:
            df = df[_truthy(df.hasfile)]
        if training_only:
            flagged = np.zeros(len(df), bool)
            for col in FLAG_COLS:
                if col in df.columns:
                    flagged |= _truthy(df[col]).to_numpy()
            for f in df.fname[flagged]:
                skipped.append({"source": i, "fname": f, "reason": "flagged (indet/outlier/invalid)"})
            df = df[~flagged]
        df.insert(0, "source", i)
        df.insert(1, "image_dir", str(Path(img_dir)))
        frames.append(df)
    return pd.concat(frames, ignore_index=True), skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", required=True, metavar="CSV:DIR",
                   help="specsin.csv:images_dir pairs, as for train_herbarium.py")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--max-side", type=int, default=1024,
                   help="Longer side in pixels (default 1024; training reads 640)")
    p.add_argument("--quality", type=int, default=90, help="JPEG quality when re-encoding (default 90)")
    p.add_argument("--per-shard", type=int, default=1000, help="Sheets per shard (default 1000, ~120 MB at 1024 px)")
    p.add_argument("--training-only", action="store_true",
                   help="Leave out indet, outlier and invalid rows (default: pack every row with a file, "
                        "with the flags in the manifest, so identify and test sets can use the same pack)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0, help="Shuffle seed (default 0)")
    p.add_argument("--limit", type=int, default=0, help="Pack only this many sheets (testing)")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing pack in --output-dir")
    args = p.parse_args()

    out = args.output_dir
    if (out / "manifest.csv").exists() and not args.overwrite:
        sys.exit(f"{out} already holds a pack; pass --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    for f in list(out.glob("shard-*.tar")) + list(out.glob("shard-*.idx")):
        f.unlink()

    rows, skipped = load_rows(args.sources, args.training_only)
    rows = rows.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if args.limit:
        rows = rows.iloc[: args.limit]
    print(f"{len(rows):,} sheets to pack from {len(args.sources)} source(s); "
          f"max side {args.max_side}, {args.per_shard} per shard")

    def reads():
        for r in rows.itertuples(index=False):
            path = Path(r.image_dir) / r.fname
            defect = image_defect(path)
            yield (None if defect else path.read_bytes()), defect

    writer, used, kept = ShardWriter(out, args.per_shard), set(), []
    t0, n_in, n_out, bytes_out = time.time(), 0, 0, 0
    pending = deque()  # rows whose bytes went to the pool, in order (filled by the pool's feeder thread)

    def jobs():
        for (data, defect), r in zip(reads(), rows.to_dict("records")):
            if data is None:
                skipped.append({"source": r["source"], "fname": r["fname"],
                                "reason": defect})
                continue
            pending.append(r)
            yield data, args.max_side, args.quality

    with Pool(args.workers) as pool:
        for jpg, err in pool.imap(_prepare, jobs(), chunksize=4):
            r = pending.popleft()
            n_in += 1
            if jpg is None:
                skipped.append({"source": r["source"], "fname": r["fname"], "reason": err})
                continue
            key = _key(r["fname"], used)
            sid = len(kept)
            meta = {k: v for k, v in r.items() if k != "image_dir"}
            writer.add(key, [("jpg", jpg), ("id", struct.pack("<q", sid)),
                             ("json", json.dumps(meta, ensure_ascii=False).encode())])
            kept.append({"id": sid, "key": key, "shard": writer.shard_name, **meta})
            n_out += 1
            bytes_out += len(jpg)
            if n_out % 5000 == 0:
                rate = n_in / (time.time() - t0)
                print(f"  {n_out:,} packed, {writer.n_shard + 1} shards, "
                      f"{bytes_out / n_out / 1e3:.0f} KB/sheet, {rate:.0f} sheets/s", flush=True)
    writer.close()

    pd.DataFrame(kept).to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(skipped, columns=["source", "fname", "reason"]).to_csv(out / "skipped.csv", index=False)
    json.dump({"sources": args.sources, "max_side": args.max_side, "quality": args.quality,
               "per_shard": args.per_shard, "training_only": args.training_only, "seed": args.seed,
               "sheets": n_out, "shards": writer.n_shard + 1, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(out / "pack_info.json", "w"), indent=1)
    dt = time.time() - t0
    print(f"Done: {n_out:,} sheets in {writer.n_shard + 1} shards, {bytes_out / 1e9:.2f} GB "
          f"({bytes_out / max(n_out, 1) / 1e3:.0f} KB/sheet), {dt / 60:.1f} min; "
          f"{len(skipped):,} skipped (see skipped.csv)")


if __name__ == "__main__":
    main()
