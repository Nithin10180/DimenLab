#!/usr/bin/env python
"""Download, validate and sample the official Fashion-MNIST dataset.

Source: https://github.com/zalandoresearch/fashion-mnist (MIT License,
Copyright (c) 2017 Zalando SE). See DATASET_CREDITS.md.

What this script does
---------------------
1. Downloads the four official IDX ``.gz`` files over HTTPS into ``data/raw/``
   (skipped if already present and valid).
2. Verifies each file against the MD5 checksum published in the official README.
3. Parses the IDX format with plain NumPy (no TensorFlow / PyTorch needed).
4. Validates shapes, dtype, label range and the official per-class counts.
5. Writes a deterministic, class-balanced (stratified) sample to
   ``data/samples/fashion_mnist_sample.npz`` plus provenance metadata to
   ``data/metadata/fashion_mnist.json``.

The sample has two disjoint splits so reconstruction results can be reported
honestly:

* ``fit``     - drawn from the official TRAINING set; used to fit PCA.
* ``heldout`` - drawn from the official TEST set; never used for fitting.

Usage::

    python scripts/prepare_data.py                       # default compact sample
    python scripts/prepare_data.py --fit-per-class 1200  # larger local profile
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import struct
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SAMPLE_DIR = ROOT / "data" / "samples"
META_DIR = ROOT / "data" / "metadata"

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"

# MD5 checksums copied from the official README table
# (https://github.com/zalandoresearch/fashion-mnist#get-the-data).
FILES: dict[str, str] = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

IDX_DTYPES = {0x08: np.uint8}


def md5_of(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity check against published checksums, not security
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_idx(path: Path) -> np.ndarray:
    """Parse a (gzipped) IDX file into a NumPy array.

    IDX header: 2 zero bytes, 1 dtype byte, 1 ndim byte, then ``ndim``
    big-endian uint32 dimension sizes, then raw data in C order.
    """
    with gzip.open(path, "rb") as fh:
        header = fh.read(4)
        if len(header) != 4 or header[0] != 0 or header[1] != 0:
            raise ValueError(f"{path.name}: not a valid IDX file (bad magic bytes)")
        dtype_code, ndim = header[2], header[3]
        if dtype_code not in IDX_DTYPES:
            raise ValueError(f"{path.name}: unsupported IDX dtype code {dtype_code:#x}")
        dims = struct.unpack(">" + "I" * ndim, fh.read(4 * ndim))
        data = np.frombuffer(fh.read(), dtype=IDX_DTYPES[dtype_code])
    expected = int(np.prod(dims))
    if data.size != expected:
        raise ValueError(f"{path.name}: expected {expected} values, found {data.size}")
    return data.reshape(dims)


def download(name: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / name
    if dest.exists() and md5_of(dest) == FILES[name]:
        print(f"[ok]   {name} already downloaded and verified")
        return dest
    url = BASE_URL + name
    print(f"[get]  {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310 - fixed https URL
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    got = md5_of(tmp)
    if got != FILES[name]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {name}: expected {FILES[name]}, got {got}")
    tmp.replace(dest)
    print(f"[ok]   {name} MD5 verified")
    return dest


def validate(train_x, train_y, test_x, test_y) -> None:
    assert train_x.shape == (60000, 28, 28), train_x.shape
    assert test_x.shape == (10000, 28, 28), test_x.shape
    assert train_y.shape == (60000,) and test_y.shape == (10000,)
    assert train_x.dtype == np.uint8 and test_x.dtype == np.uint8
    assert set(np.unique(train_y)) == set(range(10)) == set(np.unique(test_y))
    assert (np.bincount(train_y) == 6000).all(), "official training set has 6,000 images per class"
    assert (np.bincount(test_y) == 1000).all(), "official test set has 1,000 images per class"
    print("[ok]   shapes, dtypes and per-class counts match the official description")


def stratified_indices(labels: np.ndarray, per_class: int, rng: np.random.Generator) -> np.ndarray:
    picks = []
    for c in range(10):
        idx = np.flatnonzero(labels == c)
        picks.append(rng.choice(idx, size=per_class, replace=False))
    out = np.concatenate(picks)
    rng.shuffle(out)  # avoid class-sorted order so head(n) is not a single class
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-per-class", type=int, default=500, help="images per class from the official TRAIN set (default 500 -> 5,000)")
    ap.add_argument("--heldout-per-class", type=int, default=200, help="images per class from the official TEST set (default 200 -> 2,000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=SAMPLE_DIR / "fashion_mnist_sample.npz")
    args = ap.parse_args()

    if not 1 <= args.fit_per_class <= 6000 or not 1 <= args.heldout_per_class <= 1000:
        print("per-class counts must be 1..6000 (fit) and 1..1000 (heldout)", file=sys.stderr)
        return 2

    paths = {name: download(name) for name in FILES}
    train_x = read_idx(paths["train-images-idx3-ubyte.gz"])
    train_y = read_idx(paths["train-labels-idx1-ubyte.gz"])
    test_x = read_idx(paths["t10k-images-idx3-ubyte.gz"])
    test_y = read_idx(paths["t10k-labels-idx1-ubyte.gz"])
    validate(train_x, train_y, test_x, test_y)

    rng = np.random.default_rng(args.seed)
    fit_idx = stratified_indices(train_y, args.fit_per_class, rng)
    held_idx = stratified_indices(test_y, args.heldout_per_class, rng)

    X = np.concatenate([train_x[fit_idx], test_x[held_idx]]).reshape(-1, 784).astype(np.uint8)
    y = np.concatenate([train_y[fit_idx], test_y[held_idx]]).astype(np.uint8)
    split = np.concatenate([np.zeros(len(fit_idx), np.uint8), np.ones(len(held_idx), np.uint8)])  # 0=fit, 1=heldout
    source_index = np.concatenate([fit_idx, held_idx]).astype(np.int32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, X=X, y=y, split=split, source_index=source_index)
    print(f"[ok]   wrote {args.output.relative_to(ROOT)}  ({args.output.stat().st_size / 1e6:.2f} MB, {len(y):,} images)")

    META_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": "Fashion-MNIST",
        "source": "https://github.com/zalandoresearch/fashion-mnist",
        "license": "MIT (Copyright (c) 2017 Zalando SE)",
        "citation": "Xiao, Rasul, Vollgraf. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747 (2017)",
        "class_names": CLASS_NAMES,
        "full_dataset": {"total": 70000, "train": 60000, "test": 10000, "image_shape": [28, 28], "features": 784, "classes": 10},
        "source_files_sha256": {n: sha256_of(p) for n, p in paths.items()},
        "source_files_md5_verified": FILES,
        "sample": {
            "seed": args.seed,
            "fit_split": {"drawn_from": "official training set", "per_class": args.fit_per_class, "total": int(len(fit_idx))},
            "heldout_split": {"drawn_from": "official test set", "per_class": args.heldout_per_class, "total": int(len(held_idx))},
            "total": int(len(y)),
            "file": str(args.output.relative_to(ROOT)),
            "sampling": "numpy.random.default_rng(seed).choice per class without replacement, then shuffled",
        },
        "prepared_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (META_DIR / "fashion_mnist.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[ok]   wrote data/metadata/fashion_mnist.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
