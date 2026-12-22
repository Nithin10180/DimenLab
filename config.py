"""Central, environment-driven configuration for DimenLab.

All compute limits are configurable through environment variables so the same
code runs on a 512 MB free web service and on a developer workstation.

Two built-in profiles provide the defaults (select with ``DIMENLAB_PROFILE``):

* ``render`` (default) - conservative limits for a ~512 MB RAM, low-CPU host.
* ``local``            - larger limits for experiments on 10,000+ samples
                         (needs a larger bundled sample, see README).

Any individual ``DIMENLAB_*`` variable overrides the profile value.
These are *starting* limits, not benchmark guarantees - see ``scripts/benchmark.py``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
APP_VERSION = "3.0.0"

# Per-profile defaults. Keys map 1:1 to Config fields / DIMENLAB_<KEY> env vars.
# scikit-learn's TSNE spends its first 250 iterations on early exaggeration; with max_iter <= 250 the real
# optimisation never runs and kl_divergence_ stays at the float maximum. Keep a margin above that.
MIN_TSNE_ITER = 300

PROFILES: dict[str, dict[str, Any]] = {
    "render": {
        "max_pca_samples": 2000,
        "max_pca_components": 200,
        "max_pca_export_cells": 400_000,
        "max_tsne_samples": 500,
        "max_tsne_iter": 750,
        "default_tsne_iter": 500,
        "max_umap_samples": 1000,
        "max_compare_samples": 500,
        "max_upload_bytes": 2 * 1024 * 1024,
        "max_upload_rows": 2000,
        "max_upload_features": 1000,
        "max_image_upload_bytes": 4 * 1024 * 1024,
        "max_image_dimension": 512,
        "max_image_pixels": 9_000_000,
        "max_image_raw_dim": 6000,
        "max_svd_rank": 512,
        "max_gallery_ranks": 8,
        "max_gallery_preview_dim": 220,
        "max_restore_dimension": 1024,
        "max_output_pixels": 4_000_000,
        "max_restore_iterations": 30,
        "max_batch_images": 8,
        "max_processing_seconds": 25,
        "cpu_threads": 1,
        "cache_max_entries": 16,
        "rate_limit_per_minute": 30,
        "light_rate_limit_per_minute": 300,
    },
    "local": {
        "max_pca_samples": 12000,
        "max_pca_components": 784,
        "max_pca_export_cells": 4_000_000,
        "max_tsne_samples": 5000,
        "max_tsne_iter": 2000,
        "default_tsne_iter": 1000,
        "max_umap_samples": 10000,
        "max_compare_samples": 3000,
        "max_upload_bytes": 20 * 1024 * 1024,
        "max_upload_rows": 20000,
        "max_upload_features": 1000,
        "max_image_upload_bytes": 15 * 1024 * 1024,
        "max_image_dimension": 1024,
        "max_image_pixels": 40_000_000,
        "max_image_raw_dim": 16384,
        "max_svd_rank": 1024,
        "max_gallery_ranks": 8,
        "max_gallery_preview_dim": 260,
        "max_restore_dimension": 2048,
        "max_output_pixels": 16_000_000,
        "max_restore_iterations": 60,
        "max_batch_images": 24,
        "max_processing_seconds": 60,
        "cpu_threads": 2,
        "cache_max_entries": 32,
        "rate_limit_per_minute": 120,
        "light_rate_limit_per_minute": 900,
    },
}


def _env(name: str) -> str | None:
    value = os.environ.get(f"DIMENLAB_{name.upper()}")
    return value.strip() if value and value.strip() else None


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"DIMENLAB_{name.upper()} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"DIMENLAB_{name.upper()} must be >= {minimum}, got {value}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    """Immutable application configuration."""

    env: str
    profile: str
    debug: bool
    data_dir: Path
    fashion_sample_path: Path
    max_pca_samples: int
    max_pca_components: int
    max_pca_export_cells: int
    max_tsne_samples: int
    max_tsne_iter: int
    default_tsne_iter: int
    max_umap_samples: int
    max_compare_samples: int
    max_upload_bytes: int
    max_upload_rows: int
    max_upload_features: int
    max_image_upload_bytes: int
    max_image_dimension: int
    max_image_pixels: int
    max_image_raw_dim: int
    max_svd_rank: int
    max_gallery_ranks: int
    max_gallery_preview_dim: int
    max_restore_dimension: int
    max_output_pixels: int
    max_restore_iterations: int
    max_batch_images: int
    max_processing_seconds: int
    cpu_threads: int
    cache_max_entries: int
    rate_limit_per_minute: int
    light_rate_limit_per_minute: int
    trust_proxy: bool
    log_level: str

    @property
    def max_content_length(self) -> int:
        """Hard request-body cap enforced by Flask (largest allowed upload + form overhead)."""
        return max(self.max_upload_bytes, self.max_image_upload_bytes) + 512 * 1024

    @property
    def precomputed_dir(self) -> Path:
        return self.data_dir / "precomputed"

    @property
    def metadata_dir(self) -> Path:
        return self.data_dir / "metadata"

    @property
    def max_upload_columns(self) -> int:
        """Total columns allowed in a CSV (numeric features + label/id/extra columns)."""
        return self.max_upload_features + 50

    def public_limits(self) -> dict[str, Any]:
        """Limits safe to expose to the browser (used for slider bounds)."""
        return {
            "profile": self.profile,
            "max_pca_samples": self.max_pca_samples,
            "max_pca_components": self.max_pca_components,
            "max_pca_export_cells": self.max_pca_export_cells,
            "max_tsne_samples": self.max_tsne_samples,
            "min_tsne_iter": MIN_TSNE_ITER,
            "max_tsne_iter": self.max_tsne_iter,
            "default_tsne_iter": self.default_tsne_iter,
            "max_umap_samples": self.max_umap_samples,
            "max_compare_samples": self.max_compare_samples,
            "max_upload_bytes": self.max_upload_bytes,
            "max_upload_rows": self.max_upload_rows,
            "max_upload_features": self.max_upload_features,
            "max_image_upload_bytes": self.max_image_upload_bytes,
            "max_image_dimension": self.max_image_dimension,
            "max_image_pixels": self.max_image_pixels,
            "max_svd_rank": self.max_svd_rank,
            "max_gallery_ranks": self.max_gallery_ranks,
            "max_gallery_preview_dim": self.max_gallery_preview_dim,
            "max_restore_dimension": self.max_restore_dimension,
            "max_output_pixels": self.max_output_pixels,
            "max_restore_iterations": self.max_restore_iterations,
            "max_batch_images": self.max_batch_images,
            "max_processing_seconds": self.max_processing_seconds,
        }

    @classmethod
    def from_env(cls, **overrides: Any) -> "Config":
        env = overrides.get("env") or _env("env") or "production"
        profile = overrides.get("profile") or _env("profile") or "render"
        if profile not in PROFILES:
            raise ValueError(f"DIMENLAB_PROFILE must be one of {sorted(PROFILES)}, got {profile!r}")
        base = PROFILES[profile]
        data_dir = Path(_env("data_dir") or BASE_DIR / "data")
        # Debug mode is only honoured outside production - it can never be switched on there.
        debug = env == "development" and _env_bool("debug", False)
        cfg = cls(
            env=env,
            profile=profile,
            debug=debug,
            data_dir=data_dir,
            fashion_sample_path=Path(_env("fashion_sample") or data_dir / "samples" / "fashion_mnist_sample.npz"),
            max_pca_samples=_env_int("max_pca_samples", base["max_pca_samples"]),
            max_pca_components=_env_int("max_pca_components", base["max_pca_components"]),
            max_pca_export_cells=_env_int("max_pca_export_cells", base["max_pca_export_cells"], minimum=100),
            max_tsne_samples=_env_int("max_tsne_samples", base["max_tsne_samples"], minimum=10),
            max_tsne_iter=_env_int("max_tsne_iter", base["max_tsne_iter"], minimum=MIN_TSNE_ITER),
            default_tsne_iter=_env_int("default_tsne_iter", base["default_tsne_iter"], minimum=MIN_TSNE_ITER),
            max_umap_samples=_env_int("max_umap_samples", base["max_umap_samples"], minimum=10),
            max_compare_samples=_env_int("max_compare_samples", base["max_compare_samples"], minimum=10),
            max_upload_bytes=_env_int("max_upload_bytes", base["max_upload_bytes"], minimum=1024),
            max_upload_rows=_env_int("max_upload_rows", base["max_upload_rows"], minimum=10),
            max_upload_features=_env_int("max_upload_features", base["max_upload_features"], minimum=2),
            max_image_upload_bytes=_env_int("max_image_upload_bytes", base["max_image_upload_bytes"], minimum=1024),
            max_image_dimension=_env_int("max_image_dimension", base["max_image_dimension"], minimum=32),
            max_image_pixels=_env_int("max_image_pixels", base["max_image_pixels"], minimum=1024),
            max_image_raw_dim=_env_int("max_image_raw_dim", base["max_image_raw_dim"], minimum=64),
            max_svd_rank=_env_int("max_svd_rank", base["max_svd_rank"], minimum=1),
            max_gallery_ranks=_env_int("max_gallery_ranks", base["max_gallery_ranks"], minimum=2),
            max_gallery_preview_dim=_env_int("max_gallery_preview_dim", base["max_gallery_preview_dim"], minimum=64),
            max_restore_dimension=_env_int("max_restore_dimension", base["max_restore_dimension"], minimum=64),
            max_output_pixels=_env_int("max_output_pixels", base["max_output_pixels"], minimum=1024),
            max_restore_iterations=_env_int("max_restore_iterations", base["max_restore_iterations"], minimum=1),
            max_batch_images=_env_int("max_batch_images", base["max_batch_images"], minimum=1),
            max_processing_seconds=_env_int("max_processing_seconds", base["max_processing_seconds"], minimum=5),
            cpu_threads=_env_int("cpu_threads", base["cpu_threads"]),
            cache_max_entries=_env_int("cache_max_entries", base["cache_max_entries"]),
            rate_limit_per_minute=_env_int("rate_limit_per_minute", base["rate_limit_per_minute"]),
            light_rate_limit_per_minute=_env_int("light_rate_limit_per_minute", base["light_rate_limit_per_minute"]),
            trust_proxy=_env_bool("trust_proxy", False),
            log_level=(_env("log_level") or "INFO").upper(),
        )
        if overrides:
            cfg = replace(cfg, **overrides)
        if cfg.default_tsne_iter > cfg.max_tsne_iter:
            cfg = replace(cfg, default_tsne_iter=cfg.max_tsne_iter)
        return cfg
