"""HTML page routes. Pages are server-rendered shells; data arrives via the JSON API."""
from __future__ import annotations

import inspect
import textwrap
from functools import lru_cache
from pathlib import Path

from flask import Blueprint, render_template

bp = Blueprint("pages", __name__)

# path -> (template, nav id, title, one-line lead, needs Plotly)
PAGES = {
    "/": ("index.html", "home", "Explore high-dimensional data. Visualize the invisible.",
          "Interactive PCA, t-SNE and UMAP on Fashion-MNIST and more, computed by scikit-learn.", True),
    "/datasets": ("datasets.html", "datasets", "Dataset explorer",
                  "Inspect any built-in dataset before reducing it: shape, class balance, distributions and sample images.", True),
    "/pca": ("pca.html", "pca", "PCA laboratory",
             "Linear projection onto the directions of greatest variance. Starts with a precomputed Fashion-MNIST demo (784 to 120 features); run it live with your own settings.", True),
    "/tsne": ("tsne.html", "tsne", "t-SNE laboratory",
              "A non-linear map that keeps local neighbourhoods together. Click any point to see the original item.", True),
    "/umap": ("umap.html", "umap", "UMAP laboratory",
              "Optional advanced method. It needs the umap-learn package, which is not part of the lightweight install.", True),
    "/comparison": ("comparison.html", "comparison", "Algorithm comparison",
                    "The same samples, preprocessing, seed and output dimensions for every method. Metrics appear only where they apply.", True),
    "/reconstruction": ("reconstruction.html", "reconstruction", "Image reconstruction laboratory",
                        "Rebuild Fashion-MNIST images from a handful of principal components and see exactly what was lost.", True),
    "/image-compression": ("image_compression.html", "image_compression", "Image compression studio",
                           "Upload any photograph and compress it with exact truncated SVD, or compare against the 28×28 Fashion-MNIST PCA model.", True),
    "/image-utilities": ("image_compression.html", "image_utilities", "Image utilities",
                         "Convert formats (PNG/JPEG/WebP), grayscale, resize, EXIF auto-orient, and strip metadata in memory.", True),
    "/image-restoration": ("image_restoration.html", "image_restoration", "Image restoration studio",
                           "Deblur, denoise, auto-enhance, color-correct, restore old photos/documents, upscale, and batch process images in memory.", True),
    "/image-enhancement": ("image_restoration.html", "image_enhancement", "Image enhancement",
                           "Auto-enhance exposure, contrast, CLAHE, white balance, shadows, highlights, old photographs, and documents.", True),
    "/image-upscaling": ("image_restoration.html", "image_upscaling", "Image upscaling",
                         "Enlarge images with Bicubic or Lanczos interpolation and optional controlled edge sharpening.", True),
    "/experiments": ("experiments.html", "experiments", "Experiments & reports",
                     "Review, compare, delete, and export metadata-only experiment history stored locally in your browser.", False),
    "/custom": ("upload.html", "custom", "Custom dataset analysis",
                "Upload a CSV and reduce it with PCA, t-SNE or UMAP. The file is processed in memory and never stored.", True),
    "/learn": ("learn.html", "learn", "Learn dimensionality reduction",
               "From the curse of dimensionality to trustworthiness, with the project's real code alongside.", True),
    "/about": ("about.html", "about", "About DimenLab",
               "What this project is, what it is not, where the data comes from and what its limits are.", False),
}

ROOT = Path(__file__).resolve().parents[1]


def _make_view(template: str, active: str, title: str, lead: str, plotly: bool):
    def view():
        extra = {"snippets": code_snippets()} if active == "learn" else {}
        if active == "image_enhancement":
            extra["initial_tool"] = "color"
        elif active == "image_upscaling":
            extra["initial_tool"] = "upscale"
        elif active == "image_restoration":
            extra["initial_tool"] = "clarity"
        elif active == "image_utilities":
            extra["initial_studio_tab"] = "util"
        return render_template(template, active=active, page_title=title, page_lead=lead, needs_plotly=plotly, **extra)
    view.__name__ = f"page_{active}"
    return view


for path, (tpl, active, title, lead, plotly) in PAGES.items():
    bp.add_url_rule(path, view_func=_make_view(tpl, active, title, lead, plotly))


@lru_cache(maxsize=1)
def code_snippets() -> dict[str, dict[str, str]]:
    """Real source from this project, extracted with ``inspect`` so the Learn page can never drift from the code."""
    from services import metrics, pca_service, reconstruction, tsne_service
    from utils import limits, serialization

    def grab(obj, filename: str) -> dict[str, str]:
        return {"file": filename, "code": textwrap.dedent(inspect.getsource(obj)).rstrip()}

    return {
        "feature_reduction": grab(metrics.feature_reduction_pct, "services/metrics.py"),
        "reconstruction_mse": grab(metrics.reconstruction_mse, "services/metrics.py"),
        "pca_transform": grab(reconstruction.FittedPCA.transform, "services/reconstruction.py"),
        "pca_inverse": grab(reconstruction.FittedPCA.inverse_transform, "services/reconstruction.py"),
        "check_components": grab(pca_service.check_components, "services/pca_service.py"),
        "check_perplexity": grab(tsne_service.check_perplexity, "services/tsne_service.py"),
        "embed_tsne": grab(tsne_service.embed_tsne, "services/tsne_service.py"),
        "trustworthiness": grab(metrics.trustworthiness_score, "services/metrics.py"),
        "csv_safety": grab(serialization.safe_csv_cell, "utils/serialization.py"),
        "compute_slot": grab(limits.ComputeSlot, "utils/limits.py"),
    }
