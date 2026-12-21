"""Deterministic, rule-based result interpreter for DimenLab.

Every sentence produced here comes strictly from real calculated metrics —
no external AI API is used and no number is ever fabricated or guessed.
Each interpreter returns::

    {
        "headline": str,
        "points": list[dict[str, str]],   # [{"topic": ..., "text": ...}]
        "next_step": str,
        "technical_explanation": str,
    }
"""
from __future__ import annotations

from typing import Any


def _fmt_bytes(b: int | float | None) -> str:
    if b is None:
        return "N/A"
    n = float(b)
    if n < 1024:
        return f"{int(round(n))} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def interpret_image_compression(result: dict[str, Any]) -> dict[str, Any]:
    method = result.get("method")
    rk = result.get("rank") or {}
    m = result.get("metrics") or {}
    st = result.get("storage") or {}
    dims = result.get("dimensions") or {}
    rec = result.get("recommendation") or {}

    k = int(rk.get("selected", 0))
    mx = int(rk.get("max_possible", 1))
    energy = m.get("retained_energy")
    mse = m.get("mse")
    psnr = m.get("psnr_label") or "N/A"
    ssim = m.get("ssim")
    break_even = rk.get("break_even_rank")
    d_proc = dims.get("processed") or {}
    w, h, ch = d_proc.get("width", 0), d_proc.get("height", 0), d_proc.get("channels", 1)

    if method == "fashion_pca":
        headline = f"Fashion-MNIST PCA kept {k} of 784 features ({energy * 100:.2f}% model training-set variance)." if energy is not None else f"Fashion-MNIST PCA kept {k} of 784 features."
        points = [
            {"topic": "Algorithm applied", "text": f"Precomputed 200-component Fashion-MNIST PCA projected 784 grayscale pixels (28×28) onto {k} principal components."},
            {"topic": "Dimensionality reduction", "text": f"{rk.get('rank_reduction_pct', 0):.1f}% fewer per-image features ({k} latent coefficients vs 784 input pixels), excluding the shared fitted PCA basis."},
            {"topic": "Reconstruction error", "text": f"Unclipped MSE is {mse:.6f} (0–1 scale), PSNR is {psnr}, and SSIM is {ssim:.4f} against the 28×28 model input — not against the full-resolution upload." if mse is not None and ssim is not None else "Error metrics compare against the 28×28 model input."},
            {"topic": "Domain warning", "text": "Because the basis was learned only from 5,000 Fashion-MNIST clothing images, out-of-domain photos (faces, animals, buildings, nature) lose fidelity."},
            {"topic": "File-size reality", "text": f"The native 28×28 reconstructed PNG is {_fmt_bytes(st.get('reconstructed_png_bytes'))} versus {_fmt_bytes(st.get('original_upload_bytes'))} uploaded — smaller mainly because resolution dropped to 28×28."},
        ]
        next_step = (
            "Switch to General-Purpose Truncated SVD for real photographs, or try k=10 vs k=120 on a clothing image to observe how the PCA basis smooths detail."
        )
        tech = (
            "PCA computes z = (x − μ) Vₖᵀ and reconstructs x̂ = z Vₖ + μ using orthonormal eigenvectors of the training-set covariance matrix. "
            "Retained variance reflects the training distribution (5,000 Fashion-MNIST images), not this single image's singular-value energy. "
            "In storage accounting, the k latent floats exclude the shared mean (784 floats) and basis matrix (200×784 floats ≈ 615.6 KB in float32)."
        )
        return {"headline": headline, "points": points, "next_step": next_step, "technical_explanation": tech}

    # SVD
    reduces_scalar = bool(st.get("reduces_scalar_count"))
    reduces_file = bool(st.get("reduces_actual_file_vs_upload"))
    reduces_f32_u8 = bool(st.get("reduces_vs_uint8_as_float32"))
    orig_rank = rk.get("original_matrix_rank")

    if m.get("perfect_reconstruction"):
        headline = f"Exact full-rank SVD reconstruction at k={k} of {mx} (zero measurable error)."
    else:
        headline = f"Truncated SVD at rank k={k} of {mx} retained {energy * 100:.2f}% Frobenius energy (PSNR {psnr})." if energy is not None else f"Truncated SVD at rank k={k} of {mx}."

    points = [
        {"topic": "Algorithm applied", "text": f"Per-channel exact thin SVD (A ≈ UₖΣₖVₖᵀ) processed {w}×{h} {'grayscale' if ch == 1 else 'RGB (R, G, B independently)'} pixels without any training data."},
        {"topic": "Rank & matrix structure", "text": f"Selected rank {k} of max {mx} (numerical matrix rank: {orig_rank if orig_rank is not None else 'N/A'}). " + (f"That uses {st.get('estimated_scalar_ratio', 0):.2f}× fewer matrix scalars." if reduces_scalar else f"That uses {abs(st.get('estimated_scalar_change_pct', 0)):.1f}% MORE matrix scalars than the original pixel grid (break-even rank is k={break_even}).")},
        {"topic": "Energy vs perceptual quality", "text": f"{energy * 100:.2f}% of squared singular-value energy was kept; unclipped MSE={mse:.6f} (0–1 scale), PSNR={psnr}, SSIM={ssim:.4f}. High energy does not guarantee sharp fine edges or perceptual fidelity." if energy is not None and mse is not None and ssim is not None else "Metrics reflect unclipped reconstruction error."},
        {"topic": "Actual downloadable file size", "text": (
            f"The reconstructed PNG ({_fmt_bytes(st.get('reconstructed_png_bytes'))}) IS smaller than the uploaded file ({_fmt_bytes(st.get('original_upload_bytes'))})."
            if reduces_file
            else f"The reconstructed PNG ({_fmt_bytes(st.get('reconstructed_png_bytes'))}) is LARGER than the uploaded file ({_fmt_bytes(st.get('original_upload_bytes'))}) because JPEG/WebP use entropy/transform coding while lossless PNG does not."
        )},
        {"topic": "Float32 factor storage", "text": (
            f"Storing Uₖ, Σₖ, Vₖᵀ as float32 ({_fmt_bytes(st.get('low_rank_float32_bytes'))}) is smaller than raw uint8 pixels ({_fmt_bytes(st.get('original_uint8_bytes'))})."
            if reduces_f32_u8
            else f"Storing Uₖ, Σₖ, Vₖᵀ as float32 ({_fmt_bytes(st.get('low_rank_float32_bytes'))}) exceeds raw 8-bit pixels ({_fmt_bytes(st.get('original_uint8_bytes'))}) because each float32 takes 4 bytes vs 1 byte per uint8 pixel."
        )},
    ]
    if rec and rec.get("recommended_rank") is not None and rec.get("mode") != "manual":
        points.append({
            "topic": "Automatic recommendation",
            "text": f"Mode '{rec['mode'].replace('_', ' ')}' (target {rec.get('target_energy_pct')}% energy) selected k={rec['recommended_rank']}."
        })

    if m.get("perfect_reconstruction"):
        next_step = "Lower k (or switch to Balanced 95% / Multi-Rank Gallery) to observe how low-rank approximation removes high-frequency detail."
    elif not reduces_scalar and break_even:
        next_step = f"Lower k below the break-even rank k={break_even} to achieve a mathematical scalar reduction, or switch to the Target File Size tab for smaller JPEG/WebP downloads."
    elif ssim is not None and ssim < 0.75 and k < mx:
        next_step = f"Try increasing k toward {min(mx, max(k * 2, (rec or {}).get('recommended_rank') or k + 20))} or opening the Multi-Rank Gallery to locate the error elbow."
    else:
        next_step = "Use the Multi-Rank Gallery to compare error and size trade-offs across ranks, or switch to Target File Size for codec-compressed JPEG/WebP output."

    tech = (
        "By the Eckart–Young–Mirsky theorem, rank-k truncated SVD yields the globally optimal rank-k approximation in both Frobenius and spectral norms. "
        "Frobenius energy ratio equals Σᵢ₌₁ᵏ σᵢ² / Σᵢ₌₁ʳ σᵢ² = 1 − ‖A − Aₖ‖_F² / ‖A‖_F². "
        "Because float32 factor storage takes 4·k·(H+W+1)·C bytes, real byte savings over raw uint8 require k < H·W / (4·(H+W+1)). "
        "Actual file-size reduction depends on lossless PNG vs lossy JPEG/WebP entropy coding."
    )
    return {"headline": headline, "points": points, "next_step": next_step, "technical_explanation": tech}


def interpret_target_size(result: dict[str, Any]) -> dict[str, Any]:
    orig = int(result["original_bytes"])
    target = int(result["target_bytes"])
    actual = int(result["output_bytes"])
    red_pct = float(result["reduction_pct"])
    achieved = bool(result["target_achieved"])
    fmt = result["output_format"].upper()
    q = result["quality_used"]
    qm = result.get("metrics") or {}
    resized = bool(result["was_resized"])

    headline = (
        f"{fmt} output reached {_fmt_bytes(actual)} (target {_fmt_bytes(target)}, {red_pct:+.1f}% vs original)."
        if achieved
        else f"Target {_fmt_bytes(target)} could not be reached under current constraints; closest output is {_fmt_bytes(actual)}."
    )
    points = [
        {"topic": "Codec vs SVD", "text": f"This uses lossy {fmt} transform/entropy coding (quality={q}), NOT mathematical SVD matrix factorization."},
        {"topic": "File-size result", "text": f"Original {_fmt_bytes(orig)} → output {_fmt_bytes(actual)} ({abs(red_pct):.1f}% {'smaller' if red_pct >= 0 else 'LARGER'})."},
        {"topic": "Resolution", "text": f"{result['original_dimensions']['width']}×{result['original_dimensions']['height']} → {result['output_dimensions']['width']}×{result['output_dimensions']['height']} px" + (" (downscaled with your consent)." if resized else " (preserved).")},
    ]
    if qm.get("psnr_label") is not None:
        points.append({"topic": "Reconstruction quality", "text": f"Measured against the same-resolution reference: PSNR={qm['psnr_label']}, SSIM={qm['ssim']:.4f}, MSE={qm['mse']:.6f}."})
    if not achieved:
        next_step = "Enable 'Allow resolution reduction' so the encoder can downscale proportionally, choose WebP for stronger compression, or raise the target size."
    elif red_pct < 0:
        next_step = "Your original file was already smaller than the target; choose a smaller target size or keep the original file."
    else:
        next_step = "Inspect the download carefully at 100% zoom or try WebP vs JPEG at the same target size to compare visual artifacts."
    tech = (
        "Bounded binary search evaluates codec quality in [5, 95] in O(log 90) ≈ 7–9 encodes without guessing file size. "
        "JPEG uses 8×8 DCT + quantization + Huffman entropy coding; WebP uses VP8 intra-prediction + arithmetic coding. "
        "Unlike truncated SVD, codecs exploit perceptual color subsampling (chroma) and entropy coding, producing much smaller actual files."
    )
    return {"headline": headline, "points": points, "next_step": next_step, "technical_explanation": tech}


def interpret_pca(result: dict[str, Any]) -> dict[str, Any]:
    m = result.get("metrics") or {}
    d = result.get("dimensions") or {}
    p = result.get("params") or {}
    k = d.get("output")
    orig = d.get("input_to_pca") or d.get("original")
    ev = m.get("total_explained_variance")
    mse_in = m.get("reconstruction_mse")
    mse_h = m.get("reconstruction_mse_heldout")
    solver = p.get("svd_solver_used", "auto")

    headline = f"PCA reduced {orig} features to {k} components ({m.get('feature_reduction_pct', 0):.1f}% fewer features), retaining {ev * 100:.2f}% variance." if ev is not None else f"PCA reduced {orig} features to {k} components."
    points = [
        {"topic": "Algorithm & solver", "text": f"Linear PCA executed with solver '{solver}'" + (" (approximate randomized SVD)." if solver == "randomized" else " (exact decomposition).")},
        {"topic": "In-sample vs held-out error", "text": (
            f"Unclipped MSE is {mse_in:.6f} in-sample and {mse_h:.6f} on held-out test images (gap: {mse_h - mse_in:+.6f})."
            if mse_h is not None else f"Unclipped in-sample MSE is {mse_in:.6f} in the original feature units."
        )},
        {"topic": "Plot vs full export", "text": f"The scatter chart displays only the first {d.get('visualization', 2)} components; use 'Full reduced dataset ({k} PCs, CSV)' to export all {k} transformed features."},
    ]
    next_step = "Use the variance-target table to pick the smallest k meeting 90%/95%/99% variance, or choose solver='full' if 'randomized' ran."
    tech = (
        "PCA centers each feature (and optionally scales it) then computes the SVD Xc = UΣVᵀ. "
        "In-sample MSE × p × n / (n − 1) equals the sum of discarded eigenvalues. "
        "Note that reconstruction MSE is always reported back in unscaled feature units without clipping, so large-range tabular columns dominate it."
    )
    return {"headline": headline, "points": points, "next_step": next_step, "technical_explanation": tech}


def interpret_tsne(result: dict[str, Any]) -> dict[str, Any]:
    m = result.get("metrics") or {}
    p = result.get("params") or {}
    kl = m.get("kl_divergence")
    tr = m.get("trustworthiness")
    headline = f"t-SNE embedded {m.get('samples_processed')} samples to {result['dimensions']['output']}D (trustworthiness {tr:.4f})." if tr is not None else "t-SNE completed."
    points = [
        {"topic": "Local neighborhood quality", "text": f"Trustworthiness (k={m.get('trustworthiness_k')}) is {tr:.4f} in [0, 1] — measures how well local neighbors survived, NOT accuracy." if tr is not None else "Trustworthiness unavailable."},
        {"topic": "KL divergence", "text": f"Final KL divergence is {kl:.3f} after {m.get('iterations_run')} iterations (floor ≥ 300 avoids scikit-learn's early-exaggeration sentinel)." if kl is not None else "KL divergence unavailable (non-finite)."},
        {"topic": "Not applicable metrics", "text": "t-SNE has no explained variance, no inverse transform (reconstruction MSE), and no classification accuracy — shown as N/A on purpose."},
    ]
    next_step = f"Re-run with a different seed or perplexity (currently {p.get('perplexity')}) to check which clusters are stable; never judge cluster sizes or gaps literally."
    tech = (
        "t-SNE converts pairwise high-dimensional distances to Gaussian probabilities P and low-dimensional distances to Student-t probabilities Q, minimizing KL(P‖Q). "
        "Because Student-t has heavy tails and the objective is non-convex, global distances and cluster areas are distorted."
    )
    return {"headline": headline, "points": points, "next_step": next_step, "technical_explanation": tech}


def interpret_umap(result: dict[str, Any]) -> dict[str, Any]:
    m = result.get("metrics") or {}
    p = result.get("params") or {}
    tr = m.get("trustworthiness")
    headline = f"UMAP embedded {m.get('samples_processed')} samples to {result['dimensions']['output']}D (trustworthiness {tr:.4f})." if tr is not None else "UMAP completed."
    points = [
        {"topic": "Local neighborhood quality", "text": f"Trustworthiness (k={m.get('trustworthiness_k')}) is {tr:.4f} in [0, 1] — not classification accuracy." if tr is not None else "Trustworthiness unavailable."},
        {"topic": "Parameters", "text": f"Ran with n_neighbors={p.get('n_neighbors')}, min_dist={p.get('min_dist')}, metric={p.get('metric')} (legacy layout pinned when supported)."},
        {"topic": "Not applicable metrics", "text": "Explained variance, exact reconstruction MSE, and classification accuracy do not apply to UMAP."},
    ]
    next_step = "Adjust n_neighbors (lower for local detail, higher for global layout) and min_dist to test embedding sensitivity."
    tech = "UMAP models data as a fuzzy simplicial set and optimizes cross-entropy against a low-dimensional layout graph."
    return {"headline": headline, "points": points, "next_step": next_step, "technical_explanation": tech}


def interpret_comparison(result: dict[str, Any]) -> dict[str, Any]:
    methods = result.get("methods") or {}
    order = result.get("method_order") or list(methods)
    s = result.get("shared") or {}
    best_tr = max(((m, methods[m]["metrics"].get("trustworthiness")) for m in order if methods[m]["metrics"].get("trustworthiness") is not None), key=lambda x: x[1], default=None)
    fastest = min(((m, methods[m].get("runtime_seconds", 0.0)) for m in order), key=lambda x: x[1], default=None)
    headline = f"Compared {', '.join(m.upper() if m != 'tsne' else 't-SNE' for m in order)} on identical {s.get('samples')} samples ({s.get('input_features')} → {s.get('output_dimensions')}D)."
    points = []
    if best_tr:
        points.append({"topic": "Neighborhood preservation", "text": f"Highest trustworthiness on this sample was {best_tr[0].upper() if best_tr[0] != 'tsne' else 't-SNE'} ({best_tr[1]:.4f})."})
    if fastest:
        points.append({"topic": "Speed (fit step)", "text": f"Fastest method on this run was {fastest[0].upper() if fastest[0] != 'tsne' else 't-SNE'} ({fastest[1]:.3f} s)."})
    points.append({"topic": "No universal winner", "text": "PCA offers linearity, explained variance, and exact inverse reconstruction; t-SNE and UMAP capture non-linear neighborhoods but omit explained variance and inverse MSE."})
    next_step = "Toggle class filters to inspect overlap across all plots, or change output dimensions to 3D and re-run."
    tech = "All methods received the exact same selected row IDs, preprocessing scaler, random seed, and output dimensionality for a fair apples-to-apples comparison."
    return {"headline": headline, "points": points, "next_step": next_step, "technical_explanation": tech}
