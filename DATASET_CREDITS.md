# Dataset credits

DimenLab does not own any of the data it visualises. This file lists where each dataset comes from.

## Fashion-MNIST (primary dataset)

- **Source:** https://github.com/zalandoresearch/fashion-mnist
- **License:** MIT, Copyright (c) 2017 Zalando SE
- **Citation:** Han Xiao, Kashif Rasul, Roland Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747 (2017).
- **Official size:** 70,000 images (60,000 train + 10,000 test), 28 x 28 grayscale, 784 features, 10 classes.
- **What this repository bundles:** a small, deterministic, class-balanced **sample of 7,000 images** in `data/samples/fashion_mnist_sample.npz`
  (5,000 from the official training set: 500 per class, used to fit PCA; 2,000 from the official test set: 200 per class, held out).
  Sampling uses `numpy.random.default_rng(42).choice` per class without replacement. The full provenance (source file MD5 and SHA-256 checksums,
  sampling method, preparation time) is recorded in `data/metadata/fashion_mnist.json`.
- The app never claims that its live runs use all 70,000 images. The Dashboard and Dataset Explorer show the official size and the bundled size separately.
- To rebuild the sample from the official files: `python scripts/prepare_data.py` (downloads about 30 MB into `data/raw/`, which is git-ignored).

## Datasets that ship with scikit-learn

These are loaded through `sklearn.datasets` at runtime (no download). Original references are those given in scikit-learn's own dataset descriptions.
Check the original providers for their terms of use before redistributing the data outside this project.

| Dataset | Reference |
|---|---|
| Iris | R. A. Fisher, "The use of multiple measurements in taxonomic problems", Annals of Eugenics 7(2), 179-188 (1936). |
| Wine | S. Aeberhard, D. Coomans, O. de Vel, "Comparison of Classifiers in High Dimensional Settings", Tech. Rep. 92-02, James Cook University of North Queensland (1992). |
| Breast Cancer Wisconsin (Diagnostic) | W. N. Street, W. H. Wolberg, O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis", IS&T/SPIE 1993 International Symposium on Electronic Imaging, vol. 1905, pp. 861-870. |
| Digits (8 x 8 handwritten digits) | C. Kaynak (1995), MSc thesis, Bogazici University; E. Alpaydin, C. Kaynak (1998), "Cascading Classifiers", Kybernetika. |

## Synthetic datasets

Swiss Roll, S-Curve and Gaussian Blobs are generated on demand by `sklearn.datasets.make_swiss_roll`, `make_s_curve` and `make_blobs` with a fixed random seed.
They contain no real-world data.

## Image Compression Studio sample images

Five small, metadata-free original sample images (246 KB total) are bundled in `static/assets/samples/` with provenance in `data/metadata/sample_images.json`. No third-party copyrighted photographs are included.

| File | Category | Dimensions / mode | Source |
|---|---|---|---|
| `sneaker.jpg` | Clothing | 512 × 512 RGB | Original AI-generated studio photograph created for DimenLab (2026-12-20) via Nano Banana image generator; resized and metadata-stripped. |
| `cat.jpg` | Animal | 512 × 384 RGB | Original AI-generated daylight photograph created for DimenLab (2026-12-20) via Nano Banana image generator; resized and metadata-stripped. |
| `architecture.jpg` | Building | 512 × 384 RGB | Original AI-generated architectural photograph created for DimenLab (2026-12-20) via Nano Banana image generator; resized and metadata-stripped. |
| `alpine_lake.jpg` | Nature | 512 × 384 RGB | Original AI-generated landscape photograph created for DimenLab (2026-12-20) via Nano Banana image generator; resized and metadata-stripped. |
| `grayscale_target.png` | Grayscale | 512 × 512 L | Procedurally generated mathematical calibration chart created with NumPy and Pillow for DimenLab. |

## Your own CSV files and photographs

Files uploaded on the Custom Dataset page and Image Compression Studio are processed in memory and discarded. They are not stored, cached or logged by DimenLab. Image metadata (EXIF, ICC profiles, comments and PNG text chunks) is stripped from all generated outputs.
