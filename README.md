# Forest Surface Pipeline (FSP)

[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![C++17 / SIMD](https://img.shields.io/badge/Native-C%2B%2B17%20%7C%20SIMD%20%7C%20OpenMP-00599C.svg)](scripts/build_native.sh)

**Forest Surface Pipeline (FSP)** is a clean, three-stage satellite stereo reconstruction and evaluation framework for forest canopy digital surface model (**DSM**) retrieval:

1. **`epipolar/` (Stage 1 — Epipolar Rectification):** Pure-RPC epipolar trajectory fitting and inverse-map image/mask resampling without tie-point dependencies.
2. **`fsp3d/` (Stage 2 — 3D Reconstruction):** Joint radiometric normalization, disparity-aware center-core stereo matching (**8-direction MGM/SGM-SIMD** across `AD`, `Census`, `MI`, `NCC` + **5 deep learning plugins**), SIMD RPC forward intersection, and 1 m cell-mean elevation aggregation.
3. **`fsp_dsm/` (Stage 3 — Strip DSM & Evaluation):** Overlapping geographic tiling, seam-free core-only 1 m UTM mosaicking (`NaN`-preserving), and unified canopy accuracy–coverage evaluation (**RMSE** + **W3R** + **2,000-sequence bootstrap Pareto selector**).

> **Accompanying Paper:**
> Shaodong Wei, Weiwei Tan, Cailin Zhou, and Tiangang Yin* (2026). *Optimizing stereo matching for forest surface elevation retrieval using 3D radiative transfer modeling.* **Remote Sensing of Environment**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Adjusted Stereo Pair<br/>(GeoTIFF + RPC)"] --> B["1. epipolar/<br/>Pure-RPC Epipolar Rectification"]
    B --> C["2. fsp3d/<br/>SGM/MGM8 or DL Matching<br/>+ SIMD RPC Triangulation"]
    C --> D["3. fsp_dsm/<br/>Core-Only 1 m UTM Mosaic<br/>+ RMSE / W3R Evaluation"]
```

## Repository Layout

```text
FSP/
├── epipolar/                          # Stage 1: Pure-RPC epipolar rectification (`fsp epipolar`)
├── fsp3d/                             # Stage 2: Pairwise 3D reconstruction (`fsp 3d`)
│   ├── dl_plugins/                    # Adapters for PSMNet, HMSM-Net, IGEV, GMStereo, FoundationStereo
│   └── native/                        # C++/SIMD cores: `mgm_simd` (matching) & `rpctri_turbo` (RPC triangulation)
├── fsp_dsm/                           # Stage 3: Tiled strip core-mosaicking (`fsp dsm`)
│   └── evaluation/                    # Canopy DSM RMSE + W3R evaluator & Pareto selector (`fsp eval`)
├── configs/
│   ├── recommended_sgm_settings.yaml  # Forest- & angle-specific SGM settings (Table S1)
│   ├── recommended_sgm_settings.csv   # CSV lookup table of recommended SGM settings
│   ├── pair_3d_example.yaml           # Single-pair 3D reconstruction example
│   └── strip_dsm_example.yaml         # Large-strip tiled DSM mosaicking example
├── scripts/build_native.sh            # Linux/WSL2 C++ compilation for `mgm_simd` & `rpctri_turbo`
└── tests/                             # Unit tests for `epipolar`, `fsp3d`, `fsp_dsm`, and `evaluation`
```

---

## Installation

Python modules run on `Python >= 3.11`; the two C++/SIMD cores (`mgm_simd` and `rpctri_turbo`) compile on 64-bit Linux or WSL2 Ubuntu.

```bash
git clone https://github.com/shaodwei/FSP.git
cd FSP

conda env create -f environment.yml
conda activate fsp

# Compile C++/SIMD matching and RPC triangulation cores (Linux / WSL2)
bash scripts/build_native.sh

# Verify with unit tests
pytest
```

---

## Quickstart: Three-Stage Mainline (`fsp`)

### Stage 1 — Pure-RPC Epipolar Rectification (`epipolar`)

```bash
fsp epipolar --pair-dir data/SERC/pair_01 --output runs/epipolar_pair_01
```

### Stage 2 — Pairwise 3D Reconstruction (`fsp3d`)

```bash
fsp 3d plan --config configs/pair_3d_example.yaml
fsp 3d --threads 16 run --config configs/pair_3d_example.yaml --output runs/pair_3d
```

### Stage 3 — Strip-Scale Tiled DSM Mosaicking & Evaluation (`fsp_dsm`)

```bash
# Produce seam-free 1 m UTM DSM mosaic from overlapping geographic tiles
fsp dsm run --config configs/strip_dsm_example.yaml

# Evaluate canopy RMSE (3x median-centered gate) and full-domain W3R (CHM >= 2 m)
fsp eval \
  --generated-dsm runs/serc_strip_dsm/mosaic/dsm_utm.tif \
  --reference-dsm data/reference/SERC_GT_DSM.tif \
  --chm data/reference/SERC_CHM.tif \
  --output-root runs/eval_serc
```

---

## Recommended Forest- and Angle-Specific SGM Settings

Full machine-readable settings (top-3 candidates per stratum + presets) are provided in [`configs/recommended_sgm_settings.yaml`](configs/recommended_sgm_settings.yaml) and [`configs/recommended_sgm_settings.csv`](configs/recommended_sgm_settings.csv).

| Forest Type (Scene) | Convergence Angle | Satellite Analog | Measure | Window $W$ (px) | $P_1 / P_2$ | DART RMSE (m) | DART W3R (%) | Bootstrap Best (%) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| **Open-canopy conifer (`GPNA`)** | 10° | Pléiades (~12°) | `AD` | — | `8 / 64` | 2.96 | 75.48 | 97.90 |
| **Open-canopy conifer (`GPNA`)** | 20° | ZY-3 (~22°) | `AD` | — | `8 / 128` | 3.83 | 62.23 | 100.00 |
| **Open-canopy conifer (`GPNA`)** | 30° | GF-7 (~31°) | `NCC` | 3 | `8 / 128` | 6.17 | 47.83 | 89.35 |
| **Open-canopy conifer (`GPNA`)** | 40° | WorldView-1/3 (~38°–42°) | `AD` | — | `16 / 256` | 7.05 | 35.45 | 50.00 |
| **Closed-canopy deciduous (`SERC`)** | 10° | Pléiades (~12°) | `NCC` | 5 | `8 / 128` | 2.39 | 81.10 | 94.00 |
| **Closed-canopy deciduous (`SERC`)** | 20° | ZY-3 (~22°) | `NCC` | 3 | `8 / 128` | 2.18 | 82.76 | 78.05 |
| **Closed-canopy deciduous (`SERC`)** | 30° | GF-7 (~31°) | `NCC` | 5 | `16 / 256` | 2.41 | 79.43 | 97.95 |
| **Closed-canopy deciduous (`SERC`)** | **40°** *(Frozen WV)* | **WorldView-1/3 (~38°–42°)** | **`NCC`** | **5** | **`16 / 256`** | **2.45** | **77.00** | **99.90** |
| *Baseline preset* | *Any* | *Terrain / urban default* | *`Census`* | *5* | *`8 / 32`* | — | — | — |

> **Real WorldView-1/3 Validation (`SERC`, `NCC W=5 P1=16 P2=256` frozen from 0.16 km² DART plot):**
> - **WorldView-1 (`37.83°`, `6.50 km²` canopy):** RMSE reduced **25.91 m $\rightarrow$ 7.05 m**, W3R increased **21.2% $\rightarrow$ 43.5%**.
> - **WorldView-3 (`41.55°`, `7.91 km²` canopy):** RMSE reduced **7.42 m $\rightarrow$ 3.88 m**, W3R increased **48.6% $\rightarrow$ 56.2%**.

---

## Benchmark Datasets and Model Weights (Google Drive)

Both the **DART Forest Stereo Benchmark Dataset** and the **Deep Learning Stereo Matcher Checkpoints** are hosted on Google Drive (kept out of Git to keep the code repository lightweight):

<!-- BENCHMARK_GOOGLE_DRIVE_URL_START -->
- **Google Drive Release Root (Benchmark Dataset + Model Weights):** [https://drive.google.com/drive/folders/1s8PYjnfrd3EAGaRM2z9aM-J_fiLjg5bL?usp=sharing](https://drive.google.com/drive/folders/1s8PYjnfrd3EAGaRM2z9aM-J_fiLjg5bL?usp=sharing)
- **Model Weights Subfolder (`model_weights/`):** [https://drive.google.com/drive/folders/1brhur-k1AQFuhGFdvCTN18iIwkA9HA5d?usp=sharing](https://drive.google.com/drive/folders/1brhur-k1AQFuhGFdvCTN18iIwkA9HA5d?usp=sharing)
<!-- BENCHMARK_GOOGLE_DRIVE_URL_END -->

### 1. DART Forest Stereo Benchmark Dataset
- **All 1,470 original multi-view DART images** (`49` solar sequences $\times$ `15` views [`0°`, `±5°`, …, `±35°`] per forest from Yin et al., 2023b, with embedded RPCs).
- **784 epipolar-rectified 0.5 m stereo pairs and pixel-aligned reference disparity maps (`disp_ref.tif` + visibility masks)** derived from the **7 views (`0°`, `±10°`, `±20°`, `±30°` $\rightarrow$ 8 along-track pairs per sequence across `10°`, `20°`, `30°`, `40°` convergence angles)** evaluated in the paper, together with rectification transforms, RPCs, and airborne-lidar **1 m reference DSM, DTM, and CHM** GeoTIFFs.
- *External data note:* G-LiHT lidar is available from the [NASA G-LiHT Portal](https://glihtdata.gsfc.nasa.gov/); commercial WorldView-1/3 Stereo OR2A pairs (`1020010065A61B00`/`1020010061095E00` and `1040010078091300`/`104001007A399500`) can be licensed from Apollo Mapping / Maxar.

### 2. Deep Learning Stereo Matcher Checkpoints (`model_weights/`)
Download `<model>/weights/model.pt` from Google Drive and place into `fsp3d/dl_plugins/<model>/weights/model.pt` (`fsp3d` automatically verifies the SHA-256 digest in `plugin.json` before inference). For `foundationstereo`, also place the official `cfg.yaml` in `weights/cfg.yaml`, clone NVlabs `FoundationStereo` (`6e8806816b53`) into `vendor/FoundationStereo` (or set `FOUNDATIONSTEREO_ROOT`), and set `"right_epipolar_shift_px": 64` in `config.json` (with `"vit_size": "vits"` or `"vitl"`) for terrain-centered WorldView strips:

| Plugin | Architecture | Checkpoint Source | Expected SHA-256 |
|---|---|---|---|
| `psmnet` | PSMNet (Chang & Chen, 2018) | Google Drive `model_weights/psmnet/weights/model.pt` | `3be272b2989bc5582c7e70f20db63212bd28a4634678a440aa92770e94fe12c3` |
| `hmsm` | HMSM-Net (He et al., 2022) | Google Drive `model_weights/hmsm/weights/model.pt` | `abc726a1bdebbf4b42299939e452186e8087ff43e6de8bd374957896696d5818` |
| `igev` | IGEV-Stereo (G. Xu et al., 2023) | Google Drive `model_weights/igev/weights/model.pt` | `1c0a5eb5654468c52a84505ee8b7565f9facab4576c19fda4932d266763384b3` |
| `gmstereo` | GMStereo / UniMatch (H. Xu et al., 2023) | Google Drive `model_weights/gmstereo/weights/model.pt` | `87ae3844416a5df3e6006dd2ad4e4b212256fe8b951e122b43643d3fa7ca14cf` |
| `foundationstereo` | FoundationStereo ViT-small `11-33-40` (Wen et al., 2025) | [Official NVIDIA Release](https://drive.google.com/drive/folders/1Ei-EBaF3EQA977zdjbXdmoXE7WuyJ1ib) *(research/non-commercial)* | `8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be` |

---

## Extensibility with FoScenes and DART

FSP couples directly with [**FoScenes**](https://foscenes.3msi.net/) ([www.3msi.net/foscenes](https://www.3msi.net/foscenes)) 3D forest stand reconstructions and [**DART**](https://dart.omp.eu/) radiative-transfer multi-angular simulations: generate synthetic stereo imagery + RPCs over any target biome or sensor geometry, evaluate matching candidates with `fsp 3d` and `fsp eval`, select Pareto-optimal parameters via `fsp_dsm.evaluation.select_configuration_pareto()`, and deploy them directly to real satellite strips with `fsp dsm`.

---

## Citation and License

```bibtex
@article{wei2026fsp,
  title   = {Optimizing stereo matching for forest surface elevation retrieval using 3D radiative transfer modeling},
  author  = {Wei, Shaodong and Tan, Weiwei and Zhou, Cailin and Mkaouar, Ameni and Shean, David and Neigh, Christopher S.R. and Montesano, Paul M. and Chavanon, Eric and Wang, Yingjie and Qin, Rongjun and Yin, Tiangang},
  journal = {Remote Sensing of Environment},
  year    = {2026}
}
```

First-party FSP code (`epipolar`, `fsp3d`, `fsp_dsm`) is released under the [**MIT License**](LICENSE). The standalone C++ MGM-SIMD subprocess core (`fsp3d/native/mgm_simd/`) retains its upstream AGPL-3.0 license (`fsp3d/native/mgm_simd/LICENSE`), and vendored PyTorch model layers under `fsp3d/dl_plugins/*/vendor/` retain their upstream MIT licenses.
