# OpenSight

**OpenSight** is an educational, research-only computer vision prototype that explores retinal fundus image quality gating, OpenCV preprocessing, interpretable classical feature extraction, and uncertainty-aware research scoring for **one binary dataset label**: **Referable Diabetic Retinopathy (RDR)**.

> **Important Safety Notice**
> OpenSight is **not a diagnostic tool, screening service, or medical device**. It has not been clinically validated, must never be used to determine whether a person has an eye disease or disability, and never provides diagnoses or medical treatment advice. Dataset metrics do not establish clinical performance.

---

## Key Capabilities

- **OpenCV Retinal Quality Gate (`src/opensight/vision/quality.py`):** Isolates the circular retinal field of view (FOV), erodes the vignetted camera rim, and flags images that are blurry (resolution-normalized interior Laplacian variance), too dark or overexposed (FOV intensity and clipping ratios), or poorly framed (area coverage, circularity, aspect ratio, and centering) as unsuitable for analysis.
- **Inspectable OpenCV Preprocessing (`src/opensight/vision/preprocess.py` & `features.py`):** Generates canonical crops, green-channel CLAHE enhancements, resolution-scaled illumination normalization, and unvalidated computer-vision candidate dark/bright-region overlays alongside 38 interpretable color, texture, gradient, and morphological features.
- **Patient-Grouped Splits & Uncertainty Deferral (`src/opensight/data/` & `src/opensight/modeling/`):** Keeps all images from the same person in a single train/val/test split whenever `patient_id` is available (with an explicit warning if absent). Trains a lightweight CPU-friendly `scikit-learn` pipeline and returns **"Unable to Assess"** whenever an image fails OpenCV quality checks or falls within the configured uncertainty band (`0.35–0.65`).
- **Evaluation Module (`src/opensight/evaluation/`):** Reports confusion matrix, sensitivity, specificity, ROC-AUC, precision/NPV/F1, quality/uncertainty deferral counts, and split integrity on the held-out test split, with an interactive **Operating-Point & Uncertainty Explorer** (live ROC crosshair and sensitivity/specificity/coverage tradeoffs) and downloadable `CSV`/`JSON` research audit exports carrying explicit non-clinical disclaimers.
- **Local Web Workbench (`src/opensight/web/`):** FastAPI + lightweight HTML/CSS/JS daylight architectural interface featuring a sculptural optical overview with an interactive OpenCV split-shutter viewer, a **Sample Inspector** for configured dataset images (no personal eye photo uploads or storage), and an **Evaluation Report**.

---

## Project Structure

```text
├── config/
│   ├── default.yaml               # Default synthetic demo configuration
│   └── aptos2019.yaml             # Template config for public APTOS 2019 data
├── src/opensight/
│   ├── config.py                  # Typed YAML configuration loader & validator
│   ├── exceptions.py              # Structured domain error classes
│   ├── cli.py                     # CLI: generate-demo, train, evaluate, pipeline, serve
│   ├── data/
│   │   ├── loader.py              # Validation, ICDR binary mapping, patient-grouped splits
│   │   └── synthetic.py           # Clearly labeled synthetic fundus dataset generator
│   ├── vision/
│   │   ├── io.py                  # Strict OpenCV image loader
│   │   ├── quality.py             # Retinal FOV detection + focus/exposure/framing checks
│   │   ├── preprocess.py          # Crop, green CLAHE, illumination normalization
│   │   └── features.py            # Rim-eroded color, GLCM texture, candidate region features
│   ├── modeling/
│   │   ├── train.py               # scikit-learn training, calibration & artifact persistence
│   │   └── infer.py               # Quality gate + uncertainty band ("Unable to Assess")
│   ├── evaluation/
│   │   └── metrics.py             # Confusion matrix, sensitivity, specificity, ROC-AUC
│   └── web/
│       ├── app.py                 # FastAPI REST endpoints & static serving
│       └── static/                # HTML, CSS, and ES module JS workbench
├── tests/                         # Unit and API integration tests
└── pyproject.toml
```

---

## Setup & Quick Start (CPU-Only)

OpenSight runs on a standard CPU using Python `3.11+` (`3.12` recommended).

### 1. Create a virtual environment and install dependencies

Using `uv` (recommended):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or using standard `python3` and `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the full synthetic demo pipeline

When a public retinal dataset is not yet downloaded locally, `config/default.yaml` uses a clearly labeled local **synthetic demo dataset** (including multi-image synthetic patient IDs and deliberately blurry, dark, overexposed, and poorly framed samples):

```bash
opensight pipeline
opensight serve
```

Then open **http://127.0.0.1:8000** in your browser.

Individual CLI commands are also available:

```bash
opensight generate-demo [--overwrite]   # Generate clearly labeled synthetic demo dataset
opensight train                         # Split data, gate quality, and train classifier
opensight evaluate --split test         # Compute confusion matrix, sensitivity, specificity, ROC-AUC
opensight compare-models                # Benchmark all 4 CPU classifiers on the same patient-grouped split
opensight serve --host 127.0.0.1 --port 8000
```

### 3. Run the automated test suite

```bash
pytest -v
```

---

## Using the Public APTOS 2019 Dataset

OpenSight does **not** redistribute any third-party medical dataset. To evaluate OpenSight on de-identified public fundus photographs instead of the synthetic demo:

1. **Obtain the dataset** from the official Kaggle competition page (requires accepting the competition terms and data-use agreement):
   - **Dataset:** *APTOS 2019 Blindness Detection* (Asia Pacific Tele-Ophthalmology Society / Aravind Eye Hospital, hosted on Kaggle: `https://www.kaggle.com/competitions/aptos2019-blindness-detection`).
   - **Citation:** Karthik, Maggie, and Sohier Dane. *"APTOS 2019 Blindness Detection."* Kaggle, 2019.
   - **License & Terms:** Subject to the APTOS 2019 Kaggle competition rules (non-commercial research and educational use only; do not redistribute raw images or attempt re-identification).
2. **Organize the files locally** (do not commit raw dataset files to version control):

   ```text
   data/aptos2019/
   ├── train.csv
   └── train_images/
       ├── 000c1434d8d7.png
       └── ...
   ```

3. **Run OpenSight with the APTOS configuration template:**

   ```bash
   OPENSIGHT_CONFIG=config/aptos2019.yaml opensight train
   OPENSIGHT_CONFIG=config/aptos2019.yaml opensight evaluate --split test
   OPENSIGHT_CONFIG=config/aptos2019.yaml opensight serve
   ```

---

## Label Definitions & Data Splitting

### Single Target Label Mapping

OpenSight maps the five International Clinical Diabetic Retinopathy (ICDR) severity grades used in APTOS 2019 into a single binary research label (`referable_dr`):

| ICDR Grade | Dataset Description | Binary Label | OpenSight Research Label |
|---:|---|---:|---|
| `0` | No DR | `0` | `non_referable` |
| `1` | Mild NPDR | `0` | `non_referable` |
| `2` | Moderate NPDR | `1` | `referable_dr` |
| `3` | Severe NPDR | `1` | `referable_dr` |
| `4` | Proliferative DR | `1` | `referable_dr` |

### Patient-Grouped Splitting

- Whenever the configured `patient_id_column` is present in the labels CSV (as in the synthetic demo and patient-linked public cohorts), OpenSight assigns **every image belonging to a person to exactly one split** (`train`, `val`, or `test`) and verifies `patient_overlap_count == 0`.
- Standard public APTOS 2019 `train.csv` files do **not** include a `patient_id` column. When `patient_id` is absent, OpenSight falls back to a stratified image-level split and records an explicit warning in the training metadata, CLI output, and Evaluation View noting that same-person separation cannot be guaranteed without patient IDs.

---

## Configuration & Error Handling

All paths, label mappings, split ratios, OpenCV quality thresholds, model hyperparameters, and uncertainty bounds (`0.35–0.65`) live in YAML configuration (`config/default.yaml` or `config/aptos2019.yaml`), selectable via `--config` or the `OPENSIGHT_CONFIG` environment variable.

OpenSight surfaces explicit, structured errors across CLI and REST endpoints for:
- **Missing data** (missing CSV, missing image directory, missing image IDs)
- **Unsupported file formats** (any extension outside `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`)
- **Unreadable or corrupt image files**
- **Failed OpenCV image-quality checks** (flagged as `Unable to Assess` with specific focus, exposure, and framing diagnostics)

---

## Limitations & What OpenSight Cannot Be Used For

- **Not for clinical or personal medical use:** OpenSight is strictly an educational research prototype and is **not** a medical device, screening service, or clinical decision-support system.
- **No diagnosis or treatment advice:** A high research score is not a diagnosis, and a low research score does not rule out diabetic retinopathy or any other eye condition.
- **Single-label scope:** OpenSight only explores one binary dataset label (`referable_dr`) and cannot assess glaucoma, age-related macular degeneration, cataracts, visual acuity, or general eye health.
- **Synthetic demo limitations:** Results on the locally generated synthetic dataset demonstrate software behavior and OpenCV pipeline mechanics only; they carry zero clinical or biological meaning.
- **Classical CV feature limits:** Handcrafted OpenCV color, texture, and unvalidated candidate-region features do not match clinically validated deep-learning screening systems and are sensitive to camera models, pupil dilation, lighting, and demographic shifts.
- **No personal image collection:** OpenSight intentionally omits personal photo upload/storage and operates only on configured, de-identified datasets.
