<h1 align="center">
  Human-Inspired Asymmetric Collaboration for<br>
  Dual-Student Semi-Supervised Medical Image Segmentation
</h1>

<p align="center">AAAI 2027</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.18133"><img alt="arXiv paper" src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white"></a>&nbsp;
  <a href="https://github.com/Jiangyou-rhyyy/HAC/releases/tag/checkpoints-v1"><img alt="Download pretrained checkpoints" src="https://img.shields.io/badge/Weights-Download-276B72?style=flat-square&amp;logo=pytorch&amp;logoColor=white"></a>&nbsp;
  <a href="https://github.com/Jiangyou-rhyyy/HAC/archive/refs/heads/main.zip"><img alt="Download code ZIP" src="https://img.shields.io/badge/Download-Code%20ZIP-3D5385?style=flat-square&amp;logo=github&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#training-strategy">Demo</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#checkpoints">Checkpoints</a>
</p>

<p align="center">
  <img src="assets/hac-framework.png" alt="HAC architecture showing adaptive augmentation, Gramian geometry preservation, and structure–detail fusion">
</p>

<p>
  <em>Figure 2. Overview of HAC. After warm-up, RDC uses training feedback to adjust the difficulty of strong augmentation for each window. At each iteration, G2PC preserves the target geometry of AIS (a), DPS (d), and the EMA teacher (t) by constraining volume and pairwise areas. At inference, the two students’ predictions are fused.</em>
  <a href="https://arxiv.org/pdf/2610.18133v1#page=3">View in paper</a>
</p>

<a name="method"></a>

## 🧩 Method

HAC pairs a **detail-preserving student (DPS)** trained on weakly augmented volumes with an **appearance-invariant student (AIS)** trained on stronger views. An EMA teacher supervises both students.

| Component | Role |
| --- | --- |
| [Reinforcement-guided Difficulty Calibration](methods/rdc.py) | Adjusts strong augmentation using training feedback. |
| [Gramian Geometry Preservation Constraint](methods/g2pc.py) | Preserves the distinct feature relationships of the students and teacher. |
| [Structure–detail fusion](methods/fusion.py) | Combines the AIS structure with the DPS detail residual at inference. |

<a name="training-strategy"></a>

### 🎬 Training strategy

As shown in the animation below, warm-up establishes the reference geometry for the two students and the EMA teacher. During fine-tuning, RDC adjusts strong augmentation while G2PC preserves that geometry.

<p align="center">
  <a href="assets/training-strategy.mp4">
    <img src="assets/training-strategy.gif" width="800" alt="HAC training animation showing warm-up and fine-tuning">
  </a>
</p>

<a name="results"></a>

## 📊 Results

HAC results from Table 1. Dice and Jaccard are reported as percentages. Evaluation coverage and checkpoint results are documented in the [reproduction notes](REPRODUCIBILITY.md).

| Dataset | Labeled | Dice ↑ | Jaccard ↑ | HD95 ↓ |
| --- | ---: | ---: | ---: | ---: |
| LA | 5% | **90.28** | 82.36 | 6.89 |
| LA | 10% | **91.41** | 84.21 | 5.46 |
| Pancreas | 10% | **81.14** | 68.86 | 9.52 |
| Pancreas | 20% | **84.23** | 72.95 | 4.86 |
| BraTS-2019 | 10% | **86.20** | 77.08 | 7.96 |
| BraTS-2019 | 20% | **87.10** | 78.26 | 7.05 |

<a name="installation"></a>

## ⚙️ Installation

Use Python 3.10 or newer. Install PyTorch for your hardware, then install the dependencies and run the unit tests.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The profiles default to CUDA device 0. Use `--gpu 1` to select a different device or `--gpu -1` for a CPU check.

<a name="data-preparation"></a>

## 🗂️ Data preparation

Use the original case lists in their original order. Pass the dataset root with `--data-root`. The H5 options `--data-dir` and `--list-dir` accept absolute paths or paths relative to that root.

| Dataset | Expected layout | Labeled cases |
| --- | --- | --- |
| LA | `train.list`, `test.list`, and `<split>/<case>/{image,label}.nii.gz` | First 4 or 8 entries in `train.list` |
| Pancreas | `data/<case>.h5` and `data_lists-<ratio>/pancreas/{train_lab,train_unlab,test}.txt` | 6 or 12 entries in `train_lab.txt` |
| BraTS-2019 | `data/<case>.h5` and `{train,val,test}.txt` | First 25 or 50 entries in `train.txt` |

H5 volumes contain `image` and `label` arrays. BraTS-2019 uses FLAIR and binary whole-tumor labels. Use `--data-dir data/data` if the BraTS H5 files are nested one directory deeper.

<details>
<summary>🧪 Prepare Pancreas H5 volumes</summary>

Use the original `Pancreas-CT` DICOM and `Pancreas-CT-Label` folders with the matching case lists.

```bash
python datasets/prepare_pancreas.py --root_path "$PANCREAS_ROOT" \
  --list-dir "$PANCREAS_ROOT/data_lists-20/pancreas"
```

</details>

<a name="training"></a>

## 🧠 Training

Set `LA_ROOT`, `PANCREAS_ROOT`, and `BRATS_ROOT` to your local dataset roots.

```bash
bash scripts/train_la_5.sh --data-root "$LA_ROOT"
bash scripts/train_la_10.sh --data-root "$LA_ROOT"

bash scripts/train_pancreas_10.sh --data-root "$PANCREAS_ROOT"
bash scripts/train_pancreas_20.sh --data-root "$PANCREAS_ROOT"

bash scripts/train_brats_10.sh --data-root "$BRATS_ROOT"
bash scripts/train_brats_20.sh --data-root "$BRATS_ROOT"
```

The `HAC_CONFIG` block in each training script overrides the [shared defaults](scripts/experiment_defaults.sh). Training and evaluation read the same profile. You can also run `python train.py --cfg la_5 --data-root "$LA_ROOT"` directly. `--cfg` accepts a profile name, a training script path, or a custom YAML file.

The trainer writes `best_student1.pth`, `best_student2.pth`, and `best_teacher.pth` to `runs/<profile>/`. Set `--output-dir` to choose another location.

<a name="evaluation"></a>

## 📏 Evaluation

Supply the DPS checkpoint first and the AIS checkpoint second for fused evaluation.

```bash
bash scripts/test.sh --cfg la_5 --data-root "$LA_ROOT" \
  --students checkpoints/la_5/best_student1.pth checkpoints/la_5/best_student2.pth
```

| Profile | Dataset root | Checkpoint directory |
| --- | --- | --- |
| `la_5` | `LA_ROOT` | `checkpoints/la_5` |
| `la_10` | `LA_ROOT` | `checkpoints/la_10` |
| `pancreas_10` | `PANCREAS_ROOT` | `runs/pancreas_10` or your checkpoint directory |
| `pancreas_20` | `PANCREAS_ROOT` | `checkpoints/pancreas_20` |
| `brats_10` | `BRATS_ROOT` | `checkpoints/brats_10` |
| `brats_20` | `BRATS_ROOT` | `checkpoints/brats_20` |

Use `--ckpt PATH` for single-model evaluation, `--save-dir PATH` to save predictions and per-case metrics, and `--max-cases 1` for a quick check. `python test.py` accepts the same arguments. Distances are reported in voxels.

<a name="checkpoints"></a>

## 💾 Checkpoints

Download the ZIP for your profile from [HAC Pretrained Checkpoints](https://github.com/Jiangyou-rhyyy/HAC/releases/tag/checkpoints-v1) and extract it at the repository root. Each archive contains both student checkpoints and the EMA teacher. See the [checkpoint manifest](checkpoints/manifest.csv) for file sizes and SHA-256 checksums. For Pancreas 10%, supply compatible checkpoints.

<a name="citation-and-acknowledgements"></a>

## 📚 Citation and acknowledgements

Author names, affiliations, and BibTeX will be added when the public citation record is available. HAC uses the V-Net backbone and evaluates established LA, NIH Pancreas, and BraTS-2019 benchmarks.
