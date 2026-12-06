#!/usr/bin/env bash
set -euo pipefail

: <<'HAC_CONFIG'
dataset: brats2019
labeled_num: 50
max_samples: 250
patch_size: [96, 96, 96]
test_stride: [16, 16, 16]
validation_split: val
test_interval_ep: 1
normalize: minmax
random_scale: true
max_iterations: 30000
warmup_iters: 4000
cons_rampup_iters: 4000
gram_rampup_iters: 4000
lambda_u: 0.1
pseudo_linear_ramp: true
dice_valid_images_only: true
fusion_filter: 3
fusion_weight: 0.7
data_dir: data
list_dir: .
HAC_CONFIG

repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec "${PYTHON:-python}" "$repo/train.py" --cfg "$0" "$@"
