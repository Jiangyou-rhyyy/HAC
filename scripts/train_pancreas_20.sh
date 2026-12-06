#!/usr/bin/env bash
set -euo pipefail

: <<'HAC_CONFIG'
dataset: pancreas
labeled_num: 12
max_samples: 62
patch_size: [96, 96, 96]
test_stride: [16, 16, 16]
validation_split: test
test_interval_ep: 30
normalize: none
random_scale: true
max_iterations: 15000
warmup_iters: 2000
cons_rampup_iters: 2000
gram_rampup_iters: 2000
lambda_u: 0.5
pseudo_linear_ramp: false
dice_valid_images_only: false
fusion_filter: 50
fusion_weight: 2.0
data_dir: data
list_dir: data_lists-20/pancreas
HAC_CONFIG

repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec "${PYTHON:-python}" "$repo/train.py" --cfg "$0" "$@"
