#!/usr/bin/env bash
set -euo pipefail

: <<'HAC_CONFIG'
dataset: la
labeled_num: 4
max_samples: 80
patch_size: [112, 112, 80]
test_stride: [18, 18, 4]
validation_split: test
test_interval_ep: 1
normalize: minmax
random_scale: false
max_iterations: 15000
warmup_iters: 2000
cons_rampup_iters: 500
gram_rampup_iters: 500
lambda_u: 1.0
pseudo_linear_ramp: false
dice_valid_images_only: false
fusion_filter: 5
fusion_weight: 0.01
HAC_CONFIG

repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec "${PYTHON:-python}" "$repo/train.py" --cfg "$0" "$@"
