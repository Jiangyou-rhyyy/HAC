#!/usr/bin/env bash

: <<'HAC_CONFIG'
# Runtime and batch sampling
workers: 4
pin_memory: true
deterministic: 1
seed: 2025
in_channels: 1
num_classes: 2
labeled_bs: 2
batch_size: 4
flag_sampling_based_on_lb: false
background_class: 0

# Segmentation optimizer and EMA
base_lr: 0.01
momentum: 0.9
weight_decay: 0.0001
poly: true
poly_power: 0.9
ema_decay: 0.99

# Initial augmentation difficulty
a_mag_warmup: 0.5
a_num_warmup: 0.5
a_span_warmup: 0.1

# Consistency and pseudo-label losses
consistency_warmup_weight: 0.1
consistency_weight: 1.0
pseudo_threshold: 0.8
use_entropy_filter: false
entropy_threshold: 0.05
entropy_eps: 1.0e-06
pseudo_ignore_index: -100
ce_loss_weight: 0.5
dice_loss_weight: 0.5
lambda_u_min: 0.05
use_reliability_weight: true
reliability_power: 1.0

# G2PC
gram_in_channels: 16
gram_proj_dim: 128
gram_eps: 1.0e-06
gram_detach_teacher: true
gram_detach_entropy_weight: true
gram_entropy_tau: 1.0
hard_voxel_ratio: 0.5
target_area_var_min: 1.0e-06
lambda_area: 1.0
lambda_proj_warm: 1.0
lambda_gram: 1.0

# RDC
rl_lr: 0.0001
rl_beta1: 0.9
rl_beta2: 0.999
rl_optimizer_eps: 1.0e-08
rl_weight_decay: 0.0
rl_state_dim: 8
rl_action_dim: 3
rl_hidden_dim: 32
rl_window_size: 100
rl_action_std: 0.1
delta_scale_mag: 0.05
delta_scale_num: 0.05
delta_scale_span: 0.05
rl_reward_w1: 1.0
rl_reward_w2: 1.0
rl_reward_w3: 1.0
rl_reward_w4: 1.0
rl_eps: 1.0e-06
rl_log_prob_eps: 1.0e-08
rl_reward_alpha: 0.9

# Device and evaluation split
gpu: 0
test_split: test
HAC_CONFIG
