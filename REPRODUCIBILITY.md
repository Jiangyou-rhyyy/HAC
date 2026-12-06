# Reproduction notes

## Training profiles

The `HAC_CONFIG` block in each training script defines its settings. The [shared command file](scripts/experiment_defaults.sh) defines defaults for all six profiles.

| Profile | Labeled / train | Steps | Warm-up | KL and G2PC ramps | Pseudo-label weight | Validation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `la_5` | 4 / 80 | 15,000 | 2,000 | 500 | 1.0 | Test, every epoch |
| `la_10` | 8 / 80 | 15,000 | 2,000 | 500 | 1.0 | Test, every epoch |
| `pancreas_10` | 6 / 62 | 15,000 | 2,000 | 2,000 | 0.5 | Test, every 30 epochs |
| `pancreas_20` | 12 / 62 | 15,000 | 2,000 | 2,000 | 0.5 | Test, every 30 epochs |
| `brats_10` | 25 / 250 | 30,000 | 4,000 | 4,000 | 0.1 with linear ramp | Val, every epoch |
| `brats_20` | 50 / 250 | 30,000 | 4,000 | 4,000 | 0.1 with linear ramp | Val, every epoch |

All profiles use a single-channel, binary V-Net. SGD uses a learning rate of 0.01, momentum of 0.9, and weight decay of 0.0001. The seed is 2025, each batch includes two labeled and two unlabeled samples, and the RDC window spans 100 steps. The EMA teacher follows the detail-preserving student (DPS).

Training combines supervised and pseudo-label losses with symmetric two-student KL. The warm-up stage trains the projection with a decorrelation loss to establish the target G2PC geometry. KL sums the two directions with equal weight and averages over batch, class, and spatial dimensions. Images without accepted pseudo-labels contribute zero. LA 10% and BraTS average pseudo-label Dice over images with accepted labels. LA 5% and Pancreas average it over all images.

Weak and strong views share a crop. Pancreas and BraTS apply image-only scaling in their augmentation pipeline. Fusion uses the appearance-invariant student (AIS) for the smoothed structure and DPS for the residual detail.

## Checkpoint evaluation

The [checkpoint manifest](checkpoints/manifest.csv) gives filenames, byte sizes, and SHA-256 checksums. Pancreas 10% accepts compatible checkpoints supplied by the evaluator. The LA checkpoint results correspond to the supplied weights. Retraining LA with the released symmetric KL objective may yield different results.

Re-fusing the supplied probability caches reproduced all four metrics per case for the five runs below. Values are based on the supplied split lists. Pancreas has 18 available test cases, and Table 1 describes 20. Table 1 also reports 91.41% Dice for LA 10% and 4.86 HD95 for Pancreas 20%.

| Run | Cases | Dice (%) | Jaccard (%) | HD95 | ASD |
| --- | ---: | ---: | ---: | ---: | ---: |
| LA 5% | 20 | 90.2809 | 82.3573 | 6.8882 | 2.0328 |
| LA 10% | 20 | 91.4017 | 84.2132 | 5.4619 | 1.6254 |
| Pancreas 20% | 18 | 84.2344 | 72.9463 | 4.8651 | 1.5643 |
| BraTS-2019 10% | 60 | 86.1960 | 77.0764 | 7.9552 | 2.0790 |
| BraTS-2019 20% | 60 | 87.0956 | 78.2630 | 7.0543 | 1.8937 |

Surface distances are measured in voxels. When either mask has an empty foreground, the undefined distances are written as JSON null and omitted from the distance averages.

## Runtime checks

- Six profiles resolved their local dataset paths and splits. Training counts were 80, 62, and 250 for LA, Pancreas, and BraTS-2019.
- Four CPU optimizer steps per profile covered warm-up, RDC policy updates, G2PC, checkpoint writing, and fused evaluation with synthetic volumes.
- All 15 supplied checkpoints loaded strictly and produced finite logits and features. Native-patch sliding-window inference and fusion ran on one real case from each dataset.
- Unit tests exercise symmetric KL, its gradients, rejected pseudo-label batches, and duplicate H5 references. Python syntax, module imports, Bash script syntax, and Windows multi-worker loading were checked.
- Full training schedules and all-case inference from weights require separate runtime verification. The checks above ran without CUDA.
