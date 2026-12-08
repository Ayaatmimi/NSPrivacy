# CIC-IDS2017 held-out test verification

Balanced accuracy is reported as mean ± sample SD (percentage points) across five fits on the same 252,236 flows. For each budget the shared trial IDs are 42, 123, 456, 789 and 1024.

| Method | ε | Fits on the manuscript releases | Fresh private releases |
|---|---:|---:|---:|
| NSPrivacy | 1.0 | 98.24 ± 0.20 | 98.21 ± 0.17 |
| Tab-PE + RF | 1.0 | 93.22 ± 3.23 | 92.13 ± 2.42 |
| NSPrivacy | 0.114 | 97.44 ± 0.04 | 97.46 ± 0.07 |
| Tab-PE + RF | 0.114 | 91.90 ± 1.62 | 89.62 ± 3.92 |

The manuscript cohort retrains the student from initialization on its saved noisy tables and refits each forest on its saved synthetic records. All ten full student checkpoints match exactly, and all ten forest fits recover the archived validation choices and test confusion matrices. The fresh cohort reruns the private mechanisms from the prepared training flows. The synthetic-training and forest seeds are the same across cohorts. Privacy noise is sampled independently.

## Student training and ablations

| Update | Mean balanced accuracy at ε = 0.114 (%) |
|---:|---:|
| 0 | 35.3099 |
| 120 | 96.4178 |
| 240 | 97.3934 |
| 600 | 97.4248 |
| 900 | 97.3950 |
| 1,200 | 97.4412 |

| Matched setting at update 1,200 | Balanced accuracy (%) | MIA AUC | Dispersion |
|---|---:|---:|---:|
| NSPrivacy | 97.4412 | 0.4959 | 0.6436 |
| Mask fixed to one | 97.4369 | 0.4954 | 0.6760 |
| Perturbation disabled | 97.4432 | 0.4961 | 0.6440 |
| Norm penalty disabled | 97.4599 | 0.4959 | 0.6576 |
| Mask frozen at initialization | 97.4940 | 0.4977 | 0.5712 |

Every ablation reuses the corresponding private tables, signature lookup, synthetic seed and test flows. On this split the two highest ablation means occur with a frozen mask and with the norm penalty disabled. These individual removals do not measure the joint effect of the policy modules.

## Tab-PE class recalls

Mean class recalls are fractions, in the manuscript column order. The downstream forest is fitted on the upstream generator’s saved synthetic data.

| ε | Benign | DoS | DDoS | PortScan | Brute Force | Botnet | Web Attack | Infiltration | BA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.6883 | 0.9945 | 0.9985 | 0.9881 | 1.0000 | 0.9528 | 0.9684 | 0.8667 | 0.9322 |
| 0.114 | 0.5450 | 0.9832 | 0.9985 | 0.9827 | 0.9954 | 0.9200 | 0.9274 | 1.0000 | 0.9190 |

[Run commands](TEST_REPRODUCTION.md) · [Per-fit test balanced accuracy](test_fit_metrics.csv) · [Matched student training trajectory](test_training_steps.csv)
