# Evidence behind the reviewer check

Run `python verify_results.py` at the repository root to compare the reconstructed measurements with the [manuscript snapshot](MANUSCRIPT_RESULTS.md).

| File | Contents and scope |
|---|---|
| `fits.jsonl` | One aggregate record per method, budget and seed, including 105 Table III fits and 10 additional PATE fits for Table VI. Each confusion matrix uses true labels as rows and predictions as columns. Axis order is Benign, Botnet, Brute Force, DDoS, DoS, Infiltration, PortScan, Web Attack. Macro-AUROC and MIA AUC are recorded ranking metrics. Confusion matrices suffice to recompute balanced accuracy, class recall and macro-F1. |
| `sensitivity.csv` | Five fits for each of the 18 plotted parameter settings. The selected value of each sweep uses the full NSPrivacy configuration. |
| `cost.csv` | Original per-fit CPU profiling measurements. Memory uses decimal GB. The latency is a median over 25 batches within each fit and is averaged across fits. Tree ensemble sizes come from the profiled configurations. |
| `count_accounting.json` | Recorded disjoint-partition privacy bounds at ε = 0.114. Their maximum is the per-fit bound displayed through synthetic training in Figure 3(b). |
| [Training steps](../test_training_steps.csv) | Six observations per student fit with balanced accuracy, MIA AUC and mean representation dispersion. |
| [Release comparison](../test_fit_metrics.csv) | Held-out balanced accuracy for manuscript releases and separately generated releases of NSPrivacy and Tab-PE. |

The verification used all eight raw input SHA-256 hashes and the three prepared-array hashes. The private-gradient baselines and MLP were scored again from the archived fitted networks. For PATE the student forests were refitted on the archived noisy query labels. Random forest and XGBoost were retrained. For Tab-PE the downstream forests were refitted on the archived upstream synthetic records. Final decisions used the saved study protocol. The five full NSPrivacy students at each budget, the four ablations, and the 90 sensitivity fits were retrained on the corresponding private releases.

The cost measurements describe the archived profiling configurations. The patient-level clinical records and the original clinical training logs are outside this evidence set.
