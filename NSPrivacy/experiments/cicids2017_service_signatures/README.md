# CIC-IDS2017 service-signature experiment

For the current CIC-IDS2017 test experiment, see the [training and evaluation commands](TEST_REPRODUCTION.md) and [test results](TEST_RESULTS.md).

A service-specific correction to a privately distilled NSPrivacy student achieved **97.49% ± 0.10% validation balanced accuracy** over five fits at a per-fit budget of ε ≤ 0.114 and δ = 0. These validation measurements document development of the CIC-IDS2017 count-release classifier. The result is exploratory: the validation split informed feature and model selection across 12 corrections. The current manuscript reports a separate, previously inspected test split.

| Five-seed validation metric | Earlier calibrated student | Service-specific correction |
| --- | ---: | ---: |
| Balanced accuracy | 95.95% ± 0.31% | 97.49% ± 0.10% |
| Macro-F1 | 0.642 | 0.622 |
| Macro one-vs-rest AUROC | 0.9956 | 0.9977 |
| Output-based membership inference AUC | 0.5000 | 0.4992 |
| Benign recall | 95.32% | 92.38% |
| Web Attack recall | 86.07% | 93.83% |

Seeds 42, 123, 456, 789, and 1024 obtained 97.36%, 97.59%, 97.52%, 97.57%, and 97.41% balanced accuracy. The standard deviation is across fits evaluated on the same 252,235 validation flows. Infiltration has four examples on this split. Mean recall across the other seven classes reached 97.13%.

The full [summary](validation/validation_summary.csv) and [per-seed measurements](validation/all_validation_per_seed.csv) include all 12 alternatives and the previous calibrated comparator. The selected row is labeled `service_2048`. The membership metric is an empirical logistic audit of probability outputs. PUE requires a separate audit-evidence input and was left unscored.

## Matched privacy budgets

We fixed the selected `service_2048` rule, input fields, seeds, synthetic training schedule and validation flows before running the ε = 1 comparison. The budget changes count noise and the corresponding noise-scale term in the base estimator. Each model used 1,200 synthetic training updates. The table reports mean ± sample standard deviation across the five fits.

| Per-fit budget | Balanced accuracy (%) | Macro-F1 | Macro AUROC | Output-based MIA AUC |
| --- | ---: | ---: | ---: | ---: |
| ε ≤ 0.114 | 97.491 ± 0.099 | 0.6221 ± 0.0074 | 0.99765 ± 0.00014 | 0.4992 ± 0.0037 |
| ε ≤ 1 | 98.238 ± 0.174 | 0.6502 ± 0.0009 | 0.99861 ± 0.00011 | 0.4994 ± 0.0021 |

Both rows use δ = 0 for a single fitted mechanism under prepared-flow adjacency. The ε = 1 run allocates one quarter of the budget to each common-class table, one half to each rare-class pair table, and fractions 94/114 and 20/114 to the two calibration releases. Disjoint partitions and conservative geometric rounding give a maximum of 0.9999834 per fit. Validation-informed method selection, metric release, and composition across multiple fits are outside this bound.

Download the [full-precision summaries](validation/matched_budget_summary.csv), [per-seed metrics and class recalls](validation/matched_budget_per_seed.csv), [confusion matrices](validation/matched_confusion_matrices.json), and [ε = 1 run configuration and input hashes](validation/epsilon_1_config.json). The [run logs](run_logs/) contain the ε = 1 training and checkpoint replay output and the archived ε = 0.114 base, routed evaluation and routed replay output. Logs record seed-level progress. The ε = 1 replay recomputed the metrics and checked each confusion matrix against the saved counts. All five ε = 1 fits exceeded 97.89% on validation. An independent test evaluation is needed to compare against the manuscript's test result.

After preparing both inputs with the commands below, run the matched classifier from this directory. Each new training run requires an unused output directory.

```bash
python run_matched_budget.py --epsilon 1 --output runs/epsilon_1
python run_matched_budget.py --epsilon 1 --output runs/epsilon_1 --verify
python run_matched_budget.py --epsilon 0.114 --output runs/epsilon_0114
```

## Model and privacy unit

The base student uses seven flow fields and learns from synthetic examples generated from private count tables. A stable hash of source-row ID partitions the prepared training set into disjoint model-training and calibration subsets. On calibration flows, destination port nominates Brute Force for FTP/SSH, Web Attack for HTTP/HTTPS, and Botnet otherwise. Two-direction TCP window signatures provide evidence for Botnet. Packet-length signatures provide evidence for Brute Force and Web Attack. Two additional input fields are the backward initial TCP window and minimum forward packet length. The corrected classifier retains the base prediction unless the privatized class-normalized counts support a change. Source-row IDs serve only to reconstruct dataset partitions.

For one fixed fit, adjacency is adding or removing one labeled **prepared flow** with stable partition membership. In calibration each flow changes at most one service/class/signature bucket and one class total. The two geometric-noise releases have individual budgets bounded by 0.094 and 0.020. The base training mechanism on its disjoint subset has a bound of 0.114. Parallel composition bounds the fixed classifier by ε ≤ 0.114, δ = 0. This accounting excludes dataset preparation, validation-based selection, publication of evaluation metrics, and joint release of multiple fits.

## Reproduce from the eight weekday CSVs

Obtain the CIC-IDS2017 MachineLearningCSV files following [DATA.md](../../../DATA.md). The commands below run from this experiment directory, using Python 3.12. The experiment has its own dependency versions.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_seven.py /path/to/MachineLearningCSV cic7.npz
python prepare_transport.py --raw /path/to/MachineLearningCSV
python train_base.py --out base
python routed_model.py
```

The preparation script deduplicates original labeled rows, excludes Heartbleed, and constructs a stratified eight-class split with 2,017,880 training, 252,235 validation, and 252,236 test flows. It retains the source-row indices required to align supplemental fields. The generic tabular NPZ uses a different schema. The model evaluation reads training and validation arrays. Results for the selected classifier and its two routed alternatives appear in `routed_results/per_seed.csv`.

For the other nine corrections and a summary of a fresh run:

```bash
python transport_model.py
python service_model.py
python signature_model.py
python summarize.py
```

Public seeds control the reproducible parts of each neural fit. Privacy noise comes from the operating system, so new fits can produce different measurements. To replay your own saved routed outputs with their checkpoints and count tables in place, run `python routed_model.py --verify`. Code and aggregate measurements are distributed here. Raw benchmark inputs and fitted model artifacts are generated locally.
