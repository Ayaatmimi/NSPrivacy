# Reviewer guide

## Check the reported CIC-IDS2017 numbers

From the root of a clean checkout, run the following with Python 3.12. The check uses the Python standard library and the checked-in aggregate records.

```bash
python verify_results.py
python verify_results.py --print
```

| Manuscript item | What can be checked |
|---|---|
| Tables III–IV | Five test confusion matrices per method and budget give balanced accuracy, its sample SD, macro-F1 and every class recall. Macro-AUROC and MIA AUC are averaged from recorded per-fit scores. |
| Figure 2 | The signed changes use unrounded five-fit means at ε = 0.114 minus those at ε = 1.0. |
| Tables VI–VII | Five MIA AUC values per method and budget. The empirical privacy component is computed for each fit before averaging. All fits receive zero audit credit. |
| Table VIII and Figure 3 | Matched students share the same private releases and lookup. The three policy controls and mask adaptation are individually changed. The training log covers six checkpoints. The CIC privacy bound is fixed after release and is recorded in the release manifest. |
| Figure 4 | Eighteen one-parameter settings and five seeds per setting. The common selected configuration has three entries, one per panel. |
| Table IX | Per-fit training seconds, peak resident memory and median inference latency for batches of 256. These timings apply to the configurations that were profiled, including the compact 584-parameter baselines and local Tab-PE implementation. |
| Table V | The clinical results are transcribed in [the MIMIC-IV record](NSPrivacy/reported_results/MIMIC_IV_RESULTS.md). The original cohort extraction, five clinical run records, membership-attack outputs and bootstrap inputs were unavailable for independent replay. |

The [reconstructed tables](NSPrivacy/experiments/cicids2017_service_signatures/evidence/MANUSCRIPT_RESULTS.md) use 252,236 held-out CIC-IDS2017 flows. Configuration development also inspected this split. The five-fit SD measures variation across runs on those flows. Only three distinct test flows belong to Infiltration.

## Train from the CIC-IDS2017 weekday CSVs

Use Bash on Linux, Python 3.12, Git, and the eight original MachineLearningCVE CSVs from [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). Use a new work directory per independent set of releases. Run these commands from the repository root.

```bash
python3.12 -m venv .venv-cic
source .venv-cic/bin/activate
src=NSPrivacy/experiments/cicids2017_service_signatures
python -m pip install -r "$src/baselines/requirements.txt" -r "$src/tabpe/requirements.txt"
export RAW=/absolute/path/to/MachineLearningCVE
export WORK=/absolute/path/to/new-experiment
bash run_cicids.sh prepare
bash run_cicids.sh nsprivacy
bash run_cicids.sh ablations
bash run_cicids.sh sensitivity
bash run_cicids.sh baselines
bash run_cicids.sh tabpe
python verify_results.py --runs "$WORK"
```

Preparation verifies the eight raw SHA-256 hashes, rebuilds train, validation and test arrays and verifies the three prepared hashes. After preparation, each training stage can be run separately. Ablations and sensitivity require the ε = 0.114 release from the NSPrivacy stage. The local comparison prints the completed seed count for all 21 Table III rows. Each complete row shows the local mean, sample SD and signed difference from the manuscript. Stage logs are written under `$WORK/logs/`. Full-model logs identify the test split, seed, checkpoint, confusion matrix and distance from the fitted checkpoint. The fitted class tables and synthetic records stay in the work directory.

Each new private release draws independent noise. A reviewer can repeat the training protocol from raw flows and compare variation across fits. Exact retraining of the manuscript students or forests requires the original per-fit private releases or synthetic tables. The public repository distributes aggregate evidence. For a measured comparison of manuscript and independently generated releases, see [test results](NSPrivacy/experiments/cicids2017_service_signatures/TEST_RESULTS.md). See also [individual commands](NSPrivacy/experiments/cicids2017_service_signatures/TEST_REPRODUCTION.md).

The gradient baselines use the study's tabular implementations with 38 encoded inputs and 32 hidden units. The PATE adaptation trains a forest on privately labeled synthetic queries. The ten-teacher setting also supplies the additional MIA row in Table VI. The current Tab-PE comparison uses the pinned Microsoft DPSDA generator and a downstream 150-tree forest. The CIC-IDS2017 values are measurements from this study.

## MIMIC-IV

Access to MIMIC-IV requires PhysioNet credentialing. Table V reports mortality prediction for the first adult ICU stay, using the first 24 hours of measurements. A clinical replication requires the cohort query, feature definitions, subject split, original training configuration and outcome construction. The public gradient trainer can operate on an authorized derived cohort. Its defaults alone do not reconstruct Table V.

The trainer writes ordinary accuracy, binary AUROC and a per-fit RDP audit record. With five genuine local records in `seed_<seed>/run_record.json`, the command below recomputes privacy expenditure from the sampling rate, noise multiplier and completed updates, then reports mean accuracy and AUROC. It does not verify cohort identity, the bootstrap interval or the membership attack.

```bash
python3.12 -m venv .venv-clinical
source .venv-clinical/bin/activate
python -m pip install -r NSPrivacy/dp_pipeline/requirements.txt
python NSPrivacy/experiments/summarize_mimic.py /path/to/five-clinical-runs
```

The generic trainer's accountant covers its private gradient updates conditional on fixed inputs and training choices. If preprocessing or class weights use protected data, their privacy cost requires separate accounting. Keep patient records and individual predictions in the authorized clinical environment.

## Software checks

With the clinical training dependencies installed, run these checks from the repository root.

```bash
python NSPrivacy/dp_pipeline/smoke_test.py
(cd NSPrivacy/dp_pipeline && python -m unittest -v test_core.py)
(cd NSPrivacy/experiments && python -m unittest -v test_experiments.py)
```
