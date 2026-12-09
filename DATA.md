# Data Access and Preparation

NSPrivacy uses derived tabular inputs. Raw datasets are not redistributed in this repository.

## CIC-IDS2017

Obtain CIC-IDS2017 from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).

Use the eight weekday MachineLearningCVE CSV files. Run the [raw-data preparation stage](REPRODUCIBILITY.md) directly on the distributed files. It verifies their SHA-256 hashes, groups the attack labels, excludes Heartbleed and removes duplicate labeled rows. The resulting train, validation and test partitions have 2,017,880, 252,235 and 252,236 flows. The benchmark retains source-row indices to align the transport fields and checks the three prepared file hashes.

## MIMIC-IV

Obtain MIMIC-IV from [PhysioNet](https://physionet.org/content/mimiciv/) and complete its credentialing and data-use requirements.

The manuscript cohort uses adult patients from their first ICU admission, requires an ICU stay of at least 48 hours, uses measurements from the first 24 hours, and predicts in-hospital mortality from 29 clinical variables. Construct the cohort according to the manuscript protocol before using the generic tabular preprocessor.

## Generic derived CSV for private gradient training

The input to `prepare_tabular.py` must contain:

- one row per example;
- numeric feature columns;
- one label column selected with `--label-column`;
- no identifiers or free-text fields intended only for record linkage.

Example:

```bash
python NSPrivacy/experiments/prepare_tabular.py \
  --csv path/to/derived_table.csv \
  --label-column label \
  --output prepared/data.npz \
  --seed 42
```

The generated NPZ file contains `x_train`, `y_train`, `x_val`, `y_val`, `x_test`, `y_test`, class weights, and preprocessing metadata.
