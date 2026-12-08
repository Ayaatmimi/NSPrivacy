# Reproduce CIC-IDS2017 test results

The test partition contains 252,236 flows. The existing service classifier runner prints validation scores on 252,235 other flows. Use the test commands below for Table III, Table VIII and Figure 3. Balanced accuracy is the unweighted mean of eight class recalls. Each trial has its own private count releases and a public seed for synthetic training. The five seeds are 42, 123, 456, 789 and 1024.

## Prepare the data once

Run in Bash with Python 3.12 and the eight original MachineLearningCVE weekday CSV files. Set RAW to their absolute directory and WORK to a new experiment directory. Start at the repository root.

```bash
set -euo pipefail
SRC="$PWD/NSPrivacy/experiments/cicids2017_service_signatures"
export RAW=/absolute/path/to/MachineLearningCVE
export WORK=/absolute/path/to/experiment
export TABPE_WORK="$WORK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
python -m pip install -r "$SRC/requirements.txt"
(cd "$RAW" && sha256sum -c "$SRC/raw_sha256.txt")
mkdir -p "$WORK"/{paired_study,transport_study,table3_matched,logs}
cd "$WORK"
python "$SRC/prepare_seven.py" "$RAW" paired_study/cic7.npz
python "$SRC/prepare_transport.py" --raw "$RAW" --data paired_study/cic7.npz --out transport_study/transport.npz
python "$SRC/prepare_test_fields.py" "$RAW"
sha256sum -c "$SRC/prepared_sha256.txt"
```

## NSPrivacy and matched ablations

The first command in the loop draws fresh privacy noise, fits five students and writes five sets of private tables and lookup counts. The second loop retrains from each saved release with the recorded synthetic seed. It logs the test confusion matrix, balanced accuracy, representation dispersion and empirical MIA AUC at six fixed updates. Full-model runs also compare the final weights with the saved checkpoint. Evaluation never feeds test labels back into training. Reusing a release keeps the comparison paired. Generating new releases changes the numerical results. Access to the original release artifacts is required for exact numerical replay.

```bash
data=paired_study/cic7.npz
extra=transport_study/transport.npz
for eps in 0.114 1.0; do
  python -u "$SRC/run_matched_budget.py" --data "$data" --extra "$extra" \
    --epsilon "$eps" --output "release-$eps" | tee "logs/release-$eps.txt"
  settings=(full)
  if [[ "$eps" == 0.114 ]]; then
    settings+=(no_gate no_perturbation no_norm_penalty frozen_mask)
  fi
  for setting in "${settings[@]}"; do
    for seed in 42 123 456 789 1024; do
      python -u "$SRC/test_trajectory.py" --data "$data" --extra "$extra" \
        --test-extra table3_matched/extra_test_local.npz --release "release-$eps" \
        --epsilon "$eps" --setting "$setting" --seed "$seed" \
        | tee "logs/${eps}-${setting}-${seed}.txt"
    done
  done
done
```

## Tab-PE with a downstream random forest

The CIC-IDS2017 results measure the NSPrivacy study's application of [Tran et al.'s tabular generator](https://proceedings.mlr.press/v306/tran26a.html). The adapter uses the pinned DPSDA tabular implementation, a 64-level feature grid, 29 Gaussian voting rounds, 125 final synthetic rows per class and a 150-tree random forest. Validation balanced accuracy selects one of six score offsets. The held-out flows are scored once for that choice. Each synthetic table has its own Gaussian noise stream. The trial seed controls the public sampling operations and the forest. Exact replay of the published forest scores requires the corresponding saved synthetic tables. Running the generator below creates independent tables and will yield different scores.

```bash
python -m pip install -r "$SRC/tabpe/requirements.txt"
git clone https://github.com/microsoft/DPSDA.git "$WORK/DPSDA"
git -C "$WORK/DPSDA" checkout 82c1fa64d86e6410577daea236692bd96c11a330
python "$SRC/tabpe/setup_runtime.py"
python "$SRC/tabpe/prepare.py"
python "$SRC/tabpe/generate.py" --check
python "$SRC/tabpe/check_full_votes.py"
for eps in 1.0 0.114; do
  for seed in 42 123 456 789 1024; do
    python -u "$SRC/tabpe/generate.py" "$eps" "$seed" 2>&1 | tee "logs/generator-$eps-$seed.txt"
    python -u "$SRC/tabpe/evaluate.py" "$eps" "$seed" | tee "logs/forest-$eps-$seed.txt"
  done
done
python "$SRC/tabpe/summarize.py" | tee logs/forest-summary.txt
```

The evaluator records the validation scores, chosen offset, test confusion matrix, membership attack AUC and per-class recalls in `$WORK/outputs`. The sample standard deviation measures variation over fits on the fixed split. Only three distinct test flows belong to Infiltration.
