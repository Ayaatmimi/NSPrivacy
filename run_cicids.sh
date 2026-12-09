#!/usr/bin/env bash
# Run from any directory. WORK contains local inputs, releases and logs.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)/NSPrivacy/experiments/cicids2017_service_signatures"
case "${1:-}" in
  prepare|nsprivacy|ablations|sensitivity|baselines|tabpe) stage="$1" ;;
  *) echo "Usage: WORK=/path/to/run bash run_cicids.sh {prepare|nsprivacy|ablations|sensitivity|baselines|tabpe}" >&2; exit 2 ;;
esac
: "${WORK:?Set WORK to a local experiment directory}"
mkdir -p "$WORK"
work=$(cd "$WORK" && pwd)
if [[ "$stage" == prepare ]]; then
  : "${RAW:?Set RAW to the directory containing the eight original CSVs}"
  raw=$(cd "$RAW" && pwd)
fi
cd "$work"
export TABPE_WORK="$work" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
mkdir -p logs
logged() {
  local name=$1
  shift
  "$@" 2>&1 | tee "logs/$name.txt"
}
data=paired_study/cic7.npz
extra=transport_study/transport.npz
test_extra=table3_matched/extra_test_local.npz
seeds=(42 123 456 789 1024)
epsilons=(1.0 0.114)
if [[ "$stage" == prepare ]]; then
  (cd "$raw" && sha256sum -c "$src/raw_sha256.txt")
  mkdir -p paired_study transport_study table3_matched
  logged prepare-seven python -u "$src/prepare_seven.py" "$raw" "$data"
  logged prepare-transport python -u "$src/prepare_transport.py" --raw "$raw" --data "$data" --out "$extra"
  logged prepare-test python -u "$src/prepare_test_fields.py" "$raw"
fi
sha256sum -c "$src/prepared_sha256.txt"
student() {
  local eps=$1 setting=$2 seed=$3 tag=$4
  shift 4
  logged "$tag" python -u "$src/test_trajectory.py" --data "$data" --extra "$extra" \
    --test-extra "$test_extra" --release "release-$eps" --epsilon "$eps" --setting "$setting" --seed "$seed" "$@"
}
case "$stage" in
  nsprivacy)
    for eps in "${epsilons[@]}"; do
      if [[ -d "release-$eps" ]]; then
        logged "check-release-$eps" python -u "$src/run_matched_budget.py" --data "$data" --extra "$extra" --epsilon "$eps" --output "release-$eps" --verify
      else
        logged "release-$eps" python -u "$src/run_matched_budget.py" --data "$data" --extra "$extra" --epsilon "$eps" --output "release-$eps"
      fi
      for seed in "${seeds[@]}"; do student "$eps" full "$seed" "full-$eps-$seed"; done
    done ;;
  ablations)
    for setting in no_gate no_perturbation no_norm_penalty frozen_mask; do
      for seed in "${seeds[@]}"; do student 0.114 "$setting" "$seed" "$setting-$seed"; done
    done ;;
  sensitivity)
    for param in sparse design warm; do
      case "$param" in
        sparse) values=(1e-6 1e-5 1e-4 1e-3 1e-2) ;;
        design) values=(1e-5 1e-4 1e-3 1e-2 1e-1) ;;
        warm) values=(0 60 120 180 240 300 360 480) ;;
      esac
      for value in "${values[@]}"; do
        for seed in "${seeds[@]}"; do student 0.114 full "$seed" "$param-$value-$seed" --sweep "$param" "$value"; done
      done
    done ;;
  baselines)
    for method in 'DP-SGD' 'Adaptive DP-SGD' 'Auto-S' 'DP-RandP adaptation' 'DPSUR adaptation' DiSK 'Standard MLP'; do
      logged "$method" python -u "$src/baselines/gradient.py" "$method"
    done
    for teachers in 10 1024; do logged "pate-$teachers" python -u "$src/baselines/pate.py" "$teachers"; done
    logged rf python -u "$src/baselines/rf.py"
    logged xgb python -u "$src/baselines/xgb_control.py" ;;
  tabpe)
    if [[ ! -d DPSDA ]]; then git clone https://github.com/microsoft/DPSDA.git DPSDA; git -C DPSDA checkout 82c1fa64d86e6410577daea236692bd96c11a330; fi
    python "$src/tabpe/setup_runtime.py"
    python "$src/tabpe/prepare.py"
    python "$src/tabpe/generate.py" --check
    python "$src/tabpe/check_full_votes.py"
    for eps in "${epsilons[@]}"; do
      for seed in "${seeds[@]}"; do
        if [[ ! -f "outputs/synth_${eps}_${seed}.npz" ]]; then
          logged "tabpe-generate-$eps-$seed" python -u "$src/tabpe/generate.py" "$eps" "$seed"
        fi
        logged "tabpe-score-$eps-$seed" python -u "$src/tabpe/evaluate.py" "$eps" "$seed"
      done
    done
    logged tabpe-summary python "$src/tabpe/summarize.py" ;;
esac
