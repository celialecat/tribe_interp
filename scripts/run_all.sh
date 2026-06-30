#!/usr/bin/env bash
# Run every experiment end-to-end (synthetic data, CPU). Reproducible.
set -euo pipefail
cd "$(dirname "$0")/.."

for exp in exp001_baseline exp002_geometry exp003_ccgp exp004_mixed_selectivity \
           exp005_multimodal exp006_predictive_coding exp007_ablation \
           exp008_backend_compare exp009_method_validation; do
  echo "=================  $exp  ================="
  python "experiments/$exp/run.py" "$@"
done
echo "All experiments done. Outputs in results/."
