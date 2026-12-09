# CIC-IDS2017 comparison methods

`bash run_cicids.sh baselines` runs the study's main comparison baselines and the additional ten-teacher PATE row. Use the prepared arrays and Python dependencies in the [reviewer guide](../../../../REPRODUCIBILITY.md). Output is written to `$WORK/baseline_results`. An existing fitted network or set of noisy PATE query labels is reused in that work directory. Choose a new work directory for an independent set of private fits.

The MLP and the six gradient-based methods use a 38-input network with 32 hidden units. The private fits allocate 5% of ε to the class-count estimate. The remainder is accounted for at δ = 10⁻⁵. The candidate prior adjustments are selected on the fixed validation set. PATE uses separate query-generation and teacher partitions and a 150-tree downstream forest. Tab-PE uses the [separate generator and scorer](../tabpe).

`vendor/opacus_rdp.py` is the archived Opacus Rényi DP accounting implementation used to calibrate the baselines. It is distributed under the [Apache License 2.0](vendor/LICENSE), with the original copyright and source notices retained.
