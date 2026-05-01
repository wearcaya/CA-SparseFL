# CA-SparseFL - UrbCom Artifact

This repository contains the paper, code, real-data experiment, figures, and results for:

**CA-SparseFL: Context-Aware Sparse Federated Learning for Energy-Efficient Urban Air-Quality Intelligence**

## Current Paper Status

- IEEE two-column paper: `paper/main.tex`
- Modular structure: `paper/content/*.tex`
- Compiled PDF: `paper/main.pdf`
- Length: 8 pages
- Dataset: Beijing Multi-Site Air Quality, 12 monitoring stations
- Real-data evaluation: 6,000-hour continuous window per station
- Ablations included: fairness, zone coverage, context utility, sparsity sensitivity

## Main Commands

From `code/`:

```bash
python real_experiment_ablation.py
```

This regenerates:

```text
outputs_real_ablation/real_summary_results.csv
outputs_real_ablation/real_final_results.csv
outputs_real_ablation/real_round_metrics.csv
outputs_real_ablation/real_ablation_results.csv
outputs_real_ablation/real_sparsity_sensitivity.csv
outputs_real_ablation/real_client_distribution_summary.csv
```

It also updates the paper figures under:

```text
paper/figures/
```

To compile the paper:

```bash
cd ../paper
pdflatex main.tex
pdflatex main.tex
```

## Dataset Placement

The experiment expects the real Beijing CSV files under:

```text
code/dataset/PRSA_Data_20130301-20170228/
```

Expected files include:

```text
PRSA_Data_Aotizhongxin_20130301-20170228.csv
PRSA_Data_Changping_20130301-20170228.csv
...
PRSA_Data_Wanshouxigong_20130301-20170228.csv
```

The current package includes the extracted dataset files if the ZIP was generated after dataset integration.

## Reproducibility Configuration

The main experiment is controlled at the top of `real_experiment_ablation.py`:

```python
MAX_ROWS_PER_STATION = 6000
WINDOW = 12
K = 4
ROUNDS = 25
LOCAL_EPOCHS = 2
```

To run the full dataset, set:

```python
MAX_ROWS_PER_STATION = None
```

## Methods Evaluated

Main comparison:

- `random_dense`: random client selection, dense updates
- `sparse_random`: random client selection, 50% sparse updates
- `energy_only`: lowest-energy clients, 50% sparse updates
- `ca_sparsefl`: proposed method, 50% sparse updates

Ablations:

- `ca_no_fairness`: removes recent-participation penalty
- `ca_no_zones`: removes zone coverage
- `ca_no_context`: removes utility/context terms
- sparsity sensitivity: CA-SparseFL with rho = 1.0, 0.75, 0.5, 0.25

## Notes

The air-quality observations are real. The energy and solar-assisted battery profiles are simulated because the Beijing dataset does not include device-level telemetry. The paper states this explicitly.
