# CA-SparseFL

Context-Aware Sparse Federated Learning for Energy-Efficient Urban Air-Quality Intelligence.

This repository contains code and scripts used for the CA-SparseFL paper (experiments, models, and analysis). Large datasets and experiment outputs are intentionally excluded; see Data & Outputs below.

## Requirements
Create a Python virtual environment and install dependencies:

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

(See `requirements.txt` for core packages: flwr, torch, numpy, pandas, matplotlib, pulp)

## Quick start
- Small reproducible run (uses included code and sample data if present):
  python src/run_simulation.py

- Real-data experiments (place dataset as described below):
  python src/real_experiment_fast.py
  python src/real_experiment_ablation.py

- Pilot experiments:
  python src/pilot_experiment_fast.py

## Project layout
- src/: main code and experiment scripts
- data/, dataset/: input datasets (ignored by git)
- outputs_*: experiment outputs (ignored)
- docs/: paper-related documentation and reproduction notes

## Reproducibility notes
- Large datasets are excluded from the repo. Add a small sample under `data/sample/` for reviewers if needed.
- All experiment parameters are available near the top of each script (e.g., `NUM_ROUNDS`, `LOCAL_EPOCHS`).
- To reproduce figures, run the real experiment scripts then run the plotting utilities in `src/utils/plotting.py`.

## Citation
If you use CA-SparseFL, please cite:

CA-SparseFL: Context-Aware Sparse Federated Learning for Energy-Efficient Urban Air-Quality Intelligence.

Contact: wearcaya <wearcaya@unap.edu.pe>

## License
MIT License — see LICENSE file.

