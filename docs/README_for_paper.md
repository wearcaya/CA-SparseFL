This repository is organized for inclusion with an academic paper.

Structure:
- src/: source code and scripts
- data/, dataset/: input data (kept out of git if large; see .gitignore)
- outputs_*: experiment outputs (ignored)
- models/: model definitions (moved into src/)
- docs/: documentation and paper artifacts

How to run:
- Create a Python virtualenv and install requirements (if any).
- Run experiments from scripts in src/.

Notes:
- Large datasets and experiment outputs are excluded from version control by .gitignore. Add small sample data in data/ if needed for reproducibility.
