# ML Systems Labs

Individual lab work for the ML Systems course (textbook: V. J. Reddi, *Introduction to Machine Learning Systems*).

## Setup

Python 3.11.8 is required (pinned in `.python-version`).

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Structure

Each lab has its own folder with `report.md`, `src/` (code) and `results/` (outputs). Datasets are downloaded into `data/` (git-ignored).

| Lab | Topic |
|---|---|
| [lab01](lab01/report.md) | Environment and first system measurements |
| [lab02](lab02/report.md) | A neural network from scratch |
| [lab03](lab03/report.md) | Architectures and their costs |
| [lab04](lab04/report.md) | Data pipeline and quality |
| [lab05](lab05/report.md) | Frameworks and automatic differentiation |
| [lab06](lab06/report.md) | Training pipelines and project proposal |
| [lab07](lab07/report.md) | Compression: pruning and distillation |
| [lab08](lab08/report.md) | Quantization and export |
| [lab09](lab09/report.md) | Benchmarking and acceleration concepts |
| [lab10](lab10/report.md) | Deployment and MLOps |
