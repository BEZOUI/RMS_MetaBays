# MBAE Module

This repository packages the **Meta-Bayesian Active Explorer (MBAE)** as a
standard Python module so that it can be executed via `python -m mbae` or
installed through `pip install .`.

## Installation

```bash
pip install .
```

Optional visualization and statistical dependencies can be installed with:

```bash
pip install .[plots,stats]
```

## Usage

After installation you can run the full MBAE workflow from the command line:

```bash
python -m mbae
# or
mbae
```

Both commands launch the experiment runner, statistical analyzer, visualization
suite (when plotting libraries are installed), and the LaTeX-style report
generator described in `mbae/__init__.py`.
