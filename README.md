# tedi

<img align="right" width="180" height="180" src="docs/images/logo_tedi.png" alt="tedi logo">

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![PyPI](https://badge.fury.io/py/tedi.svg)](https://pypi.org/project/tedi/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14558329.svg)](https://doi.org/10.5281/zenodo.14558329)
[![pipeline status](https://gitlab.com/jdavidrcamacho-projects/astronomy/tedi/badges/master/pipeline.svg)](https://gitlab.com/jdavidrcamacho-projects/astronomy/tedi/-/pipelines)
[![coverage report](https://gitlab.com/jdavidrcamacho-projects/astronomy/tedi/badges/master/coverage.svg)](https://gitlab.com/jdavidrcamacho-projects/astronomy/tedi/-/graphs/master/charts)

`tedi` provides Gaussian-process and Student-t-process regression tools for
time-series analysis, with a focus on modelling stellar activity in radial
velocity measurements and supporting exoplanet searches.

---
## Installation

Install the core library from PyPI (Python 3.11–3.14):

```bash
python -m pip install tedi
```

The plotting and MCMC examples use optional dependencies:

```bash
python -m pip install "tedi[examples]"
```

---
## Quick start

```python
import numpy as np

from tedi import gaussian_process, kernels, means

time = np.linspace(0, 10, 50)
values = np.sin(time)
errors = np.full_like(time, 0.1)

kernel = kernels.SquaredExponential(1.0, 2.0) + kernels.WhiteNoise(0.1)
process = gaussian_process.CreateProcess(
    kernel, means.Constant(0.0), time, values, errors
)

prediction_time = np.linspace(0, 10, 200)
prediction, uncertainty, covariance, _ = process.prediction(
    time=prediction_time
)
```

More examples are available in [`examples/`](examples), and the project
documentation is published on [GitLab Pages](https://jdavidrcamacho-projects.gitlab.io/astronomy/tedi/).

---
## Mathematical conventions

- Kernel amplitude parameters are standard deviations and are squared inside
covariance functions.
- Measurement uncertainties (`yerr`) are standard deviations and enter the
covariance diagonal as `yerr**2`.
- Student-t process covariance follows the finite-covariance parameterization
of Shah, Wilson, and Ghahramani (2014), requiring degrees of freedom greater
than two.
- White noise is independent per observation, including when timestamps are
duplicated, and is omitted from latent-function predictions.

---
## Development

```bash
poetry install
poetry run pytest
make static-check
```

To run all examples, install their optional dependencies first:

```bash
poetry install --all-extras
make run-examples
```

The source repository and issue tracker are hosted on
[GitLab](https://gitlab.com/jdavidrcamacho-projects/astronomy/tedi).

---
## License

MIT © 2018–2026 [João Camacho](https://gitlab.com/jdavidrcamacho)

---
## AI disclaimer

This project is an update of its GitHub sister [repository](https://github.com/jdavidrcamacho/tedi) and uses AI-assisted development tools. AI agents have operated
autonomously on multi-step tasks, while a human reviewed their output and
diffs, resolved conflicts, and approved merges. Final decisions and
responsibility remain with the human maintainers.
