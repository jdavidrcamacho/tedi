# tedi

<img align="right" width="180" height="180" src="logo_tedi.png" alt="tedi logo">

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![PyPI](https://badge.fury.io/py/tedi.svg)](https://pypi.org/project/tedi/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14558329.svg)](https://doi.org/10.5281/zenodo.14558329)
[![GitHub Actions](https://github.com/jdavidrcamacho/tedi/actions/workflows/ci.yaml/badge.svg?branch=master)](https://github.com/jdavidrcamacho/tedi/actions/workflows/ci.yaml)

`tedi` provides Gaussian-process and Student-t-process regression tools for
time-series analysis, with a focus on modelling stellar activity in radial
velocity measurements and supporting exoplanet searches.

---
## Installation

This source tree supports Python 3.11–3.15. Install the latest published
version compatible with your interpreter using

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

See [examples](examples/) for runnable scripts. Use Python help for the API,
for example `help(gaussian_process.CreateProcess.prediction)`.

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
## Compatibility notes

- `MultivariateGaussian.pdf()` returns densities. Use `logpdf()` for the
  previous log-density behavior. Covariance matrices must be positive
  definite. Add any required diagonal jitter explicitly.
- `rms()` and `wrms()` use uncentered values. Subtract the ordinary or
  weighted mean first to recover the previous scatter statistic.
- Both processes accept `prediction(return_cov=False)` for large grids.
  The covariance entry becomes `None` and the other entries keep their order.
- Evidence estimates can change because zero-weight samples now count in
  the denominator. Remove fixed parameters before fitting continuous densities.


---
## License

MIT © 2018–2026 [João Camacho](https://github.com/jdavidrcamacho)

---
## AI-assisted development

This project uses AI-assisted development tools. AI agents have worked
autonomously on multi-step tasks. A human maintainer reviewed their output and
diffs, resolved conflicts, and approved merges. Final decisions and
responsibility remain with the human maintainers.

For a release predating AI-assisted development, use tedi 3.0.1 or earlier.
