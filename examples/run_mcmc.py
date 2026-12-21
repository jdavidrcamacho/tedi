"""Fit an exponential GP and plot the retained posterior draws."""

from multiprocessing import Pool

import corner
import emcee
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from tedi import gaussian_process
from tedi.kernels import Exponential, WhiteNoise
from tedi.means import Constant

time = np.linspace(1, 10, 50)
y = 10 * np.sin(time)
yerr = np.random.default_rng(23011990).uniform(0, 0.5, time.size)
priors = (
    stats.uniform(0, 50),
    stats.uniform(0, 10),
    stats.uniform(y.min(), np.ptp(y)),
    stats.uniform(0, 1),
)
process = gaussian_process.CreateProcess(
    Exponential(10, 1), None, time, y, yerr
)


def log_transform(theta):
    """Return log posterior density for amplitude, scale, offset and jitter."""
    amplitude, scale, offset, jitter = theta
    prior = sum(p.logpdf(x) for p, x in zip(priors, theta))
    if not np.isfinite(prior) or scale <= 0:
        return -np.inf
    kernel = Exponential(amplitude, scale) + WhiteNoise(jitter)
    return prior + process.log_marginal_likelihood(kernel, Constant(offset))


def main():
    """Run four workers and show the posterior after burn-in and thinning."""
    np.random.seed(23011990)
    ndim = len(priors)
    nwalkers = 2 * ndim
    initial = np.column_stack([p.rvs(size=nwalkers) for p in priors])
    with Pool(4) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_transform, pool=pool
        )
        sampler.run_mcmc(initial, 1000)
    samples = sampler.get_chain(discard=100, flat=True, thin=10)
    print(f"Chain shape: {samples.shape}")
    corner.corner(
        samples,
        labels=["eta1", "eta2", "offset", "jitter"],
        color="k",
        bins=50,
        quantiles=[0.16, 0.5, 0.84],
        smooth=True,
        smooth1d=True,
        show_titles=True,
        plot_density=True,
        plot_contours=True,
        fill_contours=True,
        plot_datapoints=True,
    )
    if plt.get_backend().lower() == "agg":
        plt.gcf().canvas.draw()
    else:
        plt.show()


if __name__ == "__main__":
    main()
