"""Functions for the evidence calculation."""

from typing import Callable, Literal, Optional, Tuple

import numpy as np
import scipy as sp  # type: ignore
from scipy.special import logsumexp  # type: ignore


def multivariate_normal(
    r: np.ndarray,
    c: np.ndarray,
    method: Literal["cholesky", "solve"] = "cholesky",  # NOQA
) -> float:
    """Return log N(r | 0, c) for one residual vector.

    The covariance must be finite, symmetric and positive definite.
    Both methods verify positive definiteness by Cholesky factorization.
    """
    if np.ndim(r) != 1:
        raise ValueError("Expected a one-dimensional residual")
    return float(_logpdf(np.atleast_2d(r), c, method)[0])


def _logpdf(rows: np.ndarray, cov: np.ndarray, method: str) -> np.ndarray:
    """Solve for all residuals together using one covariance factor."""
    if method not in ("cholesky", "solve"):
        raise ValueError(
            "Invalid method. Choose either 'cholesky' or 'solve'."
        )
    cov = np.asarray(cov, dtype=float)
    dimension = rows.shape[1]
    if cov.shape != (dimension, dimension) or not np.allclose(cov, cov.T):
        raise ValueError("Expected a symmetric covariance matching the input")
    factor = sp.linalg.cholesky(cov, lower=True)
    if method == "solve":
        solution = np.linalg.solve(cov, rows.T)
        squared = np.einsum("ij,ji->i", rows, solution)
    else:
        z = sp.linalg.solve_triangular(factor, rows.T, lower=True)
        squared = np.sum(z**2, axis=0)
    logdet = 2 * np.log(factor.diagonal()).sum()
    return -0.5 * (dimension * np.log(2 * np.pi) + logdet + squared)


class MultivariateGaussian(sp.stats.rv_continuous):
    """Gaussian distribution with mean vector mu and covariance matrix cov.

    Supply a positive definite covariance of shape (k, k). Density methods
    accept one point (k,) or a batch (n, k) and return a vector of length n,
    including for one point. No diagonal jitter is added.
    """

    def __init__(self, mu: np.ndarray, cov: np.ndarray) -> None:
        """Store a k-dimensional mean and its matching covariance."""
        super().__init__()
        self.mu = np.asarray(mu, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        self.dimensions = self.mu.size
        if self.mu.ndim != 1 or self.cov.shape != (self.mu.size, self.mu.size):
            raise ValueError("Mean and covariance dimensions must match")

    def logpdf(
        self, x: np.ndarray, method: Literal["cholesky", "solve"] = "cholesky"
    ) -> np.ndarray:
        """Return one natural log density per point."""
        x = np.asarray(x, dtype=float)
        if x.ndim not in (1, 2) or x.shape[-1] != self.dimensions:
            raise ValueError("Input array not aligned with covariance")
        return _logpdf(np.atleast_2d(x) - self.mu, self.cov, method)

    def pdf(
        self, x: np.ndarray, method: Literal["cholesky", "solve"] = "cholesky"
    ) -> np.ndarray:
        """Return probability densities. Use logpdf for log probabilities."""
        return np.exp(self.logpdf(x, method))

    def rvs(self, nsamples: int) -> np.ndarray:
        """
        Generate random samples from the multivariate Gaussian distribution.

        Args:
            nsamples (int): Number of samples to generate.

        Returns:
            np.ndarray: Random samples with shape (nsamples, k).
        """
        return np.random.multivariate_normal(self.mu, self.cov, nsamples)


def log_sum(log_summands: np.ndarray) -> float:
    """
    Compute the logarithm of the sum of exponentials of input elements.

    Args:
        log_summands (np.ndarray): Array of log values to sum.

    Returns:
        float: Logarithm of the sum of exponentials of the input elements.
    """
    if np.size(log_summands) == 0:
        raise ValueError("log_summands must not be empty")
    return float(logsumexp(log_summands))


def compute_harmonicmean(
    lnlike_post: np.ndarray,
    posterior_sample: Optional[np.ndarray] = None,
    lnlikefunc: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    lnlikeargs: Tuple = (),
    **kwargs,
) -> float:
    """
    Compute the harmonic mean estimate of the log marginal likelihood.

    The estimation is based on n posterior samples (indexed by s, with s = 0,
    ..., n-1), but can be done directly if the log(likelihood) in this sample
    is passed.

    Args:
        lnlike_post (np.ndarray): Log-likelihood computed over a posterior
            sample. 1-D array of length n. If an empty array is given, then
            compute from posterior sample.
        posterior_sample (Optional[np.ndarray], optional): A sample from the
            parameter posterior distribution. Dimensions are (n x k), where k
            is the number of parameters. If None, the computation is done using
            the log(likelihood) obtained from the posterior sample.
        lnlikefunc (Optional[Callable[[np.ndarray], np.ndarray]], optional):
            Function to compute ln(likelihood) on the marginal samples.
        lnlikeargs (Tuple, optional): Extra arguments passed to the likelihood
            function.
        **kwargs: Additional parameters. The `size` parameter is expected to
            specify the size of the sample used for computation. If none is
            given, use the size of the given array or posterior sample.

    Returns:
        float: The harmonic mean estimate of the log marginal likelihood.

    References:
        Kass & Raftery (1995), JASA vol. 90, N. 430, pp. 773-795
    """
    if len(lnlike_post) == 0 and posterior_sample is not None:
        if lnlikefunc is None:
            raise ValueError(
                "Likelihood function must be provided if lnlike_post is empty."
            )

        samplesize = kwargs.pop("size", len(posterior_sample))
        if samplesize < len(posterior_sample):
            indexes = np.random.choice(
                len(posterior_sample), size=samplesize, replace=False
            )
            posterior_subsample = posterior_sample[indexes]
        else:
            posterior_subsample = posterior_sample.copy()
        # Compute log likelihood in posterior sample.
        log_likelihood = lnlikefunc(posterior_subsample, *lnlikeargs)
    elif len(lnlike_post) > 0:
        samplesize = kwargs.pop("size", len(lnlike_post))
        if samplesize <= 0 or samplesize > len(lnlike_post):
            raise ValueError("size must be between 1 and the sample length")
        log_likelihood = np.random.choice(
            lnlike_post, size=samplesize, replace=False
        )  # NOQA
    else:
        raise ValueError(
            "At least one of lnlike_post or posterior_sample must be provided."
        )

    hme = -log_sum(-log_likelihood) + np.log(len(log_likelihood))
    return hme


def run_hme_mc(
    log_likelihood: np.ndarray, nmc: int, samplesize: int
) -> np.ndarray:  # NOQA
    """
    Run Monte Carlo simulations to compute the harmonic mean estimate.

    Args:
        log_likelihood (np.ndarray): Array of log-likelihood values.
        nmc (int): Number of Monte Carlo simulations.
        samplesize (int): Size of the sample used in each simulation.

    Returns:
        np.ndarray: Array of harmonic mean estimates from each simulation.
    """
    hme = np.zeros(nmc)
    for i in range(nmc):
        hme[i] = compute_harmonicmean(log_likelihood, size=samplesize)
    return hme
