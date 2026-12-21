"""Computation of the evidence using the method of Perrakis et al. (2014)."""

from math import log
from typing import Callable, Optional, Tuple, Union

import numpy as np
import scipy.stats  # type: ignore

from .utils.evidence import log_sum


def compute_perrakis_estimate(
    marginal_sample: np.ndarray,
    lnlikefunc: Callable[[np.ndarray], np.ndarray],
    lnpriorfunc: Callable[[np.ndarray], np.ndarray],
    nsamples: int = 1000,
    lnlikeargs: Tuple = (),
    lnpriorargs: Tuple = (),
    densityestimation: str = "kde",
    errorestimation: bool = False,
    **kwargs,
) -> Union[float, Tuple[float, float]]:
    """
    Estimate the natural logarithm of Bayesian evidence.

    Callbacks must return one log value per row. Negative infinity
    represents zero weight. Remove fixed parameters before estimation.
    Error estimation requires at least four selected rows.

    Args:
        marginal_sample (np.ndarray): A sample from the parameter marginal
            posterior distribution. Dimensions are (n x k), where k is the
            number of parameters.
        lnlikefunc (Callable[[np.ndarray], np.ndarray]): Function to
            compute ln(likelihood) on the marginal samples.
        lnpriorfunc (Callable[[np.ndarray], np.ndarray]): Function to
            compute ln(prior density) on the marginal samples.
        nsamples (int, optional): Number of samples to produce.
            Defaults to 1000.
        lnlikeargs (Tuple, optional): Extra arguments passed to the likelihood
            function. Defaults to empty tuple.
        lnpriorargs (Tuple, optional): Extra arguments passed to the lnprior
            function. Defaults to empty tuple.
        densityestimation (str, optional): Method to estimate the marginal
            posterior density ("normal", "kde", or "histogram").
            Defaults to "kde".
        errorestimation (bool, optional): Whether to estimate the error of the
            Perrakis method. Defaults to False.
        **kwargs: Additional arguments passed to estimate_density function.

    Returns:
        Union[float, Tuple[float, float]]: The Perrakis estimate of the
            log evidence. If `errorestimation` is True, also returns the
            standard error of the batch log estimates.

    References:
        Perrakis et al. (2014; arXiv:1311.0674)
    """
    initial = np.asarray(marginal_sample, dtype=float)
    sample = make_marginal_samples(initial, nsamples)
    count = len(sample)
    log_density = np.zeros(count)
    for column in sample.T:
        log_density += _log_density(column, densityestimation, **kwargs)

    prior = np.asarray(lnpriorfunc(sample, *lnpriorargs))
    likelihood = np.asarray(lnlikefunc(sample, *lnlikeargs))
    for values in (prior, likelihood):
        if values.shape != (count,) or np.any(
            np.isnan(values) | np.isposinf(values)
        ):
            raise ValueError("Expected one finite log value or -inf per row")
    estimate = log_sum(likelihood + prior - log_density) - log(count)
    if not errorestimation:
        return estimate

    batches = min(10, count // 2)
    if batches < 2:
        raise ValueError("Error estimation requires at least four samples")
    estimates = [
        _perrakis_error(
            batch,
            lnlikefunc,
            lnpriorfunc,
            nsamples=len(batch),
            densityestimation=densityestimation,
            lnlikeargs=lnlikeargs,
            lnpriorargs=lnpriorargs,
            **kwargs,
        )
        for batch in np.array_split(initial[-count:], batches)
    ]
    if not np.all(np.isfinite(estimates)):
        raise ValueError(
            "Cannot estimate uncertainty with zero-evidence batches"
        )
    return estimate, float(np.std(estimates, ddof=1) / np.sqrt(batches))


def _perrakis_error(
    marginal_samples: np.ndarray,
    lnlikefunc: Callable[[np.ndarray], np.ndarray],
    lnpriorfunc: Callable[[np.ndarray], np.ndarray],
    nsamples: int = 1000,
    densityestimation: str = "histogram",
    errorestimation: bool = False,
    lnlikeargs: Tuple = (),
    lnpriorargs: Tuple = (),
    **kwargs,
) -> Union[float, Tuple[float, float]]:
    """
    Estimate the error of the Perrakis method.

    Args:
        marginal_samples (np.ndarray): A sample from the parameter marginal
            posterior distribution. Dimensions are (n x k), where k is the
            number of parameters.
        lnlikefunc (Callable[[np.ndarray], np.ndarray]): Function to
            compute ln(likelihood) on the marginal samples.
        lnpriorfunc (Callable[[np.ndarray], np.ndarray]): Function to
            compute ln(prior density) on the marginal samples.
        nsamples (int, optional): Number of samples to produce.
            Defaults to 1000.
        densityestimation (str, optional): Method to estimate the marginal
            posterior density ("normal", "kde", or "histogram").
            Defaults to "histogram".
        errorestimation (bool, optional): Whether to estimate the error.
            Defaults to False.

    Returns:
        float: The Perrakis estimate of the Bayesian evidence.
    """
    return compute_perrakis_estimate(
        marginal_samples,
        lnlikefunc,
        lnpriorfunc,
        nsamples=nsamples,
        densityestimation=densityestimation,
        errorestimation=errorestimation,
        lnlikeargs=lnlikeargs,
        lnpriorargs=lnpriorargs,
        **kwargs,
    )


def estimate_density(
    x: np.ndarray, method: str = "histogram", **kwargs
) -> np.ndarray:  # NOQA
    """
    Estimate probability density based on a sample.

    Args:
        x (np.ndarray): Sample data.
        method (str, optional): Method for density estimation
            ("histogram", "kde", or "normal"). Defaults to "histogram".
        **kwargs: Set nbins for histograms (default 100).

    Returns:
        np.ndarray: Density estimation at the sample points.

    Raises:
        ValueError: For unknown methods, nonfinite data or constant
            samples with normal or KDE estimation.
    """
    return np.exp(_log_density(x, method, **kwargs))


def _log_density(x: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """Evaluate the fitted log density at each observed parameter value."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty parameter vector")
    if method in ("normal", "kde") and np.ptp(x) == 0:
        raise ValueError(
            "Remove constant parameters before density estimation"
        )
    if method == "normal":
        return scipy.stats.norm.logpdf(x, loc=x.mean(), scale=x.std())
    if method == "kde":
        return scipy.stats.gaussian_kde(x).logpdf(x)
    if method == "histogram":
        density, edges = np.histogram(
            x, kwargs.get("nbins", 100), density=True
        )
        indexes = np.searchsorted(edges[1:-1], x, side="right")
        return np.log(density[indexes])
    raise ValueError("Invalid method specified for density estimation.")


def make_marginal_samples(
    joint_samples: np.ndarray, nsamples: Optional[int] = None
) -> np.ndarray:  # NOQA
    """
    Independently shuffle each column of the last nsamples rows.

    Reshuffles samples from joint distribution to obtain samples from the
    marginal distribution of each parameter.

    Args:
        joint_samples (np.ndarray): Samples from the joint distribution of
            parameters. Dimensions are (n x k).
        nsamples (Optional[int], optional): Number of samples to produce.

    Returns:
        np.ndarray: Samples from the marginal distribution of each parameter.
    """
    joint_samples = np.asarray(joint_samples)
    if joint_samples.ndim != 2 or not all(joint_samples.shape):
        raise ValueError("Expected a nonempty sample-by-parameter matrix")
    if nsamples is None:
        nsamples = len(joint_samples)
    if nsamples <= 0:
        raise ValueError("nsamples must be positive")
    if nsamples > len(joint_samples):
        nsamples = len(joint_samples)
    marginal_samples = joint_samples[-nsamples:, :].copy()
    number_parameters = marginal_samples.shape[-1]
    # Reshuffle joint posterior samples to obtain _marginal_ posterior samples
    for parameter_index in range(number_parameters):

        marginal_samples[:, parameter_index] = np.random.permutation(
            marginal_samples[:, parameter_index]
        )
    return marginal_samples
