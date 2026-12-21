import numpy as np
import pytest

from tedi.evidence import (
    _perrakis_error,
    compute_perrakis_estimate,
    estimate_density,
)


def test_compute_perrakis_estimate() -> None:
    marginal_samples = np.random.default_rng(42).normal(size=(100, 2))

    def mock_lnlike(x):
        return -0.5 * np.sum(x**2, axis=1)

    def mock_lnprior(x):
        return -0.5 * np.sum(x**2, axis=1)

    result = compute_perrakis_estimate(
        marginal_samples, mock_lnlike, mock_lnprior
    )  # NOQA
    assert isinstance(result, float), "Expected result to be a float."

    result_with_error = compute_perrakis_estimate(
        marginal_samples, mock_lnlike, mock_lnprior, errorestimation=True
    )
    assert isinstance(
        result_with_error, tuple
    ), "Expected result to be a tuple."  # NOQA
    assert (
        len(result_with_error) == 2
    ), "Expected tuple to contain two elements."  # NOQA
    assert isinstance(
        result_with_error[0], float
    ), "First element should be a float."  # NOQA
    assert isinstance(
        result_with_error[1], float
    ), "Second element should be a float."  # NOQA


def test_perrakis_error() -> None:
    marginal_samples = np.random.default_rng(42).normal(size=(100, 2))

    def mock_lnlike(x):
        return -0.5 * np.sum(x**2, axis=1)

    def mock_lnprior(x):
        return -0.5 * np.sum(x**2, axis=1)

    result = _perrakis_error(marginal_samples, mock_lnlike, mock_lnprior)
    assert isinstance(result, float), "Expected result to be a float."


def test_estimate_density_histogram() -> None:
    data = np.random.default_rng(42).normal(size=100)

    density = estimate_density(data, method="histogram", nbins=10)
    assert (
        density.shape == data.shape
    ), "Density shape should match input data shape."  # NOQA


def test_estimate_density_kde() -> None:
    data = np.random.default_rng(42).normal(size=100)

    density = estimate_density(data, method="kde")
    assert (
        density.shape == data.shape
    ), "Density shape should match input data shape."  # NOQA


def test_estimate_density_normal() -> None:
    data = np.random.default_rng(42).normal(size=100)

    density = estimate_density(data, method="normal")
    assert (
        density.shape == data.shape
    ), "Density shape should match input data shape."  # NOQA


def test_estimate_density_invalid_method() -> None:
    data = np.random.default_rng(42).normal(size=100)

    with pytest.raises(ValueError, match="Invalid method"):
        estimate_density(data, method="invalid_method")


def zeros(x):
    """Assign unit probability to each row."""
    return np.zeros(len(x))


def test_zero_weights_count_in_denominator():
    sample = np.arange(2.0)[:, None]
    result = compute_perrakis_estimate(
        sample,
        lambda x: np.where(x[:, 0] == 0, 0, -np.inf),
        zeros,
        densityestimation="histogram",
        nbins=1,
    )
    assert result == pytest.approx(-np.log(2))


@pytest.mark.parametrize("width", [1e-100, 1e100])
def test_log_density_product(width):
    data = np.vstack([np.zeros(5), np.full(5, width)])
    result = compute_perrakis_estimate(
        data, zeros, zeros, densityestimation="histogram", nbins=1
    )
    assert result == pytest.approx(5 * np.log(width))


def test_histogram_right_edges():
    density = estimate_density(np.array([0, 1, 1, 2]), nbins=2)
    np.testing.assert_allclose(density, [0.25, 0.75, 0.75, 0.75])


@pytest.mark.parametrize("method", ["normal", "kde"])
def test_fixed_parameter(method):
    with pytest.raises(ValueError, match="constant"):
        estimate_density(np.ones(5), method)


def test_kde_small_batches():
    data = np.arange(12.0)[:, None]
    estimate, error = compute_perrakis_estimate(
        data, zeros, zeros, errorestimation=True
    )
    assert np.isfinite(estimate)
    assert error == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="four"):
        compute_perrakis_estimate(data[:3], zeros, zeros, errorestimation=True)
