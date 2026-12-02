"""Regression tests for previously incorrect mathematical behavior."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal, multivariate_t

from src.tedi import gaussian_process, kernels, means, student_process
from src.tedi.utils.function import keplerian
from src.tedi.utils.kernels import rebuild_kernel
from src.tedi.utils.time import days_to_hmsm


def observations():
    """Return a small deterministic time series."""
    time = np.array([0.0, 0.5, 1.0])
    values = np.array([0.2, -0.1, 0.4])
    errors = np.array([0.1, 0.2, 0.15])
    return time, values, errors


def test_harmonic_kernel_is_finite_symmetric_and_periodic():
    """The Fourier map must remain finite at period boundaries."""
    kernel = kernels.HarmonicPeriodic(3, 2.0, 1.0, 0.8)
    time = np.array([0.0, 0.25, 1.0])
    matrix = kernel(time[:, None], time[None, :])
    assert np.all(np.isfinite(matrix))
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(matrix[0], matrix[2])
    assert np.min(np.linalg.eigvalsh(matrix)) > -1e-12


def test_nested_kernel_update_and_parameter_count():
    """Nested composites must consume every parameter in tree order."""
    kernel = (kernels.SquaredExponential(1, 2) + kernels.WhiteNoise(0.1)) * (
        kernels.Exponential(3, 4) + kernels.Constant(5)
    )
    time, values, errors = observations()
    process = gaussian_process.CreateProcess(
        kernel, means.Constant(0), time, values, errors
    )
    new_parameters = [2, 3, 0.2, 4, 5, 6]
    process.update_kernel(new_parameters)
    assert np.allclose(process.kernel.pars, new_parameters)
    assert kernels.NewRQP(1, 2, 3, 4, 5, 6).params_number == 6


def test_white_noise_is_independent_for_duplicate_timestamps():
    """Two observations at one time must still have independent noise."""
    time = np.array([1.0, 1.0])
    kernel = kernels.WhiteNoise(0.5)
    process = gaussian_process.CreateProcess(
        kernel, means.Constant(0), time, np.zeros(2), np.zeros(2)
    )
    assert np.allclose(
        process._compute_kernel_matrix(kernel, time), 0.25 * np.eye(2)
    )


@pytest.mark.parametrize(
    "process_type",
    [gaussian_process.CreateProcess, student_process.CreateProcess],
)
def test_process_input_validation(process_type):
    """Observation arrays cannot silently broadcast or become matrices."""
    arguments = [kernels.Constant(1), means.Constant(0)]
    if process_type is student_process.CreateProcess:
        arguments.insert(1, 5)
    with pytest.raises(ValueError):
        process_type(*arguments, np.arange(3), np.arange(2))
    with pytest.raises(ValueError):
        process_type(*arguments, np.arange(3), np.arange(3), np.ones((3, 3)))


def test_gaussian_likelihood_matches_scipy():
    """The GP likelihood must use squared measurement uncertainties."""
    time, values, errors = observations()
    kernel = kernels.SquaredExponential(1.2, 0.7)
    process = gaussian_process.CreateProcess(
        kernel, means.Constant(0.1), time, values, errors
    )
    covariance = kernel(time[:, None] - time[None, :]) + np.diag(errors**2)
    expected = multivariate_normal.logpdf(
        values, mean=np.full(3, 0.1), cov=covariance
    )
    assert np.isclose(process.log_marginal_likelihood(), expected)


def test_student_likelihood_matches_scipy():
    """The TP scale parameterization must yield the documented covariance."""
    time, values, errors = observations()
    degrees = 5
    kernel = kernels.SquaredExponential(1.2, 0.7)
    process = student_process.CreateProcess(
        kernel, degrees, means.Constant(0.1), time, values, errors
    )
    covariance = kernel(time[:, None] - time[None, :]) + np.diag(errors**2)
    expected = multivariate_t.logpdf(
        values,
        loc=np.full(3, 0.1),
        shape=covariance * (degrees - 2) / degrees,
        df=degrees,
    )
    assert np.isclose(process.log_likelihood(kernel, degrees), expected)


def test_keplerian_phase_does_not_depend_on_array_start():
    """An explicit phase describes the same orbit for every input slice."""
    time = np.linspace(2, 5, 7)
    _, whole = keplerian(3, 2, 0.4, 0.2, phi=0.7, t=time)
    _, subset = keplerian(3, 2, 0.4, 0.2, phi=0.7, t=time[2:])
    assert np.allclose(whole[2:], subset)


@pytest.mark.parametrize("period,eccentricity", [(0, 0.1), (1, -0.1), (1, 1)])
def test_keplerian_rejects_invalid_orbits(period, eccentricity):
    """Invalid elliptical-orbit parameters must fail clearly."""
    with pytest.raises(ValueError):
        keplerian(p=period, ecc=eccentricity, t=np.arange(3))


def test_gaussian_composes_harmonic_kernel_in_nested_sum():
    """A harmonic kernel can occur anywhere inside a GP kernel tree."""
    time, values, errors = observations()
    kernel = kernels.Constant(0.5) + (
        kernels.HarmonicPeriodic(2, 1, 1, 1) + kernels.WhiteNoise(0.1)
    )
    process = gaussian_process.CreateProcess(
        kernel, means.Constant(0), time, values, errors
    )
    assert np.all(np.isfinite(process._compute_kernel_matrix(kernel, time)))


def test_student_composes_harmonic_kernel_in_product():
    """A harmonic kernel can occur anywhere inside a TP kernel tree."""
    time, values, errors = observations()
    kernel = kernels.HarmonicPeriodic(2, 1, 1, 1) * kernels.Constant(0.5)
    process = student_process.CreateProcess(
        kernel, 5, means.Constant(0), time, values, errors
    )
    assert np.all(np.isfinite(process._kernel_matrix(kernel, time)))


def test_student_rebuilds_nested_kernel():
    """Student-t kernel updates preserve nested composite structure."""
    time, values, errors = observations()
    kernel = kernels.Constant(1) + (
        kernels.Exponential(2, 3) * kernels.WhiteNoise(0.1)
    )
    process = student_process.CreateProcess(
        kernel, 5, means.Constant(0), time, values, errors
    )
    updated = process.new_kernel(kernel, [2, 3, 4, 0.2])
    assert np.allclose(updated.pars, [2, 3, 4, 0.2])


def test_rebuild_kernel_rejects_wrong_parameter_count():
    """Kernel reconstruction cannot silently discard parameters."""
    with pytest.raises(ValueError):
        rebuild_kernel(kernels.Constant(1), [1, 2])


def test_gaussian_rejects_negative_errors():
    """Gaussian observation standard deviations cannot be negative."""
    time, values, errors = observations()
    errors[0] = -1
    with pytest.raises(ValueError):
        gaussian_process.CreateProcess(
            kernels.Constant(1), means.Constant(0), time, values, errors
        )


def test_student_rejects_negative_errors():
    """Student-t observation standard deviations cannot be negative."""
    time, values, errors = observations()
    errors[0] = -1
    with pytest.raises(ValueError):
        student_process.CreateProcess(
            kernels.Constant(1), 5, means.Constant(0), time, values, errors
        )


def test_gaussian_separated_likelihood_is_tuple():
    """Separated likelihood terms follow the documented return type."""
    time, values, errors = observations()
    process = gaussian_process.CreateProcess(
        kernels.Constant(1), means.Constant(0), time, values, errors
    )
    result = process.log_marginal_likelihood(return_separated=True)
    assert isinstance(result, tuple) and len(result) == 3


def test_gaussian_monte_carlo_requires_samples(tmp_path):
    """The Monte Carlo estimator rejects an empty sample average."""
    time, values, errors = observations()
    process = gaussian_process.CreateProcess(
        kernels.Constant(1), means.Constant(0), time, values, errors
    )
    with pytest.raises(ValueError):
        process.compute_marginal_likelihood_sample(
            num_samples=0, output_file=str(tmp_path / "result.txt")
        )


def test_gaussian_nugget_is_additive():
    """A nugget adds variance without shrinking off-diagonal covariance."""
    time, values, errors = observations()
    process = gaussian_process.CreateProcess(
        kernels.Constant(1), means.Constant(0), time, values, errors
    )
    plain = process.compute_covariance_matrix(process.kernel, time)
    nugget = process.compute_covariance_matrix(
        process.kernel, time, add_nugget=True
    )
    assert np.allclose(nugget - plain, 0.01 * np.eye(3))


def test_student_nugget_is_additive():
    """The Student-t nugget has the same additive interpretation."""
    time, values, errors = observations()
    process = student_process.CreateProcess(
        kernels.Constant(1), 5, means.Constant(0), time, values, errors
    )
    plain = process.compute_matrix(process.kernel, time)
    nugget = process.compute_matrix(process.kernel, time, nugget=True)
    assert np.allclose(nugget - plain, 0.01 * np.eye(3))


def test_student_constructor_rejects_infinite_variance():
    """Degrees at or below two do not define a finite covariance."""
    time, values, errors = observations()
    with pytest.raises(ValueError):
        student_process.CreateProcess(
            kernels.Constant(1), 2, means.Constant(0), time, values, errors
        )


def test_student_likelihood_rejects_infinite_variance():
    """Likelihood overrides must also preserve finite covariance."""
    time, values, errors = observations()
    process = student_process.CreateProcess(
        kernels.Constant(1), 5, means.Constant(0), time, values, errors
    )
    with pytest.raises(ValueError):
        process.log_likelihood(process.kernel, 2)


def test_student_sample_rejects_infinite_variance():
    """Sampling rejects Student-t distributions without finite covariance."""
    time, values, errors = observations()
    process = student_process.CreateProcess(
        kernels.Constant(1), 5, means.Constant(0), time, values, errors
    )
    with pytest.raises(ValueError):
        process.sample(process.kernel, 2, time)


def test_student_infinite_degrees_matches_gaussian_likelihood():
    """The Student-t likelihood converges exactly to the Gaussian branch."""
    time, values, errors = observations()
    kernel = kernels.SquaredExponential(1.2, 0.7)
    gaussian = gaussian_process.CreateProcess(
        kernel, means.Constant(0.1), time, values, errors
    )
    student = student_process.CreateProcess(
        kernel, np.inf, means.Constant(0.1), time, values, errors
    )
    assert np.isclose(
        student.log_likelihood(kernel, np.inf),
        gaussian.log_marginal_likelihood(),
    )


def test_student_prediction_covariance_matches_standard_deviation():
    """Student-t predictions return covariance, not an unscaled kernel."""
    time, values, errors = observations()
    process = student_process.CreateProcess(
        kernels.SquaredExponential(1, 1),
        5,
        means.Constant(0),
        time,
        values,
        errors,
    )
    _, standard_deviation, covariance = process.prediction(time=time)
    assert np.allclose(standard_deviation**2, np.diag(covariance))


def test_gaussian_prediction_covariance_matches_standard_deviation():
    """Gaussian prediction variance is clipped only for roundoff."""
    time, values, errors = observations()
    process = gaussian_process.CreateProcess(
        kernels.SquaredExponential(1, 1),
        means.Constant(0),
        time,
        values,
        errors,
    )
    _, standard_deviation, covariance, _ = process.prediction(time=time)
    assert np.allclose(standard_deviation**2, np.diag(covariance))


def test_gaussian_latent_prediction_excludes_white_noise():
    """White noise belongs to observations rather than the latent function."""
    time, values, errors = observations()
    process = gaussian_process.CreateProcess(
        kernels.WhiteNoise(1), means.Constant(0), time, values, errors
    )
    _, standard_deviation, covariance, _ = process.prediction(time=time)
    assert np.allclose(standard_deviation, 0)
    assert np.allclose(covariance, 0)


def test_student_latent_prediction_excludes_white_noise():
    """Student-t latent predictions also omit independent observation noise."""
    time, values, errors = observations()
    process = student_process.CreateProcess(
        kernels.WhiteNoise(1), 5, means.Constant(0), time, values, errors
    )
    _, standard_deviation, covariance = process.prediction(time=time)
    assert np.allclose(standard_deviation, 0)
    assert np.allclose(covariance, 0)


def test_days_to_hmsm_rejects_negative_fraction():
    """Negative values are not fractions within a civil day."""
    with pytest.raises(ValueError):
        days_to_hmsm(-0.1)


def test_days_to_hmsm_rounding_does_not_create_hour_24():
    """Microsecond rounding at the day boundary remains a valid time."""
    result = days_to_hmsm(np.nextafter(1.0, 0.0))
    assert result == (23, 59, 59, 999999)
