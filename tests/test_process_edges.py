"""Numerical and API checks shared by both process families."""

import datetime as dt
from unittest.mock import patch

import numpy as np
import pytest

from tedi import gaussian_process, kernels, means, student_process
from tedi.utils.time import datetime_to_jd

GP = gaussian_process.CreateProcess
TP = student_process.CreateProcess


@pytest.fixture(params=[GP, TP])
def process(request):
    x = np.arange(4.0)
    kernel = kernels.SquaredExponential(1, 2) + kernels.WhiteNoise(0.1)
    kwargs = {"degrees": 4} if request.param is TP else {}
    return request.param(kernel, mean=None, time=x, y=np.sin(x), **kwargs)


def test_timezone_same_instant():
    instant = dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc)
    local = instant.astimezone(dt.timezone(dt.timedelta(hours=-4)))
    assert datetime_to_jd(instant) == datetime_to_jd(local) == 2451545.0


def test_mean_initialization():
    sine = means.Sine.initialize()
    cosine = means.Cosine.initialize()
    orbit = means.Keplerian.initialize()
    model = (sine + cosine) * orbit
    np.testing.assert_array_equal(model.initialize()(np.arange(3.0)), [0] * 3)


def test_zero_mean_and_invalid_shape(process):
    assert process.log_marginal_likelihood() == pytest.approx(
        process.log_marginal_likelihood(mean=means.Constant(0))
    )
    with pytest.raises(ValueError, match="mean"):
        process.log_marginal_likelihood(mean=lambda t: t[:, None])


@pytest.mark.parametrize("field", ["time", "y", "yerr"])
def test_nonfinite_inputs(process, field):
    args = dict(time=[1], y=[1], yerr=[0.1], mean=None)
    if isinstance(process, TP):
        args["degrees"] = 4
    args[field] = [np.nan]
    with pytest.raises(ValueError):
        type(process)(process.kernel, **args)


def test_diagonal_prediction_and_composites(process):
    harmonic = kernels.HarmonicPeriodic(2, 1, 4, 2)
    kernel = harmonic * process.kernel
    r = process.time[:, None]
    np.testing.assert_allclose(kernel(r, r.T), process._kernel_matrix(kernel))
    np.testing.assert_allclose(kernel(r), kernel(r, np.zeros_like(r)))
    t = np.linspace(0.2, 6, 11)
    full = process.prediction(kernel=kernel, time=t)
    diagonal = process.prediction(kernel=kernel, time=t, return_cov=False)
    assert diagonal[2] is None
    np.testing.assert_allclose(full[0], diagonal[0])
    np.testing.assert_allclose(np.diag(full[2]), diagonal[1] ** 2)


def test_lag_cache_refresh(process):
    kernel = process.kernel
    matrix = process._kernel_matrix(kernel)
    lag = process._lag
    process.log_marginal_likelihood()
    assert process._lag is lag
    process.time[0] = -3
    assert not np.allclose(matrix, process._kernel_matrix(kernel))


@pytest.mark.parametrize("degrees", [0, 1, 2, np.nan, -np.inf])
def test_prediction_degrees(degrees):
    model = TP(kernels.Constant(1), 5, None, [0], [1])
    with pytest.raises(ValueError, match="degrees"):
        model.prediction(degrees=degrees)


def test_gaussian_singleton_and_singular(tmp_path):
    model = GP(kernels.Constant(1), None, [1, 1], [1, 2], [0, 0])
    assert model.sample(time=np.array([0])).shape == (1,)
    terms = model.log_marginal_likelihood(return_separated=True)
    assert len(terms) == 3 and sum(terms) == -np.inf
    output = str(tmp_path / "progress")
    with pytest.raises(ValueError, match="jitter"):
        model.compute_marginal_likelihood_sample(output_file=output)
    with patch("numpy.linalg.eigh", wraps=np.linalg.eigh) as eigh:
        estimate = model.compute_marginal_likelihood_sample(
            jitter=1, output_file=output, num_samples=501
        )
        assert np.isfinite(estimate)
        assert eigh.call_count == 1
    assert (tmp_path / "progress").read_text().startswith("500 ")


@pytest.mark.parametrize(
    "factory,args",
    [
        (kernels.Exponential, [1, -1]),
        (kernels.SquaredExponential, [1, 0]),
        (kernels.Periodic, [1, 0, 1]),
        (kernels.RationalQuadratic, [1, 0, 1]),
        (kernels.HarmonicPeriodic, [1.5, 1, 1, 1]),
        (kernels.Constant, [np.nan]),
    ],
)
def test_invalid_kernel_parameters(factory, args):
    with pytest.raises(ValueError):
        factory(*args)
