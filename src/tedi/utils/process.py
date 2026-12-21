"""Shared observation validation and conditioning for time-series processes."""

from typing import Callable

import numpy as np
from scipy.linalg import (  # type: ignore
    cho_factor,
    cho_solve,
    solve_triangular,
)

from .kernels import Kernel, evaluate, rebuild_kernel


def vector(values: np.ndarray, name: str) -> np.ndarray:
    """Require a nonempty finite vector to prevent accidental broadcasting."""
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return result


class Process:
    """Hold observations and compute the common Gaussian conditioning terms."""

    def __init__(
        self,
        kernel: Kernel,
        mean: Callable | None,
        time: np.ndarray,
        y: np.ndarray,
        yerr: np.ndarray | None = None,
    ) -> None:
        """Validate aligned times, measurements and standard deviations."""
        self.kernel = kernel
        self.mean = mean
        self.time = vector(time, "time")
        self.y = vector(y, "y")
        self.yerr = (
            np.full(self.time.shape, 1e-12)
            if yerr is None
            else vector(yerr, "yerr")
        )
        if (
            self.time.shape != self.y.shape
            or self.time.shape != self.yerr.shape
        ):
            raise ValueError("time, y and yerr must have the same shape")
        if np.any(self.yerr < 0):
            raise ValueError("yerr values must be non-negative")
        self.yerr2 = self.yerr**2
        self._lag_time: np.ndarray | None = None
        self._lag: np.ndarray | None = None

    def update_kernel(self, new_params: list[float]) -> None:
        """Replace the process kernel using parameters in kernel.pars order."""
        self.kernel = self.new_kernel(self.kernel, new_params)

    def new_kernel(self, kernel: Kernel, new_pars: list[float]) -> Kernel:
        """Return a rebuilt kernel without changing the fitted process."""
        return rebuild_kernel(kernel, new_pars)

    def _mean_function(
        self, mean: Callable | None, time: np.ndarray | None = None
    ) -> np.ndarray:
        points = self.time if time is None else time
        if mean is None:
            return np.zeros_like(points)
        values = vector(mean(points), "mean")
        if values.shape != points.shape:
            raise ValueError("mean must return one value per timestamp")
        return values

    def _kernel_matrix(
        self, kernel: Kernel, time: np.ndarray | None = None
    ) -> np.ndarray:
        points = self.time if time is None else vector(time, "time")
        r, s = points[:, None], points[None, :]
        lag = None
        if (
            points is self.time
            and not kernel.requires_coordinates
            and not kernel.white_noise
        ):
            if self._lag_time is None or not np.array_equal(
                points, self._lag_time
            ):
                self._lag_time = points.copy()
                self._lag = r - s
            lag = self._lag
        return evaluate(kernel, r, s, lag=lag)

    def _predict_kernel_matrix(
        self, kernel: Kernel, time: np.ndarray
    ) -> np.ndarray:
        return evaluate(kernel, time[:, None], self.time[None, :], noise=False)

    def compute_covariance_matrix(
        self,
        kernel: Kernel,
        time: np.ndarray,
        add_nugget: bool = False,
        add_shift: bool = False,
    ) -> np.ndarray:
        """Return training covariance including measurement variances.

        Supply one time per observation, in observation order. Each enabled
        stabilization flag adds 0.01 to every diagonal entry.
        """
        points = vector(time, "time")
        if points.shape != self.time.shape:
            raise ValueError("time must match observations")
        matrix = self._kernel_matrix(kernel, points)
        matrix[np.diag_indices(points.size)] += (
            self.yerr2 + 0.01 * add_nugget + 0.01 * add_shift
        )
        return matrix

    def compute_matrix(
        self,
        kernel: Kernel,
        time: np.ndarray,
        nugget: bool = False,
        shift: bool = False,
    ) -> np.ndarray:
        """Return training covariance using the Student-t keyword names."""
        return self.compute_covariance_matrix(kernel, time, nugget, shift)

    def _condition(
        self,
        kernel: Kernel | None,
        mean: Callable | None,
        points: np.ndarray,
        return_cov: bool,
        degrees: float = np.inf,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Condition latent values and optionally skip the full test matrix."""
        kernel = self.kernel if kernel is None else kernel
        mean = self.mean if mean is None else mean
        residual = self.y - self._mean_function(mean)
        factor = cho_factor(
            self.compute_covariance_matrix(kernel, self.time), lower=True
        )
        solution = cho_solve(factor, residual)
        cross = self._predict_kernel_matrix(kernel, points)
        prediction = cross @ solution + self._mean_function(mean, points)
        projected = solve_triangular(factor[0], cross.T, lower=True)
        scale = 1.0
        if degrees != np.inf:
            scale = (degrees - 2 + residual @ solution) / (
                degrees - 2 + residual.size
            )
        covariance = None
        if return_cov:
            prior = evaluate(
                kernel, points[:, None], points[None, :], noise=False
            )
            covariance = (prior - projected.T @ projected) * scale
            variance = covariance.diagonal()
        else:
            diagonal = evaluate(kernel, points, points, noise=False)
            variance = (
                diagonal - np.einsum("ij,ij->j", projected, projected)
            ) * scale
        return prediction, np.sqrt(np.maximum(variance, 0)), covariance
