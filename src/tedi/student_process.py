"""Student-t process regression."""

from typing import Callable, Optional, Tuple

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve  # type: ignore
from scipy.special import loggamma  # type: ignore

from . import kernels
from .utils.kernels import Kernel, Product, Sum, rebuild_kernel


class CreateProcess:
    """Create a Student-t process with finite covariance."""

    def __init__(
        self,
        kernel: Kernel,
        degrees: float,
        mean: Callable,
        time: np.ndarray,
        y: np.ndarray,
        yerr: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize and validate a Student-t process."""
        if degrees != np.inf and degrees <= 2:
            raise ValueError("degrees must be greater than 2")
        self.kernel = kernel
        self.degrees = degrees
        self.mean = mean
        self.time = np.asarray(time, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if self.time.ndim != 1 or self.y.ndim != 1:
            raise ValueError("time and y must be one-dimensional arrays")
        if self.time.shape != self.y.shape:
            raise ValueError("time and y must have the same shape")
        self.yerr = (
            np.asarray(yerr, dtype=float)
            if yerr is not None
            else np.full(self.time.shape, 1e-12)
        )
        if self.yerr.ndim != 1 or self.yerr.shape != self.time.shape:
            raise ValueError(
                "yerr must be a one-dimensional array matching time"
            )
        if np.any(self.yerr < 0):
            raise ValueError("yerr values must be non-negative")
        self.yerr2 = self.yerr**2

    def _kernel_pars(self, kernel: Kernel) -> np.ndarray:
        """Return kernel parameters."""
        return kernel.pars

    def _evaluate_kernel(
        self,
        kernel: Kernel,
        r: np.ndarray,
        s: np.ndarray,
        include_white_noise: bool = True,
    ) -> np.ndarray:
        """Evaluate stationary, harmonic, and nested composite kernels."""
        if isinstance(kernel, Sum):
            return np.sum(
                [
                    self._evaluate_kernel(k, r, s, include_white_noise)
                    for k in kernel.base_kernels
                ],
                axis=0,
            )
        if isinstance(kernel, Product):
            return np.prod(
                [
                    self._evaluate_kernel(k, r, s, include_white_noise)
                    for k in kernel.base_kernels
                ],
                axis=0,
            )
        if isinstance(kernel, kernels.WhiteNoise):
            shape = np.broadcast_shapes(r.shape, s.shape)
            if not include_white_noise:
                return np.zeros(shape)
            return kernel.wn**2 * np.eye(shape[0], shape[1])
        if isinstance(
            kernel, (kernels.HarmonicPeriodic, kernels.QuasiHarmonicPeriodic)
        ):
            return kernel(r, s)
        return kernel(r - s)

    def _kernel_matrix(
        self, kernel: Kernel, time: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Return the prior kernel matrix at ``time``."""
        points = self.time if time is None else np.asarray(time, dtype=float)
        return self._evaluate_kernel(kernel, points[:, None], points[None, :])

    def _predict_kernel_matrix(
        self, kernel: Kernel, time: np.ndarray
    ) -> np.ndarray:
        """Return cross-covariance with observation times."""
        points = np.asarray(time, dtype=float)
        return self._evaluate_kernel(
            kernel,
            points[:, None],
            self.time[None, :],
            include_white_noise=False,
        )

    def _mean_function(
        self, mean: Optional[Callable], time: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Evaluate a mean function, or zero when it is absent."""
        points = self.time if time is None else time
        return mean(points) if mean is not None else np.zeros_like(points)

    def new_kernel(self, kernel: Kernel, new_pars: list[float]) -> Kernel:
        """Rebuild a possibly nested kernel with new parameters."""
        return rebuild_kernel(kernel, new_pars)

    def compute_matrix(
        self,
        kernel: Kernel,
        time: np.ndarray,
        nugget: bool = False,
        shift: bool = False,
    ) -> np.ndarray:
        """Construct the covariance matrix used by the likelihood."""
        points = np.asarray(time, dtype=float)
        if points.ndim != 1 or points.shape != self.time.shape:
            raise ValueError(
                "time must be one-dimensional and match observations"
            )
        covariance = self._kernel_matrix(kernel, points) + np.diag(self.yerr2)
        if nugget:
            covariance += 0.01 * np.identity(points.size)
        if shift:
            covariance += 0.01 * np.identity(points.size)
        return covariance

    def log_likelihood(
        self,
        kernel: Kernel,
        degrees: float,
        mean: Optional[Callable] = None,
        nugget: bool = False,
        shift: bool = False,
    ) -> float:
        """Compute the Student-t process log marginal likelihood."""
        if degrees != np.inf and degrees <= 2:
            raise ValueError("degrees must be greater than 2")
        covariance = self.compute_matrix(kernel, self.time, nugget, shift)
        selected_mean = self.mean if mean is None else mean
        residual = self.y - self._mean_function(selected_mean)
        try:
            factor = cho_factor(covariance, lower=False, check_finite=False)
            beta = float(np.dot(residual.T, cho_solve(factor, residual)))
            log_determinant_half = np.sum(np.log(np.diag(factor[0])))
            if degrees == np.inf:
                result = (
                    -0.5 * beta
                    - log_determinant_half
                    - 0.5 * residual.size * np.log(2 * np.pi)
                )
            else:
                result = (
                    loggamma(0.5 * (degrees + residual.size))
                    - loggamma(0.5 * degrees)
                    - 0.5 * residual.size * np.log((degrees - 2) * np.pi)
                    - log_determinant_half
                    - 0.5
                    * (degrees + residual.size)
                    * np.log1p(beta / (degrees - 2))
                )
        except LinAlgError:
            return float("-inf")
        return float(np.real(result))

    def sample(
        self, kernel: Kernel, degrees: float, time: np.ndarray
    ) -> np.ndarray:
        """Draw a sample whose covariance equals the kernel matrix."""
        if degrees != np.inf and degrees <= 2:
            raise ValueError("degrees must be greater than 2")
        points = np.asarray(time, dtype=float)
        covariance = self._kernel_matrix(kernel, points)
        if degrees == np.inf:
            return np.random.multivariate_normal(
                np.zeros_like(points), covariance
            )
        scale = covariance * (degrees - 2) / degrees
        normal = np.random.multivariate_normal(np.zeros_like(points), scale)
        mixing = np.random.chisquare(degrees) / degrees
        return normal / np.sqrt(mixing)

    def prediction(
        self,
        kernel: Optional[Kernel] = None,
        degrees: Optional[float] = None,
        mean: Optional[Callable] = None,
        time: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict the conditional Student-t distribution at new times."""
        selected_kernel = self.kernel if kernel is None else kernel
        selected_degrees = self.degrees if degrees is None else degrees
        selected_mean = self.mean if mean is None else mean
        points = self.time if time is None else np.asarray(time, dtype=float)
        residual = self.y - self._mean_function(selected_mean, self.time)
        covariance = self.compute_matrix(selected_kernel, self.time)
        factor = cho_factor(covariance, check_finite=False)
        solution = cho_solve(factor, residual)
        cross_covariance = self._predict_kernel_matrix(selected_kernel, points)
        prior_covariance = self._evaluate_kernel(
            selected_kernel,
            points[:, None],
            points[None, :],
            include_white_noise=False,
        )
        predicted_mean = cross_covariance @ solution + self._mean_function(
            selected_mean, points
        )
        conditional_scale = prior_covariance - cross_covariance @ cho_solve(
            factor, cross_covariance.T
        )
        conditional_scale = 0.5 * (conditional_scale + conditional_scale.T)
        if selected_degrees == np.inf:
            multiplier = 1.0
        else:
            beta = float(np.dot(residual.T, solution))
            multiplier = (selected_degrees - 2 + beta) / (
                selected_degrees - 2 + residual.size
            )
        predicted_covariance = multiplier * conditional_scale
        predicted_variance = np.clip(np.diag(predicted_covariance), 0, None)
        return (
            predicted_mean,
            np.sqrt(predicted_variance),
            predicted_covariance,
        )
