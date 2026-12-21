"""Student-t process regression."""

from typing import Callable, Optional

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve  # type: ignore
from scipy.special import loggamma  # type: ignore

from .utils.kernels import Kernel
from .utils.process import Process, vector


def _validate_degrees(degrees: float) -> None:
    if not degrees > 2:
        raise ValueError("degrees must be greater than 2")


class CreateProcess(Process):
    """Fit a Student-t process using a kernel parameterized as covariance.

    Args:
        kernel: Covariance function, optionally including white noise.
        degrees: Degrees of freedom above two, or np.inf for a Gaussian.
        mean: Function returning one value per timestamp, or None for zero.
        time: Nonempty finite vector of observation times.
        y: One finite measurement per time.
        yerr: Measurement standard deviations, defaulting to 1e-12 per time.
    """

    def __init__(
        self,
        kernel: Kernel,
        degrees: float,
        mean: Callable | None,
        time: np.ndarray,
        y: np.ndarray,
        yerr: np.ndarray | None = None,
    ) -> None:
        """Validate degrees of freedom and aligned observation vectors."""
        _validate_degrees(degrees)
        self.degrees = degrees
        super().__init__(kernel, mean, time, y, yerr)

    def _kernel_pars(self, kernel: Kernel) -> np.ndarray:
        return kernel.pars

    def log_marginal_likelihood(
        self,
        kernel: Kernel | None = None,
        mean: Callable | None = None,
        add_nugget: bool = False,
        add_shift: bool = False,
    ) -> float:
        """Return log evidence at the process degrees of freedom.

        Uses the stored kernel and mean unless overridden. Each enabled
        stabilization flag adds 0.01 to the covariance diagonal.
        """
        return self.log_likelihood(
            self.kernel if kernel is None else kernel,
            self.degrees,
            mean,
            add_nugget,
            add_shift,
        )

    def log_likelihood(
        self,
        kernel: Kernel,
        degrees: float,
        mean: Optional[Callable] = None,
        nugget: bool = False,
        shift: bool = False,
    ) -> float:
        """Compute log evidence for a kernel and degrees of freedom above two.

        The stored mean is used by default. Each enabled stabilization flag
        adds 0.01 to the covariance diagonal. A failed factorization returns
        negative infinity. Use degrees=np.inf for a Gaussian likelihood.
        """
        _validate_degrees(degrees)
        covariance = self.compute_matrix(kernel, self.time, nugget, shift)
        selected_mean = self.mean if mean is None else mean
        residual = self.y - self._mean_function(selected_mean)
        try:
            factor = cho_factor(covariance, lower=False, check_finite=True)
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
        """Draw a zero-mean prior vector at the supplied times.

        The covariance is the kernel matrix, without measurement errors.
        Supply degrees above two or np.inf for a Gaussian sample.
        """
        _validate_degrees(degrees)
        points = vector(time, "time")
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
        *,
        return_cov: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Predict latent values, excluding independent observation noise.

        Omitted arguments use the stored kernel, degrees, mean and times.
        Degrees must exceed two. Return the conditional mean, standard
        deviation and covariance. For m times the vectors have length m.
        Set return_cov=False to avoid the (m, m) allocation and receive None
        for covariance. Singular training matrices raise LinAlgError.
        """
        selected = self.degrees if degrees is None else degrees
        _validate_degrees(selected)
        points = self.time if time is None else vector(time, "time")
        return self._condition(kernel, mean, points, return_cov, selected)
