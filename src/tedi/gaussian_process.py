"""Gaussian process regression and prior and posterior sampling."""

from typing import Callable, Optional, Tuple, Union

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve  # type: ignore
from scipy.special import logsumexp  # type: ignore

from .utils.kernels import Kernel
from .utils.process import Process, vector


class CreateProcess(Process):
    """Fit a Gaussian process to one-dimensional observations.

    Args:
        kernel: Covariance function, optionally including white noise.
        mean: Function returning one value per time, or None for zero.
        time: Finite observation times of shape (n,).
        y: Measurements in the same order as time.
        yerr: Nonnegative measurement standard deviations of shape (n,).
            Defaults to 1e-12 per observation.

    Raises:
        ValueError: If vectors are empty, nonfinite or misaligned.

    Examples:
        >>> from tedi.kernels import Exponential
        >>> times = np.arange(3.0)
        >>> gp = CreateProcess(Exponential(1, 2), None, times, times)
        >>> mean, std, cov, _ = gp.prediction(return_cov=False)
        >>> mean.shape, std.shape, cov is None
        ((3,), (3,), True)
    """

    def _kernel_parameters(self) -> np.ndarray:
        return self.kernel.pars

    _compute_kernel_matrix = Process._kernel_matrix
    _compute_predictive_kernel_matrix = Process._predict_kernel_matrix

    def _compute_mean_function(
        self, mean: Callable | None = None, time: np.ndarray | None = None
    ) -> np.ndarray:
        return self._mean_function(self.mean if mean is None else mean, time)

    def log_marginal_likelihood(
        self,
        kernel: Optional[Kernel] = None,
        mean: Optional[Callable] = None,
        add_nugget: bool = False,
        add_shift: bool = False,
        return_separated: bool = False,
    ) -> Union[float, Tuple[float, float, float]]:
        """
        Compute the marginal log likelihood of the Gaussian process.

        Args:
            kernel (Optional[Kernel], default=None): The covariance function.
                If None, uses the kernel provided during initialization.
            mean (Optional[Callable], default=None): The mean function. If
                None, uses the mean function provided during initialization.
            add_nugget (bool, default=False): Whether to add a nugget term to
                the covariance matrix.
            add_shift (bool, default=False): Whether to shift the eigenvalues
                of the covariance matrix.
            return_separated (bool, default=False): Whether to return the
                data, determinant and normalization terms.
                Singular matrices yield (-inf, 0, 0) in this mode.

        Returns:
            Union[float, Tuple[float, float, float]]: The marginal log
                likelihood, or a tuple of its separated terms if
                `return_separated` is True.
        """
        kernel = self.kernel if kernel is None else kernel
        covariance_matrix = self.compute_covariance_matrix(
            kernel, self.time, add_nugget=add_nugget, add_shift=add_shift
        )
        residuals = self.y - self._compute_mean_function(mean)
        try:
            factor = cho_factor(covariance_matrix, overwrite_a=True)
        except LinAlgError:
            if return_separated:
                return -np.inf, 0.0, 0.0
            return -np.inf
        terms = (
            float(-0.5 * (residuals @ cho_solve(factor, residuals))),
            float(-np.log(factor[0].diagonal()).sum()),
            float(-0.5 * residuals.size * np.log(2 * np.pi)),
        )
        return terms if return_separated else sum(terms)

    def compute_marginal_likelihood_sample(
        self,
        kernel: Optional[Kernel] = None,
        mean: Optional[Callable] = None,
        jitter: Optional[float] = None,
        num_samples: int = 1000,
        output_file: str = "results.txt",
    ) -> float:
        """
        Estimate log evidence by averaging likelihoods over prior draws.

        Each combined measurement and jitter scale must be positive.
        Append a running estimate every 500 draws to output_file.

        Args:
            kernel (Optional[Kernel], default=None): The covariance kernel
                function. If None, uses the kernel provided during
                initialization.
            mean (Optional[Callable], default=None): The mean function. If
                None, uses the mean function provided during initialization.
            jitter (Optional[float]): Nonnegative standard deviation
                added in quadrature to measurement errors.
            num_samples (int, default=1000): Number of samples to compute.
            output_file (str, default="results.txt"): File to write the
                progress.

        Returns:
            float: The log of the estimated marginal likelihood.
        """
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if jitter is not None and (not np.isfinite(jitter) or jitter < 0):
            raise ValueError("jitter must be finite and non-negative")
        error = np.hypot(self.yerr, jitter or 0.0)
        if np.any(error == 0):
            raise ValueError(
                "Supply positive yerr or jitter for every observation"
            )
        residual = self.y - self._compute_mean_function(mean)
        prior = self._kernel_matrix(self.kernel if kernel is None else kernel)
        # Singular priors (e.g. constant kernels) are valid for sampling.
        eigenvalues, basis = np.linalg.eigh(prior)
        tolerance = np.finfo(float).eps * len(prior) * np.max(abs(eigenvalues))
        if eigenvalues.min() < -tolerance:
            raise ValueError("Prior covariance must be positive semidefinite")
        root = basis * np.sqrt(np.maximum(eigenvalues, 0))
        normalization = (
            np.log(error).sum() + len(error) * np.log(2 * np.pi) / 2
        )
        total = -np.inf
        with open(output_file, "a") as f:
            for start in range(0, num_samples, 500):
                size = min(500, num_samples - start)
                draws = np.random.standard_normal((size, len(error))) @ root.T
                z = (residual - draws) / error
                terms = -0.5 * np.sum(z**2, axis=1) - normalization
                total = np.logaddexp(total, logsumexp(terms))
                if size == 500:
                    print(start + size, total - np.log(start + size), file=f)
        return float(total - np.log(num_samples))

    def sample(
        self,
        kernel: Optional[Kernel] = None,
        time: Optional[np.ndarray] = None,
        add_nugget: bool = False,
    ) -> np.ndarray:
        """
        Draw a zero-mean prior sample of shape (len(time),).

        Args:
            kernel (Optional[Kernel], default=None): The covariance kernel
                function. If None, uses the kernel provided during
                initialization.
            time (Optional[np.ndarray], default=None): The time points.
                Defaults to the time points provided during initialization.
            add_nugget (bool, default=False): Whether to add a nugget term to
                the covariance matrix.

        Returns:
            np.ndarray: A sample from the Gaussian process.
        """
        if kernel is None:
            kernel = self.kernel
        if time is None:
            time = self.time
        time = vector(time, "time")
        covariance = self._kernel_matrix(kernel, time)
        if add_nugget:
            covariance[np.diag_indices(time.size)] += 0.01
        return np.random.multivariate_normal(np.zeros_like(time), covariance)

    def posterior_sample(
        self,
        kernel: Kernel,
        mean: Callable,
        time: np.ndarray,
    ) -> np.ndarray:
        """
        Sample from the posterior distribution of the Gaussian process.

        Args:
            kernel (Kernel): The covariance function.
            mean (Callable): The mean function.
            time (np.ndarray): The time points for sampling.

        Returns:
            np.ndarray: One posterior draw of shape (len(time), 1).
        """
        predicted_mean, _, predicted_covariance, _ = self.prediction(
            kernel, mean, time
        )  # NOQA
        assert predicted_covariance is not None
        return np.random.multivariate_normal(
            predicted_mean, predicted_covariance, 1
        ).T  # NOQA

    def prediction(
        self,
        kernel: Optional[Kernel] = None,
        mean: Optional[Callable] = None,
        time: Optional[np.ndarray] = None,
        *,
        return_cov: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
        """Predict latent values at a vector of times, excluding white noise.

        Omitted kernel, mean and time use the process defaults. Return the
        mean, standard deviation, covariance and prediction times in order.
        For m points the vectors have length m and covariance has shape
        (m, m). Set return_cov=False to skip that matrix and return None
        in its place. Singular training matrices raise LinAlgError.
        """
        points = self.time if time is None else vector(time, "time")
        return (*self._condition(kernel, mean, points, return_cov), points)
