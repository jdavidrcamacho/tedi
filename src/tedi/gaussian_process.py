"""Gaussian process class."""

from typing import Optional, Tuple, Union

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve  # type: ignore
from scipy.special import logsumexp  # type: ignore
from scipy.stats import multivariate_normal, norm  # type: ignore

from . import kernels
from .utils.kernels import Kernel, Product, Sum, rebuild_kernel
from .utils.means import MeanModel


class CreateProcess:
    """
    A class to represent a Gaussian Process (GP).

    Attributes:
        kernel (Kernel): The covariance function of the Gaussian process.
        mean (MeanModel): The mean function of the Gaussian process.
        time (np.ndarray): The time points at which the Gaussian process is
            observed.
        y (np.ndarray): The observed measurements.
        yerr (Optional[np.ndarray]): The measurement errors. Defaults to a
            small identity matrix if not provided.
        yerr2 (np.ndarray): Squared measurement errors.
    """

    def __init__(
        self,
        kernel: Kernel,
        mean: MeanModel,
        time: np.ndarray,
        y: np.ndarray,
        yerr: Optional[np.ndarray] = None,
    ):
        """Initialize kernel."""
        self.kernel = kernel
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

    def _evaluate_kernel(
        self,
        kernel: Kernel,
        r: np.ndarray,
        s: np.ndarray,
        include_white_noise: bool = True,
    ) -> np.ndarray:
        """Evaluate stationary, harmonic, and nested composite kernels."""
        if isinstance(kernel, Sum):
            values = [
                self._evaluate_kernel(k, r, s, include_white_noise)
                for k in kernel.base_kernels
            ]
            return np.sum(values, axis=0)
        if isinstance(kernel, Product):
            values = [
                self._evaluate_kernel(k, r, s, include_white_noise)
                for k in kernel.base_kernels
            ]
            return np.prod(values, axis=0)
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

    def _kernel_parameters(self) -> np.ndarray:
        """
        Retrieve the parameters of the specified kernel.

        Returns:
            np.ndarray: The parameters of the kernel.
        """
        return self.kernel.pars

    def _compute_kernel_matrix(
        self,
        kernel: Kernel,
        time: np.ndarray,  # NOQA
    ) -> np.ndarray:
        """
        Compute the covariance matrix given a kernel and time array.

        Args:
            kernel (Kernel): The kernel function.
            time (np.ndarray): The time points.

        Returns:
            np.ndarray: The covariance matrix.
        """
        r = time[:, None]
        s = time[None, :]
        return self._evaluate_kernel(kernel, r, s)

    def _compute_predictive_kernel_matrix(
        self,
        kernel: Kernel,
        time: np.ndarray,  # NOQA
    ) -> np.ndarray:
        """
        Compute the predictive kernel matrix for the specified kernel.

        Args:
            kernel (Kernel): The kernel function.
            time (np.ndarray): The time points for prediction.

        Returns:
            np.ndarray: The predictive kernel matrix.
        """
        r = time[:, None]
        s = self.time[None, :]
        return self._evaluate_kernel(kernel, r, s, include_white_noise=False)

    def _compute_mean_function(
        self,
        mean: Optional[MeanModel] = None,
        time: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute the mean function values at the given time points.

        Args:
            mean (Optional[MeanModel], default=None): The mean function.
                Defaults to the mean function provided during initialization.
            time (Optional[np.ndarray], default=None): The time points.
                Defaults to the time points provided during initialization.

        Returns:
            np.ndarray: The mean function values.
        """
        if mean is None:
            mean = self.mean
        if time is None:
            time = self.time
        return mean(time) if mean is not None else np.zeros_like(time)

    def update_kernel(
        self,
        new_params: list,  # NOQA
    ) -> None:
        """
        Update the parameters of the given kernel.

        Args:
            new_params (list): The new hyperparameters for the kernel.

        """
        self.kernel = rebuild_kernel(self.kernel, new_params)

    def compute_covariance_matrix(
        self,
        kernel: Kernel,
        time: np.ndarray,
        add_nugget: bool = False,
        add_shift: bool = False,
    ) -> np.ndarray:
        """
        Construct the covariance matrix used in the log marginal likelihood.

        Args:
            kernel (Kernel): The
                covariance kernel function.
            time (np.ndarray): The time points.
            add_nugget (bool, default=False): Whether to add a nugget term to
                the matrix to ensure positive definiteness.
            add_shift (bool, default=False): Whether to shift the eigenvalues
                to ensure positive definiteness.

        Returns:
            np.ndarray: The covariance matrix.
        """
        time = np.asarray(time, dtype=float)
        if time.ndim != 1 or time.shape != self.time.shape:
            raise ValueError(
                "time must be one-dimensional and match observations"
            )
        kernel_matrix = self._compute_kernel_matrix(kernel, time)
        diag_matrix = np.diag(self.yerr2)
        covariance_matrix = kernel_matrix + diag_matrix
        if add_nugget:
            nugget_value = 0.01
            covariance_matrix = (
                nugget_value * np.identity(time.size, dtype=np.float64)
                + covariance_matrix
            )
        if add_shift:
            shift_value = 0.01
            covariance_matrix += shift_value * np.identity(
                time.size, dtype=np.float64
            )  # NOQA

        return covariance_matrix

    def log_marginal_likelihood(
        self,
        kernel: Optional[Kernel] = None,
        mean: Optional[MeanModel] = None,
        add_nugget: bool = False,
        add_shift: bool = False,
        return_separated: bool = False,
    ) -> Union[float, Tuple[float, float, float]]:
        """
        Compute the marginal log likelihood of the Gaussian process.

        Args:
            kernel (Optional[Kernel], default=None): The covariance function.
                If None, uses the kernel provided during initialization.
            mean (Optional[MeanModel], default=None): The mean function. If
                None, uses the mean function provided during initialization.
            add_nugget (bool, default=False): Whether to add a nugget term to
                the covariance matrix.
            add_shift (bool, default=False): Whether to shift the eigenvalues
                of the covariance matrix.
            return_separated (bool, default=False): Whether to return the
                separated terms of the log likelihood.

        Returns:
            Union[float, Tuple[float, float, float]]: The marginal log
                likelihood, or a tuple of its separated terms if
                `return_separated` is True.
        """
        kernel = kernel if kernel else self.kernel
        covariance_matrix = self.compute_covariance_matrix(
            kernel, self.time, add_nugget=add_nugget, add_shift=add_shift
        )
        residuals = self.y - (
            self._compute_mean_function(mean) if mean else self.mean(self.time)
        )
        try:
            cholesky_factor = cho_factor(
                covariance_matrix,
                overwrite_a=True,
                lower=False,
                check_finite=False,  # NOQA
            )
            if return_separated:
                log_likelihood = (
                    -0.5
                    * np.dot(
                        residuals.T, cho_solve(cholesky_factor, residuals)
                    ),  # NOQA
                    -np.sum(np.log(np.diag(cholesky_factor[0]))),
                    -0.5 * residuals.size * np.log(2 * np.pi),
                )
            else:
                log_likelihood = (
                    -0.5
                    * np.dot(
                        residuals.T, cho_solve(cholesky_factor, residuals)
                    )  # NOQA
                    - np.sum(np.log(np.diag(cholesky_factor[0])))
                    - 0.5 * residuals.size * np.log(2 * np.pi)
                )
        except LinAlgError:
            return float("-inf")
        return log_likelihood  # type: ignore

    def compute_marginal_likelihood_sample(
        self,
        kernel: Optional[Kernel] = None,
        mean: Optional[MeanModel] = None,
        jitter: Optional[float] = None,
        num_samples: int = 1000,
        output_file: str = "results.txt",
    ) -> float:
        """
        Compute the marginal likelihood by sampling.

        Args:
            kernel (Optional[Kernel], default=None): The covariance kernel
                function. If None, uses the kernel provided during
                initialization.
            mean (Optional[MeanModel], default=None): The mean function. If
                None, uses the mean function provided during initialization.
            jitter (Optional[float], default=None): The jitter value to be
                added to the measurement errors.
            num_samples (int, default=1000): Number of samples to compute.
            output_file (str, default="results.txt"): File to write the
                progress.

        Returns:
            float: The log of the estimated marginal likelihood.
        """
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        with open(output_file, "a") as f:
            sample_mean = self._compute_mean_function(mean, self.time)
            sample_error = np.sqrt(
                (jitter if jitter else 0.0) ** 2 + self.yerr2
            )  # NOQA
            sample_log_likelihoods = []
            for n in range(num_samples):
                sample = self.sample(kernel, self.time) + sample_mean
                log_likelihood = np.sum(
                    norm(loc=sample, scale=sample_error).logpdf(self.y)
                )
                sample_log_likelihoods.append(log_likelihood)
                if (n + 1) % 500 == 0:
                    estimate = logsumexp(sample_log_likelihoods) - np.log(
                        n + 1
                    )
                    print(
                        n + 1,
                        estimate,
                        file=f,
                    )
        return float(logsumexp(sample_log_likelihoods) - np.log(num_samples))

    def sample(
        self,
        kernel: Optional[Kernel] = None,
        time: Optional[np.ndarray] = None,
        add_nugget: bool = False,
    ) -> np.ndarray:
        """
        Sample from the Gaussian process given a kernel function.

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
        sample_mean = np.zeros_like(time)
        covariance_matrix = self._compute_kernel_matrix(kernel, time)
        if add_nugget:
            nugget_value = 0.01
            covariance_matrix += nugget_value * np.identity(time.size)
        return multivariate_normal(
            sample_mean, covariance_matrix, allow_singular=True
        ).rvs()

    def posterior_sample(
        self,
        kernel: Kernel,
        mean: MeanModel,
        time: np.ndarray,
    ) -> np.ndarray:
        """
        Sample from the posterior distribution of the Gaussian process.

        Args:
            kernel (Kernel): The covariance function.
            mean (MeanModel): The mean function.
            time (np.ndarray): The time points for sampling.

        Returns:
            np.ndarray: A sample from the posterior distribution.
        """
        predicted_mean, _, predicted_covariance, _ = self.prediction(
            kernel, mean, time
        )  # NOQA
        return np.random.multivariate_normal(
            predicted_mean, predicted_covariance, 1
        ).T  # NOQA

    def prediction(
        self,
        kernel: Optional[Kernel] = None,
        mean: Optional[MeanModel] = None,
        time: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict the conditional distribution of the Gaussian process.

        Args:
            kernel (Optional[Kernel], default=None): The covariance function.
                If None, uses the kernel provided during initialization.
            mean (Optional[MeanModel], default=None): The mean function. If
                None, uses the mean function provided during initialization.
            time (Optional[np.ndarray], default=None): The new time points for
                prediction. If None, uses the time points provided during
                initialization.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The
                predicted mean, standard deviation, and covariance matrix,
                and time used.
        """
        kernel = kernel if kernel else self.kernel
        mean = mean if mean else self.mean
        time = time if time is not None else self.time
        residuals = self.y - mean(self.time) if mean else self.y  # NOQA
        covariance_matrix = self.compute_covariance_matrix(kernel, self.time)
        cholesky_factor = cho_factor(covariance_matrix)
        solution = cho_solve(cholesky_factor, residuals)
        predictive_kernel = self._compute_predictive_kernel_matrix(
            kernel, time
        )  # NOQA
        predictive_cov_matrix = self._evaluate_kernel(
            kernel,
            time[:, None],
            time[None, :],
            include_white_noise=False,
        )
        mean_prediction = np.dot(
            predictive_kernel, solution
        ) + self._compute_mean_function(mean, time)
        covariance_prediction = predictive_cov_matrix - np.dot(
            predictive_kernel,
            cho_solve(cholesky_factor, predictive_kernel.T),
        )
        covariance_prediction = 0.5 * (
            covariance_prediction + covariance_prediction.T
        )
        variance_prediction = np.clip(np.diag(covariance_prediction), 0, None)
        std_deviation = np.sqrt(variance_prediction)

        return mean_prediction, std_deviation, covariance_prediction, time
