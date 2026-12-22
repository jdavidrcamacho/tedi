"""Covariance functions for time series.

Use finite hyperparameters, positive periods, length scales and shape
parameters, and a positive integer harmonic count. Amplitudes are squared.
Stationary kernels accept arrays of time differences. Harmonic kernels take
two broadcastable arrays of absolute coordinates in the same time units.
Combine instances with + and * to add or multiply their covariances.
"""

import numpy as np

from .utils.kernels import Kernel

pi, exp, sine, cosine, sqrt = np.pi, np.exp, np.sin, np.cos, np.sqrt
__all__ = [
    "Constant",
    "WhiteNoise",
    "SquaredExponential",
    "Periodic",
    "QuasiPeriodic",
    "RationalQuadratic",
    "Cosine",
    "Exponential",
    "Matern32",
    "Matern52",
    "RQP",
    "Paciorek",
    "PiecewiseSE",
    "PiecewiseRQ",
    "NewPeriodic",
    "QuasiNewPeriodic",
    "NewRQP",
    "HarmonicPeriodic",
    "QuasiHarmonicPeriodic",
]


class Constant(Kernel):
    """Constant covariance function.

    Model an unknown shared offset with variance c**2.

    Args:
        c: Standard deviation of the shared offset.
    """

    def __init__(self, c: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(c)
        self.c: float = c
        self.params_number: int = 1

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.c**2 * np.ones_like(r)


class WhiteNoise(Kernel):
    """White noise covariance function.

    Add independent noise of standard deviation wn per observation.

    Args:
        wn: Observation noise standard deviation.
    """

    white_noise = True

    def __init__(self, wn: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(wn)
        self.wn: float = wn
        self.type: str = "stationary"
        self.params_number: int = 1

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return wn**2 on the matrix diagonal or at zero vector lags.

        Matrix entries represent observations in matching order, so
        duplicate timestamps still have independent noise.
        """
        if r.ndim == 2:
            return self.wn**2 * np.eye(*r.shape)
        return self.wn**2 * np.equal(r, 0)


class SquaredExponential(Kernel):
    """Squared exponential covariance function.

    Model smooth variations with a Gaussian decay in squared lag.

    Args:
        amp: Amplitude in measurement units.
        ell: Positive correlation length.
    """

    def __init__(self, amp: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, ell)
        if ell <= 0:
            raise ValueError("ell must be positive")
        self.amp = amp
        self.ell = ell
        self.params_number = 2

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.amp**2 * exp(-0.5 * r**2 / self.ell**2)


class Periodic(Kernel):
    """Periodic covariance function.

    Repeat a smooth covariance exactly every p time units.

    Args:
        amp: Amplitude in measurement units.
        p: Positive period in time units.
        ell: Positive correlation length.
    """

    def __init__(self, amp: float, p: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, p, ell)
        if min(p, ell) <= 0:
            raise ValueError("p, ell must be positive")
        self.amp: float = amp
        self.ell: float = ell
        self.p: float = p
        self.params_number: int = 3

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.amp**2 * exp(
            -2 * sine(pi * abs(r) / self.p) ** 2 / self.ell**2
        )  # NOQA


class QuasiPeriodic(Kernel):
    """Quasi-periodic covariance function.

    Dampen a periodic covariance with a Gaussian envelope.

    Args:
        amp: Amplitude in measurement units.
        ell_e: Positive decay length in time units.
        p: Positive period in time units.
        ell_p: Positive length scale in periodic coordinates.
    """

    def __init__(
        self, amp: float, ell_e: float, p: float, ell_p: float
    ) -> None:  # NOQA
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, ell_e, p, ell_p)
        if min(ell_e, p, ell_p) <= 0:
            raise ValueError("ell_e, p, ell_p must be positive")
        self.amp: float = amp
        self.ell_e: float = ell_e
        self.p: float = p
        self.ell_p: float = ell_p
        self.params_number: int = 4

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.amp**2 * exp(
            -2 * sine(pi * abs(r) / self.p) ** 2 / self.ell_p**2
            - r**2 / (2 * self.ell_e**2)
        )


class RationalQuadratic(Kernel):
    """Rational quadratic covariance function.

    Mix squared exponentials over a range of length scales.

    Args:
        amp: Amplitude in measurement units.
        alpha: Positive rational quadratic shape parameter.
        ell: Positive correlation length.
    """

    def __init__(self, amp: float, alpha: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, alpha, ell)
        if min(alpha, ell) <= 0:
            raise ValueError("alpha, ell must be positive")
        self.amp: float = amp
        self.alpha: float = alpha
        self.ell: float = ell
        self.params_number: int = 3

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.amp**2 * (
            1 + 0.5 * r**2 / (self.alpha * self.ell**2)
        ) ** (-self.alpha)


class Cosine(Kernel):
    """Cosine covariance function.

    Model a sinusoid with covariance amp**2 * cos(2*pi*r/p).

    Args:
        amp: Amplitude in measurement units.
        p: Positive period in time units.
    """

    def __init__(self, amp: float, p: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, p)
        if p <= 0:
            raise ValueError("p must be positive")
        self.amp: float = amp
        self.p: float = p
        self.params_number: int = 2

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.amp**2 * cosine(2 * pi * abs(r) / self.p)


class Exponential(Kernel):
    """Exponential covariance function.

    Model exponential decay with e-folding time ell.

    Args:
        amp: Amplitude in measurement units.
        ell: Positive correlation length.
    """

    def __init__(self, amp: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, ell)
        if ell <= 0:
            raise ValueError("ell must be positive")
        self.amp: float = amp
        self.ell: float = ell
        self.params_number: int = 2

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.amp**2 * exp(-abs(r) / self.ell)


class Matern32(Kernel):
    """Matérn covariance function with smoothness 3/2.

    Args:
        amp: Amplitude in measurement units.
        ell: Positive correlation length.
    """

    def __init__(self, amp: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, ell)
        if ell <= 0:
            raise ValueError("ell must be positive")
        self.amp: float = amp
        self.ell: float = ell
        self.params_number: int = 2

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        sqrt_3_r_ell = sqrt(3) * abs(r) / self.ell
        return self.amp**2 * (1 + sqrt_3_r_ell) * exp(-sqrt_3_r_ell)


class Matern52(Kernel):
    """Matérn covariance function with smoothness 5/2.

    Args:
        amp: Amplitude in measurement units.
        ell: Positive correlation length.
    """

    def __init__(self, amp: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, ell)
        if ell <= 0:
            raise ValueError("ell must be positive")
        self.amp: float = amp
        self.ell: float = ell
        self.params_number: int = 2

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        abs_r, sqrt_5 = abs(r), sqrt(5)
        minus_sqrt_5_r_ell = -sqrt_5 * abs_r / self.ell
        return (
            self.amp**2
            * (
                1
                + (3 * sqrt_5 * self.ell * abs_r + 5 * abs_r**2)
                / (3 * self.ell**2)  # NOQA
            )
            * exp(minus_sqrt_5_r_ell)
        )


class RQP(Kernel):
    """Rational quadratic multiplied by a periodic covariance function.

    Dampen a periodic kernel with a rational quadratic envelope.

    Args:
        amp: Amplitude in measurement units.
        alpha: Positive rational quadratic shape parameter.
        ell_e: Positive decay length in time units.
        p: Positive period in time units.
        ell_p: Positive length scale in periodic coordinates.
    """

    def __init__(
        self, amp: float, alpha: float, ell_e: float, p: float, ell_p: float
    ) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, alpha, ell_e, p, ell_p)
        if min(alpha, ell_e, p, ell_p) <= 0:
            raise ValueError("alpha, ell_e, p, ell_p must be positive")
        self.amp = amp
        self.alpha = alpha
        self.ell_e = ell_e
        self.p = p
        self.ell_p = ell_p
        self.params_number = 5

    def __call__(self, r):
        """Return covariance for each lag in r, preserving its shape."""
        per_component = exp(
            -2 * sine(pi * abs(r) / self.p) ** 2 / self.ell_p**2
        )  # NOQA
        rq_component = 1 + r**2 / (2 * self.alpha * self.ell_e**2)
        return (
            self.amp**2
            * per_component
            / (np.sign(rq_component) * abs(rq_component) ** self.alpha)
        )


class Paciorek(Kernel):
    """Paciorek covariance function.

    Combine two fixed length scales in a stationary covariance.

    Args:
        amp: Amplitude in measurement units.
        ell_1: First positive length scale.
        ell_2: Second positive length scale.
    """

    def __init__(self, amp: float, ell_1: float, ell_2: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, ell_1, ell_2)
        if min(ell_1, ell_2) <= 0:
            raise ValueError("ell_1, ell_2 must be positive")
        self.amp: float = amp
        self.ell_1: float = ell_1
        self.ell_2: float = ell_2
        self.params_number: int = 3

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        length_scales = sqrt(
            2 * self.ell_1 * self.ell_2 / (self.ell_1**2 + self.ell_2**2)
        )
        exp_decay = exp(-2 * r * r / (self.ell_1**2 + self.ell_2**2))
        return self.amp**2 * length_scales * exp_decay


class PiecewiseSE(Kernel):
    """Squared exponential function multiplied by a piecewise linear function
    with compact support.

    Taper a squared exponential to zero at lag eta3/2.

    Args:
        eta1: Amplitude in measurement units.
        eta2: Positive correlation length in time units.
        eta3: Positive full width of the support interval.
    """

    def __init__(self, eta1: float, eta2: float, eta3: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(eta1, eta2, eta3)
        if min(eta2, eta3) <= 0:
            raise ValueError("eta2, eta3 must be positive")
        self.eta1: float = eta1
        self.eta2: float = eta2
        self.eta3: float = eta3
        self.params_number: int = 3

    def __call__(self, r):
        """Return covariance for each lag in r, preserving its shape."""
        SE_term = self.eta1**2 * exp(-0.5 * abs(r) ** 2 / self.eta2**2)
        abs_r_normalized = abs(r / (0.5 * self.eta3))
        piecewise = (3 * abs_r_normalized + 1) * (1 - abs_r_normalized) ** 3
        piecewise = np.where(abs_r_normalized > 1, 0, piecewise)
        return SE_term * piecewise


class PiecewiseRQ(Kernel):
    """Rational quadratic function multiplied by a piecewise linear function
    with compact support.

    Taper a rational quadratic to zero at lag eta3/2.

    Args:
        eta1: Amplitude in measurement units.
        alpha: Positive rational quadratic shape parameter.
        eta2: Positive correlation length in time units.
        eta3: Positive full width of the support interval.
    """

    def __init__(
        self, eta1: float, alpha: float, eta2: float, eta3: float
    ) -> None:  # NOQA
        """Store parameters in the order used by kernel updates."""
        super().__init__(eta1, alpha, eta2, eta3)
        if min(alpha, eta2, eta3) <= 0:
            raise ValueError("alpha, eta2, eta3 must be positive")
        self.eta1: float = eta1
        self.alpha: float = alpha
        self.eta2: float = eta2
        self.eta3: float = eta3
        self.params_number: int = 4

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        rq_term = self.eta1**2 * (
            1 + 0.5 * abs(r) ** 2 / (self.alpha * self.eta2**2)
        ) ** (-self.alpha)
        abs_r_normalized = abs(r / (0.5 * self.eta3))
        piecewise = (3 * abs_r_normalized + 1) * (1 - abs_r_normalized) ** 3
        piecewise = np.where(abs_r_normalized > 1, 0, piecewise)
        k = rq_term * piecewise
        return k


class NewPeriodic(Kernel):
    """New periodic covariance function obtained by mapping (or warping) the
    rational quadratic function into a two-dimensional space.

    Args:
        amp: Amplitude in measurement units.
        alpha: Positive rational quadratic shape parameter.
        p: Positive period in time units.
        ell: Positive correlation length.
    """

    def __init__(self, amp: float, alpha: float, p: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, alpha, p, ell)
        if min(alpha, p, ell) <= 0:
            raise ValueError("alpha, p, ell must be positive")
        self.amp: float = amp
        self.alpha: float = alpha
        self.p: float = p
        self.ell: float = ell
        self.params_number: int = 4

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        return self.amp**2 * (
            1
            + 2
            * sine(pi * abs(r) / self.p) ** 2
            / (self.alpha * self.ell**2)  # NOQA
        ) ** (-self.alpha)


class QuasiNewPeriodic(Kernel):
    """Multiply the new periodic covariance function with a squared exponential
    covariance function.

    Dampen a periodic rational quadratic with a Gaussian envelope.

    Args:
        amp: Amplitude in measurement units.
        alpha: Positive rational quadratic shape parameter.
        ell_e: Positive decay length in time units.
        p: Positive period in time units.
        ell_p: Positive length scale in periodic coordinates.
    """

    def __init__(
        self, amp: float, alpha: float, ell_e: float, p: float, ell_p: float
    ) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, alpha, ell_e, p, ell_p)
        if min(alpha, ell_e, p, ell_p) <= 0:
            raise ValueError("alpha, ell_e, p, ell_p must be positive")
        self.amp: float = amp
        self.alpha: float = alpha
        self.ell_e: float = ell_e
        self.p: float = p
        self.ell_p: float = ell_p
        self.params_number: int = 5

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        abs_r = abs(r)
        per_component = (
            1
            + 2
            * sine(pi * abs_r / self.p) ** 2
            / (self.alpha * self.ell_p**2)  # NOQA
        ) ** (-self.alpha)
        exp_component = exp(-0.5 * abs_r**2 / self.ell_e**2)
        return self.amp**2 * per_component * exp_component


class NewRQP(Kernel):
    """Multiply the new periodic covariance function with a rational quadratic
    function.

    Args:
        amp: Amplitude in measurement units.
        alpha1: Positive shape parameter of the decay envelope.
        alpha2: Positive shape parameter of the periodic kernel.
        ell_e: Positive decay length in time units.
        p: Positive period in time units.
        ell_p: Positive length scale in periodic coordinates.
    """

    def __init__(
        self,
        amp: float,
        alpha1: float,
        alpha2: float,
        ell_e: float,
        p: float,
        ell_p: float,
    ) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(amp, alpha1, alpha2, ell_e, p, ell_p)
        if min(alpha1, alpha2, ell_e, p, ell_p) <= 0:
            raise ValueError(
                "alpha1, alpha2, ell_e, p, ell_p must be positive"
            )
        self.amp: float = amp
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.ell_e: float = ell_e
        self.p: float = p
        self.ell_p: float = ell_p
        self.params_number: int = 6

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Return covariance for each lag in r, preserving its shape."""
        abs_r = np.abs(r)
        alpha1_component = (
            1 + 0.5 * abs_r**2 / (self.alpha1 * self.ell_e**2)
        ) ** (  # NOQA
            -self.alpha1
        )
        alpha2_component = (
            1
            + 2
            * sine(pi * abs_r / self.p) ** 2
            / (self.alpha2 * self.ell_p**2)  # NOQA
        ) ** (-self.alpha2)
        return self.amp**2 * alpha1_component * alpha2_component


def _harmonic_components(
    time: np.ndarray, number_harmonics: int, period: float
) -> tuple[np.ndarray, np.ndarray]:
    """Map times to the finite Fourier feature space used by the kernel."""
    harmonics = np.arange(1, number_harmonics + 1)
    angles = 2 * pi * np.asarray(time)[..., None] * harmonics / period
    return np.sum(cosine(angles), axis=-1), np.sum(sine(angles), axis=-1)


class HarmonicPeriodic(Kernel):
    """Definition of a new periodic covariance function.

    Models a periodic signal with a specified number of harmonics.

    Args:
        n: Positive integer number of harmonics, starting at one.
        amp: Amplitude in measurement units.
        p: Positive period in time units.
        ell: Positive correlation length.
    """

    requires_coordinates = True

    def __init__(self, n: int, amp: float, p: float, ell: float) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(n, amp, p, ell)
        if min(p, ell) <= 0:
            raise ValueError("p, ell must be positive")
        if n < 1 or int(n) != n:
            raise ValueError("n must be a positive integer")
        self.n: int = n
        self.amp: float = amp
        self.ell: float = ell
        self.p: float = p
        self.params_number: int = 4

    def __call__(self, r: np.ndarray, s: np.ndarray) -> np.ndarray:  # type: ignore  # NOQA
        """Return covariance at broadcastable times r and s.

        Use column and row vectors to obtain a pairwise matrix.
        """
        first_cos, first_sin = _harmonic_components(r, self.n, self.p)
        second_cos, second_sin = _harmonic_components(s, self.n, self.p)
        squared_distance = (first_cos - second_cos) ** 2 + (
            first_sin - second_sin
        ) ** 2
        return self.amp**2 * exp(-0.5 * squared_distance / self.ell**2)


class QuasiHarmonicPeriodic(Kernel):
    """Harmonic periodic multiplied by a squared exponential covariance function.

    Args:
        n: Positive integer number of harmonics, starting at one.
        amp: Amplitude in measurement units.
        ell_e: Positive decay length in time units.
        p: Positive period in time units.
        ell_p: Positive length scale in periodic coordinates.
    """

    requires_coordinates = True

    def __init__(
        self, n: int, amp: float, ell_e: float, p: float, ell_p: float
    ) -> None:
        """Store parameters in the order used by kernel updates."""
        super().__init__(n, amp, ell_e, p, ell_p)
        if min(ell_e, p, ell_p) <= 0:
            raise ValueError("ell_e, p, ell_p must be positive")
        if n < 1 or int(n) != n:
            raise ValueError("n must be a positive integer")
        self.n: int = n
        self.amp: float = amp
        self.ell_e: float = ell_e
        self.p: float = p
        self.ell_p: float = ell_p
        self.params_number: int = 5

    def __call__(self, r: np.ndarray, s: np.ndarray) -> np.ndarray:  # type: ignore  # NOQA
        """Return covariance at broadcastable times r and s.

        Use column and row vectors to obtain a pairwise matrix.
        """
        first_cos, first_sin = _harmonic_components(r, self.n, self.p)
        second_cos, second_sin = _harmonic_components(s, self.n, self.p)
        squared_distance = (first_cos - second_cos) ** 2 + (
            first_sin - second_sin
        ) ** 2
        hp_kernel = exp(-0.5 * squared_distance / self.ell_p**2)
        se_kernel = exp(-0.5 * abs(r - s) ** 2 / self.ell_e**2)
        return self.amp**2 * hp_kernel * se_kernel
