"""Kernel classes for creating and combining covariance functions."""

import numpy as np


class Kernel(object):
    """
    Base class for all kernel functions.

    Attributes:
        pars (numpy.ndarray): Array containing the kernel's hyperparameters.
    """

    requires_coordinates = False
    white_noise = False

    def __init__(self, *args: float) -> None:
        """
        Initialize the kernel with its hyperparameters.

        Args:
            *args (float): Variable number of hyperparameter values.
        """
        self.pars = np.asarray(args, dtype=float)
        if not np.isfinite(self.pars).all():
            raise ValueError("Kernel parameters must be finite")

    def __call__(self, r: np.ndarray) -> np.ndarray:  # type: ignore
        """
        Compute the kernel value between two data points.

        Args:
            r (numpy.ndarray): Difference between two data points.

        Returns:
            numpy.ndarray: Kernel value between the data points.

        Raises:
            NotImplementedError: Base class implementation doesn't define
                                a specific kernel function.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        """
        Create string representation of the kernel.

        Returns:
            str: String representation of the kernel type and hyperparameters.
        """
        return "{0}({1})".format(
            self.__class__.__name__, ", ".join(map(str, self.pars))
        )

    def __add__(self, b: "Kernel") -> "Sum":
        """
        Define addition operation between two kernels.

        Args:
            b (Kernel): Another kernel object.

        Returns:
            Sum: Sum kernel object representing the sum of the two kernels.
        """
        return Sum(self, b)

    def __radd__(self, b: "Kernel") -> "Sum":
        """
        Define right addition operation for compatibility.

        Args:
            b (Kernel): Another kernel object.

        Returns:
            Sum: Sum kernel object representing the sum of the two kernels.
        """
        return self.__add__(b)

    def __mul__(self, b: "Kernel") -> "Product":
        """
        Define multiplication operation between two kernels.

        Args:
            b (Kernel): Another kernel object.

        Returns:
            Product: Object representing the product of the two kernels.
        """
        return Product(self, b)

    def __rmul__(self, b: "Kernel") -> "Product":
        """
        Define right multiplication operation for compatibility.

        Args:
            b (Kernel): Another kernel object.

        Returns:
            Product: Object representing the product of the two kernels.
        """
        return self.__mul__(b)


class CompositeKernel(Kernel):
    """Combine two kernels in parameter order, preserving nested operations."""

    def __init__(self, k1: Kernel, k2: Kernel) -> None:
        """Combine the parameter vectors without changing either operand."""
        self.base_kernels = [k1, k2]
        self.type = "composite"
        self.pars = np.concatenate([k1.pars, k2.pars])
        self.params_number = len(self.pars)
        self.requires_coordinates = any(
            k.requires_coordinates for k in self.base_kernels
        )

    def __call__(
        self, r: np.ndarray, s: np.ndarray | None = None
    ) -> np.ndarray:
        """Evaluate at lags r or at broadcastable coordinates r and s.

        With one argument, composites containing harmonics interpret r as
        coordinates relative to the origin. Pass both coordinates for general
        nonstationary comparisons, e.g. k(t[:, None], t[None, :]).
        """
        if s is None and not self.requires_coordinates:
            return self._combine(*(child(r) for child in self.base_kernels))
        return evaluate(self, r, np.zeros_like(r) if s is None else s)

    def _combine(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        """Return the two operands separated by their arithmetic operator."""
        op = " + " if isinstance(self, Sum) else " * "
        return op.join(map(str, self.base_kernels))


class Sum(CompositeKernel):
    """Add the covariances of two independent processes."""

    def _combine(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return left + right


class Product(CompositeKernel):
    """Multiply two kernels element by element."""

    def _combine(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return left * right


def evaluate(
    kernel: Kernel,
    r: np.ndarray,
    s: np.ndarray,
    *,
    noise: bool = True,
    lag: np.ndarray | None = None,
) -> np.ndarray:
    """Share lags across kernels and omit noise for latent predictions."""
    if isinstance(kernel, CompositeKernel):
        if lag is None:
            lag = r - s
        left, right = kernel.base_kernels
        return kernel._combine(
            evaluate(left, r, s, noise=noise, lag=lag),
            evaluate(right, r, s, noise=noise, lag=lag),
        )
    if kernel.white_noise and not noise:
        return np.zeros(np.broadcast_shapes(r.shape, s.shape))
    if kernel.requires_coordinates:
        return kernel(r, s)  # type: ignore[call-arg]
    return kernel(r - s if lag is None else lag)


def rebuild_kernel(kernel: Kernel, new_params: list[float]) -> Kernel:
    """Rebuild a possibly nested kernel using a flat parameter sequence."""
    if len(new_params) != len(kernel.pars):
        raise ValueError(
            f"Expected {len(kernel.pars)} kernel parameters, "
            f"received {len(new_params)}"
        )

    def rebuild(current: Kernel, offset: int) -> tuple[Kernel, int]:
        if isinstance(current, CompositeKernel):
            children = []
            for child in current.base_kernels:
                rebuilt_child, offset = rebuild(child, offset)
                children.append(rebuilt_child)
            return type(current)(*children), offset

        count = len(current.pars)
        values = new_params[offset : offset + count]
        return type(current)(*values), offset + count

    rebuilt, consumed = rebuild(kernel, 0)
    if consumed != len(new_params):
        raise ValueError("Not all kernel parameters were consumed")
    return rebuilt
