"""Shared helpers vendored from romda.utils (pure numpy/scipy, no romda dependency)."""

import inspect
import os
import sys
import warnings
from collections.abc import Sequence
from functools import partialmethod, singledispatchmethod

import numpy as np
import scipy.io as sio
from numpy.typing import NDArray
from scipy.interpolate import interp1d

# Frames of files in the package directory (dynamodels and dynamodels.physical) are internal to dynamodels.
_PACKAGE_PREFIX = os.path.dirname(__file__) + os.sep
_HAS_SKIP_FILE_PREFIXES = sys.version_info >= (3, 12)  # warnings.warn(skip_file_prefixes=...) exists from Python 3.12


def _warn(message: str, category: type[Warning] = UserWarning) -> None:
    """Issue a warning attributed to the first frame outside dynamodels.

    That frame is the line of the call or, for a call through a subclass or a wrapper defined outside dynamodels, the
    line of that subclass or wrapper. A fixed ``stacklevel`` cannot reach it, because the number of dynamodels frames
    in between varies: ``Lorenz63(sigam=5.)`` passes through two, `Lorenz63.__init__` and `Model.__init__`, whereas
    ``model.psi0 = psi`` passes through one, the setter of `psi0`. Python shows a warning once per location by
    default, so a location inside dynamodels would also merge the warnings of all callers into one. The decorator
    ``@typechecked`` of `Model.__init__` adds no frame: typeguard 3 and later instrument the function in place,
    whereas typeguard 2 wrapped it in a function of its own.
    """
    if _HAS_SKIP_FILE_PREFIXES:
        warnings.warn(message, category, stacklevel=2, skip_file_prefixes=(_PACKAGE_PREFIX,))
        return
    frame, level = sys._getframe(1), 2  # the caller of _warn is stacklevel 2
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_PREFIX):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level if frame is not None else 2)


def _is_method(cls: type, name: str) -> bool:
    """Whether the class attribute `name` of `cls` (or of a base class) is a method rather than a value.

    A method is a staticmethod, a classmethod, a partialmethod, a singledispatchmethod or a callable that binds to
    the instance, e.g. a function defined in the class body. A partialmethod and a singledispatchmethod are not
    callable themselves, but give a method when they bind. A value may be callable too, e.g. a ufunc, a class or a
    builtin function held by a class attribute: it does not bind, and a keyword of the model may set it, whereas a
    keyword that named a method would replace the method.
    """
    attr = inspect.getattr_static(cls, name, None)
    if isinstance(attr, (staticmethod, classmethod, partialmethod, singledispatchmethod)):
        return True
    return callable(attr) and hasattr(type(attr), '__get__')


def _is_real_number(value) -> bool:
    """Whether `value` is a real number: an int or a float of Python or numpy, or a 0-d array of one, but not a bool
    (a bool is an int in Python) and not a complex number."""
    return np.ndim(value) == 0 and np.asarray(value).dtype.kind in 'iuf'


def allowed_kwargs_for_func(func, kwargs):
    """Return the subset of `kwargs` that are valid parameter names of `func`."""
    sig = inspect.signature(func)
    accepted = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in accepted}




def _num(x) -> str:
    """`x` with three significant digits for an axis label: 1.1042402826855124 -> 1.1, 2.6666666666666665 -> 2.67."""
    return f'{float(x):.3g}'


def normalized_time(
    reference_t: float, *times
) -> tuple[Sequence[np.ndarray | None], str]:
    """Rescale each array in `times` by `reference_t` and build a matching axis label."""
    if reference_t == 1.0:
        return times, '$t$'
    return [t / reference_t if t is not None else t for t in times], f'$t/{_num(reference_t)}$'


def normalized_y(
    reference_y: float | np.ndarray,
    y_labels,
    *ys,
) -> tuple[Sequence[np.ndarray | None], Sequence[str | None]]:
    """Divide each array in `ys` by `reference_y` (scalar or per-observable) and
    annotate `y_labels` accordingly."""
    Nys = [y.shape[1] for y in ys if y is not None]
    assert Nys, 'At least one y must be provided.'
    Ny = Nys[0]
    if isinstance(reference_y, (int, float)):
        if reference_y == 1.0:
            return ys, y_labels
        reference_y = reference_y * np.ones(Ny)
    reference_y = np.asarray(reference_y)
    ref = reference_y[np.newaxis, :, np.newaxis]
    ys_norm = [y.copy() / ref if y is not None else y for y in ys]
    lbls = [f'{y_labels[qi]} / ${_num(reference_y[qi])}$' for qi in range(Ny)]
    return ys_norm, lbls


def normalized_alpha(alpha, alpha_keys, alpha_labels, reference_a=None):
    """Divide each estimated parameter in `alpha` by its `reference_a` value (default
    1.0) and annotate `alpha_labels` accordingly."""
    reference_alpha = {key: 1.0 for key in alpha_keys}
    # default to the raw key for estimated parameters without a pretty label (e.g. ESN 'svd_0')
    alpha_lbls = {**{key: key for key in alpha_keys}, **alpha_labels}
    alpha = alpha.copy()
    if reference_a is not None and isinstance(reference_a, dict):
        for ai, key in enumerate(alpha_keys):
            ref = reference_a.get(key, 1.0)
            reference_alpha[key] = ref
            if ref != 1.0:
                alpha_lbls[key] += f' / {_num(ref)}'
            alpha[:, ai] /= ref
    return alpha, alpha_lbls



def mean_vector_to_ensemble(rng: np.random.Generator,
                            mean_vec: NDArray[np.floating],
                            std: float | NDArray[np.floating] | list[float] | dict[str, float | list[float] | tuple[float, float]],
                            m: int,
                            method: str = 'uniform',
                            ensure_mean_at_init: bool = False) -> np.ndarray:
    """Perturb a mean state/parameter vector to build an initial ensemble.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator used to draw the perturbations.
    mean_vec : ndarray
        Mean vector to perturb, shape ``(state_dim,)``.
    std : float, ndarray, list or dict
        Uncertainty around `mean_vec`. A float or array gives a relative standard
        deviation applied multiplicatively to every component of `mean_vec`. A
        dict (one entry per estimated parameter) gives, for ``method='uniform'``,
        ``[min, max]`` bounds per parameter, or, for ``method='normal'``, a
        location/scale derived from those bounds (or a single value).
    m : int
        Ensemble size.
    method : {'uniform', 'normal'}, optional
        Sampling distribution. Default ``'uniform'``.
    ensure_mean_at_init : bool, optional
        If True, overwrite the first ensemble member with the unperturbed mean.
        Default False.

    Returns
    -------
    np.ndarray
        Ensemble array, shape ``(state_dim, m)``.
    """
    if method not in ['uniform', 'normal']:
        raise ValueError(f'Distribution "{method}" not supported. Choose "uniform" or "normal".')

    mean_vec = np.asarray(mean_vec.copy())
    if mean_vec.ndim > 1:
        mean_vec = np.atleast_1d(mean_vec.squeeze())  # Ensure mean_vec is 1D


    # Case 1: std is a dictionary (for estimated parameters 'alpha')
    if isinstance(std, dict):
        ensemble_ = []
        for sa in std.values():
            if method == 'uniform':
                # For uniform, std values are [min_val, max_val]
                ensemble_.append(rng.uniform(low=sa[0], high=sa[1], size=m)) #type: ignore
            else: # normal
                # Use mean of bounds as location, and half the range as a heuristic scale (std)
                loc = np.mean(sa)
                if isinstance(sa, (list, tuple)) and len(sa) == 2:      # bounds: a list or a tuple alike
                    scale = (sa[1] - sa[0]) / 4.0
                else:
                    scale = abs(loc) * 0.5
                ensemble_.append(rng.normal(loc=loc, scale=scale, size=m))
        ensemble_ = np.array(ensemble_) # Shape: (num_params, m)

    # Case 2: std is a single number or a different std for each component (relative standard deviation for state or parameters)
    elif isinstance(std, (int, float, list, np.ndarray)) and not isinstance(std, bool):
        std = float(std) if np.isscalar(std) else np.asarray(std, dtype=float)
        if method == 'uniform':
            # ensure std is an array with. compatible shape
            if isinstance(std, float):
                std = std * np.ones_like(mean_vec)
            if std.ndim == 1:
                std = std[:, np.newaxis]


            perturbation = 1.0 + rng.uniform(-std, std, size=(mean_vec.size, m))
            ensemble_ = mean_vec[:, np.newaxis] * perturbation

        else: # normal: independent per-component perturbation, std relative to the mean
            # The covariance is diagonal, so sample component-wise -- equivalent to
            # multivariate_normal(mean, diag((mean*std)^2)) without its SVD of the
            # (N, N) covariance, which dominated init_ensemble for field-sized states
            def _normal(mu):
                return mu[:, np.newaxis] + rng.normal(size=(mu.size, m)) * np.abs(mu * std)[:, np.newaxis]

            if np.iscomplexobj(mean_vec):
                # Handle complex state by perturbing real and imaginary parts independently
                ensemble_ = _normal(np.real(mean_vec)) + 1j * _normal(np.imag(mean_vec))
            else:
                ensemble_ = _normal(mean_vec)

    else:
        raise TypeError(f'Initial std must be a number, an array or a dict, not {type(std)}')


    # Replace the first member with the unperturbed mean
    if ensure_mean_at_init and ensemble_ is not None:
        ensemble_[:, 0] = mean_vec

    return ensemble_


def Cheb(Nc, lims=(0, 1), getg=False):
    """Compute the Chebyshev collocation derivative matrix and grid.

    Parameters
    ----------
    Nc : int
        Number of Chebyshev intervals; the grid has ``Nc + 1`` points.
    lims : tuple of float, optional
        Domain limits. If ``lims[0] == 0``, the grid is mapped from $[-1, 1]$ to
        $[0, 1]$. Default ``(0, 1)``.
    getg : bool, optional
        If True, also return the grid points. Default False.

    Returns
    -------
    D : np.ndarray
        Chebyshev differentiation matrix, shape ``(Nc + 1, Nc + 1)``.
    g : np.ndarray, optional
        Chebyshev grid points, shape ``(Nc + 1,)``. Only returned if `getg` is True.
    """
    g = - np.cos(np.pi * np.arange(Nc + 1, dtype=float) / Nc)
    c = np.hstack([2., np.ones(Nc - 1), 2.]) * (-1) ** np.arange(Nc + 1)
    X = np.outer(g, np.ones(Nc + 1))
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(Nc + 1))
    D -= np.diag(D.sum(1))

    # Modify
    if lims[0] == 0:
        g = (g + 1.) / 2.
    if getg:
        return D, g
    else:
        return D


def interpolate(t_y, y, t_eval, fill_values: tuple[float, float] | str | None = None):
    """Linearly interpolate `y(t_y)` (along its leading axis) at `t_eval`.

    Parameters
    ----------
    t_y : array-like
        Time points of `y`, shape ``(T,)``.
    y : array-like
        Values to interpolate, shape ``(T, ...)``.
    t_eval : array-like
        Time points at which to evaluate the interpolant.
    fill_values : tuple of float or str, optional
        Value(s) used outside the range of `t_y`. Defaults to ``(y[0], y[-1])``
        (constant extrapolation); see `scipy.interpolate.interp1d`'s
        ``fill_value`` for accepted values.

    Returns
    -------
    np.ndarray
        Interpolated values at `t_eval`, shape ``(len(t_eval), ...)``.
    """
    if fill_values is None:
        fill_values = (y[0], y[-1])

    interpolator = interp1d(t_y, y,
                            axis=0,  # interpolate along columns
                            bounds_error=False,
                            kind='linear',
                            fill_value=fill_values # type: ignore
                            )
    return interpolator(t_eval)


def load_from_mat_file(filename, squeeze_me=True):
    """Load a ``.mat`` file as a dict (thin wrapper around `scipy.io.loadmat`)."""
    return sio.loadmat(filename, appendmat=True, squeeze_me=squeeze_me)


def save_to_mat_file(filename, data: dict, oned_as='column', do_compression=True):
    """Save `data` to a ``.mat`` file, creating parent directories (wraps `scipy.io.savemat`)."""
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    sio.savemat(filename, data, oned_as=oned_as, do_compression=do_compression)


def create_dataset(model_class, data_folder, num_lyap_times=300,
                              noise_level=0.02, seed=0, **kwargs):
    """Long noisy time series of any `Model`, cached as a .mat file in `data_folder`.

    Integrates a fresh ``model_class(**kwargs)`` for `num_lyap_times` Lyapunov times
    and adds Gaussian noise of `noise_level` times each component's standard
    deviation (seeded by `seed`). The *full* state is returned — a data-driven model
    trains on all the state variables; select its inputs downstream.

    The cache file is keyed by `Model.filename` (which encodes the non-default
    parameters, ``fixed_params`` such as Lorenz96's ``Nx`` included), plus `dt` if
    it is not the default of the model, the record length, noise level and seed.

    Returns
    -------
    tuple
        ``(dict(clean_data, noisy_data, t, N_lyap), filename)`` — arrays of shape
        ``(Nt, Nphi)``, the time vector, the steps per Lyapunov time, and the full
        path of the .mat cache.
    """
    model = model_class(**kwargs)
    N_lyap = int(model.t_lyap / model.dt)
    # a dt other than the class default enters the key (the default keeps the names of earlier caches)
    dt_key = f'_dt{model.dt}' if model.dt != model_class().dt else ''     # also a dt set by a case
    filename = os.path.join(
        data_folder, f'{model.filename}{dt_key}_Nlyap{num_lyap_times}_noise{noise_level}_seed{seed}')

    try:
        dataset = load_from_mat_file(filename)
    except FileNotFoundError:
        pass
    else:
        # A cache with the wrong state dimension must fail loudly, not silently
        # train a network on the wrong system: e.g. a file written before
        # `Model.filename` encoded structural parameters such as Lorenz96's `Nx`.
        n_cached = np.shape(dataset['clean_data'])[1]
        if n_cached != model.Nphi:
            raise RuntimeError(
                f"Cached dataset '{filename}' has state dimension {n_cached}, but "
                f'{model_class.__name__}(**kwargs) has Nphi={model.Nphi}. The cache key '
                f"(Model.filename = '{model.filename}') is not disambiguating the "
                'structural parameters — most likely a cache written by an older '
                'dynamodels without the fixed_params filename suffix. Delete the '
                'stale file and rerun.')
        return dataset, filename

    model.create_long_timeseries(Nt=num_lyap_times * N_lyap)
    clean = model.hist[:, :model.Nphi, 0].copy()

    rng = np.random.default_rng(seed)
    noisy = clean + rng.normal(scale=noise_level * clean.std(axis=0), size=clean.shape)

    dataset = dict(clean_data=clean, noisy_data=noisy, t=model.hist_t, N_lyap=N_lyap)
    save_to_mat_file(filename, dataset)
    return dataset, filename
