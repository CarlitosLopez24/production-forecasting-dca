"""Arps decline-curve helpers used by the notebook.

Rates are in m3/d of oil, time t is in months since first production.
"""
import numpy as np
from scipy.optimize import curve_fit

DAYS_PER_MONTH = 30.4375


def hyperbolic(t, qi, di, b):
    """Arps hyperbolic rate. di is the nominal initial decline per month."""
    return qi / np.power(1.0 + b * di * t, 1.0 / b)


def exponential(t, qi, di):
    return qi * np.exp(-di * t)


def modified_hyperbolic(t, qi, di, b, d_min):
    """Hyperbolic decline that switches to exponential when the decline rate
    falls to d_min (nominal, per month). Standard practice for shale wells,
    because a pure hyperbolic with b >= 1 gives an unbounded EUR."""
    t = np.asarray(t, dtype=float)
    # time at which the instantaneous decline D(t) = di / (1 + b di t) reaches d_min
    t_sw = (di / d_min - 1.0) / (b * di) if di > d_min else 0.0
    q_sw = hyperbolic(t_sw, qi, di, b)
    return np.where(t < t_sw, hyperbolic(t, qi, di, b), q_sw * np.exp(-d_min * (t - t_sw)))


def fit_hyperbolic(t, q, b_bounds=(0.01, 2.0)):
    """Least-squares fit on log-rate so early high rates do not dominate.
    Returns (qi, di, b) or None if the fit fails."""
    t = np.asarray(t, float)
    q = np.asarray(q, float)
    mask = np.isfinite(q) & (q > 0)
    t, q = t[mask], q[mask]
    if len(t) < 6:
        return None
    p0 = (q.max(), 0.15, 1.0)
    lower = (q.max() * 0.5, 1e-4, b_bounds[0])
    upper = (q.max() * 3.0, 5.0, b_bounds[1])

    def log_model(tt, qi, di, b):
        return np.log(hyperbolic(tt, qi, di, b))

    try:
        popt, _ = curve_fit(log_model, t, np.log(q), p0=p0, bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    return tuple(popt)


def cumulative(rate_fn, months, *params):
    """Cumulative volume (m3) over the given number of months, monthly steps."""
    t = np.arange(months) + 0.5
    return float(np.sum(rate_fn(t, *params)) * DAYS_PER_MONTH)


def annual_to_monthly_nominal(d_annual_effective):
    """Convert an effective annual decline (e.g. 0.08) to a nominal monthly decline."""
    return -np.log(1.0 - d_annual_effective) / 12.0
