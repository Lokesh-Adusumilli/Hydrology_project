from __future__ import annotations

import numpy as np


def nse(obs, sim) -> float:
    """Nash-Sutcliffe Efficiency."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)

    mask = ~(np.isnan(obs) | np.isnan(sim))
    obs, sim = obs[mask], sim[mask]

    if len(obs) < 30:
        return np.nan

    denom = np.sum((obs - obs.mean()) ** 2)
    if denom < 1e-10:
        return np.nan

    return float(1.0 - np.sum((obs - sim) ** 2) / denom)


def smape(obs, sim) -> float:
    """Symmetric mean absolute percentage error, in percent."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)

    mask = ~(np.isnan(obs) | np.isnan(sim))
    obs, sim = obs[mask], sim[mask]

    if len(obs) == 0:
        return np.nan

    denom = np.abs(obs) + np.abs(sim) + 1e-8
    return float(100.0 * np.mean(2.0 * np.abs(sim - obs) / denom))


def rmse(obs, sim) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)

    mask = ~(np.isnan(obs) | np.isnan(sim))
    obs, sim = obs[mask], sim[mask]

    if len(obs) == 0:
        return np.nan

    return float(np.sqrt(np.mean((sim - obs) ** 2)))


def mae(obs, sim) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)

    mask = ~(np.isnan(obs) | np.isnan(sim))
    obs, sim = obs[mask], sim[mask]

    if len(obs) == 0:
        return np.nan

    return float(np.mean(np.abs(sim - obs)))


def metric_dict(obs, sim) -> dict:
    return {
        "nse": nse(obs, sim),
        "smape": smape(obs, sim),
        "rmse": rmse(obs, sim),
        "mae": mae(obs, sim),
    }