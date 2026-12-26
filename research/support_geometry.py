"""Check marginal training support against the actual floating-point partition."""

import numpy as np
from measure import require
from observed_support import occupied
from oracle import exact_choice
from sklearn_slice import ticks


def cells(domain, changes):
    """Cell starts in the closed observed span. Cuts go to the upper cell."""
    require(
        domain.ndim == 1
        and domain.dtype == np.float32
        and len(domain) >= 2
        and np.all(domain[1:] > domain[:-1])
        and np.isfinite(domain).all()
    )
    require(
        changes.ndim == 1
        and changes.dtype == np.float32
        and np.isfinite(changes).all()
        and np.all(changes[1:] > changes[:-1])
    )
    mask = (changes > domain[0]) & (changes <= domain[-1])
    return np.concatenate((domain[:1], changes[mask]))


def certificate(domain, changes):
    """A sufficient condition. Its failure gives no negative answer."""
    starts = cells(domain, changes)
    first, last = occupied(domain, starts)
    full = first <= last
    # Directly assigning each observed value verifies the interval search.
    owners = np.searchsorted(starts, domain, side="right") - 1
    require(np.array_equal(np.bincount(owners, minlength=len(starts)) > 0, full))
    anchored = np.isin(starts, domain)
    require(np.all(~anchored | full))
    return {
        "cells": len(starts),
        "empty_cells": int((~full).sum()),
        "covered": bool(full.all()),
        "starts_observed": bool(anchored.all()),
    }


def halves(origin, domain):
    a, b = float(domain[0]), float(domain[-1])
    x = float(origin)
    return [
        (a, b),
        (a, min(b, x)) if x >= a else None,
        (max(a, x), b) if x <= b else None,
    ]


def probes(domain, choices):
    best, lower, higher = choices

    def floor(v):
        if v is None:
            return []
        i = int(np.searchsorted(domain, v, side="right")) - 1
        return [] if i < 0 else [float(domain[i])]

    def ceiling(v):
        if v is None:
            return []
        i = int(np.searchsorted(domain, v, side="left"))
        return [] if i == len(domain) else [float(domain[i])]

    return {
        "adjacent": sorted(set(floor(best) + ceiling(best))),
        "two_sides": sorted(set(floor(lower) + ceiling(higher))),
    }


def compare(origin, continuous, supported, cert, adjacent, sides, span):
    """Check the implications using exact binary32 distance units."""
    require(span > 0)
    if continuous is None:
        require(supported is None and adjacent is None and sides is None)
        return {"extra_fraction": None, "extra_one_percent": False}
    if cert["covered"]:
        require(
            supported is not None and sides == supported,
            "Covered cells lost a supported answer",
        )
    if cert["starts_observed"] and continuous > float(origin):
        require(continuous == supported, "A higher observed start was lost")
    if supported is None:
        require(adjacent is None and sides is None)
        return {"extra_fraction": None, "extra_one_percent": False}
    x = ticks(origin)
    extra = abs(ticks(supported) - x) - abs(ticks(continuous) - x)
    require(extra >= 0)
    if extra == 0:
        require(supported >= continuous)
    return {"extra_fraction": extra / span, "extra_one_percent": extra * 100 >= span}


def select_native(points, values, prob, x, target, up):
    if not len(points):
        return None
    idx = np.searchsorted(values, points)
    require(np.array_equal(values[idx], points))
    return exact_choice(values[idx], prob[idx], x, target, up)
