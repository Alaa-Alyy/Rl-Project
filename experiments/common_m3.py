"""Shared helpers for the Member 3 result scripts."""
import re

import numpy as np

# two-sided 95% t values, key = degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def split_tag(tag):
    """'mixed_seed1_lr...' -> ('mixed', 1, 'lr...')."""
    m = re.match(r"(.+?)_seed(\d+)_(.+)", tag)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else None


def ci95(values, axis=0):
    """Half-width of the 95% CI across seeds."""
    v = np.asarray(values, float)
    n = v.shape[axis]
    if n < 2:
        return np.zeros_like(v.mean(axis=axis))
    return T95.get(n - 1, 1.96) * v.std(axis=axis, ddof=1) / np.sqrt(n)
