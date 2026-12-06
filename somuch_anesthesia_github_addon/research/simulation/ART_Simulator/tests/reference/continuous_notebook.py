"""Unmodified reference functions from user notebook cell 21 (0-based)."""
from collections import deque
import numpy as np
BIN_S = 5
MEDIAN_WINDOW_S = EMA_TAU_S = 5.0

def smooth_spi(times, values):

    queue = deque()
    output = np.full(len(values), np.nan)

    previous = None
    state = None

    for i, (t, v) in enumerate(zip(times, values)):

        if not np.isfinite(v):

            queue.clear()
            previous = None
            state = None

            continue

        if (
            previous is not None
            and t - previous > BIN_S + 1e-6
        ):

            queue.clear()
            previous = None
            state = None

        queue.append((t, v))

        while queue and queue[0][0] < t - MEDIAN_WINDOW_S:
            queue.popleft()

        median = np.median(
            [v for _, v in queue]
        )

        if state is None:

            state = median

        else:

            alpha = -np.expm1(
                -(t - previous) / EMA_TAU_S
            )

            state += alpha * (median - state)

        output[i] = state
        previous = t

    return output

def continuous_normalization(values, reference):

    values = np.asarray(values, dtype=float)

    result = np.full(len(values), np.nan)

    valid = np.isfinite(values) & (values >= 0)

    result[valid] = (
        100.0
        * values[valid]
        / (values[valid] + reference)
    )

    return result

def calculate_spi_from_norm(ppga_norm, hbi_norm):

    return np.clip(
        100
        - 0.7 * ppga_norm
        - 0.3 * hbi_norm,
        0,
        100,
    )
