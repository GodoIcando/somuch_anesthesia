# Reference functions extracted unchanged from attached notebook cell 18.
import math
from collections import deque
from types import SimpleNamespace
import numpy as np
import torch
from scipy.stats import norm as gaussian
BIN_S=5
MEDIAN_WINDOW_S=5.0
EMA_TAU_S=5.0
CORE=["map","hr","bis"]
DRUGS=["propofol_20_rate","remifentanil_20_rate","remifentanil_50_rate","rocuronium_rate"]

class Histogram:
    def __init__(self, minval=0, maxval=100, resolution=1000):
        self.minval = minval
        self.maxval = maxval
        self.bins = [0] * resolution
        self.total = 0

    def getbin(self, v):
        if v < self.minval:
            return 0
        if v > self.maxval:
            return self.bins[-1]
        bin = int((v-self.minval) / (self.maxval - self.minval) * len(self.bins))
        if bin >= len(self.bins):
            return len(self.bins) - 1
        return bin

    def learn(self, v):
        """
        add tnew data
        """
        bin = self.getbin(v)
        self.bins[bin] += 1
        self.total += 1

    # minimum value -> 0, maximum value -> 1
    def percentile(self, v):
        if self.total == 0:
            return 0
        # number of values less than the value
        cnt = 0
        bin = self.getbin(v)
        for i in range(bin):
            cnt += self.bins[i]
        return cnt / self.total * 100
pleth_spi=SimpleNamespace(Histogram=Histogram)

def resample(d, grid, max_age, method="median"):

    n = len(grid)

    raw = np.full(n, np.nan)
    raw_time = np.full(n, np.nan)
    blocked = np.zeros(n, dtype=bool)

    if not d.empty:

        rt = d.time_s.to_numpy(dtype=float)
        rv = d.value.to_numpy(dtype=float)

        left = np.searchsorted(
            rt, grid - BIN_S, side="right"
        )

        right = np.searchsorted(
            rt, grid, side="right"
        )

        for i in np.flatnonzero(right > left):

            v = rv[left[i]:right[i]]

            if method == "last":

                if not np.isfinite(v[-1]):
                    blocked[i] = True
                    continue

                raw[i] = v[-1]

            else:

                v = v[np.isfinite(v)]

                if len(v) == 0:
                    continue

                raw[i] = np.median(v)

            raw_time[i] = rt[right[i] - 1]

    observed = np.isfinite(raw)

    value = np.full(n, np.nan)
    age = np.full(n, np.nan)

    last_value = np.nan
    last_time = np.nan

    for i in range(n):

        if blocked[i]:
            last_value = np.nan

        if observed[i]:
            last_value = raw[i]
            last_time = raw_time[i]

        if np.isfinite(last_time):

            age[i] = grid[i] - last_time

            if age[i] <= max_age:
                value[i] = last_value

    return value, observed, age, raw

def encode(df, cols, means, stds, log=False):

    a = df[cols].to_numpy(dtype=float)

    valid = np.isfinite(a)

    if log:
        a = np.log1p(
            np.where(valid, a, 0)
        )

    x = np.where(
        valid,
        (a - np.asarray(means))
        / np.asarray(stds),
        0
    )

    masks = df[
        [c + "_observed" for c in cols]
    ].to_numpy(dtype=float)

    ages = df[
        [c + "_age_s" for c in cols]
    ].to_numpy(dtype=float)

    never = ~np.isfinite(ages)

    log_age = np.log1p(
        np.maximum(
            np.where(never, 0, ages), 0
        )
    )

    x = np.concatenate(
        [x, masks, log_age, never.astype(float)],
        axis=1
    )

    return x.astype(np.float32), valid

def predict_ppga(df):

    xc, vc = encode(
        df,
        CORE,
        norm["input_mean"],
        norm["input_std"]
    )

    extra = norm["extra_statistics"]

    xd, vd = encode(
        df,
        DRUGS,
        [extra[c]["mean"] for c in DRUGS],
        [extra[c]["std"] for c in DRUGS],
        log=True
    )

    X = np.concatenate([xc, xd], axis=1)

    assert X.shape[1] == 28
    assert np.isfinite(X).all()

    need_core = math.ceil(
        cfg["min_input_coverage"] * STEPS - 1e-9
    )

    need_drug = math.ceil(
        cfg["drug_coverage"] * STEPS - 1e-9
    )

    both = vd[:, 0] & (
        vd[:, 1] | vd[:, 2]
    )

    origins = []

    for e in range(
        STEPS - 1,
        len(df) - H_IDX - 1
    ):

        sl = slice(e - STEPS + 1, e + 1)

        if (
            vc[sl].sum(axis=0) < need_core
        ).any():
            continue

        if both[sl].sum() < need_drug:
            continue

        origins.append(e)

    if not origins:
        raise RuntimeError(
            "No eligible B_drug windows"
        )

    origins = np.asarray(origins)

    predictions = []

    with torch.inference_mode():

        for i in range(0, len(origins), 256):

            batch = origins[i:i + 256]

            windows = np.stack([
                X[e - STEPS + 1:e + 1]
                for e in batch
            ])

            inputs = torch.from_numpy(
                windows
            ).to(DEVICE)

            p = model(inputs)[0][:, H_IDX]

            p = (
                p.cpu().numpy()
                * norm["target_std"]
                + norm["target_mean"]
            )

            predictions.extend(p.tolist())

    df["ppga_pred"] = np.nan

    df.loc[
        origins + H_IDX + 1,
        "ppga_pred"
    ] = predictions

    df["ppga_pred"] = df.ppga_pred.where(
        df.ppga_pred >= 0
    )

    return df

class SafeHistogram(pleth_spi.Histogram):

    def getbin(self, value):

        if not np.isfinite(value):
            raise ValueError("Invalid histogram value")

        index = math.floor(
            (value - self.minval)
            / (self.maxval - self.minval)
            * len(self.bins)
        )

        return max(
            0,
            min(len(self.bins) - 1, index)
        )

def calculate_spi(ppga, hbi):

    hp = SafeHistogram(0, 100, 1000)
    hh = SafeHistogram(240, 2000, 1000)

    raw = np.full(len(ppga), np.nan)

    ppga_norm = np.full(len(ppga), np.nan)
    hbi_norm = np.full(len(ppga), np.nan)

    for i, (p, h) in enumerate(zip(ppga, hbi)):

        if not (
            np.isfinite(p) and np.isfinite(h)
        ):
            continue

        if p < 0 or not 240 <= h <= 2000:
            continue

        pn = (
            0.70 * hp.percentile(p)
            + 30 * gaussian.cdf(p, 1, 0.2)
        )

        hn = (
            0.70 * hh.percentile(h)
            + 30 * gaussian.cdf(h, 700, 100)
        )

        ppga_norm[i] = pn
        hbi_norm[i] = hn

        raw[i] = np.clip(
            100 - 0.7 * pn - 0.3 * hn,
            0, 100
        )

        hp.learn(p)
        hh.learn(h)

    return raw, ppga_norm, hbi_norm

def median_ema(times, values):

    queue = deque()

    output = np.full(len(values), np.nan)

    previous = None
    state = None

    for i, (t, v) in enumerate(
        zip(times, values)
    ):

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

        while (
            queue
            and queue[0][0] < t - MEDIAN_WINDOW_S
        ):
            queue.popleft()

        med = np.median([
            v for _, v in queue
        ])

        if state is None:
            state = med

        else:

            alpha = -np.expm1(
                -(t - previous) / EMA_TAU_S
            )

            state += alpha * (med - state)

        output[i] = state

        previous = t

    return output