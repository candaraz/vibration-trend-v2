"""Vibration trend classification and onset estimation.

Reads each *.in file (one JSON line {"timestamps": [...], "values": [...]})
from $MAKEFUN_INPUT_DIR and writes <stem>.out (one JSON line
{"label": ..., "onset_time": ...}) to $MAKEFUN_OUTPUT_DIR.

Method: all work happens on log amplitudes.  A deep, well separated low
cluster is treated as inactive floor readings and set aside; isolated
glitches are removed with a neighbour-interpolation test.  A level-shift
scan then locates a candidate change, and the change's shape is decided
by comparing explicit least-squares fits -- flat-then-flat (step),
flat-then-ramp-then-flat (step with a finite transition) and
flat-then-linear (rise) -- instead of by where a smoothed trace crosses
a band.  Fitting the departing line and extrapolating it back to the
baseline is what keeps slow-rise onsets from drifting late.  A separate
scan handles spikes, whose elevation recovers before the end.  Pure
standard library, deterministic, near-linear in the series length.
"""
import bisect
import json
import math
import os
import sys

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def med(xs):
    s = sorted(xs)
    n = len(s)
    h = n // 2
    return s[h] if n % 2 else 0.5 * (s[h - 1] + s[h])


def _gap_partition(lv):
    """(low, high) index lists at the widest sorted-value gap, or None."""
    n = len(lv)
    s = sorted(lv)
    best_gap, best_m = 0.0, -1
    for m in range(1, n - 3):
        gap = s[m] - s[m - 1]
        if gap > best_gap:
            best_gap, best_m = gap, m
    if best_m < 0 or best_gap < 0.5:
        return None
    if med(s[best_m:]) - med(s[:best_m]) < 1.15:
        return None
    cut = s[best_m - 1]
    return ([i for i in range(n) if lv[i] <= cut],
            [i for i in range(n) if lv[i] > cut])


def _means_partition(lv):
    """(low, high) index lists from a two-centre split, or None.

    Centres start at the 15th/85th percentiles and are re-estimated as
    cluster medians until stable.  Accepted only when the cluster
    medians are far apart and the clusters actually separate (a
    boundary gap), so a continuum -- a big rise, say -- is not split.
    """
    n = len(lv)
    s = sorted(lv)
    c1, c2 = s[int(0.15 * (n - 1))], s[int(0.85 * (n - 1))]
    assign = None
    for _ in range(60):
        new = [0 if abs(x - c1) <= abs(x - c2) else 1 for x in lv]
        g1 = [x for x, a in zip(lv, new) if a == 0]
        g2 = [x for x, a in zip(lv, new) if a == 1]
        if not g1 or not g2:
            return None
        n1, n2 = med(g1), med(g2)
        if new == assign or (abs(n1 - c1) < 1e-12 and abs(n2 - c2) < 1e-12):
            assign = new
            break
        assign, c1, c2 = new, n1, n2
    if assign is None:
        return None
    low = [i for i, a in enumerate(assign) if a == 0]
    high = [i for i, a in enumerate(assign) if a == 1]
    if med([lv[i] for i in low]) > med([lv[i] for i in high]):
        low, high = high, low
    if len(low) < 1 or len(high) < 4:
        return None
    sep = med([lv[i] for i in high]) - med([lv[i] for i in low])
    boundary = min(lv[i] for i in high) - max(lv[i] for i in low)
    if sep < 1.15 or boundary < 0.3:
        return None
    return low, high


def split_floor(ts, lv):
    """Indices of the active readings, with floor readings removed.

    A low cluster counts as a floor only when it sits far below the
    rest of the series.  One guard: a low side whose readings form the
    early part of the series and then stop is a former operating
    regime (a step replaced it), not a floor -- floor readings recur
    throughout a series, a replaced regime does not come back.  The
    guard itself yields when the high side is far denser than the low
    side: that is an activity burst in a mostly inactive series, and
    the low side is its floor.
    """
    n = len(lv)
    part = _gap_partition(lv)
    if part is None:
        part = _means_partition(lv)
    if part is None:
        return list(range(n))
    low, high = part
    if len(low) >= 6 and high:
        low_span = ts[low[-1]] - ts[low[0]]
        late_low = sum(1 for i in low if ts[i] > ts[high[0]] + 2.0)
        if low_span >= 10.0 and late_low <= 1:
            # A former regime, not a floor -- unless the high side is
            # far denser than the low side, which is an activity burst
            # in a mostly inactive series (the low side is its floor).
            low_span_t = max(ts[low[-1]] - ts[low[0]], 1e-9)
            high_span_t = max(ts[high[-1]] - ts[high[0]], 1e-9)
            dens_ratio = (len(low) / low_span_t) / (len(high) / high_span_t)
            if dens_ratio >= 0.25:
                return list(range(n))
    return high


def sigma_hat(lv):
    """Robust per-reading noise scale in log space, from first differences."""
    if len(lv) < 3:
        return 0.05
    diffs = sorted(abs(lv[i + 1] - lv[i]) for i in range(len(lv) - 1))
    s = 1.048 * diffs[len(diffs) // 2]
    return min(0.6, max(0.005, s))


def despike(t, lv, sigma):
    """Indices surviving an isolated-glitch test.

    A reading is a glitch when it lies far from the straight line between
    its two neighbours while those neighbours lie close to each other:
    a genuine feature bends the line, a glitch leaves it straight.
    """
    n = len(lv)
    keep = []
    lim = max(0.55, 5.5 * sigma)
    for i in range(n):
        if 0 < i < n - 1:
            span = t[i + 1] - t[i - 1]
            if span > 0:
                w = (t[i] - t[i - 1]) / span
                pred = lv[i - 1] + w * (lv[i + 1] - lv[i - 1])
                dev = abs(lv[i] - pred)
                if dev > lim and abs(lv[i + 1] - lv[i - 1]) < 0.5 * dev:
                    continue
        keep.append(i)
    return keep


class Sums:
    """Prefix sums over (t, y) so segment statistics cost O(1)."""

    def __init__(self, t, y):
        n = len(y)
        self.t = t
        self.y = y
        self.sy = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        self.st = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        for i in range(n):
            self.sy[i + 1] = self.sy[i] + y[i]
            self.syy[i + 1] = self.syy[i] + y[i] * y[i]
            self.st[i + 1] = self.st[i] + t[i]
            self.stt[i + 1] = self.stt[i] + t[i] * t[i]
            self.sty[i + 1] = self.sty[i] + t[i] * y[i]

    def seg(self, a, b):
        """(count, sum y, sum y^2, sum t, sum t^2, sum t*y) over [a, b)."""
        return (b - a, self.sy[b] - self.sy[a], self.syy[b] - self.syy[a],
                self.st[b] - self.st[a], self.stt[b] - self.stt[a],
                self.sty[b] - self.sty[a])


def step_fit(sm, j_lo, j_hi):
    """Best flat-then-flat fit of the whole series.

    Returns (sse, j, mean_before, mean_after) or None.
    """
    n = len(sm.y)
    best = None
    for j in range(j_lo, j_hi + 1):
        m1, sy1, syy1, _, _, _ = sm.seg(0, j)
        m2, sy2, syy2, _, _, _ = sm.seg(j, n)
        if m1 < 2 or m2 < 2:
            continue
        a = sy1 / m1
        b = sy2 / m2
        sse = (syy1 - 2 * a * sy1 + m1 * a * a) \
            + (syy2 - 2 * b * sy2 + m2 * b * b)
        if best is None or sse < best[0]:
            best = (sse, j, a, b)
    return best


def make_bins(t, y, target=300):
    """Aggregate a series into at most `target` consecutive bins.

    Each bin's time and value are the means of its readings.  Shape
    fits run on the bins: cheaper on very long series, and the bin
    means are steadier than single readings.
    """
    n = len(y)
    if n <= target:
        return list(t), list(y)
    per = n / target
    bt, by = [], []
    i = 0
    while i < n:
        j = min(n, int((len(bt) + 1) * per))
        if j <= i:
            j = i + 1
        bt.append(sum(t[i:j]) / (j - i))
        by.append(sum(y[i:j]) / (j - i))
        i = j
    return bt, by


def power_hinge(bt, by, p):
    """Best flat-then-power-curve fit a + s*(t - tau)^p on binned data.

    The exponent is what lets one family cover the brief's rise shapes:
    p below 1 rises steeply then slows, p = 1 is a straight ramp, p
    above 1 accelerates.  For each candidate tau the level and scale
    are the joint least-squares estimates.  Returns (sse, tau, s, a)
    or None.
    """
    m = len(by)
    sy = sum(by)
    syy = sum(v * v for v in by)
    best = None
    stride = 1 if m <= 220 else 2
    for j in range(2, m - 2, stride):
        for tau in (bt[j], 0.5 * (bt[j - 1] + bt[j])):
            su = suu = suy = 0.0
            for i in range(m):
                if bt[i] > tau:
                    u = (bt[i] - tau) ** p
                    su += u
                    suu += u * u
                    suy += u * by[i]
            det = m * suu - su * su
            if suu <= 1e-12 or det <= 1e-9:
                continue
            s = (m * suy - su * sy) / det
            if s < 0:
                continue
            a = (sy * suu - su * suy) / det
            sse = syy - a * sy - s * suy
            if best is None or sse < best[0]:
                best = (sse, tau, s, a)
    return best


def median_bins(t, y, count):
    """Aggregate a series into about `count` consecutive time bins.

    Each bin's time is its centre and its value the median of its
    readings, so a bin is steadier than any single reading while the
    series keeps its shape.
    """
    if len(y) <= count:
        return list(t), list(y)
    width = (t[-1] - t[0]) / count
    if width <= 0:
        return list(t), list(y)
    groups = {}
    for ti, yi in zip(t, y):
        groups.setdefault(int((ti - t[0]) / width), []).append(yi)
    bt, by = [], []
    for g in sorted(groups):
        bt.append(t[0] + (g + 0.5) * width)
        by.append(med(groups[g]))
    return bt, by


def power_hinge_robust(bt, by, cap):
    """Best flat-then-power-curve fit under a capped-residual loss.

    Same family and candidate starts as power_hinge, and the level
    and scale for each candidate are still the least-squares ones;
    only the scoring changes: each squared residual counts at most
    cap**2.  A stretch of baseline wander ahead of a rise then costs
    a bounded amount wherever the start is placed, so it cannot pull
    the fitted start toward itself the way it does under plain least
    squares.  Returns (loss, tau, s, a, p) or None.
    """
    m = len(by)
    sy = sum(by)
    best = None
    stride = 1 if m <= 220 else 2
    for p in (0.55, 1.0, 1.6):
        for j in range(2, m - 2, stride):
            for tau in (bt[j], 0.5 * (bt[j - 1] + bt[j])):
                su = suu = suy = 0.0
                us = [0.0] * m
                for i in range(m):
                    if bt[i] > tau:
                        u = (bt[i] - tau) ** p
                        us[i] = u
                        su += u
                        suu += u * u
                        suy += u * by[i]
                det = m * suu - su * su
                if suu <= 1e-12 or det <= 1e-9:
                    continue
                s = (m * suy - su * sy) / det
                if s < 0:
                    continue
                a = (sy * suu - su * suy) / det
                loss = 0.0
                for i in range(m):
                    d = by[i] - a - s * us[i]
                    loss += min(d * d, cap * cap)
                if best is None or loss < best[0]:
                    best = (loss, tau, s, a, p)
    return best


def ramp_onset(t, y, k, a, b):
    """Onset of a step whose split scan landed near index k.

    Fits, on a time window around the split, a model that sits at `a`
    until tau, runs straight from `a` to `b` over a ramp of 0 to 10
    days, then sits at `b`; returns the best tau.  An abrupt step is
    the ramp of length 0, and its best tau is the midpoint between the
    last old-level and first new-level readings.
    """
    t0 = t[k]
    lo = bisect.bisect_left(t, t0 - 14.0)
    hi = bisect.bisect_right(t, t0 + 16.0)
    j_lo = bisect.bisect_left(t, t0 - 12.0)
    j_hi = bisect.bisect_right(t, t0 + 3.0)
    # On very dense series the window can hold thousands of readings;
    # stride the candidate starts and the scored readings so the fit
    # stays fast.  At ordinary densities both strides are 1 and the
    # search is exactly the full one.
    estride = max(1, (hi - lo) // 500)
    cstride = max(1, (j_hi - j_lo) // 250)
    evals = range(lo, hi, estride)
    best = None
    for jj in range(max(lo + 1, j_lo), min(hi, j_hi + 1), cstride):
        for tau in (t[jj], 0.5 * (t[jj - 1] + t[jj])):
            for r in (0.0, 1.5, 3.0, 5.0, 7.5, 10.0):
                sse = 0.0
                for i in evals:
                    ti = t[i]
                    if ti <= tau:
                        p = a
                    elif r > 0 and ti < tau + r:
                        p = a + (b - a) * (ti - tau) / r
                    else:
                        p = b
                    d = y[i] - p
                    sse += d * d
                if best is None or sse < best[0]:
                    best = (sse, tau)
    return best[1] if best else t[k]


def find_shift(ct, clv, sigma, sm):
    """Strongest confirmed upward level shift: a split index, or None.

    Splits are ranked by a mean-shift statistic over the prefix sums,
    then verified with medians: the shift must clear a noise-scaled
    floor, lift most of the post segment past the midpoint level, not
    be concentrated in the last few readings, and not be a level the
    pre segment already visited in two separate sustained windows
    (recurring operating levels are not changes).
    """
    n = len(clv)
    ranked = []
    for k in range(6, n - 6):
        if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
            continue
        m1, sy1, _, _, _, _ = sm.seg(0, k)
        m2, sy2, _, _, _, _ = sm.seg(k, n)
        d = sy2 / m2 - sy1 / m1
        if d > 0:
            ranked.append((d / math.sqrt(1.0 / m1 + 1.0 / m2), k))
    ranked.sort(reverse=True)
    tried = []
    for _, k in ranked:
        if any(abs(ct[k] - ct[u]) <= 2.0 for u in tried):
            continue
        tried.append(k)
        if len(tried) > 8:
            break
        pre, post = clv[:k], clv[k:]
        pre_med, post_med = med(pre), med(post)
        delta = post_med - pre_med
        need = max(0.12, 3.2 * sigma
                   * math.sqrt(1.0 / len(pre) + 1.0 / len(post)))
        if delta < need:
            continue
        # A wandering baseline fails confirmation: the pre segment's
        # own halves must not already differ by much of the shift.
        half = len(pre) // 2
        if half >= 3 and med(pre[half:]) - med(pre[:half]) > 0.5 * delta:
            continue
        mid = pre_med + 0.5 * delta
        frac_post = sum(1 for x in post if x > mid) / len(post)
        frac_pre = sum(1 for x in pre if x > mid) / len(pre)
        if frac_post < 0.60 or frac_pre > 0.45:
            continue
        if len(post) > 10 and med(post[:-5]) - pre_med < 0.45 * delta:
            continue
        # Sustained windows of the pre segment (at least six readings
        # spanning at least three days) that already sit above the
        # midpoint level: two or more mean the level recurs.  The
        # window's right edge only moves forward and the count of
        # readings above the midpoint is kept incrementally, so the
        # scan stays linear however dense the sampling is.
        clusters = 0
        i = 0
        j = 0
        above = 0
        while i + 6 <= len(pre):
            while j < i + 6:
                if pre[j] > mid:
                    above += 1
                j += 1
            while j < len(pre) and ct[j - 1] - ct[i] < 3.0:
                if pre[j] > mid:
                    above += 1
                j += 1
            if above >= 5 and 6 * above >= 5 * (j - i):
                clusters += 1
                i = j
                above = 0
            else:
                if pre[i] > mid:
                    above -= 1
                i += 1
        if clusters >= 2:
            continue
        return k
    return None


def window_peak(post):
    """Highest window-of-5 median in a segment (strided when very long)."""
    if len(post) <= 5:
        return med(post)
    step = 1 if len(post) <= 4000 else len(post) // 2000
    peak = None
    for i in range(0, len(post) - 4, step):
        w = med(post[i:i + 5])
        if peak is None or w > peak:
            peak = w
    return peak


def decays_from_start(vals, delta):
    """True when an elevated block starts at its peak and decays away
    with most of the drop early: a restart transient's shape.  A
    genuine spike climbs into its peak or holds it before recovering,
    so its first reading is not the peak, or its first half is flat.
    """
    if len(vals) < 4:
        return False
    peak = max(vals)
    if vals[0] < peak - 1e-12:
        return False
    total_drop = vals[0] - vals[-1]
    if total_drop < 0.45 * delta:
        return False
    mid = vals[len(vals) // 2]
    return vals[0] - mid >= 0.6 * total_drop


def walk_back_onset(ct, clv, start, level):
    """Onset of a departure whose elevated run is known to reach `start`.

    Walks a 3-reading median smoothing back while readings stay above
    `level`; the onset is the midpoint just before the first elevated
    reading.
    """
    sm3 = [med(clv[max(0, i - 1):i + 2]) for i in range(len(clv))]
    d = start
    while d > 0 and sm3[d - 1] > level:
        d -= 1
    if d <= 0:
        return ct[0]
    return 0.5 * (ct[d - 1] + ct[d])


def classify_shape(ct, clv, k, sigma, sm):
    """Label a confirmed upward shift at split k, with its onset."""
    n = len(clv)
    pre, post = clv[:k], clv[k:]
    post_t = ct[k:]
    pre_med = med(pre)
    peak = window_peak(post)
    late = med(post[(2 * len(post)) // 3:])
    delta_peak = peak - pre_med
    if delta_peak >= max(0.30, 4.0 * sigma) \
            and late - pre_med < 0.42 * delta_peak:
        # The elevation recovered: a spike, if the baseline before it
        # was clean and the elevated readings form one genuine block.
        strong = [j for j, x in enumerate(post)
                  if x > pre_med + 0.5 * delta_peak]
        frac_pre_high = sum(1 for x in pre
                            if x > pre_med + 0.5 * delta_peak) / len(pre)
        block = post[strong[0]:strong[-1] + 1] if strong else []
        span_ok = False
        if strong:
            lo = strong[0]
            while lo > 0 and post[lo - 1] > pre_med + 0.3 * delta_peak:
                lo -= 1
            hi = strong[-1]
            while hi + 1 < len(post) \
                    and post[hi + 1] > pre_med + 0.3 * delta_peak:
                hi += 1
            span_ok = post_t[hi] - post_t[lo] >= 1.5
            block = post[lo:hi + 1]
        if strong and frac_pre_high <= 0.30 and len(strong) >= 4 \
                and span_ok \
                and (strong[-1] - strong[0] + 1) <= 1.6 * len(strong) + 2 \
                and not decays_from_start(block, delta_peak):
            onset = walk_back_onset(ct, clv, k + strong[0],
                                    pre_med + 0.3 * delta_peak)
            return "spike_recovery", round(onset, 4)
        return None
    # Still elevated at the end: rise or step, decided by the fits.
    # The comparison runs on binned data: a flat-then-flat step against
    # the best flat-then-power-curve rise (the exponent absorbs the
    # brief's linear, accelerating and slowing rise shapes).
    j_lo = max(4, bisect.bisect_left(ct, ct[0] + 8.0))
    j_hi = min(n - 4, bisect.bisect_right(ct, ct[-1] - 10.0) - 1)
    step = step_fit(sm, j_lo, j_hi) if j_lo <= j_hi else None
    bt, by = make_bins(ct, clv)
    bsm = Sums(bt, by)
    bstep = step_fit(bsm, 2, len(by) - 3) if len(by) >= 6 else None
    hinge = None
    for p in (0.55, 1.0, 1.6):
        fit = power_hinge(bt, by, p)
        if fit is not None and (hinge is None or fit[0] < hinge[0]):
            hinge = (fit[0], fit[1], fit[2], p)
    if hinge is not None and bstep is not None:
        sse_h, tau, scale, p = hinge
        rise_total = scale * (bt[-1] - tau) ** p
        span = ct[-1] - tau
        early = [x for t, x in zip(ct, clv)
                 if tau <= t <= tau + 0.25 * span]
        lateq = [x for t, x in zip(ct, clv)
                 if t >= ct[-1] - 0.25 * span]
        persists = bool(early) and bool(lateq) \
            and med(lateq) - med(early) >= max(0.04, 0.8 * sigma)
        if rise_total >= max(0.14, 2.4 * sigma) \
                and sse_h <= 0.88 * bstep[0] and persists:
            # The label comes from the plain fits above; the reported
            # onset comes from a capped-residual refit on median bins,
            # which keeps pre-rise baseline wander from dragging the
            # start early.
            mb_t, mb_y = median_bins(ct, clv, 60)
            rob = power_hinge_robust(mb_t, mb_y, max(0.12, 2.0 * sigma))
            if rob is not None:
                tau = rob[1]
            return "sustained_rise", round(tau, 4)
    if step is not None:
        tau = ramp_onset(ct, clv, step[1], step[2], step[3])
        return "step_stable", round(tau, 4)
    tau = ramp_onset(ct, clv, k, pre_med, med(post))
    return "step_stable", round(tau, 4)


def spike_scan(ct, clv, sigma):
    """Dedicated search for a recovered elevation (spike).

    Runs above a baseline threshold are merged across short dips; a run
    qualifies when it is a genuine multi-reading, multi-day block, the
    pre segment rarely visited its level, and the series afterwards
    settles back near the pre level.
    """
    n = len(clv)
    base = med(clv)
    thresh = base + max(0.24, 2.6 * sigma)
    runs = []
    i = 0
    while i < n:
        if clv[i] <= thresh:
            i += 1
            continue
        j = i
        while j + 1 < n and clv[j + 1] > thresh:
            j += 1
        if runs and i - runs[-1][1] <= 3:
            runs[-1][1] = j
        else:
            runs.append([i, j])
        i = j + 1
    # Recurring operating levels are not a spike: when a second,
    # separate run reaches much the same peak, both are set aside.
    peaks = [med(clv[i:j + 1]) for i, j in runs]
    recurring = [any(m != r and abs(peaks[m] - peaks[r])
                     <= max(0.08, sigma)
                     for m in range(len(runs)))
                 for r in range(len(runs))]
    for r, (i, j) in enumerate(runs[:8]):
        if recurring[r]:
            continue
        if i < 6 or ct[i - 1] - ct[0] < 10.0 or n - i < 7 \
                or ct[-1] - ct[i] < 14.0:
            continue
        pre_med = med(clv[:i])
        delta = med(clv[i:j + 1]) - pre_med
        if delta < max(0.30, 3.6 * sigma):
            continue
        strong = sum(1 for x in clv[i:j + 1] if x > pre_med + 0.5 * delta)
        if strong < 4:
            continue
        # The bump's span is measured on its shoulders (readings above
        # 30% of the height), not only on the readings clearing the
        # run threshold: a triangular bump's top is brief by shape.
        lo = i
        while lo > 0 and clv[lo - 1] > pre_med + 0.3 * delta:
            lo -= 1
        hi = j
        while hi + 1 < n and clv[hi + 1] > pre_med + 0.3 * delta:
            hi += 1
        if ct[hi] - ct[lo] < 1.5:
            continue
        if decays_from_start(clv[lo:hi + 1], delta):
            continue
        after = clv[j + 1:]
        if len(after) < 3 or med(after) - pre_med >= 0.45 * delta:
            continue
        tail = clv[i:]
        if med(tail[(2 * len(tail)) // 3:]) - pre_med >= 0.42 * delta:
            continue
        frac_pre_high = sum(1 for x in clv[:i]
                            if x > pre_med + 0.5 * delta) / i
        if frac_pre_high > 0.30:
            continue
        onset = walk_back_onset(ct, clv, lo, pre_med + 0.3 * delta)
        return "spike_recovery", round(onset, 4)
    return None


def tail_rule_c(at, ct, clv, keep, sigma):
    """Rule C: the only departure is a 2-5 reading elevated tail.

    Returns the tail's start index in the clean series, or None.  The
    time test uses the full active timestamps (before glitch removal):
    the last active time minus the midpoint between the last
    pre-departure and first elevated active timestamps is under 7 days.
    A tail that returns to an earlier high regime, or one that decays
    monotonically from its first reading (a restart transient), does
    not qualify.
    """
    n = len(clv)
    for cnt in (5, 4, 3, 2):
        d = n - cnt
        if d < 6:
            continue
        pre, tail = clv[:d], clv[d:]
        pre_med = med(pre)
        if med(pre[-5:]) > pre_med + max(0.12, 1.8 * sigma):
            continue
        tail_med = med(tail)
        delta = tail_med - pre_med
        if delta < max(0.25, 2.4 * sigma):
            continue
        if min(tail) < pre_med + max(0.08, 1.2 * sigma):
            continue
        earlier_high = False
        for i in range(0, d - cnt + 1):
            if med(pre[i:i + cnt]) >= tail_med - max(0.05, sigma):
                earlier_high = True
                break
        if earlier_high:
            continue
        if tail[0] == max(tail) and tail[0] - tail[-1] >= 0.4 * delta \
                and all(tail[i + 1] <= tail[i] + 1e-12
                        for i in range(len(tail) - 1)):
            continue
        d_full = keep[d]
        if d_full < 1:
            continue
        mid = 0.5 * (at[d_full - 1] + at[d_full])
        if at[-1] - mid < 7.0:
            return d
    return None


def classify(ts, vs):
    lv_all = [math.log(v) for v in vs]
    act = split_floor(ts, lv_all)
    at = [ts[i] for i in act]
    av = [lv_all[i] for i in act]
    # Rules A and B, on the full active set (glitches included).
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    sigma = sigma_hat(av)
    keep = despike(at, av, sigma)
    ct = [at[i] for i in keep]
    clv = [av[i] for i in keep]
    if len(clv) < 13:
        return "no_change", None
    sm = Sums(ct, clv)
    k = find_shift(ct, clv, sigma, sm)
    shape = classify_shape(ct, clv, k, sigma, sm) if k is not None else None
    d = tail_rule_c(at, ct, clv, keep, sigma)
    if d is not None:
        # Rule C -- unless a change is confirmed on the series with the
        # tail cut off, in which case that earlier change is the answer
        # and the tail is just its unconfirmable end.
        earlier = None
        sm2 = Sums(ct[:d], clv[:d])
        k2 = find_shift(ct[:d], clv[:d], sigma, sm2)
        if k2 is not None:
            earlier = classify_shape(ct[:d], clv[:d], k2, sigma, sm2)
        if earlier is None:
            earlier = spike_scan(ct[:d], clv[:d], sigma)
        if earlier is not None:
            return earlier
        return "insufficient_data", None
    if shape is not None:
        return shape
    result = spike_scan(ct, clv, sigma)
    if result is not None:
        return result
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
