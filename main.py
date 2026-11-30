"""Vibration trend classification and onset estimation (make.fun entry).

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per .out file
in MAKEFUN_OUTPUT_DIR. Standard library only.

Method (from scratch):
  1. Drop low "floor" readings logged while the sensor is inactive: the
     lowest value cluster, separated from the rest by a large multiplicative
     gap, tight, and either far below the active level or interleaved in time
     with active readings (never a plain early baseline, which would be a step).
  2. Drop isolated glitches (a reading far from both neighbours).
  3. Rules A/B: fewer than 15 active readings, or active span < 14 days,
     means insufficient_data.
  4. Baseline = median of the first ~20 clean readings, trimmed of upward
     outliers (restart transients); its relative noise sigma comes from a
     robust MAD of log values. Scan for the first departure: the next 3
     readings clearly above baseline with at least 7 of the next 14 also
     above it (this rejects restart transients and noise bumps).
     A departure found only in the last few readings, without the 7 readings
     / 14 days needed to confirm it, is rule C (insufficient_data), unless
     the tail decays back (a restart transient) or returns to an earlier
     high regime (no_change).
  5. Onset: the first time a 3-reading median crosses a level set above the
     baseline by a margin scaled to the baseline's own noise, and stays
     above it -- found by scanning back from the departure to the last
     at-baseline reading, then forward. A correlated wander can lift a noisy
     baseline for days, so a candidate onset is verified: the level far
     after it must stay elevated (step/rise) or show a strong early peak
     (spike). If it is only a wander, scanning resumes after the wander ends.
  6. Shape, split at the verified onset: a post-onset peak well above a late
     level that has come back near baseline is spike_recovery; if the level
     at the end is well above the level just after the transition it is
     sustained_rise, else step_stable. Each shape must clear a significance
     gate against the baseline noise, or the series is no_change: a wander
     is not a change.
     A change is confirmed only with >= 6 active readings strictly before
     onset spanning >= 10 days and >= 7 at/after onset spanning >= 14 days.
"""
import json
import math
import os
import statistics

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(xs):
    return statistics.median(xs)


def floor_mask(v, t):
    """True for readings belonging to the low inactive (floor) cluster."""
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    s = [v[i] for i in order]
    cands = []
    for k in range(2, min(n - 1, int(0.85 * n) + 1)):
        if s[k - 1] > 0 and s[k] / s[k - 1] >= 1.5:
            cands.append((s[k] / s[k - 1], k))
    cands.sort(reverse=True)
    for _g, k in cands:
        low = s[:k]
        high = s[k:]
        # Robust tightness: the 10th percentile, not the minimum, so one
        # near-zero reading cannot break the check.
        p10 = low[len(low) // 10]
        if low[-1] / max(p10, 1e-12) > 3.0:
            continue
        mh = med(high)
        if low[-1] >= 0.5 * mh:
            continue
        lt = [t[i] for i in order[:k]]
        ht = [t[i] for i in order[k:]]
        # Time ranges use the 10th/90th percentiles, so a few glitch
        # readings (3-8x, at odd times) cannot stretch a cluster's span.
        lt_s = sorted(lt)
        ht_s = sorted(ht)
        lt_lo = lt_s[int(0.10 * len(lt_s))]
        lt_hi = lt_s[min(len(lt_s) - 1, int(0.90 * len(lt_s)))]
        ht_lo = ht_s[int(0.10 * len(ht_s))]
        ht_hi = ht_s[min(len(ht_s) - 1, int(0.90 * len(ht_s)))]
        high_span = ht_hi - ht_lo
        low_span = lt_hi - lt_lo
        # A short-lived high cluster is a spike, not a sustained active
        # regime: the low cluster is then the baseline, not a floor.
        if high_span < 20 and low_span > 3 * high_span:
            continue
        # Overlap must be substantial (interleaved in time), not a touch
        # at one end: a step's pre-regime ends where the post-regime
        # begins, so their ranges only just meet.
        overlap_days = min(lt_hi, ht_hi) - max(lt_lo, ht_lo)
        span_days = max(lt_hi, ht_hi) - min(lt_lo, ht_lo)
        substantial = overlap_days >= 3 and overlap_days >= 0.1 * span_days
        if low[-1] < 0.08 * mh or substantial:
            return {order[i] for i in range(k)}
        # A low cluster that (almost) entirely precedes a long,
        # well-populated higher regime is a step's pre-regime, not a
        # floor. Percentiles, so a few burst readings at the onset do
        # not defeat the test.
        if lt_hi < ht_lo and len(high) >= 7 and high_span >= 14:
            continue
        return {order[i] for i in range(k)}
    return set()


def glitch_mask(va):
    """True for isolated readings far from both neighbours (active only)."""
    n = len(va)
    bad = set()
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        nb = [va[j] for j in range(lo, hi) if j != i]
        if len(nb) < 2:
            continue
        m = med(nb)
        if m <= 0:
            continue
        prev_ok = i == 0 or va[i - 1] < va[i] / 2.0
        next_ok = i == n - 1 or va[i + 1] < va[i] / 2.0
        if va[i] > 3.0 * m and prev_ok and next_ok:
            bad.add(i)
            continue
        prev_ok = i == 0 or va[i - 1] > 2.5 * va[i]
        next_ok = i == n - 1 or va[i + 1] > 2.5 * va[i]
        if va[i] < m / 3.0 and prev_ok and next_ok:
            bad.add(i)
    return bad


def refine_onset(tc, vc, j, b0, sig):
    """Onset as the first sustained crossing of a noise-adaptive level.

    Two levels: a loose one (one noise sigma above baseline) that a slow
    rise crosses early, and a strict one (two sigmas) that a correlated
    wander cannot reach. A loose crossing counts only if the level never
    dips back below it before the first strict crossing within 14 readings
    -- that rejects a wander, which returns to baseline, while a genuine
    slow rise keeps climbing. If no loose crossing qualifies, fall back to
    the first strict crossing. Scan backwards from the detected departure
    to the last reading still at baseline, then forward; scanning backwards
    keeps an early restart transient out of reach.
    Returns (onset, multiplier_used).
    """
    m = len(tc)
    lm_s = b0 * (1.0 + max(0.08, 2.0 * sig))
    lm_l = b0 * (1.0 + max(0.08, 1.0 * sig))
    last = None
    for i in range(j, max(-1, j - 61), -1):
        if i + 2 < m and med(vc[i:i + 3]) <= lm_s:
            last = i
            break
    if last is None:
        return (0.5 * (tc[j - 1] + tc[j]) if j > 0 else tc[j]), 1.2
    for i in range(last + 1, m - 5):
        if med(vc[i:i + 3]) <= lm_l or med(vc[i + 3:i + 6]) <= lm_l:
            continue
        ks = None
        for k in range(i, min(m - 2, i + 15)):
            if med(vc[k:k + 3]) > lm_s:
                ks = k
                break
        if ks is None:
            continue
        if all(med(vc[k:k + 3]) > lm_l for k in range(i, ks + 1)):
            return (0.5 * (tc[i - 1] + tc[i]) if i > 0 else tc[i]), 1.0
    for i in range(last + 1, m - 5):
        if med(vc[i:i + 3]) > lm_s and med(vc[i + 3:i + 6]) > lm_s:
            return (0.5 * (tc[i - 1] + tc[i]) if i > 0 else tc[i]), 2.0
    return (0.5 * (tc[j - 1] + tc[j]) if j > 0 else tc[j]), 1.2


def window_level(tc, vc, a, b, trim=False, after_only=False):
    """Median of readings with times in [a, b]; nearest readings if empty.

    With trim, the top quarter of the window's readings is dropped first:
    a spike inside a 7-day window can otherwise dominate its median and
    make a passing wander look like a sustained level. With after_only,
    an empty window falls back to readings after it (a recovery past a
    gap) but never to readings before it: for the far window, falling
    back to earlier readings would reuse the very transient the check is
    meant to look past.
    """
    xs = [vc[k] for k in range(len(tc)) if a <= tc[k] <= b]
    if len(xs) >= 2:
        if trim and len(xs) >= 6:
            xs = sorted(xs)[:max(2, (3 * len(xs)) // 4)]
        return med(xs)
    after = [vc[k] for k in range(len(tc)) if tc[k] > b][:3]
    if after:
        return med(after)
    if after_only:
        return None
    before = [vc[k] for k in range(len(tc)) if tc[k] < a][-3:]
    if before:
        return med(before)
    return None


def verify_onset(tc, vc, onset, b0, sig):
    """True if the departure at onset is real, not a passing wander.

    Time windows, so a later event cannot contaminate the check: a real
    step/rise stays elevated continuously from onset onward, so the median
    of the near, middle and far levels is up, and no window returns fully
    to baseline. A real spike shows a strong early peak and then comes
    back down. A wander is elevated briefly and then drops back, so its
    median level is near baseline and it fails both.
    """
    gate1 = b0 * (1.0 + max(0.12, 1.5 * sig))
    gate2 = b0 * (1.0 + max(0.40, 2.5 * sig))
    near = window_level(tc, vc, onset, onset + 7)
    mid = window_level(tc, vc, onset + 7, onset + 14, trim=True)
    far = window_level(tc, vc, onset + 14, onset + 28, after_only=True)
    peak_v = sorted([vc[k] for k in range(len(tc))
                     if onset <= tc[k] <= onset + 10], reverse=True)[:5]
    peak = med(peak_v) if peak_v else b0
    # A spike's peak must start at the onset, not days later: if the first
    # 3-reading median above the spike gate is more than 5 days after the
    # claimed onset, the onset is a bump that happens to precede a later
    # spike. (Individual readings can exceed the gate by noise alone.)
    first_peak = None
    for k in range(len(tc) - 2):
        if onset <= tc[k] <= onset + 10 and med(vc[k:k + 3]) > gate2:
            first_peak = tc[k]
            break
    step_rise = (near is not None and mid is not None and far is not None and
                 med([near, mid, far]) > gate1 and
                 min(near, mid, far) > b0 * (1.0 + 0.5 * sig) and
                 mid < 1.6 * far)
    # A dip back below the loose level in the middle window, followed by a
    # much higher level later: the claimed onset is a bump before the real
    # change, not the change itself. A real step/rise never drops back to
    # baseline once it has left it.
    lm_l = b0 * (1.0 + max(0.08, 1.0 * sig))
    dips = 0
    for k in range(len(tc)):
        if onset + 7 <= tc[k] <= onset + 14 and k + 2 < len(tc):
            if med(vc[k:k + 3]) < lm_l:
                dips += 1
    late = window_level(tc, vc, onset + 14, onset + 35)
    if step_rise and dips >= 2 and late is not None and late > 1.25 * mid:
        step_rise = False
    spike = (peak > gate2 and far is not None and far < 1.35 * b0 and
             first_peak is not None and first_peak - onset <= 5)
    return step_rise or spike


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    fl = floor_mask(v, t)
    ta = [t[i] for i in range(n) if i not in fl]
    va = [v[i] for i in range(n) if i not in fl]
    # Rule A: fewer than 15 active readings (glitches count as active).
    if len(ta) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    gl = glitch_mask(va)
    tc = [ta[i] for i in range(len(ta)) if i not in gl]
    vc = [va[i] for i in range(len(va)) if i not in gl]
    m = len(tc)
    if m < 10:
        return "insufficient_data", None
    k0 = min(20, max(6, m // 4))
    m0 = med(vc[:k0])
    kept = [x for x in vc[:k0] if x <= 1.2 * m0]
    b0 = med(kept) if kept else m0
    if b0 <= 0:
        return "insufficient_data", None
    # Relative noise of the baseline (robust, from log values).
    lg = sorted(math.log(max(x, 1e-12)) for x in kept)
    lgm = med(lg)
    sig = 1.4826 * med([abs(x - lgm) for x in lg]) if len(lg) >= 4 else 0.1
    lm_strict = b0 * (1.0 + max(0.08, 2.0 * sig))

    def scan_from(start):
        """First departure at/after index start.

        Returns (j, 'dep'), (j, 'tail') for an unconfirmable tail departure,
        or (None, None).
        """
        for j in range(max(5, start), m):
            fwd3 = vc[j:j + 3]
            if len(fwd3) < 3:
                break
            if med(fwd3) <= 1.15 * b0:
                continue
            post14 = vc[j:j + 14]
            elev = sum(1 for x in post14 if x > 1.12 * b0)
            remaining = m - j
            if remaining <= 6:
                tail = vc[j:]
                if med(tail) > b0 * (1.0 + max(0.22, 1.8 * sig)) and sum(
                        1 for x in tail if x > 1.12 * b0) >= 2:
                    # Decaying tail = restart transient, not rule C.
                    if tail[-1] <= 1.12 * b0 and max(tail) > 1.25 * b0:
                        continue
                    # Return to an earlier high regime, not a new departure.
                    early = med(vc[:max(6, m // 5)])
                    if abs(med(tail) - early) < 0.15 * early:
                        continue
                    return j, "tail"
                continue
            if elev >= 7 and med(post14) > 1.05 * b0:
                return j, "dep"
        return None, None

    # --- find a verified departure ----------------------------------------
    onset = None
    start = 5
    prev_start = 5
    while start < m:
        j, kind = scan_from(start)
        if j is None:
            break
        if kind == "tail":
            return "insufficient_data", None
        onset, _mult = refine_onset(tc, vc, j, b0, sig)
        # Confirmation first: a departure that cannot be confirmed is
        # rule C (insufficient_data), not a wander to resume past -- the
        # resume would skip the tail entirely. Unless the tail decays
        # back to baseline, which is a transient, not a change.
        pre_idx = [i for i in range(len(ta)) if ta[i] < onset]
        post_idx = [i for i in range(len(ta)) if ta[i] >= onset]
        conf_ok = (len(pre_idx) >= 6 and len(post_idx) >= 7 and
                   ta[pre_idx[-1]] - ta[pre_idx[0]] >= 10 and
                   ta[post_idx[-1]] - ta[post_idx[0]] >= 14)
        if not conf_ok:
            post_short = (len(post_idx) < 7 or
                          ta[post_idx[-1]] - ta[post_idx[0]] < 14)
            if post_short and len(vc) >= 6:
                tail6 = vc[-6:]
                # A decaying tail is a transient, and a tail that has
                # already returned to baseline is a wander: neither is a
                # change, so neither is rule C.
                decayed = (tail6[-1] <= 1.12 * b0 and
                           max(tail6) > 1.25 * b0)
                returned = med(vc[-3:]) <= 1.12 * b0
                if decayed or returned:
                    return "no_change", None
            return "insufficient_data", None
        if verify_onset(tc, vc, onset, b0, sig):
            break
        # A wander: resume scanning after the level drops back to baseline.
        # The drop must be below the scan threshold (1.15x), or the scan
        # would trigger on the same departure again and loop forever.
        pi = next((i for i in range(m) if tc[i] >= onset), m - 1)
        nxt = None
        for k in range(pi + 1, m - 2):
            if med(vc[k:k + 3]) <= 1.10 * b0:
                nxt = k
                break
        start = nxt if nxt is not None else pi + 7
        # Monotonic guard: never revisit an earlier scan position.
        start = max(start, prev_start + 1)
        prev_start = start
        onset = None
    if onset is None:
        return "no_change", None

    # --- confirmation (rules for a confirmed change) ----------------------
    pre_idx = [i for i in range(len(ta)) if ta[i] < onset]
    post_idx = [i for i in range(len(ta)) if ta[i] >= onset]
    if len(pre_idx) < 6 or len(post_idx) < 7:
        return "insufficient_data", None
    if ta[pre_idx[-1]] - ta[pre_idx[0]] < 10:
        return "insufficient_data", None
    if ta[post_idx[-1]] - ta[post_idx[0]] < 14:
        return "insufficient_data", None

    # --- shape, split at the verified onset -------------------------------
    pi = next(i for i in range(m) if tc[i] >= onset)
    post_v = vc[pi:]
    post_t = tc[pi:]
    span = post_t[-1] - post_t[0]
    top = sorted(post_v, reverse=True)[:5]
    peak = med(top)
    late_v = [post_v[i] for i in range(len(post_v))
              if post_t[i] >= post_t[-1] - span / 3.0]
    if len(late_v) < 3:
        late_v = post_v[-max(3, len(post_v) // 3):]
    late = med(late_v)
    # Level in the first half of the post-onset period vs the second half.
    # A rise keeps climbing, so the second half is well above the first;
    # a step plateaus, so the halves agree. Splitting by time (not by a
    # fixed window after the onset) is robust to an onset that is a few
    # days early and to a step's ramp.
    mid_t = post_t[0] + span / 2.0
    first_v = [post_v[i] for i in range(len(post_v)) if post_t[i] < mid_t]
    second_v = [post_v[i] for i in range(len(post_v)) if post_t[i] >= mid_t]
    # The start level is the higher of the level just after the transition
    # (past a step's ramp) and the first half's median: a ramp must not
    # drag the start level down, and an onset a few days early must not
    # drag it down with pre-change readings either.
    early_v = [post_v[i] for i in range(len(post_v))
               if 3 <= post_t[i] - onset <= 10]
    l_first = med(first_v) if first_v else b0
    if len(early_v) >= 3:
        l_start = max(med(early_v), l_first)
    else:
        l_start = l_first
    l_end = med(second_v) if second_v else med(post_v[-5:])

    if peak > 1.4 * late and late < 1.5 * b0 and \
            (late - b0) < 0.45 * (peak - b0) and \
            peak > b0 * (1.0 + max(0.40, 2.5 * sig)):
        label = "spike_recovery"
    elif l_end > 1.25 * l_start and \
            l_end > b0 * (1.0 + max(0.25, 2.0 * sig)):
        label = "sustained_rise"
    elif late > b0 * (1.0 + max(0.12, 1.8 * sig)):
        label = "step_stable"
    else:
        return "no_change", None
    onset = min(max(onset, t[0]), t[-1])
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
