[![make.fun · vibration-trend-classification](https://make.fun/badge/vibration-trend-classification.svg)](https://make.fun/bounty/vibration-trend-classification?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend-classification)
[![rank](https://make.fun/badge/vibration-trend-classification/xfreehome/vibration-trend-20261130/rank.svg)](https://make.fun/bounty/vibration-trend-classification/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend-classification)
[![reward](https://make.fun/badge/vibration-trend-classification/xfreehome/vibration-trend-20261130/reward.svg)](https://make.fun/bounty/vibration-trend-classification?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend-classification)
# Vibration trend classification

`main.py` classifies a vibration amplitude series into one of five labels:
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`, and estimates the onset time of a change when there is
one.

## How it works

1. **Floor readings** (sensor logged while inactive) are dropped: the lowest
   value cluster, separated from the rest by a large multiplicative gap,
   tight, and either far below the active level or interleaved in time with
   active readings. A low cluster that entirely precedes a long higher
   regime is a step's pre-regime, not a floor, and is kept; a short-lived
   high cluster is a spike, so the low cluster under it is the baseline.
2. **Isolated glitches** (a reading far from both neighbours) are dropped.
3. **Rules A/B**: fewer than 15 active readings, or an active span under 14
   days, means `insufficient_data`.
4. **Baseline** = median of the first ~20 clean readings, trimmed of upward
   outliers (restart transients); its relative noise comes from a robust
   MAD of log values.
5. A **departure** is the first time the next 3 readings are clearly above
   baseline with at least 7 of the next 14 also above it. A departure found
   only in the last few readings, without the readings/days to confirm it,
   is rule C (`insufficient_data`), unless the tail decays back (a restart
   transient) or returns to baseline (no change).
6. **Onset** = the first sustained crossing of a noise-adaptive level, found
   by scanning back from the departure to the last at-baseline reading, then
   forward. A candidate onset is **verified** against the levels 0-7, 7-14
   and 14-28 days after it: a step/rise stays elevated, a spike shows a
   strong early peak (within 5 days of the onset) and then recovers. If it
   is only a wander, scanning resumes after the wander ends.
7. A change is **confirmed** only with >= 6 active readings strictly before
   onset spanning >= 10 days and >= 7 at/after onset spanning >= 14 days.
   A departure that cannot be confirmed is rule C, unless its tail has
   decayed or returned to baseline.
8. **Shape**, split at the verified onset: a post-onset peak well above a
   late level that has come back near baseline is `spike_recovery`; if the
   level in the second half of the post-onset period is well above the
   first half (and the level just after the transition) it is
   `sustained_rise`, else `step_stable`. Each shape must clear a
   significance gate against the baseline noise, or the series is
   `no_change`.

## Running it

Python 3.13, standard library only. It reads one JSON line
`{"timestamps": [...], "values": [...]}` per `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` per `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem.

## Testing locally

    mkdir -p /tmp/vib/in /tmp/vib/out
    # put a test case in /tmp/vib/in/case1.in as one JSON line
    MAKEFUN_INPUT_DIR=/tmp/vib/in MAKEFUN_OUTPUT_DIR=/tmp/vib/out python3 main.py
    cat /tmp/vib/out/case1.out

The 8 development examples supplied with the competition score 8/8 against
their reference answers. A synthetic robustness suite (72 cases per seed
over 10 seeds, covering every label plus rules A/B/C, restart transients,
gaps, daily/weekly cycles and heavy-tail noise) scores about 99%.
A 30000-reading input runs in about 0.2 s, well under the 1.2 s limit.
