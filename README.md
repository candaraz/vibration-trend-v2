# Vibration Trend Classification — v2

Entry for the make.fun competition "Vibration Trend Classification and
Onset Estimation". The program is a single dependency-free Python file
(`main.py`, standard library only). For every `.in` file in
`$MAKEFUN_INPUT_DIR` — one JSON object with `timestamps` and `values` —
it writes the matching `.out` file in `$MAKEFUN_OUTPUT_DIR` containing
one JSON object with exactly the keys `label` and `onset_time`.

## How it works

1. **Floor separation.** Inactive "floor" readings are split from the
   active ones in log space, either at the widest gap between sorted
   values or with a two-centre partition when the clusters overlap.
   A low side that forms a clean early block at a comparable sampling
   density is kept — that is a former operating regime, not a floor.
2. **Insufficient data.** The brief's rules are applied to the active
   readings: too few of them, an active span under 14 days, or a short
   elevated tail (2–5 readings) too close to the preceding baseline to
   confirm. When a tail fires, the tail-truncated series is re-tested
   first, so an earlier confirmable change is not masked by it.
3. **Change detection.** Isolated glitches are replaced by neighbour
   interpolation, then a prefix-sum scan ranks candidate splits by a
   mean-shift statistic and verifies the best ones with medians,
   a noise-scaled delta floor, a baseline-wander guard, and a
   recurring-level guard. All window logic is expressed in days, so
   the behaviour is the same at any sampling density.
4. **Shape and onset.** A confirmed shift that recovers is a spike
   (with restart-transient and recurring-run rejections). One that
   stays up is decided by comparing fits on binned data: flat-then-flat
   (step) against flat-then-power-curve (rise). A step's onset comes
   from a local ramp fit; a rise's onset from a capped-residual refit
   on median bins, which keeps baseline wander ahead of the rise from
   pulling the fitted start early. No confirmed change is `no_change`.

The program is deterministic — the same input always produces
byte-identical output — and a 30,000-reading case completes in about
half a second, well inside the per-case time limit.

## Badges

[![Competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/candaraz/vibration-trend-v2/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/candaraz/vibration-trend-v2/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

## License

MIT — see `LICENSE`.
