# Mamba-3 refit and chronological validation

**Five of twelve fixed limits passed.** On 6,385,314 eligible measurements, Q50 normalized mean absolute error fell by 56.02% relative to forecasts issued at the time. The final three-day window passed only the drop Q90 pinball limit. The historical windows were reused during development. Performance on unseen future data remains unconfirmed.

The refit reproduced the earlier candidate's predictions bit for bit. Both used the entire eligible history at each cutoff, so refitting added no further improvement. The following comparisons use the forecasts originally issued on the same measurements.

| Loss, lower is better | Originally issued | Refit | Reduction |
| --- | ---: | ---: | ---: |
| Weighted loss relative to the limits (J) | 5.07945761 | 1.48510233 | 70.76% |
| Q50 normalized MAE | 0.10151759 | 0.04464328 | 56.02% |
| Q90 pinball loss | 0.06445952 | 0.02350170 | 63.54% |

The final fit at the December 23 cutoff began serving on December 27 at 06:53 KST. Results above refer only to the earlier replay windows. The live dashboard starts a separate sample with each serving release. [Serving checks](verification.md#serving-checks)

## Temporal split

All times are in Korea Standard Time (UTC+9). The three validation windows fall in December 2026. Each window starts at 09:00 and ends just before 09:00 three days later. Training uses all earlier eligible observations beginning November 11. A label must mature and complete its additional one-hour embargo before the cutoff. Each final fit includes the eligible examples from the two days used for inner calibration. Subsequent folds can use newly matured history. The last fit used 43,969 forecast origins.

| Test dates | Training cells | Scored cells | J | CPU coverage | WSS coverage | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dec 17–20 | 11,593,112 | 2,132,880 | 1.475435 | 89.105% | 89.398% | 7/12 |
| Dec 20–23 | 13,762,582 | 2,131,770 | 1.388305 | 92.186% | 92.879% | 6/12 |
| Dec 23–26 | 15,930,956 | 2,120,664 | 1.591567 | 92.264% | 91.906% | 1/12 |

The nine-day result gives the three windows equal weight. Two supplementary windows overlap the main evaluation and are reported separately in the private audit. All five windows met the Q90 coverage requirements for CPU and working set size (WSS), both overall (87–93%) and per node (85–95%). Coverage is the fraction of observations at or below Q90. It does not measure how far the misses extend.

## Fixed limits

The [scoring contract](../cnet/score_contract.json) defines each upper limit and weight. J sums the weighted ratios of loss to limit. Each limit is tested separately before rounding. The [aggregate CSV](validation.csv) includes each window, the state removal control and 120-minute block intervals.

| ID | Loss | Upper limit | Originally issued | Refit | Result |
| --- | --- | ---: | ---: | ---: | :---: |
| M01 | Agent CPU median error | 0.00961113 | 0.012313636 | 0.008816418 | Pass |
| M02 | Agent peak WSS median error | 0.007732465 | 0.042091721 | 0.026538233 | Miss |
| M03 | Agent CPU Q90 pinball | 0.00326614 | 0.006331530 | 0.003261504 | Pass |
| M04 | Agent WSS Q90 pinball | 0.00221339 | 0.030911941 | 0.005928042 | Miss |
| M05 | Agent CPU Q90 exceedance | 0.0003983 | 0.001450101 | 0.000588089 | Miss |
| M06 | Agent WSS Q90 exceedance | 0.00108193 | 0.033197532 | 0.001407718 | Miss |
| M07 | Node traffic median error | 0.15823192 | 0.312007040 | 0.138890731 | Pass |
| M08 | Workload traffic median error | 0.04268791 | 0.111420377 | 0.046043207 | Miss |
| M09 | Peak traffic median error | 0.301170215 | 0.964988032 | 0.469099746 | Miss |
| M10 | Workload resource median error | 0.018485135 | 0.030767222 | 0.017903592 | Pass |
| M11 | Drop median error | 0.146607045 | 0.244415871 | 0.158240237 | Miss |
| M12 | Drop Q90 pinball | 0.07988962 | 0.114914862 | 0.066121770 | Pass |

Median error is normalized mean absolute error at Q50. Q90 pinball loss uses the asymmetric 0.9 quantile loss. Exceedance averages the positive part of the normalized difference between observation and Q90 over **all** eligible cells, including zeros for observations within the upper bound.

The largest remaining gaps were peak WSS median error (3.43 times its limit), WSS Q90 pinball loss (2.68 times) and peak traffic error (1.56 times). In a separate event analysis, alerts with 120–300 seconds of lead time detected 10 of 39 events, including 0 of 14 in the last fold.

## What the evidence supports

- Three seeds (19, 29 and 47) were combined. With equal training budgets and the same final prediction heads, removing recurrent state changed J from 1.485102 to 1.486467. The paired 120-minute block interval for the active model minus the control was −0.004441 to +0.001704. The full gain over issued forecasts includes feature, expert and calibration changes.
- Each comparison used 2,000 paired bootstrap resamples per block length (60 and 120 minutes). All five passing point estimates had 120-minute 95% intervals extending above their limits. The intervals omit the effect of repeated model selection on this history.
- On Tesla P40, replay of 120 regular and 120 recovery origins took 0.772 s at the median and 1.299 s at P95. The first forecast after a five-minute gap took 2.125 s. Replay started with prepared input histories and auxiliary features. It excludes external collection, feature precomputation and initial model loading.

The [earlier benchmark](experiments.md) ranks errors against selected non-ML methods on 388,671 cells. This evaluation compares against absolute limits and archived forecasts. The [public example](reproduce.md) uses synthetic data. Private observations, fitted weights and operating endpoints are excluded from the repository.
