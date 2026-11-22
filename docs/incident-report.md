# Incident report: the March 2020 demand collapse

How this was produced: `taxi.replay` sent 16 consecutive weeks of real history (3 February to
24 May 2020, the 20 busiest zones, 3,360 requests per week) through the running API. After
each week we ran `python -m taxi.monitor --retrain`, exactly as a weekly scheduled job would.
All times below are simulated time. Every row of the timeline has its drift report in
[`docs/reports/`](reports/), named after the last hour of the week it covers.

## Summary

Taxi demand in New York started falling in the week of 9 March 2020 and collapsed from the
13th: 243,000 pickups on 5 March, 10,000 on the 22nd. The monitor alerted at the first weekly check that contained the fall. The model in
production (v1, trained on July to December 2019) went from a WAPE of 0.11 to 0.66 in three
weeks. Retraining was triggered at every alert, but the quality gate refused the first two
candidates, so v1 kept serving for two more weeks. The third candidate was promoted on
30 March and halved the error. The alert itself stayed on for seven more weeks, until the
reference period of the model in production no longer contained any pre-lockdown data
(v8, 18 May). No rollback was needed during the incident; we ran one afterwards as a drill.

## Timeline

| Week checked | Model | PSI `lag_1` | Live WAPE | Ratio to reference | Monitor | Retraining triggered |
|---|---|---|---|---|---|---|
| 3 to 9 Feb | v1 | 0.01 | 0.107 | 0.96 | OK | |
| 10 to 16 Feb | v1 | 0.03 | 0.185 | 1.66 | ALERT | injected outage, see below |
| 17 to 23 Feb | v1 | 0.02 | 0.118 | 1.06 | OK | |
| 24 Feb to 1 Mar | v1 | 0.01 | 0.117 | 1.05 | OK | |
| 2 to 8 Mar | v1 | 0.01 | 0.123 | 1.11 | OK | |
| **9 to 15 Mar** | v1 | **0.43** | 0.167 | 1.50 | **ALERT** | candidate MAE 5.75 vs production 4.38: refused |
| 16 to 22 Mar | v1 | 4.91 | 0.359 | 3.23 | ALERT | candidate 2.92 vs 2.59: refused |
| 23 to 29 Mar | v1 | 7.55 | 0.663 | 5.96 | ALERT | candidate 0.79 vs 1.22: **v2 promoted** |
| 30 Mar to 5 Apr | v2 | 6.97 | 0.337 | 3.02 | ALERT | 0.62 vs 0.64: v3 promoted |
| 6 to 12 Apr | v3 | 5.92 | 0.339 | 2.96 | ALERT | 0.57 vs 0.58: v4 promoted |
| 13 to 19 Apr | v4 | 4.57 | 0.328 | 2.73 | ALERT | 0.56 vs 0.57: v5 promoted |
| 20 to 26 Apr | v5 | 3.43 | 0.318 | 2.48 | ALERT | 0.56 vs 0.57: v6 promoted |
| 27 Apr to 3 May | v6 | 2.42 | 0.304 | 2.17 | ALERT | 0.64 vs 0.65: v7 promoted |
| 4 to 10 May | v7 | 1.51 | 0.299 | 1.86 | ALERT | candidate 1.93 vs 0.74: refused |
| 11 to 17 May | v7 | 1.49 | 0.290 | 1.80 | ALERT | 0.79 vs 0.81: v8 promoted |
| **18 to 24 May** | v8 | **0.02** | 0.278 | 1.16 | **OK** | |

Thresholds (`params.yaml`): PSI above 0.2, or live WAPE more than 1.5 times the WAPE of the
model on its own training period. MAE figures in the last column are measured on the most
recent week, which neither model was trained on.

## Detection

- **Both signals fired at the same weekly check**, 9 to 15 March: PSI on `lag_1` at 0.43 and
  the WAPE ratio just above 1.5. The previous check (2 to 8 March) was clean, so with a weekly
  monitor the detection delay is at most one week. Daily pickups were already 15 to 20% below
  the previous week from 9 March (181,000 on the 11th against 228,000 on the 4th) and fell
  sharply from the 13th (134,000, then 59,000 on the 15th), so the alert came two days after
  the sharp fall.
- **PSI was the louder signal.** One week later it was at 4.9 while the WAPE ratio was at 3.2.
  PSI needs no ground truth, so with an hourly or daily check it would have been the first
  to fire.
- **A daily check would have gained several days.** Running the monitor once a week was our
  choice for the simulation, not a property of the system: it reads the last 168 hours of the
  prediction log whenever it is run.

## Response

**Retrain, not roll back.** At the first alert the production model was v1, the first
version: there was nothing to roll back to. More importantly a rollback only helps when the
new model is the problem. Here the world had changed, and no earlier model knew the new one.

**What the gate did.** The trigger retrains on the eight weeks before the alert and compares
the candidate with production on the latest week.

- 15 and 22 March: the candidates were trained on windows that were still almost entirely
  pre-lockdown. They were worse than v1 on the latest week (5.75 vs 4.38, then 2.92 vs 2.59),
  and the gate kept v1. Promoting them would have added risk for no gain.
- 29 March: the window finally contained two weeks of the new regime. The candidate beat v1
  (0.79 vs 1.22) and became v2. Live WAPE went from 0.66 to 0.34 the following week.
- 10 May: one candidate was much worse than production (1.93 vs 0.74) and was refused. We
  have not investigated why that training run degraded. The gate is the reason it never served.

**Why the alert lasted until 18 May.** The monitor compares live traffic with the training
period of the model in production. From v2 to v7 that period still mixed pre-lockdown and
lockdown weeks, so inputs kept looking different from the reference (PSI falling steadily
from 7.0 to 1.5). With v8, trained on 16 March to 10 May, the reference was entirely
post-collapse and PSI dropped to 0.02.

**The new normal is harder.** After the collapse the WAPE settled around 0.28 to 0.30, against
0.11 before. Hourly counts in a zone went from hundreds to a handful, and small counts are
relatively noisier. The model is not broken; the problem got harder.

## Second incident, injected: one zone goes silent

In the week of 10 to 16 February we replayed normal traffic with `--silence 161`: zone 161
(Midtown Center, one of the busiest) reports zero pickups, as a broken data feed would.

- **PSI did not see it**: 0.03 on `lag_1`. One zone out of twenty is 5% of the rows, which is
  not enough to move a distribution computed over all zones.
- **Global WAPE alerted** at 0.185, or 1.66× the reference. The service received zero
  lags for zone 161 and predicted almost nothing where real demand was high.
- **Per-zone WAPE identified the affected feed** after the monitoring update.
  The outage replay with production v1 flagged only zone 161:

  ```text
  DRIFT ALERT: live WAPE 0.18 is 1.7x the reference WAPE 0.11; zone 161: live WAPE 0.98 is 8.6x its reference 0.11
  ```

  The 17–23 February normal replay returned `flagged_zones: []` and `OK: no drift`.
- **Correct response: neither retrain nor roll back.** The model is fine and the data feed is
  not. Retraining would teach the model the outage. We ran the monitor without `--retrain`
  for this week, and the next check (17 to 23 February) was clean once the feed was back.

## Rollback drill

After the incident, with v8 in production:

```
$ python -m taxi.rollback
taxi-demand@production: v8 -> v7
service: {'before': '8', 'after': '7'}
```

2.4 seconds from the command to the API answering with `"model_version": "7"`, without a
restart. `python -m taxi.rollback 8` restored v8 the same way.

## What went well

- Detection at the first check that contained the drift, with two independent signals.
- The gate refused three candidates that were worse than production.
- Every version from v1 to v8 can be traced: each run carries its git commit, the data
  fingerprint and its training period.
- Rollback works in seconds and is a single command.

## What did not

- **Two weeks on a failing model.** Between 15 and 29 March v1 served with a WAPE up to six
  times its reference, because eight-week windows adapt slowly to a sudden break.
- **Ten alerts in a row.** After v2 the model was doing its job, but the alert stayed on for
  seven weeks. An alert that is always on stops being read.
- **Eight versions in ten weeks**, several of them promoted for a gain of 0.01 MAE.
- **A single-zone outage is invisible to PSI.**
- **One degraded candidate is unexplained.**

## Follow-up actions

Since the original March incident, the retraining gate has been updated to require at
least a 2% relative reduction in MAE. The historical promotion results above used the
earlier gate.

| Action | Why |
|---|---|
| Shorten the training window after an alert (2 to 3 weeks instead of 8) | Adapt in days, not weeks, when the break is sudden |
| Separate "inputs changed" (PSI) from "model is wrong" (WAPE) into two alert levels | PSI alone after a successful retraining should be a notice, not an alert |
| Evaluate PSI per zone alongside aggregate PSI | Give an earlier local warning before actual pickup counts arrive |
| Run the monitor daily | Detect within a day instead of a week |
| Investigate the 10 May candidate | A training run that degrades that much should be understood, not only blocked |
