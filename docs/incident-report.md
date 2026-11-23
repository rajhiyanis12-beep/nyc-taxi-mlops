# Incident report: the March 2020 demand collapse

How this was produced: starting from an empty MLflow registry, we trained and registered v1, then
`taxi.replay` sent 16 consecutive weeks of real history (3 February to 24 May 2020, the 20
busiest zones, 3,360 requests per week) through the running API. After each week we ran
`python -m taxi.monitor --retrain`, exactly as a weekly scheduled job would. All times below
are simulated time. Every row of the timeline has its drift report in
[`docs/reports/`](reports/), named after the last hour of the week it covers.

This is the second replay. The first one ran before two changes to the system: a minimum
gain of 2% at the quality gate (`retrain.min_gain`) and a per-zone WAPE in the monitor
(`monitor.zone_wape_ratio_threshold`). The data, the scenario and v1 are the same, so the two
runs can be compared week by week: see [What the two changes did](#what-the-two-changes-did).

## Summary

Taxi demand in New York started falling in the week of 9 March 2020 and collapsed from the
13th: 243,000 pickups on 5 March, 10,000 on the 22nd. The monitor alerted at the first weekly
check that contained the fall. The model in production (v1, trained on July to December 2019)
went from a WAPE of 0.11 to 0.66 in three weeks. Retraining was triggered at every alert, but
the quality gate refused the first two candidates, which were worse than v1, so v1 kept
serving for two more weeks. The third candidate was promoted at the check of 29 March and
halved the error. The gate then refused two more candidates for gains below 2%, and one that
was much worse than production. Six versions served in total, against eight in the first
replay, for the same error week after week. The alert stayed on until the reference period
of the model in production no longer contained any pre-lockdown data (v6, checked on the
week of 18 to 24 May). No rollback was needed during the incident; we ran one afterwards as
a drill.

## Timeline

| Week checked | Model | PSI `lag_1` | Live WAPE | Ratio to reference | Zones flagged | Monitor | Retraining (candidate vs production MAE, gain) |
|---|---|---|---|---|---|---|---|
| 3 to 9 Feb | v1 | 0.01 | 0.107 | 0.96 | 0 | OK | |
| 10 to 16 Feb | v1 | 0.03 | 0.185 | 1.66 | 1 (161) | ALERT | injected outage, not retrained, see below |
| 17 to 23 Feb | v1 | 0.02 | 0.118 | 1.06 | 0 | OK | |
| 24 Feb to 1 Mar | v1 | 0.01 | 0.117 | 1.05 | 0 | OK | |
| 2 to 8 Mar | v1 | 0.01 | 0.123 | 1.11 | 0 | OK | |
| **9 to 15 Mar** | v1 | **0.43** | 0.167 | 1.50 | 0 | **ALERT** | 5.745 vs 4.378, −31.2%: refused |
| 16 to 22 Mar | v1 | 4.91 | 0.359 | 3.23 | 20 | ALERT | 2.923 vs 2.588, −13.0%: refused |
| 23 to 29 Mar | v1 | 7.55 | 0.663 | 5.96 | 20 | ALERT | 0.785 vs 1.218, +35.6%: **v2 promoted** |
| 30 Mar to 5 Apr | v2 | 6.97 | 0.337 | 3.02 | 20 | ALERT | 0.622 vs 0.642, +3.2%: v3 promoted |
| 6 to 12 Apr | v3 | 5.92 | 0.339 | 2.96 | 20 | ALERT | 0.565 vs 0.575, +1.6%: refused, below 2% |
| 13 to 19 Apr | v3 | 5.77 | 0.329 | 2.87 | 20 | ALERT | 0.563 vs 0.576, +2.2%: v4 promoted |
| 20 to 26 Apr | v4 | 3.43 | 0.318 | 2.48 | 18 | ALERT | 0.564 vs 0.573, +1.6%: refused, below 2% |
| 27 Apr to 3 May | v4 | 3.38 | 0.308 | 2.41 | 19 | ALERT | 0.639 vs 0.659, +3.0%: v5 promoted |
| 4 to 10 May | v5 | 1.51 | 0.299 | 1.86 | 8 | ALERT | 1.930 vs 0.738, −161.3%: refused |
| 11 to 17 May | v5 | 1.49 | 0.290 | 1.80 | 8 | ALERT | 0.786 vs 0.805, +2.4%: v6 promoted |
| **18 to 24 May** | v6 | **0.02** | 0.278 | 1.16 | 0 | **OK** | |

Thresholds (`params.yaml`): PSI above 0.2, or live WAPE more than 1.5 times the WAPE of the
model on its own training period, or a zone whose live WAPE is more than 2 times its own
reference (only for zones expecting at least 100 pickups a week). A candidate is promoted only
if its MAE is at least 2% below the MAE of production. MAE figures in the last column are
measured on the most recent week, which neither model was trained on.

## Detection

- **Both global signals fired at the same weekly check**, 9 to 15 March: PSI on `lag_1` at
  0.43 and the WAPE ratio just above 1.5. The previous check (2 to 8 March) was clean, so with
  a weekly monitor the detection delay is at most one week. Daily pickups were already 15 to
  20% below the previous week from 9 March (181,000 on the 11th against 228,000 on the 4th)
  and fell sharply from the 13th (134,000, then 59,000 on the 15th), so the alert came two
  days after the sharp fall.
- **No zone was flagged at that first check.** The fall was spread over all zones, and no
  single one reached twice its reference yet. The per-zone signal is for local failures; a
  city-wide shift is the job of PSI and the global WAPE.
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

**What the gate did.** The trigger retrains on the eight weeks before the latest week and
compares the candidate with production on that latest week.

- 15 and 22 March: the candidates were trained on windows that were still almost entirely
  pre-lockdown. They were worse than v1 on the latest week (−31% and −13%), and the gate kept
  v1. Promoting them would have added risk for no gain.
- 29 March: the window finally contained two weeks of the new regime. The candidate beat v1
  by 36% and became v2. Live WAPE went from 0.66 to 0.34 the following week.
- 12 April and 26 April: the candidates were 1.6% better than production. Under the old rule
  (any gain) both would have been promoted. The new rule kept production, and the following
  week's WAPE shows no cost (see below).
- 10 May: one candidate was much worse than production (1.930 vs 0.738) and was refused. The
  same candidate was refused in the first replay. We have not investigated why that training
  run degrades; the gate is the reason it never served.

**Why the alert lasted until the week of 18 May.** The monitor compares live traffic with the
training period of the model in production. From v2 to v5 that period still mixed
pre-lockdown and lockdown weeks, so inputs kept looking different from the reference (PSI
falling from 7.0 to 1.5). With v6, trained on 16 March to 10 May, the reference was entirely
post-collapse and PSI dropped to 0.02.

**The new normal is harder.** After the collapse the WAPE settled around 0.28 to 0.30, against
0.11 before. Hourly counts in a zone went from hundreds to a handful, and small counts are
relatively noisier. The model is not broken; the problem got harder.

## What the two changes did

The first replay ran the same 16 weeks before the two changes. Its figures come from the
previous version of this report.

| | First replay (any gain promotes, global WAPE only) | This replay (2% gain, per-zone WAPE) |
|---|---|---|
| Versions that served | 8 (v1 to v8) | 6 (v1 to v6) |
| Candidates promoted / refused | 7 / 3 | 5 / 5 |
| Promotions for a gain under 2% | several: any gain promoted, down to 0.01 of MAE | 0 (two candidates at +1.6% refused) |
| Weeks with the alert on | 10, from 9 to 15 March to 11 to 17 May | 10, same weeks |
| Live WAPE, 6 April to 24 May | 0.339, 0.328, 0.318, 0.304, 0.299, 0.290, 0.278 | 0.339, 0.329, 0.318, 0.308, 0.299, 0.290, 0.278 |
| Zone 161 outage | seen only as a global WAPE ratio of 1.66 | zone 161 named, 8.6 times its reference |

- **The stricter gate cut two versions at no measurable cost.** Week by week, the live WAPE
  of the two runs differs by at most 0.004. Every version promoted is one more model to
  trace, roll back to and explain; two fewer for the same error is a better trade.
- **It did not shorten the alert.** The alert ends when the reference period of production
  leaves the pre-lockdown months, and that depends on the training window, not on the gate.
- **The 2% bound is not a magic number.** v4 was promoted for +2.2% and v6 for +2.4%, just
  above it. A gain measured on one week of a few hundred zone-hours is noisy; a longer
  holdout would make the threshold more meaningful than raising it.

## Second incident, injected: one zone goes silent

In the week of 10 to 16 February we replayed normal traffic with `--silence 161`: zone 161
(Midtown Center, one of the busiest) reports zero pickups, as a broken data feed would.

- **PSI did not see it**: 0.03 on `lag_1`. One zone out of twenty is 5% of the rows, which is
  not enough to move a distribution computed over all zones.
- **The global WAPE did**: 0.185, a ratio of 1.66, just above the threshold of 1.5. The
  service received lags of zero for zone 161 and predicted almost nothing where real demand
  was high.
- **The per-zone WAPE named the zone**: `zone 161: live WAPE 0.98 is 8.6x its reference 0.11`,
  and no other zone was flagged. The global signal says something is wrong; this one says
  where to look. For a quieter zone the global ratio would move less, and could stay under 1.5
  while the per-zone signal still fires: that case was not replayed.
- **Correct response: neither retrain nor roll back.** The model is fine and the data feed is
  not. Retraining would teach the model the outage. We ran the monitor without `--retrain`
  for this week, and the next check (17 to 23 February) was clean once the feed was back.

## Rollback drill

After the incident, with v6 in production:

```
$ docker compose run --rm tools python -m taxi.rollback
taxi-demand@production: v6 -> v5
service: {'before': '6', 'after': '5'}
```

3.8 seconds from the command, including the start of the tools container, to the API
answering with `"model_version": "5"`, without a restart. `python -m taxi.rollback 6`
restored v6 the same way.

## What went well

- Detection at the first check that contained the drift, with two independent signals.
- The gate refused five candidates: three worse than production, two better by only 1.6%.
- A silent zone is now named in the alert, not only felt in a global number.
- Every version from v1 to v6 can be traced: each run carries its git commit, the data
  fingerprint and its training period.
- Rollback works in seconds and is a single command.

## What did not

- **Two weeks on a failing model.** Between 15 and 29 March v1 served with a WAPE up to six
  times its reference, because eight-week windows adapt slowly to a sudden break.
- **Ten alerts in a row.** After v2 the model was doing its job, but the alert stayed on for
  seven more weeks. An alert that is always on stops being read.
- **Twenty zones flagged at once.** During the collapse every zone was above twice its
  reference, so the alert listed all twenty. In a city-wide shift the per-zone list adds
  length, not information.
- **One degraded candidate is unexplained.**

## Follow-up actions

| Action | Status | Why |
|---|---|---|
| Require a minimum gain at the gate (2% of MAE) | **Done** (`retrain.min_gain`) | Two versions fewer in this replay, same error |
| Compute WAPE per zone as well as globally | **Done** (`monitor.zone_wape_ratio_threshold`) | Zone 161 named at 8.6 times its reference |
| List a zone only when it is far above the global ratio | To do | Keep the per-zone list for local failures, not city-wide shifts |
| Shorten the training window after an alert (2 to 3 weeks instead of 8) | To do | Adapt in days, not weeks, when the break is sudden |
| Separate "inputs changed" (PSI) from "model is wrong" (WAPE) into two alert levels | To do | PSI alone after a successful retraining should be a notice, not an alert |
| Evaluate PSI per zone alongside aggregate PSI | To do | Give an earlier local warning before actual pickup counts arrive |
| Measure the gate on a longer holdout | To do | One week is a noisy basis for a 2% decision |
| Run the monitor daily | To do | Detect within a day instead of a week |
| Investigate the 10 May candidate | To do | A training run that degrades that much should be understood, not only blocked |
