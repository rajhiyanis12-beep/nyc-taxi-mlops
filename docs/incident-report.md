# Incident report: <title>

Fill this in after running the incident in the README. Keep the numbers the commands printed.

## Summary

One paragraph: what broke, for how long, what the impact on predictions was, how it ended.

## Timeline

| Simulated time | Event | Evidence |
|---|---|---|
| | Normal traffic, monitor says OK | `reports/drift_....json` |
| | Drift starts | |
| | Monitor alerts | PSI and MAE ratio from the report |
| | Decision: retrain or roll back | |
| | Service back within thresholds | `/health` model_version, new report |

## Detection

Which signal fired first, PSI or live MAE? How long after the drift started? Would a lower
threshold have caught it earlier, and at what cost in false alerts?

## Response

What we did (retrain or rollback), the exact commands, and why this option and not the other.
Candidate MAE vs production MAE at the gate.

## What went well, what did not

## Follow-up actions

| Action | Owner | Due |
|---|---|---|
