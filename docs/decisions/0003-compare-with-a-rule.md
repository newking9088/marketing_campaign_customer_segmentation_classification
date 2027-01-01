# Compare with a rule that needs no model

Status: accepted, December 31, 2026

## Context

A score alone does not say if a model is worth running. The sales team already knows who subscribed last time.

## Options

| Option | Result |
|---|---|
| Compare with calling at random | Almost any model wins |
| Compare models with each other | It picks the best model, but not whether to use one |
| **Compare with calling past subscribers first** | Chosen |

## Decision

Every table, chart, and page shows the rule next to the model. The measure is the share of subscribers reached in the first 10% and 20% of calls, because a campaign has a fixed number of calls.

## Consequences

- On the latest calls, the rule reaches 22% of subscribers in the first 10% of calls, and the model 12%.
- Few customers are past subscribers. After them, the rule calls in random order, so it is averaged over 20 orders.
