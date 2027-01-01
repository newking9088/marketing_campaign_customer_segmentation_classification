# Test twice, at random and on the latest calls

Status: accepted, December 31, 2026

## Context

The rows are in date order, and conditions changed: 5% of customers subscribed in the earliest calls and 31% in the latest. A model is always used on calls that come after its training data.

## Options

| Option | Result |
|---|---|
| A random split only | The usual choice, and easy to compare with other work. It mixes periods, so it looks better than real use |
| The latest calls only | Closest to real use, with one period to judge from |
| **Both, reported side by side** | Chosen |

## Decision

Every result is given for both splits. The recommendation follows the latest calls.

## Consequences

- The two tests disagree, and that is the main finding: the model is ahead on the random split and behind on the latest calls.
- The published conclusion is not to deploy the model.
