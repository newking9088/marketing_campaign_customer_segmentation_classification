# Leave out call length

Status: accepted, December 31, 2026. Replaces the original analysis.

## Context

Call length was the strongest feature in the original model. People who subscribe stay on the phone longer. The goal is to decide whom to call, and at that time the length does not exist.

## Options

| Option | Result |
|---|---|
| Keep it | The best score, for a question nobody can ask in time |
| Keep it only for a comparison | It shows the size of the mistake, and adds a second set of numbers that could be quoted wrongly |
| **Drop it when the file is read** | Chosen |

## Decision

`load` removes the column, so no later step can use it. A test fails if it returns.

## Consequences

- Together with choosing the threshold on validation rows, this lowers recall from 0.77 to 0.59, and F1 from 0.66 to 0.50.
- Month and weekday stay. They are known when a call is planned.
