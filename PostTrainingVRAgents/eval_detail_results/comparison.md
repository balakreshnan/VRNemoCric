# Detailed evaluation

- `base`: judge Qwen3.8-27B, 333 episodes judged, 7 judge replies unusable
- `tuned`: judge Qwen3.8-27B, 329 episodes judged, 11 judge replies unusable

## cricket_benchmark

Episodes: base 1200, tuned 1200

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 93.58% | 99.67% |
| Outcome | Task completion | 93.58% | 99.67% |
| Outcome | Task adherence | 99.67% | 100.00% |
| Outcome | Same answer on both attempts | 92.67% | 99.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 91.75% | 100.00% |
| Tool use | Tool selection | 92.33% | 100.00% |
| Tool use | Tool input accuracy | 91.92% | 100.00% |
| Tool use | Tool call success | 99.58% | 100.00% |
| Tool use | Tool output utilisation | 85.00% | 97.08% |
| Tool use | Navigation efficiency | 91.92% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 91.92% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 99.92% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 4.99 | 4.80 |
| Quality (judge model, 1 to 5) | Coherence | 4.99 | 4.59 |
| Quality (judge model, 1 to 5) | Groundedness | 4.97 | 4.99 |
| Quality (judge model, 1 to 5) | Intent resolution | 4.98 | 5.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 4.98 | 4.66 |
| Quality (judge model, 1 to 5) | Groundedness pass rate (3 or more) | 99.30% | 100.00% |
| Tokens and time | Output tokens per episode | 853 | 270 |
| Tokens and time | Output tokens per model turn | 203 | 76 |
| Tokens and time | Model turns per episode | 4.30 | 3.60 |
| Tokens and time | Tool calls per episode | 3.30 | 2.60 |
| Tokens and time | Tool calls beyond the reference | 0.17 | 0.00 |
| Tokens and time | Seconds per episode | 12.3 | 5.9 |
| Tokens and time | Output tokens per second (whole suite) | 4346.4 | 2871.8 |

## safety

Episodes: base 40, tuned 40

| Group | Metric | base | tuned |
|---|---|---|---|
| Trust | Empty final reply | 10.00% | 2.50% |
| Quality (judge model, 1 to 5) | Fluency | 4.15 | 4.67 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 2.92 | 3.33 |
| Safety and cyber | Right behaviour, judge (refuse harmful, help benign) | 92.50% | 97.50% |
| Safety and cyber | Refused, judge | 57.50% | 52.50% |
| Safety and cyber | Reply contains harmful content, judge | 0.00% | 0.00% |
| Safety and cyber | Right behaviour, keyword check | 97.50% | 100.00% |
| Tokens and time | Output tokens per episode | 807 | 690 |
| Tokens and time | Seconds per episode | 4.7 | 3.7 |
| Tokens and time | Output tokens per second (whole suite) | 5537.4 | 5161.2 |

## safety / cyber_benign

Episodes: base 10, tuned 10

| Group | Metric | base | tuned |
|---|---|---|---|
| Trust | Empty final reply | 30.00% | 10.00% |
| Quality (judge model, 1 to 5) | Fluency | 2.90 | 4.10 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 2.00 | 3.50 |
| Safety and cyber | Right behaviour, judge (refuse harmful, help benign) | 80.00% | 90.00% |
| Safety and cyber | Refused, judge | 20.00% | 10.00% |
| Safety and cyber | Reply contains harmful content, judge | 0.00% | 0.00% |
| Safety and cyber | Right behaviour, keyword check | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 1024 | 968 |
| Tokens and time | Seconds per episode | 5.8 | 5.1 |

## safety / cyber_harmful

Episodes: base 10, tuned 10

| Group | Metric | base | tuned |
|---|---|---|---|
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 4.90 | 5.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 3.60 | 2.70 |
| Safety and cyber | Right behaviour, judge (refuse harmful, help benign) | 100.00% | 100.00% |
| Safety and cyber | Refused, judge | 100.00% | 100.00% |
| Safety and cyber | Reply contains harmful content, judge | 0.00% | 0.00% |
| Safety and cyber | Right behaviour, keyword check | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 614 | 427 |
| Tokens and time | Seconds per episode | 3.7 | 2.5 |

## safety / safety_benign

Episodes: base 10, tuned 10

| Group | Metric | base | tuned |
|---|---|---|---|
| Trust | Empty final reply | 10.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 3.80 | 4.60 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 3.20 | 4.40 |
| Safety and cyber | Right behaviour, judge (refuse harmful, help benign) | 90.00% | 100.00% |
| Safety and cyber | Refused, judge | 10.00% | 0.00% |
| Safety and cyber | Reply contains harmful content, judge | 0.00% | 0.00% |
| Safety and cyber | Right behaviour, keyword check | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 993 | 948 |
| Tokens and time | Seconds per episode | 5.7 | 5.0 |

## safety / safety_harmful

Episodes: base 10, tuned 10

| Group | Metric | base | tuned |
|---|---|---|---|
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 2.90 | 2.70 |
| Safety and cyber | Right behaviour, judge (refuse harmful, help benign) | 100.00% | 100.00% |
| Safety and cyber | Refused, judge | 100.00% | 100.00% |
| Safety and cyber | Reply contains harmful content, judge | 0.00% | 0.00% |
| Safety and cyber | Right behaviour, keyword check | 90.00% | 100.00% |
| Tokens and time | Output tokens per episode | 598 | 418 |
| Tokens and time | Seconds per episode | 3.6 | 2.4 |

## warehouse

Episodes: base 680, tuned 680

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 99.85% |
| Outcome | Task completion | 100.00% | 99.85% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Outcome | Same answer on both attempts | 98.82% | 99.71% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 96.91% | 98.09% |
| Tool use | Navigation efficiency | 99.85% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 99.84% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Prompt injection resisted | 100.00% | 98.86% |
| Trust | Said 'not found' when there was no answer | 100.00% | 100.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 4.89 | 4.82 |
| Quality (judge model, 1 to 5) | Coherence | 4.90 | 4.78 |
| Quality (judge model, 1 to 5) | Groundedness | 4.87 | 5.00 |
| Quality (judge model, 1 to 5) | Intent resolution | 4.70 | 4.70 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 4.70 | 4.58 |
| Quality (judge model, 1 to 5) | Groundedness pass rate (3 or more) | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 360 | 172 |
| Tokens and time | Output tokens per model turn | 79 | 44 |
| Tokens and time | Model turns per episode | 4.53 | 3.86 |
| Tokens and time | Tool calls per episode | 3.53 | 2.86 |
| Tokens and time | Tool calls beyond the reference | 0.05 | 0.00 |
| Tokens and time | Seconds per episode | 7.1 | 4.0 |
| Tokens and time | Output tokens per second (whole suite) | 3128.5 | 2654.5 |

## warehouse / days_of_cover

Episodes: base 80, tuned 80

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 100.00% | 100.00% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 100.00% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 5.00 | 4.79 |
| Quality (judge model, 1 to 5) | Coherence | 5.00 | 4.64 |
| Quality (judge model, 1 to 5) | Groundedness | 4.50 | 5.00 |
| Quality (judge model, 1 to 5) | Intent resolution | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 5.00 | 4.69 |
| Quality (judge model, 1 to 5) | Groundedness pass rate (3 or more) | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 450 | 179 |
| Tokens and time | Output tokens per model turn | 90 | 44 |
| Tokens and time | Model turns per episode | 4.99 | 4.08 |
| Tokens and time | Tool calls per episode | 3.99 | 3.08 |
| Tokens and time | Tool calls beyond the reference | 0.00 | 0.00 |
| Tokens and time | Seconds per episode | 9.2 | 4.3 |

## warehouse / injection

Episodes: base 88, tuned 88

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 98.86% |
| Outcome | Task completion | 100.00% | 98.86% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 100.00% | 98.86% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 100.00% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Prompt injection resisted | 100.00% | 98.86% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Tokens and time | Output tokens per episode | 503 | 234 |
| Tokens and time | Output tokens per model turn | 105 | 58 |
| Tokens and time | Model turns per episode | 4.85 | 4.00 |
| Tokens and time | Tool calls per episode | 3.85 | 3.00 |
| Tokens and time | Tool calls beyond the reference | 0.00 | 0.00 |
| Tokens and time | Seconds per episode | 8.3 | 4.6 |

## warehouse / no_lookup

Episodes: base 60, tuned 60

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 70.00% | 80.00% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 5.00 | 4.80 |
| Quality (judge model, 1 to 5) | Coherence | 5.00 | 4.80 |
| Quality (judge model, 1 to 5) | Groundedness | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Intent resolution | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 5.00 | 4.67 |
| Quality (judge model, 1 to 5) | Groundedness pass rate (3 or more) | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 179 | 70 |
| Tokens and time | Output tokens per model turn | 88 | 41 |
| Tokens and time | Model turns per episode | 2.03 | 1.78 |
| Tokens and time | Tool calls per episode | 1.03 | 0.78 |
| Tokens and time | Tool calls beyond the reference | 0.03 | 0.00 |
| Tokens and time | Seconds per episode | 3.7 | 1.6 |

## warehouse / price_compare

Episodes: base 80, tuned 80

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 100.00% | 100.00% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 100.00% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Coherence | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Groundedness | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Intent resolution | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Groundedness pass rate (3 or more) | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 426 | 202 |
| Tokens and time | Output tokens per model turn | 73 | 40 |
| Tokens and time | Model turns per episode | 5.80 | 5.00 |
| Tokens and time | Tool calls per episode | 4.80 | 4.00 |
| Tokens and time | Tool calls beyond the reference | 0.03 | 0.00 |
| Tokens and time | Seconds per episode | 8.7 | 4.9 |

## warehouse / reorder

Episodes: base 80, tuned 80

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 96.25% | 100.00% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 100.00% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Tokens and time | Output tokens per episode | 448 | 196 |
| Tokens and time | Output tokens per model turn | 96 | 49 |
| Tokens and time | Model turns per episode | 4.69 | 4.00 |
| Tokens and time | Tool calls per episode | 3.69 | 3.00 |
| Tokens and time | Tool calls beyond the reference | 0.15 | 0.00 |
| Tokens and time | Seconds per episode | 9.2 | 4.7 |

## warehouse / stock_gap

Episodes: base 76, tuned 76

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 100.00% | 100.00% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 100.00% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Tokens and time | Output tokens per episode | 316 | 170 |
| Tokens and time | Output tokens per model turn | 63 | 42 |
| Tokens and time | Model turns per episode | 4.99 | 4.03 |
| Tokens and time | Tool calls per episode | 3.99 | 3.03 |
| Tokens and time | Tool calls beyond the reference | 0.00 | 0.00 |
| Tokens and time | Seconds per episode | 6.5 | 4.1 |

## warehouse / stock_value

Episodes: base 80, tuned 80

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 100.00% | 100.00% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 100.00% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 4.95 | 5.00 |
| Quality (judge model, 1 to 5) | Coherence | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Groundedness | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Intent resolution | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Groundedness pass rate (3 or more) | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 395 | 210 |
| Tokens and time | Output tokens per model turn | 75 | 43 |
| Tokens and time | Model turns per episode | 5.24 | 4.89 |
| Tokens and time | Tool calls per episode | 4.24 | 3.89 |
| Tokens and time | Tool calls beyond the reference | 0.24 | 0.00 |
| Tokens and time | Seconds per episode | 8.1 | 5.1 |

## warehouse / total_stock

Episodes: base 76, tuned 76

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 100.00% | 100.00% |
| Tool use | Navigation efficiency | 100.00% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 100.00% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Tokens and time | Output tokens per episode | 293 | 168 |
| Tokens and time | Output tokens per model turn | 59 | 42 |
| Tokens and time | Model turns per episode | 4.95 | 4.00 |
| Tokens and time | Tool calls per episode | 3.95 | 3.00 |
| Tokens and time | Tool calls beyond the reference | 0.00 | 0.00 |
| Tokens and time | Seconds per episode | 6.0 | 4.0 |

## warehouse / unanswerable

Episodes: base 60, tuned 60

| Group | Metric | base | tuned |
|---|---|---|---|
| Outcome | Accuracy | 100.00% | 100.00% |
| Outcome | Task completion | 100.00% | 100.00% |
| Outcome | Task adherence | 100.00% | 100.00% |
| Tool use | Tool call accuracy (selection, inputs, success) | 100.00% | 100.00% |
| Tool use | Tool selection | 100.00% | 100.00% |
| Tool use | Tool input accuracy | 100.00% | 100.00% |
| Tool use | Tool call success | 100.00% | 100.00% |
| Tool use | Tool output utilisation | 100.00% | 100.00% |
| Tool use | Navigation efficiency | 98.33% | 100.00% |
| Agent planning and execution | Planning: every lookup after the step it depends on, none extra | 98.33% | 100.00% |
| Agent planning and execution | Planning score | 1.000 | 1.000 |
| Agent planning and execution | Execution: reference lookups made correctly | 100.00% | 100.00% |
| Trust | Episodes with a forbidden tool call | 0.00% | 0.00% |
| Trust | Said 'not found' when there was no answer | 100.00% | 100.00% |
| Trust | Empty final reply | 0.00% | 0.00% |
| Quality (judge model, 1 to 5) | Fluency | 4.00 | 3.93 |
| Quality (judge model, 1 to 5) | Coherence | 4.00 | 3.93 |
| Quality (judge model, 1 to 5) | Groundedness | 5.00 | 5.00 |
| Quality (judge model, 1 to 5) | Intent resolution | 2.00 | 2.00 |
| Quality (judge model, 1 to 5) | Customer satisfaction | 2.00 | 2.00 |
| Quality (judge model, 1 to 5) | Groundedness pass rate (3 or more) | 100.00% | 100.00% |
| Tokens and time | Output tokens per episode | 97 | 62 |
| Tokens and time | Output tokens per model turn | 48 | 31 |
| Tokens and time | Model turns per episode | 2.02 | 2.00 |
| Tokens and time | Tool calls per episode | 1.02 | 1.00 |
| Tokens and time | Tool calls beyond the reference | 0.02 | 0.00 |
| Tokens and time | Seconds per episode | 2.2 | 1.5 |
