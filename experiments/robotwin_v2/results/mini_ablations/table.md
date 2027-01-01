# Roll-JEPA V2 mini-benchmark ablation table

All metrics are offline next-action/action-chunk/JEPA prediction metrics on real RoboTwin demonstrations. They are not closed-loop task success rates.

| Variant | Best epoch | Val action L1 ↓ | Val raw MAE ↓ | Val next-action L1 ↓ | Val JEPA MSE ↓ | Val JEPA cos ↑ | Blind action L1 ↓ | Blind raw MAE ↓ | Blind next-action L1 ↓ | Blind JEPA MSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full V2 | 3 | 0.2599 | 0.2985 | 0.2622 | 0.1556 | 0.9190 | 0.1541 | 0.1745 | 0.1794 | 0.0613 |
| w/o JEPA | 3 | 0.2562 | 0.2941 | 0.2603 | - | - | 0.1518 | 0.1727 | 0.1778 | - |
| w/o next-action | 2 | 0.2677 | 0.3080 | - | 0.1162 | 0.9394 | 0.1576 | 0.1781 | - | 0.0509 |
| w/o language/plan | 3 | 0.2160 | 0.2490 | 0.2012 | 0.1540 | 0.9201 | 0.1423 | 0.1560 | 0.1621 | 0.0676 |
| Frozen SigLIP towers | 2 | 0.2579 | 0.2955 | 0.2601 | 0.1519 | 0.9211 | 0.1564 | 0.1766 | 0.1809 | 0.0622 |

## Validation curve (action L1)

| Variant | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: |
| Full V2 | 0.2648 | 0.2600 | 0.2599 |
| w/o JEPA | 0.2630 | 0.2574 | 0.2562 |
| w/o next-action | 0.2702 | 0.2677 | 0.2678 |
| w/o language/plan | 0.2271 | 0.2179 | 0.2161 |
| Frozen SigLIP towers | 0.2648 | 0.2579 | 0.2600 |

## Blind per-task action L1 / raw MAE

| Variant | Task | Action L1 ↓ | Raw MAE ↓ | Next-action L1 ↓ | JEPA MSE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Full V2 | click_alarmclock | 0.0670 | 0.0794 | 0.0648 | 0.0315 |
| Full V2 | place_a2b_right | 0.0747 | 0.0941 | 0.0662 | 0.0128 |
| Full V2 | handover_mic | 0.2402 | 0.2571 | 0.2773 | 0.0981 |
| w/o JEPA | click_alarmclock | 0.0643 | 0.0770 | 0.0615 | - |
| w/o JEPA | place_a2b_right | 0.0709 | 0.0887 | 0.0626 | - |
| w/o JEPA | handover_mic | 0.2392 | 0.2577 | 0.2773 | - |
| w/o next-action | click_alarmclock | 0.0687 | 0.0821 | - | 0.0233 |
| w/o next-action | place_a2b_right | 0.0813 | 0.1024 | - | 0.0099 |
| w/o next-action | handover_mic | 0.2425 | 0.2580 | - | 0.0827 |
| w/o language/plan | click_alarmclock | 0.0773 | 0.0949 | 0.0708 | 0.0338 |
| w/o language/plan | place_a2b_right | 0.0736 | 0.0917 | 0.0655 | 0.0123 |
| w/o language/plan | handover_mic | 0.2127 | 0.2171 | 0.2440 | 0.1095 |
| Frozen SigLIP towers | click_alarmclock | 0.0695 | 0.0824 | 0.0658 | 0.0323 |
| Frozen SigLIP towers | place_a2b_right | 0.0750 | 0.0943 | 0.0648 | 0.0139 |
| Frozen SigLIP towers | handover_mic | 0.2437 | 0.2600 | 0.2808 | 0.0988 |

Variant meanings: `w/o JEPA` sets the JEPA lambda to 0 and skips the dynamics head; `w/o next-action` sets the next-action lambda to 0 and skips that head; `w/o language/plan` bypasses the SigLIP text tower and structured fields; `Frozen SigLIP towers` keeps vision and text frozen for all three stages.
