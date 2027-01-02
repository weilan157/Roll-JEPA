### T1. B0–B4 训练概况（同 3 epochs、seed 8、no_language、raw causal）

| Run | State / 动作表示 / 夹爪 / 事件 | 3-epoch 训练计算时间 | 最佳 epoch | 最佳 val L1 | 最后 val L1 |
| --- | --- | ---: | ---: | ---: | ---: |
| B0_causal_no_language | 16D A1 history / absolute / shared w=0.2 / 无 | 59.5 min | stage3/e3 | 0.17407 | 0.17407 |
| B1_causal_qpos_no_language | 30D A2 history+qpos / absolute / shared w=0.2 / 无 | 62.0 min | stage3/e3 | 0.17595 | 0.17595 |
| B2_causal_relarm_no_language | 30D / relative arm（共享头） / shared w=0.2 / 无 | 72.2 min | stage1/e1 | 0.11579 | 0.11614 |
| B3_causal_split_no_language | 30D / relative arm / 独立 32×2 头（λ_g=1） / 无 | 60.6 min | stage3/e3 | 0.12428 | 0.12428 |
| B4_causal_event_no_language | 30D / relative arm / 独立 32×2 头（λ_g=1） / 事件 BCE λ_e=0.5 | 49.2 min | stage1/e1 | 0.12046 | 0.12436 |

### T2-val. Val（turn_switch）：因果协议下 B0–B4 离线指标（frame-weighted）

| Variant | Exec16 L1 | Active-motion L1 | Delta Action L1 | Prefix1 L1 | Full32 L1 | raw16 MAE | Gripper16 MAE | Event F1 (P/R) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B0_causal_no_language | 0.1347 | 0.1472 | 0.0449 | 0.1119 | 0.1723 | 0.1414 | 0.1213 | 0.0000 (0.000/0.000) |
| B1_causal_qpos_no_language | 0.1336 | 0.1553 | 0.0443 | 0.1093 | 0.1742 | 0.1440 | 0.1301 | 0.0009 (0.001/0.003) |
| B2_causal_relarm_no_language | 0.0667 | 0.1087 | 0.0120 | 0.0184 | 0.1146 | 0.0756 | 0.1111 | 0.0014 (0.001/0.009) |
| B3_causal_split_no_language | 0.0705 | 0.1243 | 0.0109 | 0.0166 | 0.1230 | 0.0782 | 0.0811 | 0.0000 (0.000/0.000) |
| B4_causal_event_no_language | 0.0718 | 0.1191 | 0.0118 | 0.0185 | 0.1192 | 0.0801 | 0.0930 | 0.0011 (0.001/0.006) |

### T2b-val. 任务均衡（task-equal）与分任务 Exec16

| Variant | Exec16 task-eq | Active task-eq | Delta task-eq | turn_switch |
| --- | ---: | ---: | ---: | ---: |
| B0_causal_no_language | 0.1347 | 0.1472 | 0.0449 | 0.1347 |
| B1_causal_qpos_no_language | 0.1336 | 0.1553 | 0.0443 | 0.1336 |
| B2_causal_relarm_no_language | 0.0667 | 0.1087 | 0.0120 | 0.0667 |
| B3_causal_split_no_language | 0.0705 | 0.1243 | 0.0109 | 0.0705 |
| B4_causal_event_no_language | 0.0718 | 0.1191 | 0.0118 | 0.0718 |

### T2-blind. Blind（3 tasks）：因果协议下 B0–B4 离线指标（frame-weighted）

| Variant | Exec16 L1 | Active-motion L1 | Delta Action L1 | Prefix1 L1 | Full32 L1 | raw16 MAE | Gripper16 MAE | Event F1 (P/R) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B0_causal_no_language | 0.0967 | 0.1065 | 0.0228 | 0.0717 | 0.1218 | 0.1019 | 0.0809 | 0.0995 (0.106/0.094) |
| B1_causal_qpos_no_language | 0.0942 | 0.1013 | 0.0230 | 0.0684 | 0.1198 | 0.0983 | 0.0845 | 0.1000 (0.107/0.094) |
| B2_causal_relarm_no_language | 0.0488 | 0.0576 | 0.0078 | 0.0104 | 0.0774 | 0.0540 | 0.0751 | 0.0823 (0.080/0.084) |
| B3_causal_split_no_language | 0.0500 | 0.0600 | 0.0075 | 0.0095 | 0.0797 | 0.0543 | 0.0587 | 0.1408 (0.140/0.141) |
| B4_causal_event_no_language | 0.0542 | 0.0602 | 0.0083 | 0.0110 | 0.0819 | 0.0589 | 0.0687 | 0.1033 (0.095/0.113) |

### T2b-blind. 任务均衡（task-equal）与分任务 Exec16

| Variant | Exec16 task-eq | Active task-eq | Delta task-eq | click_alarmclock | handover_mic | place_a2b_right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0_causal_no_language | 0.0843 | 0.0925 | 0.0208 | 0.0603 | 0.1384 | 0.0542 |
| B1_causal_qpos_no_language | 0.0820 | 0.0874 | 0.0208 | 0.0549 | 0.1329 | 0.0582 |
| B2_causal_relarm_no_language | 0.0435 | 0.0520 | 0.0072 | 0.0289 | 0.0632 | 0.0385 |
| B3_causal_split_no_language | 0.0446 | 0.0531 | 0.0068 | 0.0340 | 0.0683 | 0.0314 |
| B4_causal_event_no_language | 0.0477 | 0.0528 | 0.0076 | 0.0339 | 0.0749 | 0.0344 |

### T3. 旧协议（legacy retained）历史锚点（Exec16 / Prefix1 / Event F1）

| Variant | Val Exec16 | Val Prefix1 | Val Event F1 | Blind Exec16 | Blind Task-eq Exec16 | Blind Prefix1 | Blind Event F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.2234 | 0.1875 | 0.0000 | 0.1317 | 0.1093 | 0.1156 | 0.1265 |
| no_language | 0.1766 | 0.1579 | 0.0000 | 0.1159 | 0.1000 | 0.0919 | 0.0771 |
| full_v2_prev_action | 0.1774 | 0.1307 | 0.0000 | 0.1058 | 0.0893 | 0.0819 | 0.1317 |
| full_v2_prev_action_no_language | 0.1373 | 0.1134 | 0.0000 | 0.1002 | 0.0868 | 0.0735 | 0.1038 |
| full_v2_prev_action_qpos | 0.1884 | 0.1525 | 0.0000 | 0.0996 | 0.0854 | 0.0762 | 0.1254 |
| full_v2_prev_action_no_language_qpos | 0.1408 | 0.1121 | 0.0068 | 0.0967 | 0.0841 | 0.0695 | 0.1140 |

*旧协议锚点仅供历史参考：其 target 首步已执行、history 晚一步，不能与 T2 因果协议数值直接比较；旧 detailed 未计算 Active/Delta。*

### T4. 自身历史分块 rollout：`full_v2_prev_action`（16 步执行块；离线示范观测，非闭环）

| Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | teacher_history | 230 | 0.1673 | 0.1251 | 0.2239 | 0.1982 | 0.1310 |
| val | self_history | 230 | 0.2064 | 0.1576 | 0.2650 | 0.2419 | 0.1843 |
| blind | teacher_history | 1311 | 0.1036 | 0.0810 | 0.1319 | 0.1162 | 0.0947 |
| blind | self_history | 1311 | 0.1387 | 0.1200 | 0.1623 | 0.1591 | 0.1272 |

**整段 episode 拼接后的夹爪事件 F1**（每块只取执行的前 16 步、按块顺序拼接；阈值 0.5、±1 步贪心匹配；causal 协议前置初始命令 a_0）：

| Split | Mode | Stitched steps | Target events | Pred events | Precision | Recall | F1 | Macro F1 (L/R) | Episodes with target/pred |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| val | teacher_history | 3280 | 48 | 98 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| val | self_history | 3280 | 48 | 82 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| blind | teacher_history | 19832 | 298 | 517 | 0.0909 | 0.1577 | 0.1153 | 0.1692/0.0833 | 149/149 |
| blind | self_history | 19832 | 298 | 252 | 0.1230 | 0.1040 | 0.1127 | 0.0886/0.1321 | 149/149 |

按 block 的 Exec16 L1（teacher vs self；blocks 从 0 起）：

- **val**：b0: 0.0907→0.0907；b1: 0.1396→0.1772；b2: 0.2035→0.2646；b3: 0.2128→0.2662；b4: 0.1956→0.2404
- **blind**：b0: 0.0508→0.0508；b1: 0.0510→0.0635；b2: 0.0548→0.0650；b3: 0.0464→0.0549；b4: 0.0650→0.0713；b5: 0.1396→0.1639；b6: 0.1329→0.1642；b7: 0.1617→0.1956；b8: 0.2138→0.2865；b9: 0.2207→0.3490；b10: 0.1626→0.3240；b11: 0.1882→0.3171；b12: 0.2079→0.3527

- protocol: `{"block_actions": 16, "chunk": 32, "action_representation": "absolute", "action_shift": 0, "uses_action_history": true, "note": "Offline block rollout on demonstration observations; self-history uses the model's 16th executed prediction of the previous block. Not closed-loop."}`
- first_block_equal: val=True, blind=True

### T4. 自身历史分块 rollout：`full_v2_prev_action_no_language`（16 步执行块；离线示范观测，非闭环）

| Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | teacher_history | 230 | 0.1327 | 0.1109 | 0.1862 | 0.1457 | 0.1299 |
| val | self_history | 230 | 0.1696 | 0.1333 | 0.2294 | 0.1882 | 0.2137 |
| blind | teacher_history | 1311 | 0.0977 | 0.0731 | 0.1268 | 0.1070 | 0.0817 |
| blind | self_history | 1311 | 0.1226 | 0.0995 | 0.1481 | 0.1365 | 0.1115 |

**整段 episode 拼接后的夹爪事件 F1**（每块只取执行的前 16 步、按块顺序拼接；阈值 0.5、±1 步贪心匹配；causal 协议前置初始命令 a_0）：

| Split | Mode | Stitched steps | Target events | Pred events | Precision | Recall | F1 | Macro F1 (L/R) | Episodes with target/pred |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| val | teacher_history | 3280 | 48 | 67 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| val | self_history | 3280 | 48 | 95 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| blind | teacher_history | 19832 | 298 | 472 | 0.0572 | 0.0906 | 0.0701 | 0.0691/0.0685 | 149/149 |
| blind | self_history | 19832 | 298 | 351 | 0.0342 | 0.0403 | 0.0370 | 0.0205/0.0520 | 149/149 |

按 block 的 Exec16 L1（teacher vs self；blocks 从 0 起）：

- **val**：b0: 0.0807→0.0807；b1: 0.1316→0.1635；b2: 0.1737→0.2303；b3: 0.1432→0.2015；b4: 0.1345→0.1729
- **blind**：b0: 0.0509→0.0509；b1: 0.0558→0.0693；b2: 0.0602→0.0746；b3: 0.0498→0.0611；b4: 0.0657→0.0733；b5: 0.1318→0.1592；b6: 0.1267→0.1479；b7: 0.1512→0.1800；b8: 0.1835→0.2651；b9: 0.1830→0.2920；b10: 0.1542→0.2320；b11: 0.1608→0.1885；b12: 0.1635→0.1920

- protocol: `{"block_actions": 16, "chunk": 32, "action_representation": "absolute", "action_shift": 0, "uses_action_history": true, "note": "Offline block rollout on demonstration observations; self-history uses the model's 16th executed prediction of the previous block. Not closed-loop."}`
- first_block_equal: val=True, blind=True

### T4. 自身历史分块 rollout：`B0_causal_no_language`（16 步执行块；离线示范观测，非闭环）

| Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | teacher_history | 317 | 0.1289 | 0.1069 | 0.1723 | 0.1405 | 0.1243 |
| val | self_history | 317 | 0.1757 | 0.1464 | 0.2212 | 0.1993 | 0.1946 |
| blind | teacher_history | 1489 | 0.0929 | 0.0692 | 0.1191 | 0.1024 | 0.0792 |
| blind | self_history | 1489 | 0.1280 | 0.1073 | 0.1500 | 0.1435 | 0.1276 |

**整段 episode 拼接后的夹爪事件 F1**（每块只取执行的前 16 步、按块顺序拼接；阈值 0.5、±1 步贪心匹配；causal 协议前置初始命令 a_0）：

| Split | Mode | Stitched steps | Target events | Pred events | Precision | Recall | F1 | Macro F1 (L/R) | Episodes with target/pred |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| val | teacher_history | 4722 | 48 | 86 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| val | self_history | 4722 | 48 | 133 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| blind | teacher_history | 22759 | 298 | 462 | 0.0584 | 0.0906 | 0.0711 | 0.0712/0.0841 | 149/149 |
| blind | self_history | 22759 | 298 | 321 | 0.0685 | 0.0738 | 0.0711 | 0.0722/0.0568 | 149/149 |

按 block 的 Exec16 L1（teacher vs self；blocks 从 0 起）：

- **val**：b0: 0.0958→0.0958；b1: 0.1364→0.1683；b2: 0.1529→0.2305；b3: 0.1418→0.2257；b4: 0.1337→0.1853；b5: 0.1314→0.1763；b6: 0.0987→0.1296
- **blind**：b0: 0.0533→0.0533；b1: 0.0542→0.0757；b2: 0.0599→0.0807；b3: 0.0517→0.0724；b4: 0.0482→0.0633；b5: 0.0941→0.1133；b6: 0.1297→0.1699；b7: 0.1157→0.1446；b8: 0.1556→0.1971；b9: 0.1462→0.2447；b10: 0.1624→0.2994；b11: 0.1458→0.2623；b12: 0.1476→0.2132；b13: 0.1587→0.1892；b14: 0.0825→0.1140

- protocol: `{"block_actions": 16, "chunk": 32, "action_representation": "absolute", "action_shift": 1, "uses_action_history": true, "note": "Offline block rollout on demonstration observations; self-history uses the model's 16th executed prediction of the previous block. Not closed-loop."}`
- first_block_equal: val=True, blind=True

### T4. 自身历史分块 rollout：`B2_causal_relarm_no_language`（16 步执行块；离线示范观测，非闭环）

| Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | teacher_history | 317 | 0.0704 | 0.0172 | 0.1241 | 0.0749 | 0.1143 |
| val | self_history | 317 | 0.0836 | 0.0282 | 0.1318 | 0.0794 | 0.2688 |
| blind | teacher_history | 1489 | 0.0492 | 0.0104 | 0.0791 | 0.0522 | 0.0724 |
| blind | self_history | 1489 | 0.0580 | 0.0172 | 0.0875 | 0.0560 | 0.1529 |

**整段 episode 拼接后的夹爪事件 F1**（每块只取执行的前 16 步、按块顺序拼接；阈值 0.5、±1 步贪心匹配；causal 协议前置初始命令 a_0）：

| Split | Mode | Stitched steps | Target events | Pred events | Precision | Recall | F1 | Macro F1 (L/R) | Episodes with target/pred |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| val | teacher_history | 4722 | 48 | 172 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| val | self_history | 4722 | 48 | 72 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/37 |
| blind | teacher_history | 22759 | 298 | 477 | 0.0901 | 0.1443 | 0.1110 | 0.1066/0.0968 | 149/149 |
| blind | self_history | 22759 | 298 | 252 | 0.0476 | 0.0403 | 0.0436 | 0.0330/0.0463 | 149/133 |

按 block 的 Exec16 L1（teacher vs self；blocks 从 0 起）：

- **val**：b0: 0.1314→0.1314；b1: 0.0632→0.1105；b2: 0.1469→0.1516；b3: 0.0725→0.0844；b4: 0.0215→0.0335；b5: 0.0217→0.0299；b6: 0.0130→0.0176
- **blind**：b0: 0.0748→0.0748；b1: 0.0372→0.0477；b2: 0.0392→0.0425；b3: 0.0236→0.0268；b4: 0.0201→0.0285；b5: 0.0565→0.0628；b6: 0.0549→0.0570；b7: 0.0264→0.0329；b8: 0.0898→0.0884；b9: 0.0924→0.0952；b10: 0.0887→0.1130；b11: 0.0341→0.0687；b12: 0.0289→0.0668；b13: 0.0646→0.1046；b14: 0.0126→0.0523

- protocol: `{"block_actions": 16, "chunk": 32, "action_representation": "relative_arm", "action_shift": 1, "uses_action_history": true, "note": "Offline block rollout on demonstration observations; self-history uses the model's 16th executed prediction of the previous block. Not closed-loop."}`
- first_block_equal: val=True, blind=True

### T4. 自身历史分块 rollout：`B3_causal_split_no_language`（16 步执行块；离线示范观测，非闭环）

| Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | teacher_history | 317 | 0.0723 | 0.0149 | 0.1303 | 0.0813 | 0.0802 |
| val | self_history | 317 | 0.0799 | 0.0195 | 0.1401 | 0.0865 | 0.1377 |
| blind | teacher_history | 1489 | 0.0493 | 0.0094 | 0.0797 | 0.0538 | 0.0545 |
| blind | self_history | 1489 | 0.0536 | 0.0123 | 0.0821 | 0.0556 | 0.0925 |

**整段 episode 拼接后的夹爪事件 F1**（每块只取执行的前 16 步、按块顺序拼接；阈值 0.5、±1 步贪心匹配；causal 协议前置初始命令 a_0）：

| Split | Mode | Stitched steps | Target events | Pred events | Precision | Recall | F1 | Macro F1 (L/R) | Episodes with target/pred |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| val | teacher_history | 4722 | 48 | 94 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| val | self_history | 4722 | 48 | 125 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| blind | teacher_history | 22759 | 298 | 512 | 0.1562 | 0.2685 | 0.1975 | 0.2031/0.1595 | 149/149 |
| blind | self_history | 22759 | 298 | 682 | 0.0601 | 0.1376 | 0.0837 | 0.1154/0.0661 | 149/149 |

按 block 的 Exec16 L1（teacher vs self；blocks 从 0 起）：

- **val**：b0: 0.1025→0.1025；b1: 0.0744→0.0979；b2: 0.1572→0.1777；b3: 0.0817→0.0867；b4: 0.0268→0.0281；b5: 0.0257→0.0257；b6: 0.0150→0.0146
- **blind**：b0: 0.0586→0.0586；b1: 0.0338→0.0364；b2: 0.0373→0.0364；b3: 0.0213→0.0233；b4: 0.0223→0.0253；b5: 0.0585→0.0596；b6: 0.0604→0.0572；b7: 0.0461→0.0449；b8: 0.0985→0.0905；b9: 0.0924→0.0975；b10: 0.0811→0.1358；b11: 0.0359→0.0705；b12: 0.0295→0.0488；b13: 0.0615→0.0688；b14: 0.0186→0.0194

- protocol: `{"block_actions": 16, "chunk": 32, "action_representation": "relative_arm", "action_shift": 1, "uses_action_history": true, "note": "Offline block rollout on demonstration observations; self-history uses the model's 16th executed prediction of the previous block. Not closed-loop."}`
- first_block_equal: val=True, blind=True

### T4. 自身历史分块 rollout：`B4_causal_event_no_language`（16 步执行块；离线示范观测，非闭环）

| Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | teacher_history | 317 | 0.0750 | 0.0173 | 0.1292 | 0.0827 | 0.0986 |
| val | self_history | 317 | 0.0796 | 0.0203 | 0.1346 | 0.0848 | 0.1465 |
| blind | teacher_history | 1489 | 0.0536 | 0.0108 | 0.0822 | 0.0578 | 0.0654 |
| blind | self_history | 1489 | 0.0570 | 0.0139 | 0.0840 | 0.0585 | 0.1023 |

**整段 episode 拼接后的夹爪事件 F1**（每块只取执行的前 16 步、按块顺序拼接；阈值 0.5、±1 步贪心匹配；causal 协议前置初始命令 a_0）：

| Split | Mode | Stitched steps | Target events | Pred events | Precision | Recall | F1 | Macro F1 (L/R) | Episodes with target/pred |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| val | teacher_history | 4722 | 48 | 151 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| val | self_history | 4722 | 48 | 161 | 0.0000 | 0.0000 | 0.0000 | 0.0000/0.0000 | 48/48 |
| blind | teacher_history | 22759 | 298 | 624 | 0.0978 | 0.2047 | 0.1323 | 0.1284/0.1029 | 149/149 |
| blind | self_history | 22759 | 298 | 857 | 0.0338 | 0.0973 | 0.0502 | 0.0769/0.0341 | 149/149 |

按 block 的 Exec16 L1（teacher vs self；blocks 从 0 起）：

- **val**：b0: 0.1182→0.1182；b1: 0.0778→0.0923；b2: 0.1529→0.1704；b3: 0.0770→0.0783；b4: 0.0313→0.0300；b5: 0.0286→0.0274；b6: 0.0152→0.0153
- **blind**：b0: 0.0583→0.0583；b1: 0.0371→0.0391；b2: 0.0446→0.0435；b3: 0.0242→0.0262；b4: 0.0211→0.0257；b5: 0.0576→0.0584；b6: 0.0656→0.0612；b7: 0.0456→0.0433；b8: 0.0961→0.0929；b9: 0.1024→0.0999；b10: 0.1248→0.1451；b11: 0.0450→0.0823；b12: 0.0336→0.0663；b13: 0.0763→0.0835；b14: 0.0117→0.0140

- protocol: `{"block_actions": 16, "chunk": 32, "action_representation": "relative_arm", "action_shift": 1, "uses_action_history": true, "note": "Offline block rollout on demonstration observations; self-history uses the model's 16th executed prediction of the previous block. Not closed-loop."}`
- first_block_equal: val=True, blind=True

