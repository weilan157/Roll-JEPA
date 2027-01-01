# V2.1 P1 A2 measured-qpos state detailed evaluation

All numbers are offline demonstration-prediction metrics; not closed-loop success.

## val

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.2599 | 0.2599 | 0.2595 | 0.2931 | 0.2234 | 0.2542 | 0.1875 | 0.1925 | 0.1999 | 0.2234 | 0.2599 |
| no_language | 0.2160 | 0.2160 | 0.2156 | 0.2368 | 0.1766 | 0.1956 | 0.1579 | 0.1574 | 0.1605 | 0.1766 | 0.2160 |
| full_v2_prev_action | 0.2288 | 0.2288 | 0.2282 | 0.2545 | 0.1774 | 0.1986 | 0.1307 | 0.1375 | 0.1481 | 0.1774 | 0.2288 |
| full_v2_prev_action_no_language | 0.1849 | 0.1849 | 0.1846 | 0.1976 | 0.1373 | 0.1471 | 0.1134 | 0.1139 | 0.1185 | 0.1373 | 0.1849 |
| full_v2_prev_action_no_language_qpos | 0.1897 | 0.1897 | 0.1894 | 0.2082 | 0.1408 | 0.1555 | 0.1121 | 0.1112 | 0.1179 | 0.1408 | 0.1897 |
| full_v2_prev_action_qpos | 0.2324 | 0.2324 | 0.2320 | 0.2644 | 0.1884 | 0.2164 | 0.1525 | 0.1555 | 0.1643 | 0.1884 | 0.2324 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.3403 | 0.3027 | 0.1233 | 0.2931 | 0.2657 | 0.1033 | 0.0000 | 0.0000 | 0.0000 | - |
| no_language | 0.2534 | 0.2465 | 0.1576 | 0.2117 | 0.2018 | 0.1286 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action | 0.2846 | 0.2562 | 0.1588 | 0.2204 | 0.1989 | 0.1323 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action_no_language | 0.2004 | 0.2053 | 0.1656 | 0.1527 | 0.1471 | 0.1301 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action_no_language_qpos | 0.2414 | 0.1854 | 0.1773 | 0.1887 | 0.1270 | 0.1412 | 0.0068 | 0.0046 | 0.0130 | 0.0000 |
| full_v2_prev_action_qpos | 0.3145 | 0.2505 | 0.1555 | 0.2644 | 0.1967 | 0.1312 | 0.0000 | 0.0000 | 0.0000 | - |

## blind

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1541 | 0.1273 | 0.1270 | 0.1695 | 0.1317 | 0.1444 | 0.1156 | 0.1157 | 0.1198 | 0.1317 | 0.1541 |
| no_language | 0.1423 | 0.1212 | 0.1209 | 0.1506 | 0.1159 | 0.1223 | 0.0919 | 0.0951 | 0.1012 | 0.1159 | 0.1423 |
| full_v2_prev_action | 0.1335 | 0.1114 | 0.1112 | 0.1454 | 0.1058 | 0.1155 | 0.0819 | 0.0842 | 0.0907 | 0.1058 | 0.1335 |
| full_v2_prev_action_no_language | 0.1291 | 0.1102 | 0.1100 | 0.1368 | 0.1002 | 0.1060 | 0.0735 | 0.0763 | 0.0839 | 0.1002 | 0.1291 |
| full_v2_prev_action_no_language_qpos | 0.1251 | 0.1074 | 0.1072 | 0.1320 | 0.0967 | 0.1010 | 0.0695 | 0.0729 | 0.0802 | 0.0967 | 0.1251 |
| full_v2_prev_action_qpos | 0.1279 | 0.1078 | 0.1076 | 0.1381 | 0.0996 | 0.1073 | 0.0762 | 0.0775 | 0.0843 | 0.0996 | 0.1279 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1390 | 0.2151 | 0.1248 | 0.1142 | 0.1873 | 0.1066 | 0.1265 | 0.1392 | 0.1159 | 0.6704 |
| no_language | 0.1227 | 0.1905 | 0.1143 | 0.0925 | 0.1621 | 0.0921 | 0.0771 | 0.0857 | 0.0701 | 0.6667 |
| full_v2_prev_action | 0.1184 | 0.1814 | 0.1181 | 0.0875 | 0.1499 | 0.0961 | 0.1317 | 0.1450 | 0.1206 | 0.6409 |
| full_v2_prev_action_no_language | 0.1116 | 0.1713 | 0.1087 | 0.0793 | 0.1406 | 0.0820 | 0.1038 | 0.1169 | 0.0933 | 0.6462 |
| full_v2_prev_action_no_language_qpos | 0.1090 | 0.1619 | 0.1113 | 0.0762 | 0.1313 | 0.0848 | 0.1140 | 0.1266 | 0.1037 | 0.6482 |
| full_v2_prev_action_qpos | 0.1161 | 0.1693 | 0.1109 | 0.0859 | 0.1350 | 0.0880 | 0.1254 | 0.1391 | 0.1142 | 0.6464 |

