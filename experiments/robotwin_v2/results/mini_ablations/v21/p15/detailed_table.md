# V2.1 P1.5 causal protocol detailed evaluation (B0-B4)

All numbers are offline demonstration-prediction metrics; not closed-loop success.

## val

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0_causal_no_language | 0.1723 | 0.1723 | 0.1719 | 0.1838 | 0.1347 | 0.1414 | 0.1119 | 0.1123 | 0.1180 | 0.1347 | 0.1741 |
| B1_causal_qpos_no_language | 0.1742 | 0.1742 | 0.1739 | 0.1898 | 0.1336 | 0.1440 | 0.1093 | 0.1110 | 0.1154 | 0.1336 | 0.1759 |
| B2_causal_relarm_no_language | 0.1146 | 0.1146 | 0.1147 | 0.1278 | 0.0667 | 0.0756 | 0.0184 | 0.0279 | 0.0404 | 0.0667 | 0.1158 |
| B3_causal_split_no_language | 0.1230 | 0.1230 | 0.1230 | 0.1369 | 0.0705 | 0.0782 | 0.0166 | 0.0267 | 0.0406 | 0.0705 | 0.1243 |
| B4_causal_event_no_language | 0.1192 | 0.1192 | 0.1192 | 0.1329 | 0.0718 | 0.0801 | 0.0185 | 0.0295 | 0.0437 | 0.0718 | 0.1205 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0_causal_no_language | 0.1982 | 0.1797 | 0.1527 | 0.1583 | 0.1312 | 0.1213 | 0.0000 | 0.0000 | 0.0000 | - |
| B1_causal_qpos_no_language | 0.2278 | 0.1607 | 0.1631 | 0.1809 | 0.1117 | 0.1301 | 0.0009 | 0.0006 | 0.0030 | 0.0000 |
| B2_causal_relarm_no_language | 0.1336 | 0.1170 | 0.1425 | 0.0756 | 0.0637 | 0.1111 | 0.0014 | 0.0007 | 0.0089 | 1.0000 |
| B3_causal_split_no_language | 0.1748 | 0.1057 | 0.1166 | 0.0995 | 0.0560 | 0.0811 | 0.0000 | 0.0000 | 0.0000 | - |
| B4_causal_event_no_language | 0.1674 | 0.1017 | 0.1232 | 0.0956 | 0.0604 | 0.0930 | 0.0011 | 0.0006 | 0.0060 | 1.0000 |

## blind

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0_causal_no_language | 0.1218 | 0.1046 | 0.1044 | 0.1295 | 0.0967 | 0.1019 | 0.0717 | 0.0751 | 0.0819 | 0.0967 | 0.1225 |
| B1_causal_qpos_no_language | 0.1198 | 0.1028 | 0.1027 | 0.1265 | 0.0942 | 0.0983 | 0.0684 | 0.0722 | 0.0792 | 0.0942 | 0.1205 |
| B2_causal_relarm_no_language | 0.0774 | 0.0670 | 0.0669 | 0.0854 | 0.0488 | 0.0540 | 0.0104 | 0.0188 | 0.0296 | 0.0488 | 0.0779 |
| B3_causal_split_no_language | 0.0797 | 0.0691 | 0.0691 | 0.0877 | 0.0500 | 0.0543 | 0.0095 | 0.0184 | 0.0296 | 0.0500 | 0.0801 |
| B4_causal_event_no_language | 0.0819 | 0.0706 | 0.0705 | 0.0897 | 0.0542 | 0.0589 | 0.0110 | 0.0208 | 0.0330 | 0.0542 | 0.0824 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0_causal_no_language | 0.1052 | 0.1609 | 0.1081 | 0.0766 | 0.1341 | 0.0809 | 0.0995 | 0.1060 | 0.0936 | 0.6347 |
| B1_causal_qpos_no_language | 0.1045 | 0.1532 | 0.1123 | 0.0757 | 0.1255 | 0.0845 | 0.1000 | 0.1065 | 0.0943 | 0.6659 |
| B2_causal_relarm_no_language | 0.0796 | 0.0831 | 0.1097 | 0.0477 | 0.0533 | 0.0751 | 0.0823 | 0.0804 | 0.0843 | 0.5969 |
| B3_causal_split_no_language | 0.0817 | 0.0900 | 0.0987 | 0.0510 | 0.0561 | 0.0587 | 0.1408 | 0.1403 | 0.1414 | 0.5743 |
| B4_causal_event_no_language | 0.0853 | 0.0884 | 0.1070 | 0.0568 | 0.0577 | 0.0687 | 0.1033 | 0.0954 | 0.1126 | 0.6067 |

