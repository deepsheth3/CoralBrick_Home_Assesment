| granularity | variant | outlier | N protect | avg bits/elem | key IP rel err | value rel MSE | score |
|---|---|---|---|---|---|---|---|
| perlayer | lm5 | True | 4 | 6.422 | 0.0315 | 0.0026 | 0.0398 |
| perlayer | lm5 | False | 4 | 6.222 | 0.0367 | 0.0026 | 0.0423 |
| perlayer | lm5 | True | 0 | 5.202 | 0.0399 | 0.0029 | 0.0470 |
| perlayer | lm5 | False | 0 | 5.000 | 0.0457 | 0.0029 | 0.0499 |
| perlayer | lm4_qjl_both | True | 4 | 6.858 | 0.0536 | 0.0075 | 0.0676 |
| perlayer | lm4_qjl_values | True | 4 | 6.217 | 0.0618 | 0.0075 | 0.0717 |
| perlayer | lm4_qjl_both | False | 4 | 6.667 | 0.0624 | 0.0074 | 0.0718 |
| perlayer | lm4_qjl_keys | True | 4 | 6.192 | 0.0536 | 0.0098 | 0.0734 |
| perlayer | lm4_qjl_values | False | 4 | 6.000 | 0.0715 | 0.0074 | 0.0764 |
| perlayer | lm4_qjl_none | True | 4 | 5.550 | 0.0617 | 0.0098 | 0.0774 |
| perlayer | lm4_qjl_keys | False | 4 | 6.000 | 0.0625 | 0.0097 | 0.0776 |
| perlayer | lm4_qjl_both | True | 0 | 5.694 | 0.0679 | 0.0084 | 0.0798 |
| repo | lm5 | True | 4 | 6.421 | 0.0797 | 0.0084 | 0.0804 |
| perlayer | lm4_qjl_none | False | 4 | 5.333 | 0.0714 | 0.0097 | 0.0821 |
| repo | lm5 | False | 4 | 6.222 | 0.0865 | 0.0084 | 0.0838 |
| perlayer | lm4_qjl_values | True | 0 | 4.969 | 0.0777 | 0.0084 | 0.0846 |
| perlayer | lm4_qjl_both | False | 0 | 5.500 | 0.0780 | 0.0084 | 0.0848 |
| perlayer | lm4_qjl_keys | True | 0 | 4.944 | 0.0680 | 0.0109 | 0.0863 |
| perlayer | lm4_qjl_values | False | 0 | 4.750 | 0.0887 | 0.0084 | 0.0902 |
| perlayer | lm4_qjl_none | True | 0 | 4.219 | 0.0776 | 0.0109 | 0.0911 |
| perlayer | lm4_qjl_keys | False | 0 | 4.750 | 0.0781 | 0.0110 | 0.0914 |
| repo | lm5 | True | 0 | 5.202 | 0.0938 | 0.0110 | 0.0950 |
| perlayer | lm4_qjl_none | False | 0 | 4.000 | 0.0890 | 0.0110 | 0.0968 |
| repo | lm5 | False | 0 | 5.000 | 0.1005 | 0.0110 | 0.0984 |
| repo | lm4_qjl_both | True | 4 | 6.857 | 0.1423 | 0.0271 | 0.1431 |
| repo | lm4_qjl_both | False | 4 | 6.667 | 0.1521 | 0.0271 | 0.1480 |
| repo | lm4_qjl_keys | True | 4 | 6.190 | 0.1477 | 0.0324 | 0.1531 |
| repo | lm4_qjl_values | True | 4 | 6.215 | 0.1623 | 0.0271 | 0.1531 |
| repo | lm4_qjl_keys | False | 4 | 6.000 | 0.1580 | 0.0324 | 0.1582 |
| repo | lm4_qjl_values | False | 4 | 6.000 | 0.1739 | 0.0271 | 0.1589 |
| repo | lm4_qjl_none | True | 4 | 5.549 | 0.1621 | 0.0355 | 0.1634 |
| repo | lm4_qjl_none | False | 4 | 5.333 | 0.1739 | 0.0355 | 0.1693 |
| repo | lm4_qjl_both | True | 0 | 5.694 | 0.1679 | 0.0354 | 0.1694 |
| repo | lm4_qjl_both | False | 0 | 5.500 | 0.1777 | 0.0354 | 0.1743 |
| repo | lm4_qjl_values | True | 0 | 4.969 | 0.1920 | 0.0354 | 0.1814 |
| repo | lm4_qjl_keys | True | 0 | 4.944 | 0.1677 | 0.0464 | 0.1816 |
| repo | lm4_qjl_keys | False | 0 | 4.750 | 0.1779 | 0.0464 | 0.1868 |
| repo | lm4_qjl_values | False | 0 | 4.750 | 0.2035 | 0.0354 | 0.1872 |
| repo | lm4_qjl_none | True | 0 | 4.219 | 0.1917 | 0.0464 | 0.1937 |
| repo | lm4_qjl_none | False | 0 | 4.000 | 0.2036 | 0.0464 | 0.1996 |

Outlier fraction (||x|| > 4 x layer median): keys mean 3.3886% (max 22.7020%), values mean 0.0004% (max 0.0061%).

omni_repo: {"granularity": "repo", "variant": "lm4_qjl_both", "outlier": false, "N_protect": 0, "protected": [], "score": 0.17428843084036605, "key_ip_rel_err": 0.17767180709347433, "value_rel_mse": 0.035415619146078825, "avg_bits": 5.5}
omni_best (N=4, avg bits < 5.5, lowest score): {"granularity": "perlayer", "variant": "lm4_qjl_none", "outlier": false, "N_protect": 4, "protected": [16, 19, 21, 35], "score": 0.08211970181948909, "key_ip_rel_err": 0.07143719031187784, "value_rel_mse": 0.009696846776124503, "avg_bits": 5.333333333333333}
