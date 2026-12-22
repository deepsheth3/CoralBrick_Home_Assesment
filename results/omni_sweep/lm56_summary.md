| config | bits/elem | key IP rel err | value rel MSE | score |
|---|---|---|---|---|
| lm5 (per-layer, no QJL, no protection) | 5.00 | 0.0458 | 0.0029 | 0.0500 |
| lm5_scale (per-layer, no QJL, no protection) | 5.25 | 0.0433 | 0.0024 | 0.0461 |
| lm6 (per-layer, no QJL, no protection) | 6.00 | 0.0248 | 0.0010 | 0.0279 |
| lm6_scale (per-layer, no QJL, no protection) | 6.25 | 0.0231 | 0.0007 | 0.0251 |
| omni_best (per-layer lm4, protect [16, 19, 21, 35]) | 5.33 | 0.0714 | 0.0097 | 0.0821 |
| int4_uniform (vLLM mirror) | 4.50 | 0.0815 | 0.0083 | 0.0862 |
