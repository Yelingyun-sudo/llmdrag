# deepseek-v4.1-flash - one-shot offline eval (threshold 20.0 px)

| Domain | n | Success@20px | Acc% | Err mean | Err median | Start err | Latency s | Failure modes |
|---|---|---|---|---|---|---|---|---|
| captcha | 20 | 9/20 | 45.0% | 173.52 px | 87.89 px | 61.46 px | 19.81 | success:9, endpoint_miss:11 |
| desktop | 20 | 16/20 | 80.0% | 13.66 px | 14.18 px | 18.77 px | 9.76 | success:16, endpoint_miss:4 |
| handwriting | 20 | 0/20 | 0.0% | 528.03 px | 529.41 px | 153.82 px | 20.85 | endpoint_miss:20 |
| powerpoint | 20 | 17/20 | 85.0% | 51.34 px | 6.67 px | 257.68 px | 12.49 | success:17, endpoint_miss:3 |
| premiere | 20 | 3/19 | 15.79% | 258.98 px | 73.54 px | 211.66 px | 23.81 | endpoint_miss:16, success:3, refusal:1 |
| **Overall** | 100 | 45/99 | **45.45%** | 204.56 px | 23.54 px | 139.96 px | 17.34 | success:45, endpoint_miss:54, refusal:1 |

`n_ok` = episodes with a parsed action (refusals/parse failures excluded from Acc% but included in n).
