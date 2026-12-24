# mpr1 updates 1-2 (series.py)

`kl_loss` already carries its weight (.05 / Z on on-policy tokens and on each anchor family), so it compares directly with `pg_loss`.

| update | pg_loss | kl_loss | abs ratio | ppo_kl | grad norm | reference pass s | training step s | generation s | update s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | -0.004996 | 1.475e-05 | 0.0030 | 0.00039 | 0.0064 | 265 | 698 | 1381 | 2406 |
| 2 | -0.02463 | 3.020e-05 | 0.0012 | 0.00040 | 0.0082 | 119 | 499 | 1457 | 2119 |

| stored chain | visits | admitted | retired at once |
|---|---|---|---|
| 1 turn | 43 | 6 | 31 |
| 2 turns | 12 | 2 | 8 |
| 3 turns | 7 | 1 | 4 |
| 4 turns | 2 | 0 | 0 |
| all | 64 | 9 | 43 |
