
#### T1pub after feasibility (lsv1): reward per row

| update | rows | nonzero r | mean r | q25 | median | q75 | invalid rows | V(after) > V(before) |
|---|---|---|---|---|---|---|---|---|
| 1 | 698 | 65.8% | 0.0361 | -0.0040 | 0 | 0 | 0.6% | 24.4% |
| 2 | 708 | 63.1% | 0.0255 | -0.0046 | 0 | 0 | 0.1% | 20.8% |
| 3 | 701 | 74.2% | 0.0364 | -0.0058 | -0.0001 | 0 | 0.3% | 25.2% |
| 4 | 700 | 74.3% | 0.0209 | -0.0107 | -0.0007 | 0 | 0.0% | 23.0% |
| 5 | 701 | 73.8% | 0.0346 | -0.0100 | -0.0012 | 0 | 1.0% | 23.3% |
| 6 | 698 | 78.1% | 0.0315 | -0.0066 | -0.0020 | 0 | 0.3% | 24.6% |

#### T1pub after feasibility (lsv1): edits

| update | rows r > 0 | changed an M | changed >= 2 params | median rel. change of largest edit | all rows | changed an M | changed >= 2 params | median rel. change of largest edit | no executed edit (all rows) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 160 | 9.4% | 20.6% | 0.250 | 698 | 21.9% | 35.1% | 0.333 | 0.9% |
| 2 | 146 | 13.0% | 32.2% | 0.200 | 708 | 19.9% | 36.9% | 0.300 | 2.0% |
| 3 | 162 | 7.4% | 30.2% | 0.236 | 701 | 17.5% | 36.7% | 0.300 | 1.0% |
| 4 | 150 | 20.7% | 30.7% | 0.200 | 700 | 23.4% | 35.4% | 0.300 | 0.6% |
| 5 | 150 | 14.0% | 21.3% | 0.211 | 701 | 17.3% | 27.0% | 0.333 | 1.9% |
| 6 | 164 | 7.9% | 21.3% | 0.200 | 698 | 20.2% | 35.5% | 0.333 | 0.6% |

#### T1pub after feasibility (lsv1): prefix groups

| update | groups | with 4 sessions | 4 identical session returns | share |
|---|---|---|---|---|
| 1 | 87 | 87 | 25 | 28.7% |
| 2 | 87 | 87 | 28 | 32.2% |
| 3 | 87 | 87 | 20 | 23.0% |
| 4 | 87 | 87 | 18 | 20.7% |
| 5 | 87 | 87 | 24 | 27.6% |
| 6 | 87 | 87 | 23 | 26.4% |

#### T1pub repair (rs1k, reference): reward per row

| update | rows | nonzero r | mean r | q25 | median | q75 | invalid rows |
|---|---|---|---|---|---|---|---|
| 1 | 114 | 44.7% | 0.2227 | 0 | 0 | 0.1261 | 0.9% |
| 2 | 124 | 43.5% | 0.3100 | 0 | 0 | 0.1036 | 0.0% |
| 3 | 129 | 35.7% | 0.1524 | 0 | 0 | 0.0867 | 0.0% |
| 4 | 123 | 50.4% | 0.3063 | 0 | 0.0005 | 0.1254 | 1.6% |
| 5 | 116 | 32.8% | 0.2481 | 0 | 0 | 0.0985 | 0.9% |
| 6 | 128 | 35.2% | 0.1097 | 0 | 0 | 0.0474 | 0.0% |

#### T1pub repair (rs1k, reference): edits

| update | rows r > 0 | changed an M | changed >= 2 params | median rel. change of largest edit | all rows | changed an M | changed >= 2 params | median rel. change of largest edit | no executed edit (all rows) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 51 | 23.5% | 52.9% | 0.750 | 114 | 23.7% | 54.4% | 0.667 | 5.3% |
| 2 | 54 | 35.2% | 57.4% | 1.000 | 124 | 28.2% | 58.1% | 1.000 | 0.0% |
| 3 | 46 | 41.3% | 67.4% | 1.450 | 129 | 43.4% | 61.2% | 1.000 | 2.3% |
| 4 | 62 | 33.9% | 56.5% | 0.850 | 123 | 34.1% | 54.5% | 1.000 | 2.4% |
| 5 | 38 | 42.1% | 65.8% | 0.708 | 116 | 43.1% | 62.1% | 1.000 | 3.4% |
| 6 | 45 | 60.0% | 73.3% | 2.125 | 128 | 52.3% | 72.7% | 2.125 | 0.0% |

#### T1pub repair (rs1k, reference): prefix groups

| update | groups | with 4 sessions | 4 identical session returns | share |
|---|---|---|---|---|
| 1 | 16 | 16 | 5 | 31.2% |
| 2 | 16 | 16 | 4 | 25.0% |
| 3 | 16 | 16 | 2 | 12.5% |
| 4 | 16 | 16 | 2 | 12.5% |
| 5 | 16 | 16 | 6 | 37.5% |
| 6 | 16 | 16 | 2 | 12.5% |

#### T1pub after feasibility: local searches read by the update's rows

| update | distinct searches | run during the update | in the run cache from an earlier update | pool build seed | precompute | after the update's rollout |
|---|---|---|---|---|---|---|
| 1 | 222 | 199 | 0 | 23 | 0 | 0 |
| 2 | 209 | 149 | 40 | 20 | 0 | 0 |
| 3 | 208 | 136 | 56 | 16 | 0 | 0 |
| 4 | 190 | 88 | 72 | 20 | 10 | 0 |
| 5 | 207 | 109 | 71 | 17 | 10 | 0 |
| 6 | 181 | 81 | 79 | 14 | 7 | 0 |

sessions by start source: {'T1pub|improve|pool': 1228, 'T1pub|repair|pool': 224, 'T1pub|improve|learner': 860, 'T1pub|repair|learner': 160} | rows without a cached search: 0
