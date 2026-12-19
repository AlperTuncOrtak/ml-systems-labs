| model | test_acc | data: training sample passes | model: params (non-zero) | model: size dense / CSR (KB) | compute: MFLOPs executed / non-zero | compute: latency b1 (ms) | compute: per image at b128 (ms) | energy: est. mJ per image |
|---|---|---|---|---|---|---|---|---|
| Baseline (teacher) | 0.9197 | 440000 | 997,434 (997,434) | 3899.2 / 7798.0 | 60.06 / 60.06 | 0.2808 | 0.5115 | 2.5577 |
| Global unstructured 90 % + FT | 0.9278 | 605000 | 997,434 (100,084) | 3899.3 / 787.3 | 60.06 / 19.54 | 0.297 | 0.5095 | 2.5476 |
| Structured 50 % filters + FT | 0.9244 | 605000 | 476,474 (476,474) | 1864.2 / 3728.0 | 15.58 / 15.58 | 0.1539 | 0.1845 | 0.9226 |
| Student, plain | 0.9173 | 440000 | 102,482 (102,482) | 403.4 / 806.2 | 11.24 / 11.24 | 0.1588 | 0.1623 | 0.8114 |
| Student, distilled | 0.9133 | 880000 | 102,482 (102,482) | 403.4 / 806.2 | 11.24 / 11.24 | 0.1589 | 0.1632 | 0.8162 |
