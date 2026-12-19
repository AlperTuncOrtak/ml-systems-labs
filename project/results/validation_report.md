# Data validation report

| Check | Status | Detail |
|---|---|---|
| train shape | PASS | (60000, 28, 28) |
| test shape | PASS | (10000, 28, 28) |
| dtype | PASS | uint8, uint8 |
| pixel range | PASS | [0, 255] |
| labels in 0..9 | PASS | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] |
| class balance | PASS | train 6000-6000 per class, test 1000-1000 |
| blank images | PASS | 0 all-black images |
| duplicates in train | PASS | 0 exact duplicate images |
| train/test overlap (leakage) | PASS | 0 test images also appear in train |
| duplicates with conflicting labels | PASS | 0 images with 2+ labels |
