# Bug Fixes

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `encode_labels` | Mixed-case or padded labels raise `KeyError` | The label lookup did not normalize input | Strip and lowercase values before lookup | Wrote a label-encoding test with " Yes ", "NO" and "YES" |
| 2 | `split_and_scale` | The scaler learns from test rows | `StandardScaler.fit(X)` ran before splitting | Split first, then fit the scaler on training rows only | Added a test and checked the training mean |
| 3 | `apply_threshold` | A probability exactly equal to the threshold becomes 0 | The comparison used `>` instead of `>=` | Change to `>=` | Added the starter equal-threshold test |
| 4 | `confusion_counts` | FP and FN are reversed | The branches assign the first mismatch incorrectly | Swap the FP and FN increments | Created a known 8-row confusion example |
| 5 | `precision_recall` | Zero-denominator cases raise `ZeroDivisionError` | Division was performed without checking denominators | Return 0.0 when a denominator is zero | Tested a case with no predicted positives and no actual positives |
| 6 | `f1` | F1 was calculated as the arithmetic mean | The function averaged precision and recall | Use the harmonic mean formula | Compared function output with 1.0 and 0.5 |
