# Churn Model Card

## 1. What the model does

The model predicts whether a Malligai Fibernet customer is likely to leave next month. It uses tenure, monthly fee, average speed, outages, support calls, late payments, plan, and payment mode. It does not use customer identity, location, or final-bill status.

## 2. Data

The original data contains 621 customer records. Cleaning rules remove invalid churn outcomes and duplicate or invalid-tenure records, leaving 600 records. The target is `churned`, with 158 churned customers overall. Missing average-speed values are imputed during model training using training-row medians only.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 | Confusion Matrix |
|---|---:|---:|---:|---:|---|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 | [[110, 0], [40, 0]] |
| Logistic | 0.800 | 0.750 | 0.375 | 0.500 | [[105, 5], [25, 15]] |
| Logistic Balanced | 0.680 | 0.429 | 0.600 | 0.500 | [[78, 32], [16, 24]] |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 | [[104, 6], [32, 8]] |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 | [[110, 0], [1, 39]] |

The balanced logistic model is preferred because it detects 24 of 40 churners in the test set. The 5-fold training-only cross-validation F1 is 0.527 with a standard deviation of 0.055.

## 4. Fairness check

On the test set, the balanced logistic model predicts churn for about 25 of 68 rural customers and 31 of 82 urban customers. Recall is 0.500 for Rural and 0.682 for Urban. Actual churn rates are similar at 26.5% and 26.8%, so the recall difference needs investigation. MFN should review errors by area, collect adequate rural examples, monitor recall after deployment, and avoid using location as an offer or enforcement feature.

## 5. Limitations and safe use

This model predicts broadly and should support, not replace, human retention decisions. It must not be used to deny service, set discriminatory prices, or determine eligibility based on location or protected characteristics. The leakage experiment uses `final_bill_raised`, which is likely to reveal the future outcome and will not be available for a real next-month prediction. The model should not act on that feature and requires regular monitoring and retraining.
