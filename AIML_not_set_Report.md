# AIML_<RegisterNumber>_Report

## 1. Project Summary
I built a churn prediction and support-ticket classification project for Malligai Fibernet. The repository link is: <add public GitHub repository URL>.

## 2. Data Cleaning and EDA
Customer data was cleaned by applying all eight rules. The final data contains 600 rows and 158 churned customers. The EDA chart is `out/eda.png`. Add the required second chart and row-removal table before submission.

## 3. Churn Model and Fairness
The checked outputs match the PDF baselines. Logistic regression with class balancing finds 24 churners on the test set and is the stronger business choice than the unbalanced model. A missed churner costs 8388 rupees, while a retention call costs 50 rupees. The leakage run is unrealistically strong because `final_bill_raised` contains future outcome information and will not be available when a next-month prediction is needed.

## 4. Ticket Classifier
The test-set ticket model is expected to reach 96.7% accuracy and 96.3% macro F1. Add the confusion matrix and top words from the official run.

## 5. Bug Fix Summary
The hardest bug was fitting the scaler before splitting, because it silently leaked test information. I found it with a focused pytest test and checked the training mean. Add the green GitHub Actions screenshot.

## 6. Next Improvements
Add calibration and probability threshold tuning for the churn model. Add an active-learning workflow for tickets sent to human review.

## 7. AI Use Declaration
I used Microsoft Copilot to assist with implementation, explanations, and test design. I changed or verified AI output through the official check tables and pytest, and I take responsibility for every submitted line.
