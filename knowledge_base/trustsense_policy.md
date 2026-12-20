# TrustSense AI decision policy

TrustSense AI predicts the chance that a loan will default and also decides whether that prediction can be trusted.

## Calibrated probability
The model's raw score is rescaled with temperature scaling (T about 1.24) so that a predicted 20% default risk matches roughly a 20% default rate in practice.

## Decisions
- ANSWER: the system gives one clear outcome even at a strict 95% coverage level. About 46% of loans fall here, and accuracy on them is about 90%.
- ANSWER WITH CAUTION: one clear outcome at 90% coverage but not at 95%. About 21% of loans. A reviewer may want a second look.
- SEND TO HUMAN REVIEW: the prediction set contains both outcomes at 90% coverage, so the model cannot separate repayment from default. About 33% of loans.

## Out-of-distribution warning
If a loan's profile is far from the training data (Mahalanobis distance above 7.80), the model has not seen similar applicants. The prediction should not be relied on and a human should review the application.

## Why abstaining helps
When the system answers only its most confident 50% of loans, accuracy rises from about 79% to about 89%.

## Limits
The system was trained on Lending Club loans from 2012 to 2015 and tested on 2017 to 2018. It supports decisions and does not replace a credit officer.