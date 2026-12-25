# MediBuddy Insurance Analytics & Machine Learning — Project Report

## 1. Objective
Analyze the supplied insurance records to answer the eight assignment questions
and develop a regression model that estimates the dataset's `charges in INR`
target.

## 2. Dataset and integration
The price workbook contains 1,338 rows and five columns: policy number, age,
sex, BMI and charges. The personal-details workbook contains 1,338 rows and
four columns: policy number, children, smoker and region. Both have 1,338
unique policy IDs. An outer merge validation found 1,338 matched IDs, with no
left-only or right-only records. The correct common key is `Policy no.`.
The combined dataset contains 1,338 records and eight fields including ID.

## 3. Data quality
The supplied workbooks have no missing values in the combined fields and no
duplicate policy IDs. Numeric fields are checked and converted before analysis.
The policy number is retained for traceability but excluded from model inputs.

## 4. Business-question findings
All figures below are descriptive averages in the numeric units stored in the
workbook. The source labels the target `charges in INR`; confirm its currency
and whether it represents billed charges, paid claims, premium, or another
measure before making business decisions.

### Q1. Does gender matter as a policy constraint?
Mean charge is 13,956.75 for males (676 records) and 12,569.58 for females
(662 records). This is a group-level association only. It does not establish
that gender causes costs or is an appropriate eligibility criterion. Do not
use gender as an automatic policy barrier; obtain legal, regulatory and
actuarial review before any pricing use.

### Q2. Average amount spent per policy
Mean charge is 13,270.42 and median is 9,382.03. The mean being above the
median suggests a right-skewed distribution, where some high-cost observations
raise the average.

### Q3. Should policies differ by geography?
Mean charges are: southeast 14,735.41 (364), northeast 13,406.38 (324),
northwest 12,417.58 (325), southwest 12,346.94 (325). Regional differences
may reflect utilization, provider prices, access or other factors. Investigate
these factors before considering any product design change; geography alone
does not justify separate policies.

### Q4. Do dependents affect claims?
Mean charges by children are: 0: 12,365.98 (574); 1: 12,731.17 (324);
2: 15,073.56 (240); 3: 15,355.32 (157); 4: 13,850.66 (25);
5: 8,786.04 (18). The pattern is not monotonic and the largest dependent
groups are small. Avoid concluding that each additional dependent increases
cost by a fixed amount.

### Q5. Does BMI provide information?
Using bands [18.5,25), [25,30), [30,35), and 35+, average charges are
10,409.34 (225), 10,987.51 (386), 14,419.67 (391), and 16,953.82 (316),
respectively. Underweight records (BMI below 18.5) average 8,852.20 (20).
BMI may contribute predictive information, but it is a limited proxy and
should not be treated as a diagnosis or causal explanation.

### Q6. Is smoking status relevant?
Mean charge is 32,050.23 for smokers (274) and 8,434.27 for non-smokers
(1,064). This is a large descriptive difference in this dataset. It is not
proof of causation and should not alone determine eligibility.

### Q7. Does age relate to claims?
Mean charges by age group: 18–25: 9,087.02 (306); 26–35: 10,495.16 (268);
36–45: 13,493.49 (264); 46–55: 15,986.90 (284); 56–64: 18,795.99 (216).
This shows an upward pattern in this sample. The dataset covers a limited
age range, so do not extrapolate beyond it.

### Q8. Should BMI-based discounts be offered?
The dataset alone cannot establish a fair or safe discount design. Consider
validated wellness interventions, accessibility, clinical evidence, privacy,
potential unintended incentives, actuarial impact and legal/regulatory review.
Avoid a simplistic discount or penalty based on a single BMI cutoff.

## 5. Machine learning methodology
The target is `charges`. Features are age, sex, BMI, children, smoker and
region. Policy number is excluded because it is an identifier, not a meaningful
predictor. Categorical variables are one-hot encoded and numeric variables
standardized inside a scikit-learn Pipeline to avoid fitting preprocessing on
the test data.

An 80:20 train/test split uses random_state=42. The comparison models are
Linear Regression, Ridge, Random Forest, Extra Trees and Gradient Boosting.
Metrics are Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and
coefficient of determination (R²). Gradient Boosting is tuned with
RandomizedSearchCV and 5-fold cross-validation using only the training set.
The held-out test partition is used for final evaluation.

Run `python run_all.py` to generate the exact model metrics for this package
and environment in `outputs/model_comparison.csv` and
`outputs/tuned_metrics.json`. Report those generated results rather than
copying numbers from a different random split or software version.

## 6. Limitations
- The dataset has only 1,338 records and may not represent a current insurer's
  policyholder population.
- The source does not document how charges were measured or the monetary
  unit, despite the column label.
- No claim dates, policy tenure, coverage design, hospital/provider details or
  medical diagnoses are supplied.
- Random splitting does not test future-period generalization.
- Group averages and model feature associations are not causal evidence.
- A high R² does not mean every individual estimate is accurate.

## 7. Conclusion
The supplied sample shows notable descriptive associations for smoking, age,
BMI and region, while dependent count has a less consistent relationship.
Regression models can estimate charges within this dataset, but any real
insurance application requires larger representative data, external/time-based
validation, fairness assessment, explainability, privacy safeguards and
formal governance.
