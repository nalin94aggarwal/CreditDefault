# Credit Default XGBoost Model Report

## Hyperparameter Search

- Search method: bayesian
- Search objective: maximize validation ROC-AUC
- Evaluated configurations: 90

## Measurement Method

Primary model measurement: **ROC-AUC**, translated to **Gini = 2 x AUC - 1**.

Why: credit default scoring is a ranking/discrimination problem. ROC-AUC is threshold-independent, is robust for this 30% default-rate dataset, and maps to the Gini measure commonly used in credit-risk model monitoring. Precision-recall AUC, KS, F1, recall, precision, and confusion matrix are reported as supporting measures.

## Validation Metrics

- target: credit_card_default
- train_rows: 7000
- validation_rows: 3000
- validation_size: 0.3
- positive_default_rate_train: 0.29928571428571427
- positive_default_rate_validation: 0.29933333333333334
- primary_measurement_method: ROC-AUC / Gini
- hyperparameter_search_method: bayesian
- hyperparameter_search_objective: maximize validation ROC-AUC
- hyperparameter_search_evaluations: 90
- best_hyperparameters: {'n_estimators': 168, 'max_depth': 2, 'learning_rate': 0.04354328, 'min_child_weight': 5.67141095, 'subsample': 0.91764505, 'colsample_bytree': 0.88587716, 'reg_lambda': 16.66733197, 'reg_alpha': 2.73557505, 'gamma': 1.14694851}
- roc_auc: 0.774764
- gini: 0.549528
- average_precision_pr_auc: 0.672487
- ks_statistic: 0.423097
- log_loss: 0.550649
- classification_threshold: 0.51
- precision_at_threshold: 0.577731
- recall_at_threshold: 0.612472
- f1_at_threshold: 0.594595

Confusion matrix order: actual rows [non-default, default] x predicted columns [non-default, default].

```json
[
  [
    1700,
    402
  ],
  [
    348,
    550
  ]
]
```

## Selected Features

- **Payment-to-income ratio** (`payment_to_income_ratio`): Compares repayment behavior with income capacity.
- **Annual income** (`annual_income`): Represents borrower repayment capacity.
- **Worst recent payment delay** (`max_pay_delay`): Captures the most severe recent repayment delay.
- **Number of late payments** (`num_late_payments`): Counts how often recent payments were late.
- **Recent credit inquiries** (`num_credit_inquiries_6m`): Frequent recent credit searches may indicate liquidity pressure.
- **Autopay enrolled** (`autopay_enrolled`): Autopay can reduce missed-payment risk.
- **Customer service calls in 6 months** (`customer_service_calls_6m`): Frequent service contact can indicate account stress or disputes.
- **Minimum payment flag** (`min_pay_flag`): Indicates reliance on minimum payments.
- **Public records** (`num_public_records`): Captures public credit events that may indicate elevated risk.
- **Credit utilization** (`credit_utilization`): Shows how much of the available credit line is currently being used.
- **Delinquencies in last 2 years** (`num_delinquencies_2yr`): Counts recent serious repayment issues.
- **Payment-to-bill ratio** (`pay_to_bill_ratio`): Compares recent payments with billed amounts.
- **Open accounts** (`num_open_accounts`): Shows breadth of current credit obligations.
- **Bankruptcy flag** (`bankruptcy_flag`): Indicates whether a bankruptcy signal is present.
- **Spend-to-limit ratio** (`spend_to_limit_ratio`): Compares spending level with the credit limit.
- **Returned payment count** (`returned_payment_count`): Counts failed or returned payments.
- **Income stability index** (`income_stability_index`): Captures the steadiness of income over time.
- **Cash advance usage** (`cash_advance_usage_pct`): Cash advance reliance can indicate short-term liquidity stress.

## Features Rejected By Correlation Rule

- `credit_limit_to_income` rejected because it correlated with `payment_to_income_ratio` at 0.945.
- `monthly_obligation_ratio` rejected because it correlated with `payment_to_income_ratio` at 0.984.
- `spend_to_income_ratio` rejected because it correlated with `payment_to_income_ratio` at 0.963.
- `debt_to_income_ratio` rejected because it correlated with `payment_to_income_ratio` at 0.783.
- `avg_pay_amt` rejected because it correlated with `payment_to_income_ratio` at 0.782.
- `limit_bal` rejected because it correlated with `payment_to_income_ratio` at 0.736.
- `current_balance` rejected because it correlated with `payment_to_income_ratio` at 0.606.
- `repeat_late_payer_flag` rejected because it correlated with `num_late_payments` at 0.650.
- `payment_consistency_score` rejected because it correlated with `num_late_payments` at 1.000.
- `balance_to_limit_6m_avg` rejected because it correlated with `credit_utilization` at 0.970.

## Best XGBoost Parameter Sets By Validation ROC-AUC

```text
search_method  search_step                  search_phase  acquisition_expected_improvement  n_estimators  max_depth  learning_rate  min_child_weight  subsample  colsample_bytree  reg_lambda  reg_alpha    gamma  roc_auc     gini  average_precision  log_loss
     bayesian           57 bayesian_expected_improvement                          0.001324           168          2       0.043543          5.671411   0.917645          0.885877   16.667332   2.735575 1.146949 0.774764 0.549528           0.672487  0.550649
     bayesian           83 bayesian_expected_improvement                          0.000017           538          2       0.015481          7.870464   0.763828          0.871685   17.394730   0.000141 2.779025 0.774562 0.549125           0.673940  0.549403
     bayesian           87 bayesian_expected_improvement                          0.000024           342          2       0.019239          6.875083   0.977135          0.966992   21.916405   0.188280 0.654389 0.774406 0.548812           0.671763  0.551375
     bayesian           88 bayesian_expected_improvement                          0.000040           358          2       0.021259          7.855347   0.833109          0.939657   10.585497   0.011449 2.766458 0.774332 0.548664           0.673359  0.549636
     bayesian           89 bayesian_expected_improvement                          0.000041           361          2       0.017455          6.469856   0.808160          0.914182    0.525406   2.632512 1.305889 0.774085 0.548169           0.672158  0.550376
     bayesian           32 bayesian_expected_improvement                          0.000665           410          2       0.015226         10.708269   0.874442          0.855683    2.390066   0.259943 2.208497 0.774048 0.548095           0.671977  0.550820
     bayesian           78 bayesian_expected_improvement                          0.000020           545          2       0.016909         10.724216   0.838200          0.975058    4.763831   1.684726 1.146940 0.773947 0.547895           0.672898  0.549183
     bayesian           43 bayesian_expected_improvement                          0.000070           359          2       0.017230         10.544424   0.769421          0.980203    1.958466   0.914238 0.411683 0.773867 0.547734           0.672433  0.550340
     bayesian           59 bayesian_expected_improvement                          0.000048           171          2       0.039559          5.134620   0.991981          0.838403    0.423802   2.034672 1.825558 0.773831 0.547662           0.671648  0.551046
     bayesian           82 bayesian_expected_improvement                          0.000006           469          2       0.020882          6.360968   0.719854          0.884346   15.046243   0.065365 0.310150 0.773798 0.547596           0.673512  0.548680
```
