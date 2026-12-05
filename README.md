# The Hidden Cost of Free Delivery

An end-to-end beginner/intermediate Data Science project investigating order-level unit economics and predicting loss-making orders.

## Research questions
1. Which order characteristics are associated with negative contribution?
2. How do distance, basket size, discounts, delivery mode and zone relate to contribution?
3. Can a classifier identify orders at risk of being loss-making?
4. What happens to contribution under a minimum-basket free-delivery policy?

## Included files
- `data/orders.csv`: 4,000 synthetic order records.
- `train_model.py`: preprocessing, Logistic Regression and Random Forest, evaluation and permutation importance.
- `app.py`: Streamlit dashboard, order-risk predictor and policy simulator.
- `models/`: model and reports created after training.

## Important data limitation
The included data is synthetic, not scraped from or provided by a real delivery company. It is designed to demonstrate a reproducible workflow. Do not describe the data or model results as real-world platform performance.

## Setup on Windows / VS Code
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Contribution definition
For this project, contribution margin is simplified as:

`product margin + delivery fee - delivery cost - packaging cost - payment cost - support cost - platform-funded discount`

This is not the same as company-wide profit. It excludes fixed overhead, customer acquisition, taxes, refunds, inventory costs and other accounting items.

## Dataset fields
- `order_value_inr`: customer basket value
- `delivery_distance_km`: delivery distance
- `items_count`: number of items
- `zone`: Dense Urban, Residential or Outer Zone
- `daypart`: Breakfast, Lunch, Evening or Late Night
- `delivery_mode`: Standard or Express
- `free_delivery`: 1 when no delivery fee is charged
- `delivery_fee_inr`: delivery fee collected
- `discount_subsidy_inr`: platform-funded discount assumption
- `product_margin_pct`: assumed product gross margin percentage
- `delivery_cost_inr`, `packaging_cost_inr`, `payment_cost_inr`, `support_cost_inr`: simulated costs
- `contribution_margin_inr`: calculated outcome
- `loss_making_order`: 1 when contribution margin is negative

## Leakage prevention
The classifier intentionally excludes the calculated contribution and the cost components used to calculate it. Those fields would reveal the target too directly. The model uses order characteristics available at decision time.

## Modelling
- Stratified train/test split.
- Numeric imputation and scaling.
- One-hot encoding for categorical features.
- Logistic Regression baseline and Random Forest.
- Accuracy, precision, recall, F1 and ROC-AUC.
- Permutation importance on held-out data.

For a real time-based dataset, use a time-based split rather than a random split. Tune the classification threshold to reflect the business cost of false negatives and false positives.

## Policy simulation caveat
The free-delivery threshold simulator is a simple static counterfactual: it adds a fee to orders below a chosen basket value and assumes demand, order value and conversion remain unchanged. In reality, fees can change customer behaviour. Validate a proposed policy with a controlled A/B test and measure conversion, average basket value, repeat purchase and contribution per visitor.

## Portfolio extension ideas
1. Add sensitivity analysis for delivery cost and gross margin assumptions.
2. Compare urban, residential and outer-zone economics.
3. Optimise the classification threshold using business costs.
4. Add SHAP explanations if you learn the library.
5. Design an A/B test for the free-delivery threshold.
6. Replace synthetic assumptions with a documented, licensed dataset or carefully collected primary data.

## Resume bullet (edit only after running)
Built an end-to-end order economics and loss-risk prediction system using Python and scikit-learn; compared Logistic Regression and Random Forest, evaluated using precision, recall, F1 and ROC-AUC, and developed a Streamlit simulator for minimum-basket free-delivery policies.
