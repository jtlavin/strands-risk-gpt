# Phase 1 - Jupyter Notebook Testing Guide

This guide shows how to test Phase 1 implementation in a Jupyter notebook.

## Setup

1. **Install dependencies:**
```bash
uv pip install -e .
```

2. **Generate sample data:**
```bash
uv run python generate_sample_data.py
```

This will create `data/sample_credit_data.csv` with 100 customer records.

## Jupyter Notebook Testing

### Option 1: Run Full Test Suite

```python
# In a Jupyter notebook cell:
%run test_phase1.py

# Run all tests
test_all()
```

### Option 2: Run Individual Tests

```python
# Load the test module
%run test_phase1.py

# Quick sanity check
quick_test()

# Run specific tests
test_data_generation()
test_customer_score_lookup()
test_rejection_reasons()
test_feature_impact()
test_query_customers()
test_top_customers()
test_aggregate_stats()
test_model_coefficients()
test_customer_summary()
```

### Option 3: Interactive Exploration

```python
import sys
sys.path.insert(0, '/Users/josetomaslavin/hackzink-risk-gpt')

import pandas as pd
import config
from tools import data_tools

# Load data
df = data_tools.load_data()
print(f"Loaded {len(df)} customers")
df.head()
```

```python
# Explore a specific customer
customer_id = "CUST0001"

# Get score
score = data_tools.get_customer_score(customer_id)
print(score)
```

```python
# Get detailed feature impact
impact = data_tools.explain_feature_impact(customer_id)

# Show top 3 contributing factors
for feature, data in list(impact['feature_impacts'].items())[:3]:
    print(f"{data['friendly_name']}: {data['contribution']:+.4f}")
    print(f"  → {data['explanation']}\n")
```

```python
# Get rejection reasons (for rejected customer)
df_rejected = df[df['approval_status'] == 'REJECTED']
rejected_id = df_rejected.iloc[0]['customer_id']

reasons = data_tools.get_rejection_reasons(rejected_id)
print(f"Score: {reasons['credit_score']:.4f}")
print(f"Reasons: {reasons['rejection_reasons']}")
```

```python
# Analyst queries: Find high-risk customers
high_risk = data_tools.query_customers(
    max_score=0.3,
    approval_status="REJECTED",
    limit=10
)

pd.DataFrame(high_risk)[['customer_id', 'credit_score', 'annual_income', 'debt_to_income_ratio']]
```

```python
# Get top 10 worst customers
worst = data_tools.get_top_customers(n=10, sort_by="credit_score", ascending=True)
pd.DataFrame(worst)[['customer_id', 'credit_score', 'approval_status', 'rejection_reasons']]
```

```python
# Aggregate statistics
stats = data_tools.aggregate_risk_stats()
print(f"Approval rate: {stats['approval_rate']*100:.1f}%")
print(f"Mean score: {stats['score_stats']['mean']:.3f}")
```

```python
# Statistics by approval status
stats_grouped = data_tools.aggregate_risk_stats(group_by='approval_status')
stats_grouped
```

## What to Verify

✅ **Data Generation**
- 100 customers created
- Scores between 0 and 1
- Realistic feature values
- Approval/rejection decisions

✅ **Score Calculation**
- Scores calculated using logistic regression
- Coefficients from `config.py` applied correctly
- Approval threshold (0.5) working

✅ **Feature Contributions**
- Each feature has a contribution value
- Contributions sorted by absolute impact
- Positive/negative direction correct

✅ **Customer Tools**
- `get_customer_score()` returns correct data
- `get_rejection_reasons()` shows reasons
- `explain_feature_impact()` provides detailed breakdown

✅ **Analyst Tools**
- `query_customers()` filters work
- `get_top_customers()` sorting works
- `aggregate_risk_stats()` calculates correctly

## Expected Output Examples

### Customer Score Example
```python
{
    'customer_id': 'CUST0001',
    'customer_name': 'Customer 1',
    'credit_score': 0.4523,
    'approval_status': 'REJECTED',
    'loan_amount': 25000.0
}
```

### Feature Impact Example
```python
{
    'debt_to_income_ratio': {
        'value': 0.658,
        'coefficient': -4.5,
        'contribution': -2.961,
        'impact': 'negative',
        'explanation': 'Your existing debt is high relative to your income',
        'friendly_name': 'Debt-to-Income Ratio'
    },
    ...
}
```

### Aggregate Stats Example
```python
{
    'total_customers': 100,
    'approved_count': 42,
    'rejected_count': 58,
    'approval_rate': 0.42,
    'score_stats': {
        'mean': 0.478,
        'median': 0.485,
        'std': 0.195,
        'min': 0.089,
        'max': 0.891
    },
    ...
}
```

## Troubleshooting

**Error: "Data file not found"**
```bash
# Generate the data first
uv run python generate_sample_data.py
```

**Error: "No module named 'config'"**
```python
# Make sure to add project root to Python path
import sys
sys.path.insert(0, '/Users/josetomaslavin/hackzink-risk-gpt')
```

**Error: "No module named 'langchain'"**
```bash
# Install dependencies
uv pip install -e .
```

## Next Steps

Once all tests pass:
1. Review the data in `data/sample_credit_data.csv`
2. Verify model coefficients make sense in `config.py`
3. Test a few customer IDs manually
4. Confirm you understand feature contributions
5. **Proceed to Phase 2**: Customer Agent implementation

## Questions to Consider

Before moving to Phase 2:
- Are the feature coefficients realistic for your use case?
- Is the approval threshold (0.5) appropriate?
- Are the customer explanations clear and helpful?
- Do the analyst tools provide the queries you need?

Feel free to adjust `config.py` and regenerate data as needed!
