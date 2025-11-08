# Phase 1: Project Setup and Data Foundation - Summary

## What Was Built

Phase 1 establishes the foundation for the HackZink Risk GPT project with:

1. **Project Structure**: Organized codebase with `agents/`, `tools/`, and `data/` directories
2. **Credit Scoring Model**: Logistic regression with realistic coefficients
3. **Sample Data Generator**: Creates 100 realistic customer profiles
4. **Data Access Tools**: Functions for querying customer data and calculating feature impacts

## Key Files Created

### `config.py`
Central configuration containing:
- **Model Coefficients**: Logistic regression weights for 8 features
- **Feature Descriptions**: Customer-friendly names and explanations
- **Scoring Thresholds**: Approval threshold (0.5) and score ranges
- **AWS Bedrock Settings**: Model selection (Claude 3 Haiku for cost)

### `generate_sample_data.py`
Generates realistic credit data with:
- 100 customer profiles with correlated features
- Credit scores calculated using logistic regression
- Approval/rejection decisions
- Top contributing factors for each customer
- Rejection reasons for denied applications

### `tools/data_tools.py`
Data access functions that will be used by agents:

**Customer-Facing Tools:**
- `get_customer_score()`: Get score and approval status
- `get_rejection_reasons()`: Get detailed rejection reasons
- `explain_feature_impact()`: Show how each feature affected the score

**Analyst-Facing Tools:**
- `query_customers()`: Filter customers by various criteria
- `get_top_customers()`: Get top/bottom N customers by any metric
- `aggregate_risk_stats()`: Calculate statistics (overall or grouped)

## How the Model Works

### Logistic Regression Formula
```
log_odds = intercept + Σ(coefficient_i × feature_i)
probability = 1 / (1 + e^(-log_odds))
```

### Example Calculation
For a customer with:
- Income: $60,000 → contributes +1.8 to log-odds
- Debt ratio: 0.45 → contributes -2.025 to log-odds
- Delinquencies: 2 → contributes -1.8 to log-odds
- ... (other features)

Final score: 0.35 → **REJECTED** (below 0.5 threshold)

### Feature Contributions
Each feature's impact is:
```
contribution = coefficient × feature_value
```

This allows us to tell customers **exactly** which factors hurt or helped their application.

## Data Schema

Generated CSV contains these columns:

| Column | Type | Description |
|--------|------|-------------|
| `customer_id` | string | Unique ID (CUST0001, etc.) |
| `customer_name` | string | Customer name |
| `annual_income` | float | Annual income ($20k-$150k) |
| `debt_to_income_ratio` | float | DTI ratio (0.05-0.85) |
| `credit_history_years` | float | Years of credit history (0-25) |
| `num_credit_lines` | int | Number of credit accounts (1-15) |
| `num_delinquencies` | int | Past missed payments (0-5) |
| `employment_length_years` | float | Years at current job (0-20) |
| `loan_amount` | float | Requested loan ($5k-$50k) |
| `credit_utilization` | float | Credit usage ratio (0-1) |
| `credit_score` | float | Calculated probability (0-1) |
| `approved` | bool | Approval decision |
| `approval_status` | string | "APPROVED" or "REJECTED" |
| `top_contributing_factors` | string | Top 3 factors with impact direction |
| `rejection_reasons` | string | Human-readable rejection reasons |

## Testing Approach

Use the included test script (`test_phase1.py`) to verify:
1. Data generation works correctly
2. Scores are calculated properly
3. Tool functions return expected data
4. Feature contributions are accurate

## Next Steps (Phase 2)

In Phase 2, we'll build the **Customer Agent** using LangChain:
- Create agent with access to customer data tools
- Design customer-friendly prompts
- Implement conversation memory
- Test with realistic customer queries

## Questions Addressed

✅ **Logistic Regression Integration**: Model coefficients are in `config.py` and used for both scoring and explainability

✅ **Feature Explainability**: Each customer has calculated feature contributions showing exactly what affected their score

✅ **Customer-Friendly Language**: `FEATURE_EXPLANATIONS` dict translates technical impacts into plain English

✅ **Data Source**: Currently uses local CSV; easily adaptable to S3 in Phase 6

## Notes for Stakeholder Demo

Key selling points for Phase 1:
1. **Fully Explainable**: Every decision traceable to specific features
2. **Regulatory Compliant**: Can explain any credit decision
3. **Realistic Data**: Sample data mimics real customer profiles
4. **Scalable Design**: Tools designed for both UI and API access
