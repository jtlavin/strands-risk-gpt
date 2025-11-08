"""
Configuration for HackZink Risk GPT
Contains model coefficients, feature definitions, and system settings
"""

import numpy as np
from pathlib import Path

# Get the directory where this config file is located
BASE_DIR = Path(__file__).parent

# ===== LOGISTIC REGRESSION MODEL =====
# Trained coefficients for credit scoring model
MODEL_COEFFICIENTS = {
    "intercept": -2.1,  # Base log-odds
    "features": {
        "annual_income": 0.00003,  # Positive: higher income → better score
        "debt_to_income_ratio": -4.5,  # Negative: higher debt ratio → worse score
        "credit_history_years": 0.15,  # Positive: longer history → better score
        "num_credit_lines": 0.08,  # Positive: more lines → better (if managed well)
        "num_delinquencies": -0.9,  # Negative: more delinquencies → worse score
        "employment_length_years": 0.12,  # Positive: longer employment → better score
        "loan_amount": -0.00002,  # Negative: higher loan amount → riskier
        "credit_utilization": -2.8,  # Negative: higher utilization → worse score
    }
}

# Feature descriptions for customer-friendly explanations
FEATURE_DESCRIPTIONS = {
    "annual_income": "Annual Income",
    "debt_to_income_ratio": "Debt-to-Income Ratio",
    "credit_history_years": "Credit History Length",
    "num_credit_lines": "Number of Credit Lines",
    "num_delinquencies": "Past Payment Issues",
    "employment_length_years": "Employment Stability",
    "loan_amount": "Requested Loan Amount",
    "credit_utilization": "Credit Card Utilization",
}

# Customer-friendly explanations for each feature
FEATURE_EXPLANATIONS = {
    "annual_income": {
        "positive": "Your income level supports loan repayment",
        "negative": "Your current income level raises concerns about repayment capacity"
    },
    "debt_to_income_ratio": {
        "positive": "You have a healthy balance between debt and income",
        "negative": "Your existing debt is high relative to your income"
    },
    "credit_history_years": {
        "positive": "Your long credit history demonstrates financial responsibility",
        "negative": "Your limited credit history makes it harder to assess risk"
    },
    "num_credit_lines": {
        "positive": "You've successfully managed multiple credit accounts",
        "negative": "You have limited experience managing credit accounts"
    },
    "num_delinquencies": {
        "positive": "Your payment history is excellent",
        "negative": "Past missed payments are a significant concern"
    },
    "employment_length_years": {
        "positive": "Your stable employment history is reassuring",
        "negative": "Your short employment history raises stability concerns"
    },
    "loan_amount": {
        "positive": "The requested loan amount is reasonable for your profile",
        "negative": "The requested loan amount is high for your risk profile"
    },
    "credit_utilization": {
        "positive": "You maintain healthy credit card balances",
        "negative": "Your credit cards are heavily utilized, indicating financial stress"
    }
}

# ===== SCORING THRESHOLDS =====
APPROVAL_THRESHOLD = 0.5  # Probability threshold for loan approval
SCORE_RANGES = {
    "excellent": (0.8, 1.0),
    "good": (0.6, 0.8),
    "fair": (0.4, 0.6),
    "poor": (0.2, 0.4),
    "very_poor": (0.0, 0.2),
}

# ===== DATA PATHS =====
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_FILE = str(DATA_DIR / "sample_credit_data.csv")
MODEL_FILE = str(DATA_DIR / "credit_model.pkl")  # For future: save actual sklearn model

# ===== AWS BEDROCK SETTINGS =====
AWS_REGION = "eu-central-1"

# Available Claude models in eu-central-1:
BEDROCK_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"  # Cost-effective (fastest, cheapest)

# Alternative models (uncomment to use):
# BEDROCK_MODEL_ID = "anthropic.claude-haiku-4-5-20251001-v1:0"  # Claude Haiku 4.5 (newer, faster)
# BEDROCK_MODEL_ID = "anthropic.claude-3-7-sonnet-20250219-v1:0"  # Claude 3.7 Sonnet (balanced)
# BEDROCK_MODEL_ID = "anthropic.claude-sonnet-4-5-20250929-v1:0"  # Claude Sonnet 4.5 (best quality)
# BEDROCK_MODEL_ID = "anthropic.claude-sonnet-4-20250514-v1:0"   # Claude Sonnet 4 (production-ready)

# ===== AGENT SETTINGS =====
CUSTOMER_AGENT_TEMPERATURE = 0.7  # More conversational
ANALYST_AGENT_TEMPERATURE = 0.1  # More precise/analytical

MAX_CONVERSATION_HISTORY = 10  # Number of messages to keep in memory
