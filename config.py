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
    "annual_income": "Ingreso Anual",
    "debt_to_income_ratio": "Ratio Deuda-Ingreso",
    "credit_history_years": "Antigüedad del Historial Crediticio",
    "num_credit_lines": "Número de Líneas de Crédito",
    "num_delinquencies": "Problemas de Pago Previos",
    "employment_length_years": "Estabilidad Laboral",
    "loan_amount": "Monto del Préstamo Solicitado",
    "credit_utilization": "Utilización de Tarjetas de Crédito",
}

# Customer-friendly explanations for each feature
FEATURE_EXPLANATIONS = {
    "annual_income": {
        "positive": "Tu nivel de ingresos respalda el pago del préstamo",
        "negative": "Tu nivel de ingresos actual genera preocupaciones sobre tu capacidad de pago"
    },
    "debt_to_income_ratio": {
        "positive": "Tienes un balance saludable entre deuda e ingresos",
        "negative": "Tu deuda existente es alta en relación a tus ingresos"
    },
    "credit_history_years": {
        "positive": "Tu largo historial crediticio demuestra responsabilidad financiera",
        "negative": "Tu historial crediticio limitado dificulta la evaluación del riesgo"
    },
    "num_credit_lines": {
        "positive": "Has gestionado exitosamente múltiples cuentas de crédito",
        "negative": "Tienes experiencia limitada gestionando cuentas de crédito"
    },
    "num_delinquencies": {
        "positive": "Tu historial de pagos es excelente",
        "negative": "Los pagos atrasados previos son una preocupación significativa"
    },
    "employment_length_years": {
        "positive": "Tu historial de empleo estable es tranquilizador",
        "negative": "Tu corto historial laboral genera preocupaciones de estabilidad"
    },
    "loan_amount": {
        "positive": "El monto del préstamo solicitado es razonable para tu perfil",
        "negative": "El monto del préstamo solicitado es alto para tu perfil de riesgo"
    },
    "credit_utilization": {
        "positive": "Mantienes balances saludables en tus tarjetas de crédito",
        "negative": "Tus tarjetas de crédito están muy utilizadas, lo que indica estrés financiero"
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
CUSTOMER_AGENT_TEMPERATURE = 0.3  # More conversational
ANALYST_AGENT_TEMPERATURE = 0.1  # More precise/analytical

MAX_CONVERSATION_HISTORY = 10  # Number of messages to keep in memory
