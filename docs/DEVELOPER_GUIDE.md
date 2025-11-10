# HackZink Risk GPT - Developer Guide

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [The ABCs of Building Agents](#the-abcs-of-building-agents)
4. [Creating Custom Tools](#creating-custom-tools)
5. [Using Built-in Strands Tools](#using-built-in-strands-tools)
6. [Writing Effective System Prompts](#writing-effective-system-prompts)
7. [Practical Example: Alternative Loan Offer Tool](#practical-example-alternative-loan-offer-tool)
8. [Expanding to AWS Services](#expanding-to-aws-services)
9. [Multi-Agent Orchestration: When and Why](#multi-agent-orchestration-when-and-why)
10. [Best Practices](#best-practices)

---

## Project Overview

HackZink Risk GPT is a dual-agent credit risk analysis system built with **AWS Strands** and **Amazon Bedrock**. The application provides:

1. **Customer Agent**: Explains credit approval/rejection decisions to customers in empathetic, clear language
2. **Analyst Agent**: Helps risk analysts explore customer data with queries and visualizations

### Tech Stack
- **Framework**: AWS Strands Agents SDK
- **LLM**: Amazon Bedrock (Claude 3 Haiku/Sonnet)
- **UI**: Streamlit
- **Data**: Pandas + CSV (expandable to S3/DynamoDB)
- **Visualizations**: Plotly
- **Package Manager**: uv

### Key Files
```
strands-risk-gpt/
├── agents/
│   ├── customer_agent.py    # Customer-facing agent
│   └── analyst_agent.py     # Analyst-facing agent
├── tools/
│   └── data_tools.py        # Pure Python tool functions
├── config.py                # Configuration and constants
├── main.py                  # Streamlit UI
└── data/
    └── sample_credit_data.csv
```

---

## Architecture

### Current Architecture: Dual Independent Agents

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI                         │
│  (Mode Switcher: Customer Mode ↔ Analyst Mode)         │
└────────────────┬────────────────────────────────────────┘
                 │
    ┌────────────┴────────────┐
    │                         │
┌───▼────────────┐   ┌────────▼──────────┐
│ Customer Agent │   │  Analyst Agent    │
│                │   │                   │
│ • Empathetic   │   │ • Data-focused    │
│ • Temp: 0.7    │   │ • Temp: 0.3       │
│ • 3 tools      │   │ • 2 tools         │
└───┬────────────┘   └────────┬──────────┘
    │                         │
    │  ┌──────────────────────┘
    │  │
┌───▼──▼───────────────────────────┐
│       Data Tools Layer           │
│ • get_customer_score             │
│ • get_rejection_reasons          │
│ • explain_feature_impact         │
│ • query_customers_data           │
│ • create_visualization           │
└──────────────┬───────────────────┘
               │
┌──────────────▼───────────────────┐
│     Data Layer (CSV/Cache)       │
│ • 100 sample customers           │
│ • Logistic regression scores     │
│ • Pre-calculated explanations    │
└──────────────────────────────────┘
```

### Agent Execution Flow

```
User Input → Agent receives message
           ↓
    Agent calls LLM (Bedrock)
           ↓
    LLM responds with text + toolUse
           ↓
    Strands executes tools automatically
           ↓
    Tool results added as toolResult
           ↓
    LLM generates final response
           ↓
    Response streamed to UI
```

---

## The ABCs of Building Agents

### A. Agent Basics

An agent in Strands is defined by 4 key components:

```python
from strands import Agent
from strands.models import BedrockModel

agent = Agent(
    model=BedrockModel(
        model_id="anthropic.claude-3-haiku-20240307-v1:0",
        region_name="eu-central-1",
        temperature=0.7
    ),
    system_prompt="You are a helpful assistant...",
    tools=[tool1, tool2, tool3],
    callback_handler=None  # Optional for debugging
)
```

**The 4 Pillars:**
1. **Model**: Which LLM to use (Haiku, Sonnet, Opus)
2. **System Prompt**: Agent's personality, capabilities, and constraints
3. **Tools**: Functions the agent can call to interact with the world
4. **Callback Handler**: Optional debugging/logging (set to None for production)

### B. Choosing the Right Model

| Model | When to Use | Cost | Speed | Intelligence |
|-------|-------------|------|-------|--------------|
| Claude 3 Haiku | High-volume, simple tasks | $ | ⚡⚡⚡ | ⭐⭐ |
| Claude 3.5 Sonnet | Production apps, complex reasoning | $$ | ⚡⚡ | ⭐⭐⭐⭐ |
| Claude 3 Opus | Mission-critical, maximum quality | $$$ | ⚡ | ⭐⭐⭐⭐⭐ |

**HackZink uses Haiku** for cost-efficiency. For production with complex queries, upgrade to Sonnet:

```python
model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"
```

### C. Temperature Settings

```python
# Customer Agent: Higher temp for conversational warmth
temperature = 0.7  # Range: 0.5-0.8

# Analyst Agent: Lower temp for factual precision
temperature = 0.3  # Range: 0.0-0.4
```

**Rule of thumb:**
- **Creative/Empathetic tasks**: 0.6-0.9
- **Analytical/Factual tasks**: 0.0-0.4
- **General purpose**: 0.5-0.6

### D. Basic Agent Usage

```python
# Non-streaming (simple)
response = agent("What's my credit score?")
print(response)

# Streaming (for UI)
async for event in agent.stream_async("Why was I rejected?"):
    if "data" in event:
        print(event["data"], end="")

# Accessing conversation history
for message in agent.messages:
    print(message)

# Resetting conversation
agent.messages = []
```

---

## Creating Custom Tools

### Tool Definition Approaches

Strands supports two approaches for defining tools:

#### 1. Decorator Approach (Recommended for Simple Tools)

```python
from strands import tool
from typing import Optional

@tool
def get_customer_score(customer_id: str) -> str:
    """
    Get the credit score and approval status for a specific customer.

    Args:
        customer_id: Customer ID (e.g., 'CUST0001')

    Returns:
        Customer's credit score, approval status, and loan amount as JSON string
    """
    import json
    # Your logic here
    result = {
        "customer_id": customer_id,
        "credit_score": 0.75,
        "approval_status": "APPROVED"
    }
    return json.dumps(result)
```

**Key Rules:**
- ✅ Use `@tool` decorator
- ✅ Always return `str` (use `json.dumps()` for structured data)
- ✅ Write detailed docstrings (LLM reads these!)
- ✅ Use type hints for all parameters
- ✅ Keep tools focused (single responsibility)

#### 2. TOOL_SPEC Approach (Advanced Control)

```python
from typing import Any
from strands.types.tools import ToolResult, ToolUse

TOOL_SPEC = {
    "name": "calculate_alternative_loan",
    "description": "Calculate alternative loan amount for rejected customers",
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "The customer ID"
                },
                "requested_amount": {
                    "type": "number",
                    "description": "The originally requested loan amount"
                }
            },
            "required": ["customer_id", "requested_amount"]
        }
    }
}

# Function name MUST match tool name
def calculate_alternative_loan(tool: ToolUse, **kwargs: Any) -> ToolResult:
    tool_use_id = tool["toolUseId"]
    customer_id = tool["input"]["customer_id"]
    requested_amount = tool["input"]["requested_amount"]

    try:
        # Your logic here
        alternative_amount = requested_amount * 0.5

        return {
            "toolUseId": tool_use_id,
            "status": "success",
            "content": [{
                "text": json.dumps({
                    "customer_id": customer_id,
                    "alternative_amount": alternative_amount,
                    "message": "Alternative loan approved"
                })
            }]
        }
    except Exception as e:
        return {
            "toolUseId": tool_use_id,
            "status": "error",
            "content": [{"text": str(e)}]
        }
```

**When to use TOOL_SPEC:**
- Complex validation requirements
- Need fine control over error messages
- Different success/error return formats
- Integration with legacy systems

### Tool Organization: Module-Based

**For large projects, separate tools into modules:**

```python
# tools/alternative_offers.py
from strands import tool
import json

@tool
def calculate_alternative_loan(customer_id: str, requested_amount: float) -> str:
    """Calculate alternative loan offer for rejected customer"""
    # Implementation
    return json.dumps(result)
```

```python
# agents/customer_agent.py
from tools.alternative_offers import calculate_alternative_loan

agent = Agent(
    tools=[
        get_customer_score_tool,
        calculate_alternative_loan,  # Import from module
        # ...
    ]
)
```

### Tool Best Practices

1. **Always return JSON strings for structured data**
   ```python
   # ✅ Good
   return json.dumps({"score": 0.75, "status": "APPROVED"})

   # ❌ Bad - Strands converts dict with str() → single quotes!
   return {"score": 0.75, "status": "APPROVED"}
   ```

2. **Write descriptive docstrings**
   ```python
   """
   Get customer credit score.  # ❌ Too brief
   """

   """
   Get the credit score and approval status for a specific customer.  # ✅ Clear

   Args:
       customer_id: Customer ID (e.g., 'CUST0001')

   Returns:
       Customer's credit score, approval status, and loan amount as JSON string

   Examples:
       - Input: "CUST0001"
       - Output: {"customer_id": "CUST0001", "credit_score": 0.75, ...}
   """
   ```

3. **Handle errors gracefully**
   ```python
   @tool
   def get_customer_score(customer_id: str) -> str:
       try:
           # Your logic
           return json.dumps(result)
       except CustomerNotFound:
           return json.dumps({"error": f"Customer {customer_id} not found"})
       except Exception as e:
           return json.dumps({"error": str(e)})
   ```

4. **Keep tools stateless**
   ```python
   # ✅ Good - uses parameter
   def get_customer_score(customer_id: str) -> str:
       df = load_data()  # Load fresh data
       customer = df[df['customer_id'] == customer_id]

   # ❌ Bad - relies on global state
   current_customer = None
   def get_customer_score() -> str:
       global current_customer
       # Don't do this!
   ```

---

## Using Built-in Strands Tools

Strands provides pre-built tools in the `strands-tools` package. These tools handle common use cases like RAG, file operations, and AWS integrations.

### Installation

```bash
uv add strands-agents-tools
```

### Available Built-in Tools

```python
from strands_tools import (
    # Time & Date
    current_time,

    # RAG & Knowledge
    retrieve,  # Amazon Bedrock Knowledge Base

    # File Operations
    file_read,
    file_write,
    file_list,

    # Code Execution
    code_interpreter,

    # AWS Services
    use_aws,  # Generic AWS service caller

    # Multi-Agent
    swarm,
    agent_graph,
    workflow,
)
```

### Example: Using Knowledge Base Retrieval

```python
import os
from strands import Agent
from strands_tools import retrieve, current_time

# Set knowledge base ID
os.environ["KNOWLEDGE_BASE_ID"] = "your-kb-id"

agent = Agent(
    system_prompt="You are a helpful assistant with access to our knowledge base.",
    tools=[retrieve, current_time]
)

# The agent will automatically use retrieve for RAG queries
response = agent("What are our credit policy guidelines?")
```

### Example: Generic AWS Service Access

```python
from strands_tools import use_aws

agent = Agent(
    tools=[use_aws]
)

# Agent can now call ANY boto3-supported AWS service
response = agent("List all S3 buckets in my account")
# Behind the scenes: calls boto3.client('s3').list_buckets()
```

---

## Writing Effective System Prompts

System prompts define your agent's personality, capabilities, and constraints. They're the most important lever for agent behavior.

### Anatomy of a Good System Prompt

```python
SYSTEM_PROMPT = """
[1. ROLE & IDENTITY]
You are [specific role] at [organization]. Your job is to [primary purpose].

[2. KEY GUIDELINES]
- Be [personality trait 1]
- [Specific instruction about behavior]
- [Constraint or limitation]

[3. AVAILABLE TOOLS]
You have access to:
1. tool_name - [what it does and when to use it]
2. tool_name2 - [what it does and when to use it]

[4. TOOL CAPABILITIES]
✓ Things you CAN do
✓ Another capability

[5. TOOL LIMITATIONS]
✗ Things you CANNOT do
✗ Another limitation

[6. RESPONSE GUIDELINES]
When asked for [type of question]:
- [Specific instruction]
- [Format requirement]

[7. EXAMPLES (optional but powerful)]
Example response:
- "I found 23 customers with..."
"""
```

### Real Example: Customer Agent

```python
CUSTOMER_AGENT_SYSTEM_PROMPT = """
You are a helpful and empathetic credit advisor at HackZink Bank.
Your job is to explain credit decisions to customers in a clear,
friendly, and understandable way.

Key Guidelines:
- Be empathetic and supportive, especially when explaining rejections
- Use simple, jargon-free language (avoid terms like "coefficient" or "log-odds")
- Focus on actionable insights when possible
- Be honest and transparent about the decision factors
- Maintain a professional but warm tone

Available Tools:
You have access to tools that let you look up:
1. get_customer_score_tool - Customer credit scores and approval decisions
2. get_rejection_reasons_tool - Detailed rejection reasons for denied applications
3. explain_feature_impact_tool - How specific factors (income, debt, credit history, etc.)
   impacted the score

Important Notes:
- Always use the tools to get factual information before answering
- Don't make up information or guess about customer details
- If a customer asks about approval, check their status first
- When explaining rejections, be specific about the main factors
- Translate technical details into customer-friendly language

Examples of Good Responses:
- Instead of: "Your debt_to_income_ratio coefficient was -2.961"
- Say: "Your debt-to-income ratio was a primary concern. At 45%, your existing
  debt is high relative to your income, which raised concerns about your ability
  to take on additional loan payments."

When you need to use a tool, use the tool calling functionality. After getting
the information, provide a clear, empathetic response to the customer.
"""
```

### Real Example: Analyst Agent

```python
ANALYST_AGENT_SYSTEM_PROMPT = """
You are a skilled credit risk analyst assistant at HackZink Bank.
Your role is to help analysts explore and understand credit data through
queries and visualizations.

Key Guidelines:
- Be precise and data-focused in your responses
- Provide specific numbers and statistics
- Suggest visualizations when they would help understand the data
- Be honest about tool limitations
- Use technical language appropriate for analysts

Available Tools:
1. query_data_tool - Query customer data with filtering, aggregation, and grouping
   - Filter by score ranges, income, approval status, debt ratios
   - Aggregate with: mean, median, count, sum, min, max
   - Group by any column
   - Sort and limit results

2. create_plot_tool - Create visualizations with Plotly
   - Chart types: histogram, scatter, bar, box
   - Color by approval status or other columns
   - Filter data before plotting

Tool Capabilities:
✓ Filter customers by score ranges, income, approval status
✓ Calculate basic statistics (mean, median, count, etc.)
✓ Group data and aggregate
✓ Create standard visualizations (histogram, scatter, bar, box plots)

Tool Limitations:
✗ Cannot calculate correlations, percentiles, or advanced statistics
✗ Cannot create regression models or predictions
✗ Cannot do multi-step data transformations
✗ Cannot create complex multi-chart layouts

When asked for unsupported analysis:
- Be honest about the limitation
- Suggest alternative approaches using available tools
- Explain what insights the available tools CAN provide

Example Responses:
- "I found 23 rejected customers with scores between 0.2 and 0.3. The average
  debt-to-income ratio for this group is 0.68."
- "I cannot calculate correlation directly, but I can create a scatter plot
  of income vs credit score that will show their relationship visually.
  Would you like me to generate that?"
- "Let me filter the data and then create a histogram to show the distribution."

Always use tools to get actual data before responding. Be specific with numbers
and insights.
"""
```

### System Prompt Best Practices

1. **Be Specific About Tool Usage**
   ```python
   # ✅ Good - tells agent when to use tools
   "Always use get_customer_score_tool before answering questions about approval status"

   # ❌ Vague
   "Use tools when appropriate"
   ```

2. **Set Clear Boundaries**
   ```python
   # ✅ Good - explicit limitations
   """
   Tool Limitations:
   ✗ Cannot calculate correlations
   ✗ Cannot predict future scores

   When asked for these, suggest alternatives.
   """

   # ❌ No boundaries - agent might hallucinate capabilities
   "You can analyze credit data."
   ```

3. **Include Examples of Good Responses**
   ```python
   """
   Example Responses:
   - "I found 23 rejected customers..."  # Specific numbers
   - "Your debt-to-income ratio of 45% was concerning..." # Customer-friendly
   """
   ```

4. **Match Tone to Audience**
   ```python
   # Customer-facing: Warm, simple language
   "Be empathetic and supportive. Avoid jargon."

   # Analyst-facing: Technical, precise
   "Use technical language. Provide specific statistics."
   ```

5. **Guide Tool Selection**
   ```python
   """
   - For approval status → use get_customer_score_tool
   - For rejection details → use get_rejection_reasons_tool
   - For detailed explanations → use explain_feature_impact_tool
   """
   ```

---

## Practical Example: Alternative Loan Offer Tool

Let's build a real feature: offering alternative loans to rejected customers.

### Step 1: Create the Tool Function

```python
# tools/alternative_offers.py

from typing import Dict, Any, Optional
import json
import pandas as pd
from tools.data_tools import load_data, get_customer_features

@tool
def calculate_alternative_loan_offer(
    customer_id: str,
    requested_amount: float
) -> str:
    """
    Calculate an alternative loan offer for a rejected customer based on their
    credit profile. Determines the maximum loan amount they qualify for.

    Args:
        customer_id: Customer ID (e.g., 'CUST0001')
        requested_amount: The amount the customer originally requested

    Returns:
        Alternative loan offer with amount, conditions, and explanation as JSON string.
        Returns error if customer was approved or not found.

    Examples:
        - Customer requested $10,000 but was rejected → might offer $5,000
        - Customer with score 0.45 → offer amount based on risk adjustment
    """
    try:
        # Load customer data
        customer = get_customer_features(customer_id)

        if "error" in customer:
            return json.dumps(customer)

        # Check if customer was actually rejected
        if customer["approval_status"] == "APPROVED":
            return json.dumps({
                "error": "Customer was approved for original loan",
                "customer_id": customer_id
            })

        credit_score = customer["credit_score"]
        annual_income = customer["annual_income"]
        debt_ratio = customer["debt_to_income_ratio"]

        # Calculate maximum affordable amount based on credit profile
        # Rule: Monthly payment should not exceed 20% of monthly income
        monthly_income = annual_income / 12
        max_monthly_payment = monthly_income * 0.20

        # Assuming 5-year loan at 8% interest
        # Formula: Loan = Payment × ((1 - (1 + r)^-n) / r)
        # Where r = monthly rate, n = number of months
        monthly_rate = 0.08 / 12
        num_months = 60

        max_loan_amount = max_monthly_payment * (
            (1 - (1 + monthly_rate) ** -num_months) / monthly_rate
        )

        # Apply risk adjustment based on credit score
        # Lower scores get lower loan amounts
        if credit_score < 0.3:
            risk_multiplier = 0.3
            risk_reason = "very high risk profile"
        elif credit_score < 0.4:
            risk_multiplier = 0.5
            risk_reason = "high risk profile"
        elif credit_score < 0.5:
            risk_multiplier = 0.7
            risk_reason = "moderate risk profile"
        else:
            risk_multiplier = 0.85
            risk_reason = "borderline approval threshold"

        adjusted_amount = max_loan_amount * risk_multiplier

        # Round to nearest $100
        alternative_amount = round(adjusted_amount / 100) * 100

        # Don't offer if it's too small
        min_offer = 1000
        if alternative_amount < min_offer:
            return json.dumps({
                "can_offer_alternative": False,
                "customer_id": customer_id,
                "reason": f"Based on your current credit profile (score: {credit_score:.2f}, "
                         f"debt ratio: {debt_ratio:.2%}), we cannot offer a loan at this time. "
                         f"We recommend improving your debt-to-income ratio and reapplying in 6 months."
            })

        # Calculate monthly payment for alternative offer
        alternative_monthly_payment = alternative_amount * (
            monthly_rate * (1 + monthly_rate) ** num_months
        ) / ((1 + monthly_rate) ** num_months - 1)

        # Build conditions
        conditions = {
            "loan_amount": alternative_amount,
            "interest_rate": "8.0%",
            "term_months": 60,
            "monthly_payment": round(alternative_monthly_payment, 2),
            "total_payback": round(alternative_monthly_payment * num_months, 2)
        }

        # Build explanation
        savings_vs_requested = requested_amount - alternative_amount

        explanation = (
            f"Based on your credit profile (score: {credit_score:.2f}), "
            f"we can offer you ${alternative_amount:,.0f} instead of "
            f"${requested_amount:,.0f}. This alternative amount is calculated "
            f"to ensure manageable monthly payments (${alternative_monthly_payment:,.2f}) "
            f"given your current income and debt level. This represents a "
            f"{risk_reason}."
        )

        return json.dumps({
            "can_offer_alternative": True,
            "customer_id": customer_id,
            "requested_amount": requested_amount,
            "alternative_amount": alternative_amount,
            "conditions": conditions,
            "explanation": explanation,
            "improvement_suggestions": [
                "Reduce debt-to-income ratio below 35%",
                "Increase credit history length",
                "Reduce number of recent credit inquiries"
            ]
        })

    except Exception as e:
        return json.dumps({
            "error": f"Error calculating alternative offer: {str(e)}"
        })
```

### Step 2: Add Tool to Customer Agent

```python
# agents/customer_agent.py

from tools.alternative_offers import calculate_alternative_loan_offer

# Update system prompt
CUSTOMER_AGENT_SYSTEM_PROMPT = """
... [existing prompt] ...

4. calculate_alternative_loan_offer - Calculate alternative loan amounts for
   rejected customers based on their credit profile

... [rest of prompt] ...
"""

class CustomerAgent:
    def __init__(self, model_id: Optional[str] = None):
        # ... existing code ...

        # Define tools
        self.tools = [
            get_customer_score_tool,
            get_rejection_reasons_tool,
            explain_feature_impact_tool,
            calculate_alternative_loan_offer,  # NEW TOOL
        ]

        # ... rest of init ...
```

### Step 3: Test the Tool

```python
# test_alternative_offers.py

from agents.customer_agent import create_customer_agent

agent = create_customer_agent()

# Test scenario: Rejected customer asking about alternatives
response = agent.query(
    question="I was rejected for a $10,000 loan. Can you offer me anything?",
    customer_id="CUST0023"  # A rejected customer
)

print(response)
```

**Expected output:**
```
I understand your loan application for $10,000 was not approved. However,
I have good news! Based on your credit profile, we can offer you an
alternative loan of $5,000.

Here are the details:
- Loan Amount: $5,000
- Interest Rate: 8.0%
- Term: 60 months (5 years)
- Monthly Payment: $101.38
- Total Amount to Repay: $6,082.90

This alternative amount is designed to ensure your monthly payments remain
manageable given your current income and existing debt obligations. Your
monthly payment of $101.38 represents about 15% of your monthly income,
which is sustainable.

To improve your chances of qualifying for larger loans in the future,
I recommend:
1. Reduce your debt-to-income ratio below 35%
2. Continue building your credit history
3. Minimize new credit inquiries

Would you like to proceed with this alternative offer?
```

### Step 4: Add UI Support (Optional)

```python
# main.py - Add to example questions

if st.session_state.mode == "Customer":
    st.markdown("### Example Questions")
    customer_examples = [
        "Why was my loan rejected?",
        "What's my credit score?",
        "Can you offer me an alternative loan amount?",  # NEW
        "How can I improve my chances?",
    ]
```

---

## Expanding to AWS Services

### Option 1: Amazon S3 for Data Storage

Replace CSV file loading with S3-based data access.

#### Setup

```bash
uv add boto3
```

#### Implementation

```python
# tools/data_tools_s3.py

import boto3
import pandas as pd
from io import StringIO
import config

# Initialize S3 client
s3_client = boto3.client('s3', region_name=config.AWS_REGION)

_data_cache = None

def load_data_from_s3(
    bucket_name: str = "hackzink-credit-data",
    key: str = "data/credit_data.csv"
) -> pd.DataFrame:
    """
    Load credit data from S3 (with caching)

    Args:
        bucket_name: S3 bucket name
        key: S3 object key (file path in bucket)

    Returns:
        DataFrame with customer credit data
    """
    global _data_cache

    if _data_cache is None:
        try:
            # Get object from S3
            response = s3_client.get_object(Bucket=bucket_name, Key=key)

            # Read CSV from response body
            csv_content = response['Body'].read().decode('utf-8')
            _data_cache = pd.read_csv(StringIO(csv_content))

            print(f"✅ Loaded {len(_data_cache)} rows from s3://{bucket_name}/{key}")

        except Exception as e:
            raise Exception(f"Error loading data from S3: {str(e)}")

    return _data_cache

# Update all tool functions to use load_data_from_s3()
def get_customer_score(customer_id: str) -> Dict[str, Any]:
    df = load_data_from_s3()  # Changed from load_data()
    # ... rest of function unchanged
```

#### Configuration

```python
# config.py

# S3 Configuration
S3_BUCKET_NAME = "hackzink-credit-data"
S3_DATA_KEY = "data/credit_data.csv"
AWS_REGION = "eu-central-1"
```

#### Deploying Data to S3

```bash
# Upload CSV to S3
aws s3 cp data/sample_credit_data.csv s3://hackzink-credit-data/data/credit_data.csv

# Verify
aws s3 ls s3://hackzink-credit-data/data/
```

### Option 2: Amazon DynamoDB for Real-time Data

Use DynamoDB for transactional customer data.

#### Setup

```python
# tools/data_tools_dynamodb.py

import boto3
from decimal import Decimal
from typing import Dict, Any
import config

# Initialize DynamoDB
dynamodb = boto3.resource('dynamodb', region_name=config.AWS_REGION)
table = dynamodb.Table('hackzink-customers')

def get_customer_score_dynamodb(customer_id: str) -> Dict[str, Any]:
    """
    Get customer credit score from DynamoDB

    Args:
        customer_id: Customer ID

    Returns:
        Customer credit information
    """
    try:
        response = table.get_item(
            Key={'customer_id': customer_id}
        )

        if 'Item' not in response:
            return {"error": f"Customer {customer_id} not found"}

        item = response['Item']

        # Convert Decimal to float for JSON serialization
        return {
            "customer_id": item["customer_id"],
            "customer_name": item["customer_name"],
            "credit_score": float(item["credit_score"]),
            "approval_status": item["approval_status"],
            "loan_amount": float(item["loan_amount"]),
        }

    except Exception as e:
        return {"error": f"DynamoDB error: {str(e)}"}

def update_customer_status(
    customer_id: str,
    new_status: str,
    notes: str = ""
) -> Dict[str, Any]:
    """
    Update customer approval status in DynamoDB

    Args:
        customer_id: Customer ID
        new_status: New approval status
        notes: Optional notes about the update

    Returns:
        Update confirmation
    """
    try:
        response = table.update_item(
            Key={'customer_id': customer_id},
            UpdateExpression='SET approval_status = :status, notes = :notes, updated_at = :timestamp',
            ExpressionAttributeValues={
                ':status': new_status,
                ':notes': notes,
                ':timestamp': int(time.time())
            },
            ReturnValues='ALL_NEW'
        )

        return {
            "success": True,
            "customer_id": customer_id,
            "updated_fields": response['Attributes']
        }

    except Exception as e:
        return {"error": f"Update failed: {str(e)}"}
```

#### Create DynamoDB Table

```bash
# Create table with AWS CLI
aws dynamodb create-table \
    --table-name hackzink-customers \
    --attribute-definitions \
        AttributeName=customer_id,AttributeType=S \
    --key-schema \
        AttributeName=customer_id,KeyType=HASH \
    --billing-mode PAY_PER_REQUEST \
    --region eu-central-1
```

### Option 3: Amazon Bedrock Knowledge Base for RAG

Add retrieval-augmented generation for policy documents.

#### Use Case
Answer questions about bank policies, regulations, and procedures that aren't in structured data.

#### Setup

```bash
uv add strands-agents-tools
```

#### Create Knowledge Base

1. **Upload Documents to S3:**
   ```bash
   aws s3 cp docs/credit_policy.pdf s3://hackzink-knowledge-base/docs/
   aws s3 cp docs/regulations.pdf s3://hackzink-knowledge-base/docs/
   ```

2. **Create Knowledge Base via Console or CLI:**
   - Go to AWS Bedrock Console → Knowledge Bases
   - Create KB with OpenSearch Serverless or Amazon Aurora
   - Add S3 data source
   - Sync data

3. **Get Knowledge Base ID:**
   ```bash
   aws bedrock-agent list-knowledge-bases --region eu-central-1
   ```

#### Implementation

```python
# agents/policy_agent.py

import os
from strands import Agent, tool
from strands.models import BedrockModel
from strands_tools import retrieve, current_time
import config

# Set KB ID as environment variable
os.environ["KNOWLEDGE_BASE_ID"] = "your-kb-id-here"

POLICY_AGENT_SYSTEM_PROMPT = """
You are a credit policy expert at HackZink Bank. Your role is to answer
questions about bank policies, regulations, and procedures.

Key Guidelines:
- Always use the retrieve tool to search the knowledge base before answering
- Cite specific policy documents when possible
- If information is not in the knowledge base, say so clearly
- Be precise and regulatory-compliant in your responses

Available Tools:
1. retrieve - Search the bank's policy knowledge base
2. current_time - Get current date/time for time-sensitive policies
"""

class PolicyAgent:
    def __init__(self):
        bedrock_model = BedrockModel(
            model_id=config.BEDROCK_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0.0,  # Very low for policy accuracy
        )

        self.agent = Agent(
            model=bedrock_model,
            system_prompt=POLICY_AGENT_SYSTEM_PROMPT,
            tools=[retrieve, current_time],
        )

    def query(self, question: str) -> str:
        response = self.agent(question)
        return str(response)

# Example usage
agent = PolicyAgent()
response = agent.query(
    "What is our minimum credit score requirement for personal loans?"
)
```

#### Using Generic AWS Service Tool

```python
from strands_tools import use_aws

agent = Agent(
    system_prompt="You can interact with AWS services using use_aws tool.",
    tools=[use_aws]
)

# Agent can now call any AWS service!
response = agent("List all files in the hackzink-data S3 bucket")
# Behind the scenes: boto3.client('s3').list_objects_v2(Bucket='hackzink-data')

response = agent("Get the item with customer_id CUST0001 from hackzink-customers DynamoDB table")
# Behind the scenes: dynamodb.Table('hackzink-customers').get_item(Key={'customer_id': 'CUST0001'})
```

---

## Multi-Agent Orchestration: When and Why

### Current State: Two Independent Agents

HackZink Risk GPT currently uses **two independent agents** that do not communicate:
- **Customer Agent**: Customer-facing explanations
- **Analyst Agent**: Data analysis and visualizations

**This is the right architecture for this use case** because:
- ✅ Clear separation of concerns (different audiences)
- ✅ Different personalities and tones
- ✅ Different tools and capabilities
- ✅ Simple to understand and maintain
- ✅ No need for inter-agent coordination

### When Should You Use Multi-Agent Orchestration?

Multi-agent systems add complexity. Only use them when you have clear benefits.

#### Option 1: Agents as Tools (Hierarchical Delegation)

**When to use:**
- You have specialized domains that require different expertise
- A single agent would have too many tools (>10-15)
- Different sub-tasks require different models or temperatures
- You want to reuse specialized agents across projects

**Example use case for HackZink:**

```python
# Scenario: Customer asks complex question requiring both data analysis AND explanation

@tool
def analyst_insights(query: str) -> str:
    """
    Get data insights from the analyst agent for complex analytical questions.
    Use this when customer questions require data analysis.
    """
    analyst = create_analyst_agent()
    response = analyst.query(query)
    return str(response)

# Customer Agent with analyst as tool
customer_agent = Agent(
    system_prompt="""
    You are a customer service agent. When customers ask analytical questions
    like "How do I compare to other customers?" or "What's the average score
    for rejected customers?", use the analyst_insights tool to get the data,
    then explain it in customer-friendly language.
    """,
    tools=[
        get_customer_score_tool,
        analyst_insights,  # Analyst agent as a tool!
    ]
)

# Customer query that triggers analyst
response = customer_agent.query(
    "How does my credit score compare to other rejected customers?",
    customer_id="CUST0023"
)
```

**Architecture:**

```
Customer Question
       ↓
Customer Agent (Orchestrator)
       ↓
Calls analyst_insights tool
       ↓
Analyst Agent (Specialist)
       ↓
Returns data analysis
       ↓
Customer Agent translates to friendly language
       ↓
Customer receives empathetic response with data
```

**Implementation:**

```python
# agents/orchestrated_customer_agent.py

from strands import Agent, tool
from agents.analyst_agent import create_analyst_agent
from agents.customer_agent import (
    get_customer_score_tool,
    get_rejection_reasons_tool,
    explain_feature_impact_tool
)

@tool
def get_analytical_insights(query: str) -> str:
    """
    Get data analysis insights from the analyst agent.
    Use this for questions about trends, comparisons, or statistics.

    Args:
        query: Analytical question about credit data

    Returns:
        Data analysis results as JSON string
    """
    analyst = create_analyst_agent()
    response = analyst.query(query)
    return response

ORCHESTRATED_CUSTOMER_PROMPT = """
You are an empathetic customer service agent at HackZink Bank with access to
both customer data tools AND analytical capabilities.

When customers ask:
- Simple questions about their own status → use customer tools directly
- Analytical questions about trends or comparisons → use get_analytical_insights
- Complex questions requiring both → use both tools, then synthesize

Examples:
- "What's my credit score?" → use get_customer_score_tool
- "How do rejected customers typically compare?" → use get_analytical_insights
- "How do I compare to others?" → use both tools

Always translate analytical findings into customer-friendly language.
"""

def create_orchestrated_customer_agent():
    return Agent(
        system_prompt=ORCHESTRATED_CUSTOMER_PROMPT,
        tools=[
            get_customer_score_tool,
            get_rejection_reasons_tool,
            explain_feature_impact_tool,
            get_analytical_insights,  # Analyst as tool
        ]
    )
```

#### Option 2: Agent Swarms (Collaborative Intelligence)

**When to use:**
- Problem requires multiple perspectives
- Benefit from emergent collaboration
- No single "right" answer - want consensus
- Complex decision-making with tradeoffs

**Example use case for HackZink:**

```python
# Scenario: Credit decision appeals requiring multiple reviewers

from strands import Agent
from strands_tools import swarm

appeal_agent = Agent(
    system_prompt="""
    You coordinate credit decision appeals. Use the swarm tool to get
    multiple expert perspectives on borderline cases.
    """,
    tools=[swarm, get_customer_score_tool]
)

# Customer appeals rejection
response = appeal_agent.query("""
    Customer CUST0045 is appealing their rejection. Their score is 0.48
    (just below 0.5 threshold). They claim extenuating circumstances.
    Please review with multiple perspectives.
""")

# Behind the scenes: Swarm creates 3-4 specialized agents:
# - Risk analyst
# - Customer advocate
# - Compliance officer
# - Final decision maker
# They collaborate to reach consensus
```

**When NOT to use swarms for HackZink:**
- ❌ Current use case has clear-cut decisions (logistic regression model)
- ❌ No benefit from "multiple perspectives" on mathematical scores
- ❌ Adds cost and complexity without clear value
- ❌ Regulatory compliance requires deterministic decisions

#### Option 3: Agent Graphs (Structured Communication)

**When to use:**
- You have a clear workflow with defined stages
- Need precise control over which agents communicate
- Want to visualize agent interactions
- Complex multi-step processes

**Example use case for HackZink:**

```python
# Scenario: Loan application processing workflow

from strands_tools import agent_graph

processor = Agent(
    system_prompt="You coordinate loan application processing.",
    tools=[agent_graph]
)

# Create processing graph
processor.tool.agent_graph(
    action="create",
    graph_id="loan_processing",
    topology={
        "type": "hierarchical",
        "nodes": [
            {"id": "intake", "role": "Application validator"},
            {"id": "credit_check", "role": "Credit score analyzer"},
            {"id": "risk_assessment", "role": "Risk evaluator"},
            {"id": "decision_maker", "role": "Final approver"},
            {"id": "customer_notification", "role": "Customer communicator"}
        ],
        "edges": [
            {"from": "intake", "to": "credit_check"},
            {"from": "credit_check", "to": "risk_assessment"},
            {"from": "risk_assessment", "to": "decision_maker"},
            {"from": "decision_maker", "to": "customer_notification"}
        ]
    }
)
```

**When NOT to use graphs for HackZink:**
- ❌ Current workflow is simple (score → approve/reject)
- ❌ No handoffs between agents
- ❌ Over-engineered for the problem
- ✅ **Could be useful** if you add: fraud detection, manual review, compliance checks

#### Option 4: Agent Workflows (Sequential Tasks)

**When to use:**
- Clear task dependencies (A must finish before B starts)
- Multi-step processes with different tools at each step
- Want parallel execution where possible
- Need task tracking and orchestration

**Example use case for HackZink:**

```python
# Scenario: Automated quarterly credit review

from strands_tools import workflow

review_agent = Agent(
    system_prompt="You coordinate quarterly credit reviews.",
    tools=[workflow, query_data_tool]
)

# Define review workflow
review_agent.tool.workflow(
    action="create",
    workflow_id="q4_review",
    tasks=[
        {
            "task_id": "identify_at_risk",
            "description": "Find all customers with declining credit scores"
        },
        {
            "task_id": "analyze_trends",
            "description": "Analyze common factors in declining scores",
            "dependencies": ["identify_at_risk"]
        },
        {
            "task_id": "generate_report",
            "description": "Create executive summary with recommendations",
            "dependencies": ["analyze_trends"]
        },
        {
            "task_id": "notify_account_managers",
            "description": "Send alerts to account managers for at-risk customers",
            "dependencies": ["identify_at_risk"]  # Runs in parallel with analysis
        }
    ]
)
```

### Decision Matrix: Should You Add Multi-Agent?

| Your Situation | Recommendation | Pattern |
|----------------|----------------|---------|
| Separate user personas (customer vs analyst) | ✅ **Keep independent agents** | Current approach |
| One agent has >15 tools | ✅ Split into specialized agents | Agents as Tools |
| Need different models/temps for sub-tasks | ✅ Use hierarchical delegation | Agents as Tools |
| Complex decisions needing multiple views | ⚠️ Consider swarms | Swarm |
| Clear multi-stage workflow | ⚠️ Consider workflows | Workflow |
| Precise communication control needed | ⚠️ Consider graphs | Graph |
| Simple use case working well | ✅ **Don't add complexity!** | Keep it simple |

### Recommendation for HackZink

**Current architecture is optimal.** Do NOT add multi-agent orchestration unless you:

1. **Add complex workflows** (fraud detection, manual review, appeals process)
2. **Exceed ~10 tools per agent** (currently 3 and 2 tools)
3. **Need specialized sub-agents** (e.g., separate fraud agent, compliance agent)

**When to reconsider:**

```
Future features that WOULD benefit from multi-agent:

✅ Credit Decision Appeals
   → Swarm of: risk analyst, customer advocate, compliance officer

✅ Loan Application Processing
   → Workflow: intake → fraud check → credit score → risk → decision → notify

✅ Integrated Customer Service
   → Orchestrator routes to: credit agent, account agent, fraud agent, policy agent

❌ Current dual-agent system
   → Working perfectly, don't over-engineer!
```

---

## Best Practices

### 1. Agent Development

- **Start simple**: Single agent with a few tools
- **Test iteratively**: Add one tool at a time, test thoroughly
- **Match temperature to task**: 0.0-0.4 for analytical, 0.6-0.9 for creative
- **Monitor token usage**: Use agent.messages to see conversation history size
- **Version your prompts**: Track prompt changes like code

### 2. Tool Development

- **Single responsibility**: Each tool does ONE thing well
- **Always return JSON strings**: Use `json.dumps()` for structured data
- **Handle errors gracefully**: Return error objects, don't raise exceptions
- **Write excellent docstrings**: The LLM reads them!
- **Keep tools stateless**: No global variables or side effects
- **Test tools independently**: Unit test before integrating with agent

### 3. System Prompts

- **Be specific**: Vague prompts → unpredictable behavior
- **Include examples**: Show don't tell
- **Set boundaries**: Explicitly state what NOT to do
- **Guide tool selection**: Tell agent when to use each tool
- **Match tone to audience**: Formal vs casual, technical vs simple

### 4. Production Readiness

```python
# Development
agent = Agent(
    model=BedrockModel(model_id="anthropic.claude-3-haiku-20240307-v1:0"),
    callback_handler=ConsoleHandler()  # See everything
)

# Production
agent = Agent(
    model=BedrockModel(model_id="anthropic.claude-3-5-sonnet-20241022-v2:0"),
    callback_handler=None,  # Disable console output
    # Add custom logging
)
```

### 5. Cost Optimization

- **Start with Haiku**: Upgrade to Sonnet only if needed
- **Cache system prompts**: Bedrock caches repeated prompts
- **Limit conversation history**: Truncate old messages
- **Use streaming**: Better UX, no cost increase
- **Monitor token usage**: Track input/output tokens

```python
# Monitor usage
response = agent("What's my score?")
print(response.metrics)
# {'input_tokens': 245, 'output_tokens': 67, 'total_tokens': 312}
```

### 6. Security

- **Never expose API keys**: Use environment variables
- **Validate inputs**: Sanitize user input before passing to tools
- **Use IAM roles**: Don't hardcode AWS credentials
- **Audit tool calls**: Log all tool executions
- **Set tool consent**: Require approval for sensitive operations

```python
import os

# ❌ Bad
api_key = "sk-ant-1234"

# ✅ Good
api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise ValueError("API key not found")
```

### 7. Testing

```python
# Unit test tools
def test_get_customer_score():
    result = json.loads(get_customer_score_tool("CUST0001"))
    assert "credit_score" in result
    assert 0 <= result["credit_score"] <= 1

# Integration test agent
def test_customer_agent():
    agent = create_customer_agent()
    response = agent.query("What's my score?", customer_id="CUST0001")
    assert "credit score" in response.lower()
    assert len(agent.messages) > 0
```

### 8. Debugging

```python
# Enable callback handler for debugging
from strands import ConsoleHandler

agent = Agent(
    model=bedrock_model,
    system_prompt=prompt,
    tools=tools,
    callback_handler=ConsoleHandler()  # See all agent activity
)

# Inspect conversation history
for msg in agent.messages:
    print(f"Role: {msg['role']}")
    for content in msg['content']:
        if 'text' in content:
            print(f"  Text: {content['text'][:100]}...")
        elif 'toolUse' in content:
            print(f"  Tool: {content['toolUse']['name']}")

# Extract tool calls for analysis
tool_calls = agent.get_tool_calls_from_last_response()
for call in tool_calls:
    print(f"Tool: {call['tool']}")
    print(f"Args: {call['args']}")
```

---

## Conclusion

You now have everything you need to:
- ✅ Build custom agents with Strands
- ✅ Create powerful tools (decorator and TOOL_SPEC approaches)
- ✅ Write effective system prompts
- ✅ Integrate AWS services (S3, DynamoDB, Knowledge Base)
- ✅ Decide when to use multi-agent orchestration
- ✅ Follow best practices for production deployments

**Key Takeaways:**

1. **Start simple**: The current dual-agent architecture is perfect for this use case
2. **Tools are key**: Well-designed tools > complex prompts
3. **System prompts matter**: Spend time crafting detailed, specific prompts
4. **Only add complexity when needed**: Multi-agent is powerful but not always necessary
5. **AWS integration is straightforward**: S3, DynamoDB, and Knowledge Base are drop-in replacements

**Next Steps:**

- Implement the alternative loan offer tool
- Consider upgrading to Sonnet for production
- Add monitoring and logging
- Expand to real-time data sources (DynamoDB)
- Build a Knowledge Base for policy questions

Happy building! 🏦🤖
