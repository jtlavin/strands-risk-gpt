# Phase 2 - Customer Agent Testing Guide

Complete guide for testing the Customer Agent in Jupyter Notebook.

## Prerequisites

1. **Install dependencies**:

```bash
uv pip install -e .
```

2. **Generate sample data** (if not done in Phase 1):

```bash
uv run python generate_sample_data.py
```

3. **Get Anthropic API Key**:
   - Go to https://console.anthropic.com/
   - Create an API key
   - Keep it handy for testing

## Quick Start

### Option 1: Run Full Test Suite

```python
# In Jupyter notebook
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."  # Your key here

%run test_phase2.py
test_all()
```

This runs 6 comprehensive tests covering all functionality.

### Option 2: Interactive Testing

```python
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."

%run test_phase2.py

# Start interactive demo
agent = demo_interactive()

# Ask questions
result = agent.query(
    "Why was my loan rejected?",
    customer_id="CUST0001"
)
print(result['answer'])
```

### Option 3: Manual Testing

```python
import sys
import os

# Setup
sys.path.insert(0, '/Users/josetomaslavin/hackzink-risk-gpt')
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."

from agents.customer_agent import create_customer_agent
from tools.data_tools import load_data

# Create agent
agent = create_customer_agent(os.getenv("ANTHROPIC_API_KEY"))

# Load data to find customers
df = load_data()

# Find a rejected customer
rejected = df[df['approval_status'] == 'REJECTED'].iloc[0]
customer_id = rejected['customer_id']

print(f"Testing with: {customer_id}")
print(f"Actual score: {rejected['credit_score']:.4f}")
print(f"Status: {rejected['approval_status']}")
```

```python
# Ask a question
result = agent.query(
    "Why was my loan rejected?",
    customer_id=customer_id
)

print("\nAGENT RESPONSE:")
print(result['answer'])
```

```python
# View reasoning steps (traceability)
print("\nAGENT REASONING:")
for i, (action, observation) in enumerate(result['intermediate_steps'], 1):
    print(f"\nStep {i}:")
    print(f"  Tool: {action.tool}")
    print(f"  Input: {action.tool_input}")
    print(f"  Result: {str(observation)[:150]}...")
```

## Test Scenarios

### Scenario 1: Rejected Customer - Why?

```python
# Find rejected customer
df = load_data()
rejected_id = df[df['approval_status'] == 'REJECTED'].iloc[0]['customer_id']

# Ask why rejected
result = agent.query(
    "Why was my loan application rejected?",
    customer_id=rejected_id
)

print(result['answer'])
```

**Expected behavior**:
- Agent calls `get_customer_score` first
- Then calls `get_rejection_reasons`
- May call `explain_feature_impact` for details
- Provides empathetic, clear explanation

### Scenario 2: Main Rejection Reason

```python
result = agent.query(
    "What was the MAIN reason my loan was rejected?",
    customer_id=rejected_id
)

print(result['answer'])
```

**Expected behavior**:
- Agent focuses on top 1-2 factors
- Provides specific numbers/details
- Explains in plain language

### Scenario 3: Approved Customer

```python
# Find approved customer
approved_id = df[df['approval_status'] == 'APPROVED'].iloc[0]['customer_id']

result = agent.query(
    "Why was my loan approved?",
    customer_id=approved_id
)

print(result['answer'])
```

**Expected behavior**:
- Agent checks status first
- Highlights positive factors
- Congratulatory tone

### Scenario 4: Improvement Advice

```python
result = agent.query(
    "How can I improve my chances of getting approved in the future?",
    customer_id=rejected_id
)

print(result['answer'])
```

**Expected behavior**:
- Agent analyzes negative factors
- Provides actionable suggestions
- Prioritizes high-impact improvements

### Scenario 5: Follow-up Questions

```python
# First question
result1 = agent.query(
    "Why was my loan rejected?",
    customer_id=rejected_id
)
print("Q1:", result1['answer'][:200], "...\n")

# Follow-up (uses memory)
result2 = agent.query(
    "Can you explain more about that first factor?",
    customer_id=rejected_id
)
print("Q2:", result2['answer'])
```

**Expected behavior**:
- Agent remembers previous context
- Understands "that first factor" refers to prior answer
- Provides more detailed explanation

### Scenario 6: Credit Score Question

```python
result = agent.query(
    "What's my credit score?",
    customer_id=rejected_id
)

print(result['answer'])
```

**Expected behavior**:
- Simple, direct answer
- Includes approval status
- May provide context

## Evaluating Agent Quality

### Good Response Characteristics

✅ **Empathetic**: Uses supportive language
✅ **Clear**: Avoids jargon and technical terms
✅ **Specific**: Mentions actual numbers and factors
✅ **Actionable**: Provides guidance when appropriate
✅ **Accurate**: Facts match the data
✅ **Complete**: Answers the full question

### Example of Good Response

```
I understand this is disappointing news. Your loan application was declined
primarily due to two key factors:

1. Debt-to-Income Ratio (45%): Your current debt level is high relative to
   your income, which raised concerns about your ability to manage additional
   loan payments.

2. Past Payment Issues: Your credit history shows 2 instances of late or
   missed payments, which significantly impacted your assessment.

Your credit score was 0.35, below our approval threshold of 0.50.
```

### Red Flags (Issues to Watch For)

❌ Uses technical jargon ("coefficient", "log-odds")
❌ Too brief or generic
❌ Doesn't use tools (makes up information)
❌ Not empathetic for rejections
❌ Doesn't answer the specific question asked

## Advanced Testing

### Test Different Models

```python
# Test with different Claude models

# Fastest/cheapest (good for development)
agent_haiku = create_customer_agent(
    api_key,
    model_name="claude-3-haiku-20240307"
)

# Default (recommended)
agent_sonnet = create_customer_agent(
    api_key,
    model_name="claude-haiku-4-5-20251001"
)

# Most powerful (highest cost)
agent_opus = create_customer_agent(
    api_key,
    model_name="claude-3-opus-20240229"
)

# Compare responses
question = "Why was my loan rejected?"
print("HAIKU:", agent_haiku.query(question, customer_id=rejected_id)['answer'][:100])
print("\nSONNET:", agent_sonnet.query(question, customer_id=rejected_id)['answer'][:100])
```

### Test Edge Cases

```python
# No customer ID provided
result = agent.query("Why was my loan rejected?")
print(result['answer'])  # Should ask for customer ID

# Invalid customer ID
result = agent.query("What's my score?", customer_id="INVALID")
print(result['answer'])  # Should handle gracefully

# Vague question
result = agent.query("Tell me about my loan", customer_id=rejected_id)
print(result['answer'])  # Should ask clarifying question or provide overview
```

### Measure Performance

```python
import time

# Test response time
start = time.time()
result = agent.query("Why was my loan rejected?", customer_id=rejected_id)
elapsed = time.time() - start

print(f"Response time: {elapsed:.2f} seconds")
print(f"Tool calls: {len(result['intermediate_steps'])}")
print(f"Answer length: {len(result['answer'])} characters")
```

### Test Traceability

```python
result = agent.query("Why was my loan rejected?", customer_id=rejected_id)

# Extract traceability info
print("\n=== TRACEABILITY REPORT ===")
print(f"Question: {result['question']}")
print(f"\nReasoning Steps: {len(result['intermediate_steps'])}")

for i, (action, observation) in enumerate(result['intermediate_steps'], 1):
    print(f"\n--- Step {i} ---")
    print(f"Tool Called: {action.tool}")
    print(f"Input: {action.tool_input}")
    print(f"Output Preview: {str(observation)[:200]}...")

print(f"\nFinal Answer: {result['answer']}")
```

## Troubleshooting

### Issue: "ANTHROPIC_API_KEY not found"

**Solution**:

```python
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."
```

### Issue: Agent doesn't call tools

**Check**:

```python
# Verify tools are loaded
from agents.customer_agent import create_customer_tools
tools = create_customer_tools()
print(f"Tools available: {[t.name for t in tools]}")
```

**Fix**: Ensure prompt includes tool descriptions and format

### Issue: Agent gives generic answers

**Check data**:

```python
from tools.data_tools import get_customer_score
result = get_customer_score("CUST0001")
print(result)  # Should show actual data, not error
```

### Issue: Slow responses

**Solutions**:
- Switch to `claude-3-haiku-20240307` (faster, cheaper)
- Reduce `max_iterations` in agent config
- Check internet connection

### Issue: Rate limit errors

**Solution**:

```python
import time

# Add delay between requests
for customer_id in customer_ids:
    result = agent.query(question, customer_id=customer_id)
    time.sleep(1)  # Wait 1 second between calls
```

## Jupyter Notebook Template

Here's a complete template for testing:

```python
# ===== SETUP =====
import sys
import os

sys.path.insert(0, '/Users/josetomaslavin/hackzink-risk-gpt')
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."  # Your key

from agents.customer_agent import create_customer_agent
from tools.data_tools import load_data
import pandas as pd

# ===== CREATE AGENT =====
agent = create_customer_agent(os.getenv("ANTHROPIC_API_KEY"))
print("✓ Agent created")

# ===== LOAD DATA =====
df = load_data()
print(f"✓ Loaded {len(df)} customers")

# ===== SELECT TEST CUSTOMERS =====
rejected_customers = df[df['approval_status'] == 'REJECTED'].head(3)
approved_customers = df[df['approval_status'] == 'APPROVED'].head(3)

print("\nTest customers (rejected):")
print(rejected_customers[['customer_id', 'credit_score', 'approval_status']])

print("\nTest customers (approved):")
print(approved_customers[['customer_id', 'credit_score', 'approval_status']])
```

```python
# ===== TEST QUERIES =====
customer_id = rejected_customers.iloc[0]['customer_id']

questions = [
    "Why was my loan rejected?",
    "What was the main reason?",
    "How can I improve my chances?",
]

for q in questions:
    print(f"\nQ: {q}")
    result = agent.query(q, customer_id=customer_id)
    print(f"A: {result['answer']}\n")
    print("-" * 60)
```

## Next Steps

After confirming Phase 2 works:

1. ✅ Agent creates and responds
2. ✅ Tool calling works correctly
3. ✅ Responses are empathetic and clear
4. ✅ Traceability shows reasoning steps
5. ✅ Memory works for follow-ups

**Proceed to Phase 3**: Analyst Agent implementation
