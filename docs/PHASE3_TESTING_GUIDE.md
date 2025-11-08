# Phase 3 - Analyst Agent Testing Guide

Complete guide for testing the Analyst Agent in Jupyter Notebook.

## Quick Start

### Option 1: Run the Example Test

```python
# In Jupyter notebook
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."  # Your key here

%run test_phase3.py
test_analyst_agent_example()
```

This runs ONE comprehensive test demonstrating both tools.

### Option 2: Interactive Testing

```python
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."

%run test_phase3.py

# Start interactive mode
agent = interactive_demo()

# Ask questions
result = agent.query("How many customers have scores below 0.3?")
print(result['answer'])
```

### Option 3: Manual Setup

```python
import sys
import os

sys.path.insert(0, '/Users/josetomaslavin/hackzink-risk-gpt')
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."

from agents.analyst_agent import create_analyst_agent

# Create agent
agent = create_analyst_agent(os.getenv("ANTHROPIC_API_KEY"))
```

## Test the Tools Directly

Before testing the agent, you can test the tools independently:

### Test Tool 1: query_customers_data

```python
from tools.data_tools import query_customers_data

# Example 1: Count rejected customers with low scores
result = query_customers_data(
    filters={
        "approval_status": "REJECTED",
        "credit_score_max": 0.3
    },
    aggregation="count"
)
print(result)
```

```python
# Example 2: Average income by approval status
result = query_customers_data(
    aggregation="mean",
    group_by="approval_status"
)
print(result)
```

```python
# Example 3: Get top 10 lowest scoring customers
result = query_customers_data(
    sort_by="credit_score",
    ascending=True,
    limit=10
)
print(result)
```

### Test Tool 2: create_visualization

```python
from tools.data_tools import create_visualization
import json

# Example 1: Histogram of credit scores
result = create_visualization(
    chart_type="histogram",
    x_column="credit_score",
    bins=20
)

if result.get("success"):
    print(f"✓ Created {result['chart_type']} with {result['data_points']} points")
    # The figure_json can be rendered in Streamlit or Jupyter
```

```python
# Example 2: Scatter plot - income vs score
result = create_visualization(
    chart_type="scatter",
    x_column="annual_income",
    y_column="credit_score",
    color_column="approval_status",
    title="Income vs Credit Score"
)
print(result)
```

```python
# Example 3: Box plot - scores by approval status
result = create_visualization(
    chart_type="box",
    x_column="approval_status",
    y_column="credit_score"
)
print(result)
```

## Test the Analyst Agent

### Simple Data Queries

```python
agent = create_analyst_agent(os.getenv("ANTHROPIC_API_KEY"))

# Query 1: Count customers
result = agent.query("How many customers have credit scores below 0.3?")
print(result['answer'])
```

```python
# Query 2: Calculate average
result = agent.query("What's the average income for rejected customers?")
print(result['answer'])
```

```python
# Query 3: Grouped statistics
result = agent.query("Show me the average debt ratio by approval status")
print(result['answer'])
```

### Visualization Requests

```python
# Viz 1: Histogram
result = agent.query("Create a histogram showing the distribution of credit scores")
print(result['answer'])
```

```python
# Viz 2: Scatter plot
result = agent.query("Show me a scatter plot of annual income vs credit score, colored by approval status")
print(result['answer'])
```

```python
# Viz 3: Box plot
result = agent.query("Create a box plot comparing credit scores for approved vs rejected customers")
print(result['answer'])
```

### Combined Analysis

```python
# Combined query using both tools
result = agent.query(
    "Find customers with scores between 0.4 and 0.5. "
    "How many are there? What's their average income? "
    "Also show me a histogram of their scores."
)
print(result['answer'])

# Check traceability
print("\nTools used:")
for step in result['intermediate_steps']:
    print(f"  - {step['tool']}")
```

### Testing Limitations

```python
# Ask for something the agent CAN'T do
result = agent.query("Calculate the correlation between income and credit score")
print(result['answer'])

# Expected: Agent explains limitation and suggests scatter plot alternative
```

```python
# Another limitation test
result = agent.query("Build a regression model to predict defaults")
print(result['answer'])

# Expected: Agent explains it can't do this, suggests what it CAN do
```

## Test Streaming

```python
# Test streaming responses
question = "Show me customers with scores below 0.2 and create a histogram"

print("Question:", question)
print("\nStreaming response:")

for chunk in agent.query_stream(question):
    if chunk['type'] == 'token':
        # Text token
        print(chunk['content'], end='', flush=True)

    elif chunk['type'] == 'tool_call':
        # Tool being called
        print(f"\n\n[Calling {chunk['tool']}...]")

    elif chunk['type'] == 'tool_result':
        # Tool result received
        print(f"[{chunk['tool']} completed]")

    elif chunk['type'] == 'complete':
        # Final answer
        print("\n\n✓ Complete!")
        print(f"Used {len(chunk['intermediate_steps'])} tool calls")
```

## Example Test Scenarios

### Scenario 1: High-Risk Customer Analysis

```python
question = """
I want to understand our highest-risk customers.
Show me customers with scores below 0.2.
How many are there? What's their average debt-to-income ratio?
Create a visualization showing the distribution of their scores.
"""

result = agent.query(question)
print(result['answer'])
```

### Scenario 2: Approval Rate Analysis

```python
question = """
What's our overall approval rate?
Break down the average credit score by approval status.
Show me a box plot comparing the score distributions.
"""

result = agent.query(question)
print(result['answer'])
```

### Scenario 3: Income Segmentation

```python
question = """
How many customers have annual income above $80,000?
What's their approval rate?
Create a scatter plot of income vs score for these customers.
"""

result = agent.query(question)
print(result['answer'])
```

## Evaluating Agent Quality

### Good Response Characteristics

✅ **Precise**: Provides specific numbers
✅ **Complete**: Answers all parts of the question
✅ **Insightful**: Highlights key findings
✅ **Visual**: Suggests or creates charts when appropriate
✅ **Honest**: Admits limitations when applicable

### Example of Good Response

```
Question: "Show me customers with scores below 0.3 and their debt ratios"

Good Answer:
"I found 45 customers with credit scores below 0.3. Here's what I discovered:

- Total count: 45 customers (45% of our portfolio)
- Average debt-to-income ratio: 0.68
- This group has significantly higher debt ratios than the overall average of 0.52

I've also created a histogram showing the distribution of their credit scores.
Most are clustered between 0.1 and 0.25, with a few extreme cases below 0.1.

[Visualization details provided]"
```

### Red Flags

❌ Vague numbers ("a lot of customers")
❌ Missing data when tools were called
❌ Doesn't suggest visualizations when helpful
❌ Claims capabilities it doesn't have

## Traceability Testing

```python
result = agent.query("Show me the top 5 customers with lowest scores")

# Inspect reasoning
print("Tools used:")
for i, step in enumerate(result['intermediate_steps'], 1):
    print(f"\nStep {i}:")
    print(f"  Tool: {step['tool']}")
    print(f"  Input: {step['input']}")
    print(f"  Output preview: {str(step['output'])[:100]}...")
```

## Performance Testing

```python
import time

questions = [
    "How many customers have scores below 0.5?",
    "What's the average income by approval status?",
    "Create a histogram of credit scores",
]

for question in questions:
    start = time.time()
    result = agent.query(question)
    elapsed = time.time() - start

    print(f"\nQ: {question}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Tools used: {len(result['intermediate_steps'])}")
```

## Testing with Different Models

```python
# Test with faster/cheaper model
agent_haiku = create_analyst_agent(
    api_key,
    model_name="claude-3-haiku-20240307"
)

result = agent_haiku.query("Show me customers with scores below 0.3")
print(result['answer'])
```

## Common Issues & Solutions

### Issue: "ANTHROPIC_API_KEY not found"

**Solution**:
```python
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-api03-..."
```

### Issue: Agent doesn't use tools

**Check tool definitions**:
```python
from agents.analyst_agent import create_analyst_agent

agent = create_analyst_agent(api_key)
print(f"Tools available: {[t.name for t in agent.tools]}")
# Should show: ['query_data_tool', 'create_plot_tool']
```

### Issue: Visualization errors

**Test tool directly**:
```python
from tools.data_tools import create_visualization

result = create_visualization(
    chart_type="histogram",
    x_column="credit_score"
)

if "error" in result:
    print(f"Error: {result['error']}")
else:
    print("✓ Visualization created successfully")
```

### Issue: Empty results

**Check data exists**:
```python
from tools.data_tools import load_data

df = load_data()
print(f"Data loaded: {len(df)} rows")
print(f"Columns: {list(df.columns)}")
```

## Next Steps

After confirming Phase 3 works:

1. ✅ Agent creates and responds
2. ✅ Data querying works
3. ✅ Visualizations generate properly
4. ✅ Streaming functions correctly
5. ✅ Traceability shows reasoning
6. ✅ Agent handles limitations gracefully

**Proceed to Phase 4**: Streamlit UI with dual-mode interface

The UI will use both agents with their streaming capabilities to provide a real-time chat experience for customers and analysts.
