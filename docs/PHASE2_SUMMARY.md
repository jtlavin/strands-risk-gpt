# Phase 2: Customer Agent Implementation - Summary

## What Was Built

Phase 2 implements a customer-facing conversational agent that explains credit decisions using LangChain and Claude (Anthropic).

### Key Components

1. **Customer Agent** (`agents/customer_agent.py`):
   - LangChain ReAct agent with tool calling
   - Anthropic Claude integration (default: Claude 3.5 Sonnet)
   - Conversation memory for multi-turn dialogue
   - Customer-friendly system prompt
   - Full traceability with intermediate steps

2. **Three Customer Tools**:
   - `get_customer_score` - Retrieve score and approval status
   - `get_rejection_reasons` - Get detailed rejection reasons
   - `explain_feature_impact` - Show how each feature affected the score

3. **Test Suite** (`test_phase2.py`):
   - 6 comprehensive tests covering different scenarios
   - Interactive demo mode
   - Example queries for reference

## How It Works

### Agent Architecture

```
Customer Question
       ↓
   LangChain Agent (ReAct)
       ↓
   Reasoning Loop:
   - Thought: "I need to check this customer's score"
   - Action: get_customer_score
   - Observation: {score: 0.35, status: "REJECTED"}
   - Thought: "Now I need rejection reasons"
   - Action: get_rejection_reasons
   - Observation: {reasons: "Debt-to-Income Ratio, ..."}
   - Thought: "I can now answer"
       ↓
   Final Answer (Customer-Friendly)
```

### ReAct Pattern

The agent uses the **ReAct** (Reasoning + Acting) pattern:
1. **Thought**: Agent reasons about what to do
2. **Action**: Agent calls a tool
3. **Observation**: Agent sees the tool result
4. Repeat until ready to answer
5. **Final Answer**: Customer-friendly response

### Example Interaction

**Customer**: "Why was my loan rejected?"

**Agent Reasoning** (internal):
```
Thought: I need to check the customer's approval status first
Action: get_customer_score
Action Input: CUST0042
Observation: {'credit_score': 0.3521, 'approval_status': 'REJECTED'}

Thought: Now I need the specific rejection reasons
Action: get_rejection_reasons
Action Input: CUST0042
Observation: {'rejection_reasons': 'Debt-to-Income Ratio, Past Payment Issues'}

Thought: Let me get detailed feature impacts for explanation
Action: explain_feature_impact
Action Input: CUST0042
Observation: {debt_to_income_ratio: -2.96 contribution, num_delinquencies: -1.8...}

Thought: I can now provide a comprehensive, empathetic answer
```

**Final Answer** (to customer):
```
I understand this is disappointing news. Your loan application was declined primarily due to two factors:

1. Debt-to-Income Ratio: Your current debt level is high relative to your income (45%), which raised concerns about your ability to manage additional loan payments.

2. Past Payment Issues: Your history shows 2 instances of missed or late payments, which significantly impacted your credit score.

Your credit score came out to 0.35, which is below our approval threshold of 0.50.
```

## Key Features

### 1. Customer-Friendly Prompts

The system prompt instructs the agent to:
- Be empathetic and supportive
- Use simple, jargon-free language
- Translate technical terms into plain English
- Focus on actionable insights
- Maintain a professional but warm tone

### 2. Conversation Memory

The agent maintains conversation history, allowing follow-up questions:

```python
Q1: "Why was my loan rejected?"
A1: "Your loan was rejected primarily due to..."

Q2: "Can you explain more about the debt ratio?"
A2: "Certainly! Your debt-to-income ratio of 45% means..."
```

### 3. Full Traceability

Every response includes intermediate steps showing:
- Which tools were called
- What inputs were provided
- What results were returned
- How the agent reasoned about the data

This is critical for:
- Debugging
- Compliance/audit trails
- Stakeholder demos
- Quality assurance

## Agent Configuration

### Model Selection

**Default**: `claude-haiku-4-5-20251001`
- Best balance of performance and cost
- Excellent reasoning capabilities
- Great at customer-friendly language

**Alternative Options**:
- `claude-3-opus-20240229` - Most powerful (highest cost)
- `claude-3-haiku-20240307` - Fastest, cheapest (good for testing)

### Temperature

**Customer Agent**: `0.7` (from `config.py`)
- Allows for more conversational, empathetic responses
- Still factually grounded
- Varies wording naturally

### Memory Limits

**Max Token Limit**: 2000 tokens
- Keeps ~10-15 message exchanges
- Prevents context overflow
- Can be adjusted in code

### Safety Features

**Max Iterations**: 5
- Prevents infinite reasoning loops
- Agent must answer within 5 tool calls
- Adjustable if needed

**Handle Parsing Errors**: True
- Gracefully handles malformed tool calls
- Recovers from formatting mistakes
- Provides helpful error messages

## Testing Approach

### Setup
```python
# In Jupyter notebook
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."

%run test_phase2.py
```

### Test Coverage

1. **Basic Query** - Check customer score and status
2. **Rejection Explanation** - Explain why rejected
3. **Main Reason** - Focus on primary factor
4. **Approved Customer** - Handle positive outcomes
5. **Conversation Memory** - Multi-turn dialogue
6. **Improvement Advice** - Provide actionable guidance

### Example Test Usage

```python
# Run all tests
test_all()

# Or run individual tests
test_rejection_explanation()
test_conversation_memory()

# Interactive demo
agent = demo_interactive()
result = agent.query("Why was I rejected?", customer_id="CUST0001")
print(result['answer'])
```

## Example Customer Queries

### Rejection Questions
- "Why was my loan rejected?"
- "What was the main reason for my rejection?"
- "Can you explain what factors hurt my application?"
- "What's my credit score?"

### Approval Questions
- "Why was my loan approved?"
- "What factors helped my application?"
- "What's my credit score and status?"

### Improvement Questions
- "How can I improve my chances next time?"
- "What should I work on to get approved?"
- "What changes would help my credit score?"

## Integration with Phase 1

The agent seamlessly uses all Phase 1 data tools:

```python
# Phase 1 tools provide the data
get_customer_score("CUST0001")
get_rejection_reasons("CUST0001")
explain_feature_impact("CUST0001")

# Phase 2 agent wraps them with:
# - Natural language understanding
# - Reasoning and planning
# - Customer-friendly explanations
# - Conversation memory
# - Traceability
```

## Technical Details

### Dependencies Added
- `langchain-anthropic` - Claude integration
- Already had: `langchain`, `pandas`, `numpy`

### File Structure
```
agents/
└── customer_agent.py
    ├── create_customer_tools() - Tool definitions
    ├── CUSTOMER_AGENT_PROMPT - System prompt
    ├── CustomerAgent class
    ├── create_customer_agent() - Factory function
    └── format_agent_response() - Display helper
```

### API Costs (Approximate)

**Claude 3.5 Sonnet pricing**:
- Input: $3 / million tokens
- Output: $15 / million tokens

**Typical query**:
- ~1000 input tokens (prompt + data)
- ~500 output tokens (response)
- Cost per query: ~$0.01

**For 100 test queries**: ~$1.00

## Troubleshooting

### Common Issues

**"ANTHROPIC_API_KEY not found"**
```python
import os
os.environ["ANTHROPIC_API_KEY"] = "your-key-here"
```

**"create_react_agent not found"**
```bash
uv pip install langchain langchain-anthropic --upgrade
```

**Agent doesn't use tools**
- Check that tools are properly formatted
- Verify tool descriptions are clear
- Increase max_iterations if needed

**Agent gives generic answers**
- Make sure customer_id is being passed
- Check that data file exists
- Verify tools return actual data (not errors)

## Success Criteria

✅ Agent successfully queries customer data
✅ Explanations are clear and empathetic
✅ Technical details translated to plain language
✅ Conversation memory works across turns
✅ Traceability shows all reasoning steps
✅ Handles both approved and rejected customers
✅ Provides actionable improvement advice

## Next Steps (Phase 3)

Build the **Analyst Agent** with:
- Data-focused tools (queries, aggregations)
- Analytical system prompt
- Support for complex data questions
- Chart/table generation capabilities

## Notes for Stakeholder Demo

Highlight these points:
1. **Empathetic AI**: Agent uses warm, supportive language
2. **Full Transparency**: Every decision is explainable
3. **Regulatory Ready**: Complete audit trail of reasoning
4. **Flexible**: Handles various question types naturally
5. **Scalable**: Same agent serves thousands of customers
6. **Cost-Effective**: ~$0.01 per customer interaction
