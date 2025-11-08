# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**HackZink Risk GPT** - A dual-agent credit risk analysis system for a bank. The application provides:

1. **Customer Agent**: Explains credit approval/rejection decisions to customers in empathetic, clear language
2. **Analyst Agent**: Helps risk analysts explore customer data with queries and visualizations

**Current Implementation**: LangChain + Streamlit + Anthropic API
**Migration Goal**: AWS Strands + AWS Bedrock (Claude models)

## Core Architecture

### Credit Scoring Model
- **Type**: Logistic regression with 8 features
- **Location**: `config.py` (MODEL_COEFFICIENTS)
- **Features**: annual_income, debt_to_income_ratio, credit_history_years, num_credit_lines, num_delinquencies, employment_length_years, loan_amount, credit_utilization
- **Threshold**: 0.5 for approval/rejection
- **Output**: Probability score (0-1) with full explainability

### Agent Structure

**Customer Agent** (`agents/customer_agent.py`):
- Uses LangChain ChatAnthropic with tool binding
- Tools: get_customer_score_tool, get_rejection_reasons_tool, explain_feature_impact_tool
- Temperature: 0.7 (conversational)
- System prompt: Empathetic credit advisor persona
- Streaming support for UI responsiveness

**Analyst Agent** (`agents/analyst_agent.py`):
- Uses LangChain ChatAnthropic with tool binding
- Tools: query_data_tool (filtering/aggregation), create_plot_tool (Plotly visualizations)
- Temperature: 0.1 (analytical/precise)
- System prompt: Data-focused analyst assistant
- Streaming support with chart JSON in responses

### Data Layer
**Location**: `tools/data_tools.py`
- Loads customer data from CSV (`data/sample_credit_data.csv`)
- In-memory caching for performance
- 100 sample customers with realistic correlated features
- All tool functions are stateless and return dictionaries

### UI Layer
**Location**: `main.py`
- Streamlit-based dual-mode interface
- Session state management for conversation history
- Plotly chart rendering from JSON
- Example prompts for each agent mode
- Traceability toggle to show agent reasoning

## Common Development Commands

### Run the Application
```bash
streamlit run main.py
```

### Generate Sample Data
```bash
python generate_sample_data.py
```

### Environment Setup
```bash
# Create .env file with:
ANTHROPIC_API_KEY=your_key_here

# Or export directly:
export ANTHROPIC_API_KEY=your_key_here
```

## Key Design Patterns

### Agent Tool Execution Loop
Both agents use a 5-iteration loop:
1. Send user message + conversation history to LLM
2. LLM responds with text and/or tool calls
3. Execute tools and add results to conversation
4. Loop back to step 1 until LLM responds without tool calls
5. Return final response to user

### Streaming Implementation
- `query_stream()` methods yield chunks: `{type: "token"|"tool_call"|"tool_result"|"complete", ...}`
- Accumulate chunks into full AIMessage before extracting tool_calls
- Charts returned as Plotly JSON in tool results

### Customer ID Injection
Customer agent automatically injects customer_id into tool calls when provided in query context, ensuring tools always have the required parameter.

## Migration Notes (LangChain → Strands)

### What Needs to Change
1. **Agent Framework**: Replace LangChain agent loop with Strands agent implementation
2. **Model Invocation**: Replace ChatAnthropic with AWS Bedrock client (boto3)
3. **Tool Definition**: Convert @tool decorators to Strands tool schema
4. **Message Handling**: Adapt LangChain message types to Strands conversation format
5. **Streaming**: Implement Bedrock streaming with Strands

### What Stays the Same
- Tool functions in `tools/data_tools.py` (pure Python, no LangChain dependencies)
- Credit scoring logic in `config.py`
- Data generation and CSV structure
- Streamlit UI structure (minor adaptations needed for streaming format)
- System prompts (copy directly to Strands agent config)

### AWS Bedrock Configuration
From `config.py`:
- Region: us-east-1
- Model: anthropic.claude-3-haiku-20240307-v1:0 (cost-effective)
- Can upgrade to claude-3-5-sonnet for better performance

## Important Constraints

### Customer Agent
- Must ALWAYS use tools before answering (no guessing)
- Must translate technical terms to customer-friendly language
- Must be empathetic especially for rejections
- Requires customer_id for all queries

### Analyst Agent
- Must provide specific numbers/statistics
- Should suggest visualizations when helpful
- Must be honest about tool limitations (no correlations, no percentiles)
- All data queries limited to 50 rows by default

### Data Integrity
- Customer credit scores are pre-calculated (not computed at runtime)
- Feature contributions are deterministic (coefficient × value)
- Rejection reasons are pre-generated strings in CSV

## Documentation Structure

The `docs/` folder contains the step-by-step build process from a previous LLM session:
- **PHASE1_SUMMARY.md**: Data foundation and logistic regression model
- **PHASE2_SUMMARY.md**: Customer agent implementation
- **PHASE3_SUMMARY.md**: Analyst agent implementation
- **PHASE4_GUIDE.md**: Streamlit UI integration
- **AGENT_BUILDING_GUIDE.md**: General agent architecture guide

These docs are valuable for understanding design decisions but describe the LangChain implementation.
