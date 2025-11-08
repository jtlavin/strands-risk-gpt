# Phase 3: Analyst Agent Implementation - Summary

## What Was Built

Phase 3 implements an analyst-facing conversational agent for credit risk data analysis using LangChain and Claude (Anthropic).

### Key Components

1. **Two Modular Tools** (`tools/data_tools.py`):
   - `query_customers_data` - Data querying with pandas (filtering, aggregation, grouping)
   - `create_visualization` - Plotly chart generation (histogram, scatter, bar, box)

2. **Analyst Agent** (`agents/analyst_agent.py`):
   - Similar structure to CustomerAgent
   - Includes `query_stream` method for streaming responses
   - Analytical, data-focused system prompt
   - Uses the two analyst tools

3. **Minimal Test Suite** (`test_phase3.py`):
   - ONE comprehensive example test
   - Example queries for reference
   - Interactive demo mode

## Architecture

### Tool 1: `query_customers_data`

**Purpose**: Flexible data querying and analysis

**Capabilities**:
- **Filtering**: Score ranges, income, approval status, debt ratios
- **Aggregation**: mean, median, count, sum, min, max
- **Grouping**: Group by any column and aggregate
- **Sorting**: Sort by any column, ascending/descending
- **Limiting**: Return top N results

**Example Usage**:
```python
# Find rejected customers with low scores
query_customers_data(
    filters={"approval_status": "REJECTED", "credit_score_max": 0.3},
    aggregation="count"
)

# Average income by approval status
query_customers_data(
    aggregation="mean",
    group_by="approval_status"
)
```

**Returns**:
- `type`: "raw_data", "aggregated"
- `original_count`: Total customers in dataset
- `filtered_count`: Customers matching filters
- `results`: Data or statistics

### Tool 2: `create_visualization`

**Purpose**: Generate Plotly visualizations

**Chart Types**:
- **Histogram**: Distribution of single variable
- **Scatter**: Relationship between two variables
- **Bar**: Grouped comparisons
- **Box**: Distribution with quartiles

**Features**:
- Filter data before plotting
- Color by categorical columns
- Auto-generated titles
- Returns Plotly JSON for rendering

**Example Usage**:
```python
# Histogram of credit scores
create_visualization(
    chart_type="histogram",
    x_column="credit_score",
    bins=30
)

# Scatter: income vs score, colored by approval
create_visualization(
    chart_type="scatter",
    x_column="annual_income",
    y_column="credit_score",
    color_column="approval_status"
)
```

**Returns**:
- `success`: True/False
- `chart_type`: Chart type used
- `data_points`: Number of data points plotted
- `figure_json`: Plotly JSON (for rendering in UI)

## Analyst Agent

### System Prompt Strategy

The agent is instructed to:
- Be precise and data-focused
- Provide specific numbers and statistics
- Suggest visualizations when helpful
- **Be honest about tool limitations**
- Use technical language appropriate for analysts

### Handling Limitations

**What the agent CAN do**:
✓ Filter and query data
✓ Calculate basic statistics
✓ Group and aggregate data
✓ Create standard visualizations

**What the agent CANNOT do**:
✗ Calculate correlations, percentiles
✗ Build regression models
✗ Multi-step data transformations
✗ Complex statistical tests

**Agent's Response to Unsupported Queries**:

Example:
```
Analyst: "Calculate the correlation between income and credit score"

Agent: "I don't have a direct correlation calculation tool, but I can
create a scatter plot of annual income vs credit score that will
visually show their relationship. This can help identify if there's
a positive, negative, or no clear relationship. Would you like me
to generate that visualization?"
```

This approach:
- Builds trust through honesty
- Suggests alternatives
- Demonstrates extensibility

## Streaming Support

Both agents now have `query_stream` methods that yield:
- `{"type": "token", "content": "..."}` - Text chunks
- `{"type": "tool_call", "tool": "...", "args": {...}}` - Tool invocations
- `{"type": "tool_result", "tool": "...", "result": "..."}` - Tool outputs
- `{"type": "complete", "answer": "...", "intermediate_steps": [...]}` - Final result

This enables real-time UI updates in Phase 4.

## Modularity Benefits

**Separation of Concerns**:
- `query_data_tool` handles all data operations
- `create_plot_tool` handles all visualizations
- Agent orchestrates tool usage

**Composability**:
```
Analyst: "Show me rejected customers with high income and visualize their scores"

Agent reasoning:
1. Call query_data_tool with filters
2. Get data summary
3. Call create_plot_tool with same filters
4. Combine insights from both tools
```

**Extensibility**:
Adding new capabilities is straightforward:
- Want percentiles? Add `calculate_percentile_tool`
- Want correlation? Add `calculate_correlation_tool`
- Each tool is independent and testable

## Testing Approach

### Minimal Testing Philosophy

Phase 3 includes **ONE comprehensive test** that demonstrates:
1. Agent creation
2. Data query
3. Visualization generation
4. Tool composition
5. Traceability

### Example Test Flow

```python
Question: "Show me customers with scores below 0.3. How many are there?
           Also create a histogram of their scores."

Agent Actions:
1. Calls query_data_tool with filters={"credit_score_max": 0.3}
2. Analyzes the count
3. Calls create_plot_tool for histogram
4. Synthesizes results into answer
```

### Running the Test

```python
# In Jupyter
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."

%run test_phase3.py
test_analyst_agent_example()
```

## Example Analyst Queries

### Data Queries
- "How many customers have scores between 0.5 and 0.6?"
- "What's the average income for rejected customers?"
- "Show me the top 10 customers with the lowest credit scores"
- "Calculate the mean debt ratio grouped by approval status"

### Visualizations
- "Create a histogram of credit scores"
- "Show me a scatter plot of income vs credit score"
- "Create a box plot of scores by approval status"
- "Generate a bar chart showing average loan amount by approval"

### Combined Analysis
- "Show me rejected customers with high income (>$80k) and create a scatter plot"
- "Find customers with scores below 0.3 and show their debt ratio distribution"

## Comparison: Customer vs Analyst Agents

| Feature | Customer Agent | Analyst Agent |
|---------|---------------|---------------|
| **Purpose** | Explain decisions | Analyze data |
| **Tone** | Empathetic, friendly | Precise, technical |
| **Temperature** | 0.7 | 0.1 |
| **Tools** | 3 customer tools | 2 analyst tools |
| **Focus** | Individual customers | Aggregate patterns |
| **Output** | Explanations | Data + visualizations |
| **Streaming** | ✓ Yes | ✓ Yes |

## Integration with Previous Phases

**Phase 1**: Provides the data foundation
- Sample credit data
- Logistic regression model
- Feature explanations

**Phase 2**: Established agent pattern
- Tool-based reasoning
- Streaming responses
- Traceability

**Phase 3**: Extends with analytical capabilities
- Data querying
- Visualization
- Modular tool design

## Technical Details

### Dependencies Used
- `pandas` - Data manipulation
- `plotly` - Visualizations
- `langchain-anthropic` - Claude integration
- `langchain-core` - Tool definitions

### File Structure
```
tools/
└── data_tools.py
    ├── query_customers_data() - NEW
    └── create_visualization() - NEW

agents/
└── analyst_agent.py - NEW
    ├── query_data_tool (wrapped)
    ├── create_plot_tool (wrapped)
    ├── AnalystAgent class
    ├── query() method
    └── query_stream() method
```

### Plotly Integration

Charts are returned as JSON:
```python
{
    "success": True,
    "chart_type": "histogram",
    "data_points": 45,
    "figure_json": "{...}",  # Plotly JSON
    "title": "Distribution of credit_score"
}
```

In the UI (Phase 4), this JSON can be rendered using Plotly's JavaScript library.

## Future Enhancements (Easy to Add)

**More Statistical Tools**:
```python
@tool
def calculate_correlation_tool(col1: str, col2: str) -> str:
    """Calculate correlation between two columns"""
    df = load_data()
    return df[col1].corr(df[col2])
```

**Export Capabilities**:
```python
@tool
def export_data_tool(filters: dict, format: str = "csv") -> str:
    """Export filtered data to CSV/Excel"""
    # Implementation
```

**Advanced Visualizations**:
```python
@tool
def create_multi_chart_tool(...) -> str:
    """Create dashboard with multiple charts"""
    # Implementation
```

## API Costs

Using Claude 3.5 Sonnet:
- ~$0.01-0.02 per analyst query
- Slightly more than customer agent (more data in context)
- Visualization generation is cheap (no image generation)

## Success Criteria

✅ Agent queries data successfully
✅ Agent creates visualizations
✅ Tools are modular and composable
✅ Streaming works for real-time UI updates
✅ Agent handles limitations gracefully
✅ Minimal test demonstrates all functionality
✅ Clear extensibility path for new tools

## Next Steps (Phase 4)

Build Streamlit UI with:
- Dual-mode interface (customer vs analyst)
- Chat interface with streaming
- Plotly chart rendering
- Traceability display
- Mode switching
