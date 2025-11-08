# Phase 4 - Streamlit UI Guide

Complete guide for running and using the hackzink Risk GPT Streamlit application.

## Running the Application

### Option 1: With Environment Variable

```bash
# Set API key
export ANTHROPIC_API_KEY="sk-ant-api03-..."

# Run Streamlit
uv run streamlit run main.py
```

### Option 2: Enter API Key in UI

```bash
# Run without setting environment variable
uv run streamlit run main.py

# App will prompt for API key in sidebar
```

## Application Features

### Dual-Mode Interface

**Customer Mode** (Blue):
- Explain credit decisions to individual customers
- Empathetic, friendly responses
- Requires Customer ID input
- Example questions provided

**Analyst Mode** (Purple):
- Analyze credit data across all customers
- Data queries and filtering
- Statistical aggregations
- Plotly visualizations
- Technical, data-focused responses

### Main Components

#### 1. Mode Selector (Sidebar)
- Radio button to switch between Customer/Analyst
- Switching modes clears chat history
- Reinitializes appropriate agent

#### 2. Customer Settings (Customer Mode)
- Text input for Customer ID
- Default: CUST0001
- Used automatically in agent queries

#### 3. Example Questions (Sidebar)
**Customer Examples:**
- "Why was my loan rejected?"
- "What's my credit score?"
- "What was the main reason for rejection?"
- "How can I improve my chances?"

**Analyst Examples:**
- "How many customers have scores below 0.3?"
- "Show average income by approval status"
- "Create histogram of credit scores"
- "Show scatter: income vs score"

Click any example to auto-populate and send

#### 4. Chat Interface
- Message history display
- User/assistant message bubbles
- Streaming responses with typing indicator (▌)
- Real-time tool call indicators (when traceability enabled)

#### 5. Traceability Toggle
- Checkbox: "Show Agent Reasoning"
- When enabled:
  - Shows tool call indicators during streaming
  - Displays expandable reasoning section after response
  - Shows tool inputs/outputs

#### 6. Clear Chat Button
- Resets conversation history
- Clears agent memory
- Keeps mode and settings

#### 7. Plotly Chart Rendering (Analyst Mode)
- Automatic chart detection from tool results
- Renders inline after agent response
- Interactive Plotly charts (zoom, pan, hover)
- Multiple charts can be displayed per response

## User Workflows

### Customer Mode Workflow

1. **Start App** → Defaults to Customer Mode
2. **Set Customer ID** → Enter or use default (CUST0001)
3. **Ask Question** → Type or click example
4. **View Response** → Streaming empathetic explanation
5. **Follow-up** → Agent remembers context

**Example Conversation:**
```
User: "Why was my loan rejected?"
Agent: [Streams response explaining rejection reasons]

User: "Can you explain more about the debt ratio?"
Agent: [Provides detailed explanation, remembering previous context]
```

### Analyst Mode Workflow

1. **Switch to Analyst Mode** → Radio button in sidebar
2. **Ask Analytical Question** → Type or click example
3. **View Data Response** → Streaming answer with statistics
4. **View Visualization** → Chart renders below (if requested)
5. **Explore Data** → Ask follow-up questions

**Example Conversation:**
```
User: "Show me customers with scores below 0.3"
Agent: "I found 45 customers with scores below 0.3..."
[Tool calls query_data_tool]

User: "Create a histogram of their scores"
Agent: "Here's a histogram showing the distribution..."
[Tool calls create_plot_tool]
[Histogram renders]
```

### Combined Analysis Workflow

```
User: "Show me customers with scores below 0.3 and create a histogram"

Agent processes:
1. Calls query_data_tool (filters, counts)
2. Analyzes results
3. Calls create_plot_tool (histogram)
4. Synthesizes insights

User sees:
- Text response with statistics
- Histogram visualization
- Optional traceability details
```

## Features Demonstration

### Streaming Responses

The app uses `query_stream()` methods from both agents:
- Text appears token-by-token
- Typing indicator shows progress
- Tool calls announced in real-time (with traceability on)
- Charts render after response complete

### Traceability Display

When "Show Agent Reasoning" is enabled:

**During streaming:**
- 🔧 Calling tool: `query_data_tool`
- 🔧 Calling tool: `create_plot_tool`

**After response:**
Expandable section showing:
```
🔍 View Agent Reasoning

Step 1: query_data_tool
  Input: {"filters": {"credit_score_max": 0.3}, ...}
  Output: {"type": "raw_data", "filtered_count": 45, ...}

Step 2: create_plot_tool
  Input: {"chart_type": "histogram", "x_column": "credit_score", ...}
  Output: {"success": true, "figure_json": "{...}", ...}
```

### Chart Rendering

Analyst mode automatically renders Plotly charts:
- Detects `figure_json` in tool results
- Parses JSON and creates Plotly figure
- Renders with `st.plotly_chart()`
- Charts are interactive (zoom, pan, hover, download)

Supported chart types:
- **Histogram**: Distribution of single variable
- **Scatter**: Relationship between two variables
- **Bar**: Grouped comparisons
- **Box**: Distribution with quartiles

### Session Management

**Session State Variables:**
- `messages`: Chat history
- `agent`: Current agent instance
- `mode`: Current mode (Customer/Analyst)
- `customer_id`: Customer ID for Customer mode
- `show_traceability`: Traceability toggle state

**Mode Switching:**
- Clears messages
- Resets agent (creates new instance)
- Preserves API key
- Updates UI immediately

### Error Handling

The app handles errors gracefully:
- Missing API key → Shows instructions
- Agent initialization failure → Error message with details
- Tool execution errors → Displayed in chat
- Chart rendering errors → Error message, doesn't crash app

## UI Customization

### Custom CSS Styling

The app includes custom styling:
- **Header**: Large, centered, blue
- **Mode Badges**: Colored pills (blue for Customer, purple for Analyst)
- **Chat Messages**: Rounded corners, padding
- Professional, clean design

### Responsive Layout

- **Wide mode**: Uses full screen width
- **Sidebar**: Collapsible, contains all controls
- **Charts**: Full width rendering
- **Mobile-friendly**: Streamlit handles responsiveness

## Keyboard Shortcuts

Streamlit built-in shortcuts:
- `Ctrl+R` / `Cmd+R`: Rerun app (refresh)
- `C`: Clear cache
- `?`: Show keyboard shortcuts

## Performance Notes

### First Load
- Agent initialization: ~1-2 seconds
- Loads model and binds tools

### Query Processing
- Streaming starts immediately
- Tool calls add ~1-2 seconds each
- Chart generation: ~0.5 seconds

### Memory Usage
- Chat history stored in session state
- Charts stored as JSON (lightweight)
- Agent maintains conversation context (last ~10-15 messages)

## Troubleshooting

### Issue: "API Key Required" Warning

**Solution**:
- Set environment variable: `export ANTHROPIC_API_KEY="..."`
- Or enter in sidebar when prompted

### Issue: Agent initialization fails

**Check**:
- API key is valid
- Internet connection is active
- Dependencies are installed: `uv sync`

### Issue: Charts not rendering

**Check**:
- In Analyst mode (charts only work here)
- Query included visualization request
- Check browser console for errors

### Issue: Streaming not working

**Check**:
- Using `query_stream()` method (main.py line 220-225)
- Not using `query()` method
- Streamlit version >= 1.31.0

### Issue: Traceability not showing

**Check**:
- "Show Agent Reasoning" checkbox is enabled
- Agent has made tool calls
- `intermediate_steps` in response

## Tips for Demos

### For Stakeholders

**Start with Customer Mode:**
1. Use a rejected customer (many available)
2. Ask "Why was my loan rejected?"
3. Enable traceability to show reasoning
4. Ask follow-up question to demonstrate memory

**Switch to Analyst Mode:**
1. Ask for data statistics
2. Request a visualization
3. Show traceability to demonstrate tool composition
4. Try a complex combined query

**Highlight Features:**
- Dual interface for different users
- Streaming for better UX
- Full explainability/traceability
- Interactive visualizations
- Conversation memory

### Best Demo Queries

**Customer Mode:**
- "Why was my loan rejected?" (shows full explanation)
- "What was the MAIN reason?" (shows focused analysis)
- "How can I improve?" (shows actionable advice)

**Analyst Mode:**
- "Show me customers with scores below 0.3 and create a histogram" (shows tool composition)
- "What's the average debt ratio by approval status?" (shows aggregation)
- "Create a scatter plot of income vs score colored by approval status" (shows complex visualization)

## Next Steps

After Phase 4:
- ✅ Functional dual-mode UI
- ✅ Streaming responses
- ✅ Chart rendering
- ✅ Basic traceability

**Phase 5** (Enhancement):
- Enhanced traceability displays
- Export capabilities
- More visualization options
- Performance metrics

**Phase 6** (Deployment):
- AWS Bedrock integration
- Production deployment
- Authentication (if needed)
- Scalability improvements
