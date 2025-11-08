# Streamlit UI Guide - main.py

## Overview
`main.py` creates a dual-mode Streamlit chat interface that connects users to either the Customer Agent or Analyst Agent. It handles streaming responses, session management, and real-time UI updates.

---

## Session State Management

**Location**: `init_session_state()` function (line 62-77)

Streamlit's `st.session_state` persists data across reruns. We store:

| Variable | Purpose |
|----------|---------|
| `messages` | Chat history (list of dicts with role, content, tool_calls, charts) |
| `agent` | Current agent instance (CustomerAgent or AnalystAgent) |
| `mode` | Current mode string ("Customer" or "Analyst") |
| `customer_id` | Customer ID for customer mode queries (default: "CUST0001") |
| `show_traceability` | Boolean to show/hide tool calls and reasoning |

**Why session_state?** Streamlit reruns the entire script on every interaction. Without session_state, all variables would reset. Session_state preserves conversation history and agent instances between reruns.

---

## Key Functions

### 1. `initialize_agent(api_key, mode)` (line 98-107)

**Purpose**: Creates the appropriate agent based on mode.

```python
if mode == "Customer":
    return create_customer_agent(api_key)
else:
    return create_analyst_agent(api_key)
```

Called once when `st.session_state.agent` is `None` (line 350-352).

---

### 2. `process_message(user_input)` (line 202-295)

**Purpose**: Core message processing - handles streaming response from agent and updates UI in real-time.

**Flow**:

1. **Add user message** to `st.session_state.messages` (line 205-208)

2. **Display user message** in chat (line 211-212)

3. **Call agent's `query_stream()` method** (line 223-229):
   - Customer mode: passes `customer_id`
   - Analyst mode: no additional context

4. **Process streaming chunks** in a loop (line 231-283):

   | Chunk Type | Handler | Action |
   |------------|---------|--------|
   | `'token'` | line 232-235 | Accumulate text, update placeholder with "▌" cursor |
   | `'tool_call'` | line 237-246 | Track tool name/args, optionally show tool indicator |
   | `'tool_result'` | line 248-257 | Extract chart JSON if present, store for rendering |
   | `'complete'` | line 259-282 | Render final response, display charts, show traceability |

5. **Save assistant message** to session_state (line 285-290)

**Key variables during streaming**:
- `accumulated_response`: Builds up the full text response
- `tool_calls`: List of all tools called with their arguments
- `charts`: List of Plotly chart JSONs extracted from tool results

---

## Message Flow Diagram

```
User types message → st.chat_input()
                        ↓
                  process_message()
                        ↓
          agent.query_stream(question, customer_id?)
                        ↓
        ┌───────────────┴───────────────┐
        │   Agent Loop (5 iterations)   │
        │   - Calls LLM                 │
        │   - Executes tools            │
        │   - Yields chunks             │
        └───────────────┬───────────────┘
                        ↓
     Chunk stream: token → tool_call → tool_result → complete
                        ↓
          UI updates in real-time:
          - response_placeholder.markdown() shows text as it streams
          - Charts rendered when 'complete' received
          - Traceability expander populated if enabled
                        ↓
          Message saved to st.session_state.messages
```

---

## Streaming Chunk Types

Each chunk from `agent.query_stream()` is a dictionary with a `'type'` key:

### `'token'`
```python
{"type": "token", "content": "Hello"}
```
**Handling**: Append to `accumulated_response`, update UI with cursor (line 234-235)

### `'tool_call'`
```python
{"type": "tool_call", "tool": "get_customer_score_tool", "args": {"customer_id": "CUST0001"}}
```
**Handling**: Store in `tool_calls` list, optionally show indicator (line 239-246)

### `'tool_result'`
```python
{"type": "tool_result", "tool": "create_plot_tool", "result": "{'figure_json': '...'}"}
```
**Handling**: Extract chart JSON if present, add to `charts` list (line 250-257)

### `'complete'`
```python
{"type": "complete", "answer": "...", "intermediate_steps": [...], "question": "..."}
```
**Handling**: Finalize response, render charts, show traceability (line 259-282)

---

## Session State and Agent Memory

**Important**: The agent maintains its own conversation history in `self.messages` (inside the agent class). Streamlit's `st.session_state.messages` is only for UI display.

When user clicks "Clear Chat" (line 177-181):
1. `st.session_state.messages = []` clears UI history
2. `st.session_state.agent.reset_memory()` clears agent's internal conversation memory

When mode changes (line 126-130):
1. Reset messages
2. Set agent to `None` (forces re-initialization)
3. Rerun app

---

## Chart Rendering

**Location**: `render_plotly_chart()` (line 192-199)

Analyst agent's `create_plot_tool` returns results like:
```python
{
    "chart_type": "histogram",
    "figure_json": "{...plotly JSON...}",
    ...
}
```

The UI:
1. Extracts `figure_json` from tool results (line 251-257)
2. Stores in `charts` list
3. Renders with Plotly when stream completes (line 264-268)

---

## Example Button Handling

Sidebar has clickable example questions (line 143-164). When clicked:
1. Button sets `st.session_state.current_input = example`
2. Main loop checks for this attribute (line 394-396)
3. Calls `process_message()` with the example text
4. Deletes `current_input` to prevent re-triggering

---

## Traceability Display

When `show_traceability` is enabled (line 271-282):

Shows `intermediate_steps` from the `'complete'` chunk:
```python
[
  {"tool": "query_data_tool", "input": {...}, "output": "..."},
  {"tool": "create_plot_tool", "input": {...}, "output": "..."}
]
```

Rendered as expandable section with:
- Tool name
- Input JSON
- Output (truncated if > 500 chars)
