# Agent Building Guide

## Agent Structure

Every agent has **3 required components**:
1. **System Prompt** - Defines agent's role, guidelines, and tool descriptions
2. **Tools** - Functions the agent can call (decorated with `@tool`)
3. **Agent Class** - Manages LLM, tool binding, conversation history, and streaming

---

## 1. System Prompts

**Location**: See `CUSTOMER_AGENT_SYSTEM_PROMPT` (customer_agent.py:71) or `ANALYST_AGENT_SYSTEM_PROMPT` (analyst_agent.py:126)

### Key Sections

```python
SYSTEM_PROMPT = """
You are [ROLE]. Your job is to [PURPOSE].

Key Guidelines:
- [Tone/style guidelines]
- [Behavior expectations]
- [Important constraints]

Available Tools:
1. tool_name - Brief description
2. another_tool - Brief description

Tool Capabilities:
✓ [What the tools CAN do]

Tool Limitations:
✗ [What the tools CANNOT do]

When asked for unsupported analysis:
- [How to handle requests the agent can't fulfill]

Example Responses:
- [Show expected response style]
"""
```

### Tone and Temperature Correlation

| Agent Type | Temperature | Tone Keywords |
|------------|-------------|---------------|
| Customer Agent | 0.7 | "empathetic", "friendly", "warm", "supportive" |
| Analyst Agent | 0.1 | "precise", "data-focused", "technical", "analytical" |

**Rule**: Higher temperature = more conversational. Lower temperature = more deterministic/analytical.

---

## 2. Creating Tools

Tools are Python functions decorated with `@tool` from `langchain_core.tools`.

### Tool Template

```python
from langchain_core.tools import tool

@tool
def your_tool_name(param1: str, param2: int) -> str:
    """
    [ONE LINE SUMMARY - Claude reads this first]

    Args:
        param1: [Clear description of what this parameter does]
        param2: [Clear description with example: "Number of results (e.g., 10)"]

    Returns:
        [What the function returns - be specific]

    Examples:
        - [Show real usage example]
        - [Show another usage example]
    """
    result = your_actual_function(param1, param2)
    return str(result)  # ALWAYS return string
```

### Critical Rules for Tools

1. **Docstring is mandatory** - Claude uses it to understand when/how to call the tool
2. **Type hints required** - `param: str`, `param: int`, `param: Optional[Dict]`
3. **Always return string** - Even if internal function returns dict/list, convert to `str(result)`
4. **Examples in docstring** - Shows Claude real usage patterns
5. **Clear parameter descriptions** - "Customer ID (e.g., 'CUST0001')" not just "Customer ID"

### Tool Naming Convention

- Use descriptive names: `get_customer_score_tool` not `get_score`
- Suffix with `_tool` to distinguish from underlying function
- Match action: `get_`, `create_`, `query_`, `explain_`

---

## 3. Agent Class Implementation

### Required Methods

```python
import os
from typing import Dict, List, Any, Optional
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

class YourAgent:
    """Brief description of agent's purpose"""

    def __init__(self, anthropic_api_key: str, model_name: str = "claude-haiku-4-5-20251001"):
        """Initialize the agent"""
        self.model_name = model_name

        # Set LangSmith project name for tracing
        os.environ["LANGCHAIN_PROJECT"] = "your-agent-name"

        # Define tools
        self.tools = [
            your_tool_1,
            your_tool_2,
        ]

        # Initialize Claude with tool binding
        self.llm = ChatAnthropic(
            anthropic_api_key=anthropic_api_key,
            model=model_name,
            temperature=0.7,  # Adjust based on agent personality
        ).bind_tools(self.tools)

        # Conversation history
        self.messages: List[Any] = [
            SystemMessage(content=YOUR_SYSTEM_PROMPT)
        ]

    def query_stream(self, question: str, **kwargs):
        """Process query with streaming support"""
        # See pattern below

    def reset_memory(self):
        """Clear conversation memory"""
        self.messages = [SystemMessage(content=YOUR_SYSTEM_PROMPT)]
```

---

## 4. The query_stream() Method

**Purpose**: Execute the ReAct loop (Reasoning + Acting) with streaming.

### Pattern (from customer_agent.py:213-358)

```python
def query_stream(self, question: str, **kwargs):
    # Create query-specific message list
    query_messages = self.messages.copy()
    query_messages.append(HumanMessage(content=question))

    intermediate_steps = []

    # Agent loop - max 5 iterations
    for iteration in range(5):
        # Stream LLM response
        response_content = ""
        accumulated_chunks = []

        for chunk in self.llm.stream(query_messages):
            accumulated_chunks.append(chunk)

            # Yield text tokens as they arrive
            if hasattr(chunk, 'content') and chunk.content:
                content = str(chunk.content)
                if content:
                    response_content += content
                    yield {"type": "token", "content": content}

        # Aggregate chunks into full message
        full_message = accumulated_chunks[0]
        for chunk in accumulated_chunks[1:]:
            full_message = full_message + chunk

        query_messages.append(full_message)
        tool_calls = getattr(full_message, 'tool_calls', []) or []

        # If no tool calls, we're done
        if not tool_calls:
            self.messages = query_messages
            yield {
                "type": "complete",
                "answer": response_content,
                "intermediate_steps": intermediate_steps,
                "question": question,
            }
            return

        # Execute each tool call
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            yield {"type": "tool_call", "tool": tool_name, "args": tool_args}

            # Find and execute tool
            tool_func = None
            for tool in self.tools:
                if tool.name == tool_name:
                    tool_func = tool
                    break

            if tool_func:
                tool_result = tool_func.invoke(tool_args)

                intermediate_steps.append({
                    "tool": tool_name,
                    "input": tool_args,
                    "output": tool_result
                })

                yield {"type": "tool_result", "tool": tool_name, "result": tool_result}

                query_messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call["id"]
                    )
                )

    # If exhausted iterations
    self.messages = query_messages
    yield {
        "type": "complete",
        "answer": "I apologize, but I'm having trouble processing your request.",
        "intermediate_steps": intermediate_steps,
        "question": question,
    }
```

### Why 5 Iterations?

Each iteration = one LLM call + tool execution cycle. Supports multi-step reasoning:
1. Agent calls tool A
2. Uses result to decide to call tool B
3. Synthesizes final answer

Most queries complete in 2-3 iterations. Limit prevents infinite loops.

---

## Quick Checklist for New Agent

- [ ] Define system prompt with role, guidelines, tool descriptions
- [ ] Create tools with `@tool` decorator
- [ ] Write detailed docstrings with examples
- [ ] All tools return strings
- [ ] Agent class with `__init__`, `query_stream()`, `reset_memory()`
- [ ] Set LangSmith project name in `__init__`
- [ ] Bind tools with `.bind_tools(self.tools)`
- [ ] Set appropriate temperature (0.1-0.9)
- [ ] Test with various queries to verify tool calling

---

## AWS Bedrock Variation

The agent pattern is identical. Only difference is the LLM initialization:

**Current (Anthropic Direct)**:
```python
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(anthropic_api_key=key, model="claude-haiku-4-5-20251001")
```

**AWS Bedrock**:
```python
from langchain_aws import ChatBedrock
llm = ChatBedrock(region_name="us-east-1", model_id="anthropic.claude-3-haiku-20240307-v1:0")
```

Everything else (tools, system prompts, query_stream pattern) stays the same. LangChain abstracts the provider.
