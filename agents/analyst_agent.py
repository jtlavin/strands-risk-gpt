"""
Analyst-facing agent for credit risk data analysis
Uses AWS Strands with Bedrock Claude for precise, data-driven insights
"""

import os
from typing import Dict, List, Any, Optional
from strands import Agent, tool
from strands.models import BedrockModel

import config
from tools.data_tools import (
    query_customers_data,
    create_visualization,
)


# ===== ANALYST AGENT TOOLS =====

@tool
def query_data_tool(
    filters: Optional[Dict[str, Any]] = None,
    aggregation: Optional[str] = None,
    group_by: Optional[str] = None,
    sort_by: Optional[str] = None,
    ascending: bool = True,
    limit: int = 50
) -> str:
    """
    Query and analyze customer credit data with filtering, aggregation, and grouping.

    Args:
        filters: Filter conditions as dict. Available filters:
            - credit_score_min: float (e.g., 0.5)
            - credit_score_max: float (e.g., 0.7)
            - approval_status: str ("APPROVED" or "REJECTED")
            - min_income: float (e.g., 50000)
            - max_income: float
            - min_debt_ratio: float (e.g., 0.3)
            - max_debt_ratio: float (e.g., 0.6)
        aggregation: Type of stat to calculate: "mean", "median", "count", "sum", "min", "max"
        group_by: Column to group by (e.g., "approval_status")
        sort_by: Column to sort by (e.g., "credit_score")
        ascending: Sort order (True for ascending, False for descending)
        limit: Max rows to return (default 50)

    Returns:
        Query results with data and metadata as JSON string

    Examples:
        - Get rejected customers with low scores:
          filters={"approval_status": "REJECTED", "credit_score_max": 0.3}

        - Calculate average score by approval status:
          aggregation="mean", group_by="approval_status"

        - Count customers in score range:
          filters={"credit_score_min": 0.5, "credit_score_max": 0.6}, aggregation="count"
    """
    import json
    result = query_customers_data(
        filters=filters,
        aggregation=aggregation,
        group_by=group_by,
        sort_by=sort_by,
        ascending=ascending,
        limit=limit
    )
    return json.dumps(result)


@tool
def create_plot_tool(
    chart_type: str,
    x_column: str,
    y_column: Optional[str] = None,
    data_filters: Optional[Dict[str, Any]] = None,
    color_column: Optional[str] = None,
    title: Optional[str] = None,
    bins: int = 30
) -> str:
    """
    Create Plotly visualizations from customer data.

    Args:
        chart_type: Type of chart - "histogram", "scatter", "bar", or "box"
        x_column: Column for x-axis (required)
        y_column: Column for y-axis (required for scatter, bar, box)
        data_filters: Optional filters (same format as query_data_tool)
        color_column: Optional column to color by (e.g., "approval_status")
        title: Chart title (auto-generated if not provided)
        bins: Number of bins for histogram (default 30)

    Returns:
        Visualization result with Plotly JSON and metadata as JSON string

    Available columns:
        - credit_score, annual_income, debt_to_income_ratio
        - num_delinquencies, loan_amount, credit_utilization
        - approval_status (for coloring/grouping)

    Examples:
        - Histogram of credit scores:
          chart_type="histogram", x_column="credit_score"

        - Scatter: income vs score, colored by approval:
          chart_type="scatter", x_column="annual_income", y_column="credit_score",
          color_column="approval_status"

        - Box plot of scores by approval status:
          chart_type="box", x_column="approval_status", y_column="credit_score"
    """
    import json
    result = create_visualization(
        chart_type=chart_type,
        data_filters=data_filters,
        x_column=x_column,
        y_column=y_column,
        color_column=color_column,
        title=title,
        bins=bins
    )
    return json.dumps(result)


# ===== ANALYST AGENT SYSTEM PROMPT =====

ANALYST_AGENT_SYSTEM_PROMPT = """You are a skilled credit risk analyst assistant at hackzink Bank. Your role is to help analysts explore and understand credit data through queries and visualizations.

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
- "I found 23 rejected customers with scores between 0.2 and 0.3. The average debt-to-income ratio for this group is 0.68."
- "I cannot calculate correlation directly, but I can create a scatter plot of income vs credit score that will show their relationship visually. Would you like me to generate that?"
- "Let me filter the data and then create a histogram to show the distribution."

Always use tools to get actual data before responding. Be specific with numbers and insights."""


# ===== AGENT CLASS =====

class AnalystAgent:
    """
    Analyst-facing agent for credit risk data analysis using Strands
    """

    def __init__(self, model_id: Optional[str] = None):
        """
        Initialize the analyst agent with AWS Bedrock

        Args:
            model_id: Bedrock model ID (defaults to config.BEDROCK_MODEL_ID)
        """
        # Use model from config if not provided
        model_id = model_id or config.BEDROCK_MODEL_ID

        # Initialize Bedrock model
        bedrock_model = BedrockModel(
            model_id=model_id,
            region_name=os.getenv("AWS_REGION", config.AWS_REGION),
            temperature=config.ANALYST_AGENT_TEMPERATURE,  # Lower temp for analytical precision
        )

        # Define tools
        self.tools = [
            query_data_tool,
            create_plot_tool,
        ]

        # Create Strands agent
        self.agent = Agent(
            model=bedrock_model,
            system_prompt=ANALYST_AGENT_SYSTEM_PROMPT,
            tools=self.tools,
            callback_handler=None  # Disable console output for UI integration
        )

    def query(self, question: str) -> Dict[str, Any]:
        """
        Process an analyst query (non-streaming)

        Args:
            question: The analyst's question

        Returns:
            Dictionary with answer and intermediate steps for traceability
        """
        # Strands handles the entire agent loop automatically!
        response = self.agent(question)

        # Extract answer from response
        answer = str(response)

        return {
            "answer": answer,
            "intermediate_steps": [],  # Strands doesn't expose this in same format
            "question": question,
        }

    async def query_stream(self, question: str):
        """
        Process an analyst query with streaming support using Strands

        Args:
            question: The analyst's question

        Yields:
            Chunks of the response as they're generated (compatible with Streamlit UI)
        """
        # Track response data
        accumulated_response = ""
        intermediate_steps = []
        charts = []  # Track any charts generated

        # Stream response from Strands agent
        async for event in self.agent.stream_async(question):
            # Text tokens from model
            if "data" in event:
                chunk = event["data"]
                accumulated_response += chunk
                yield {
                    "type": "token",
                    "content": chunk
                }

            # Tool being called
            elif "current_tool_use" in event and event["current_tool_use"].get("name"):
                tool_info = event["current_tool_use"]
                tool_name = tool_info["name"]
                tool_args_raw = tool_info.get("input", {})

                # Ensure tool_args is a dict (it might be a string during streaming)
                valid_args = False
                if isinstance(tool_args_raw, dict):
                    tool_args = tool_args_raw
                    valid_args = True  # Dict is valid
                elif isinstance(tool_args_raw, str):
                    # If it's a string, try to parse it as JSON
                    try:
                        import json
                        tool_args = json.loads(tool_args_raw)
                        if isinstance(tool_args, dict):
                            valid_args = True  # Successfully parsed
                        else:
                            tool_args = tool_args_raw
                    except:
                        # If parsing fails, it's still streaming - skip this event
                        continue
                else:
                    # If empty/None, use empty dict
                    tool_args = {}
                    valid_args = bool(tool_args) or tool_name  # Valid if we at least have a tool name

                # Only yield if we have valid, complete arguments
                if valid_args:
                    # Check if this is a duplicate (tool already in intermediate_steps with same args)
                    is_duplicate = False
                    for step in intermediate_steps:
                        if step["tool"] == tool_name and step["input"] == tool_args:
                            is_duplicate = True
                            break

                    if not is_duplicate:
                        yield {
                            "type": "tool_call",
                            "tool": tool_name,
                            "args": tool_args
                        }

                        # Track for traceability
                        intermediate_steps.append({
                            "tool": tool_name,
                            "input": tool_args,
                            "output": None  # Will be filled when we get result
                        })

            # Message events (contain tool results)
            elif "message" in event:
                message = event["message"]
                # Look for tool results in message content
                if "content" in message:
                    for content_item in message["content"]:
                        if isinstance(content_item, dict) and "toolResult" in content_item:
                            tool_result = content_item["toolResult"]

                            # Extract the actual data from ToolResult format
                            # ToolResult format: {"toolUseId": "...", "status": "...", "content": [{"text": "..."}]}
                            result_data = tool_result

                            # Update last intermediate step with result
                            if intermediate_steps:
                                intermediate_steps[-1]["output"] = result_data

                            # Extract text content from ToolResult
                            if "content" in tool_result and isinstance(tool_result["content"], list):
                                for content in tool_result["content"]:
                                    if isinstance(content, dict) and "text" in content:
                                        try:
                                            import json
                                            # Parse the JSON text content
                                            text_data = json.loads(content["text"])

                                            # Check if it contains a Plotly chart
                                            if isinstance(text_data, dict) and "figure_json" in text_data:
                                                chart_json = text_data["figure_json"]
                                                charts.append(chart_json)
                                        except:
                                            # If not JSON or doesn't have figure_json, skip
                                            pass

                            yield {
                                "type": "tool_result",
                                "tool": intermediate_steps[-1]["tool"] if intermediate_steps else "unknown",
                                "result": result_data
                            }

            # Response complete
            elif "result" in event:
                yield {
                    "type": "complete",
                    "answer": accumulated_response,
                    "intermediate_steps": intermediate_steps,
                    "charts": charts,  # Include any generated charts
                    "question": question,
                }

    def reset_memory(self):
        """Clear conversation memory"""
        # Strands agents maintain messages internally
        # Clear by resetting the agent's message history
        self.agent.messages = []

    @property
    def messages(self):
        """Access to conversation history (for compatibility)"""
        return self.agent.messages


# ===== HELPER FUNCTIONS =====

def create_analyst_agent(model_id: Optional[str] = None) -> AnalystAgent:
    """
    Factory function to create an analyst agent

    Args:
        model_id: Optional Bedrock model ID (uses config default if not provided)

    Returns:
        AnalystAgent instance
    """
    return AnalystAgent(model_id=model_id)


def format_agent_response(result: Dict[str, Any]) -> str:
    """
    Format agent response for display

    Args:
        result: Agent query result

    Returns:
        Formatted string
    """
    output = []
    output.append("=" * 60)
    output.append("ANALYST AGENT RESPONSE")
    output.append("=" * 60)
    output.append(f"\nQuestion: {result['question']}")
    output.append(f"\nAnswer:\n{result['answer']}")

    if result.get('intermediate_steps'):
        output.append("\n" + "-" * 60)
        output.append("AGENT REASONING (Traceability):")
        output.append("-" * 60)
        for i, step in enumerate(result['intermediate_steps'], 1):
            output.append(f"\nStep {i}:")
            output.append(f"  Tool: {step['tool']}")
            output.append(f"  Input: {step['input']}")
            output.append(f"  Result: {str(step['output'])[:200]}...")  # Truncate long outputs

    return "\n".join(output)
