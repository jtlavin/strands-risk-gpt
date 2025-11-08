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

    def query(self, question: str) -> str:
        """
        Process an analyst query (non-streaming)

        Args:
            question: The analyst's question

        Returns:
            The agent's response as a string
        """
        response = self.agent(question)
        return str(response)

    def get_tool_calls_from_last_response(self) -> List[Dict[str, Any]]:
        """
        Extract tool calls and results from the LAST agent response only.

        Returns:
            List of dicts with tool name, args, and result
        """
        import json
        tool_calls = []
        tool_results = {}  # Map toolUseId -> result

        # Find the last user message with actual text content (not toolResult)
        last_text_user_idx = -1
        for i in range(len(self.agent.messages) - 1, -1, -1):
            if self.agent.messages[i].get("role") == "user":
                # Check if this user message has text content (not just toolResult)
                content = self.agent.messages[i].get("content", [])
                has_text = any(isinstance(c, dict) and "text" in c for c in content)
                if has_text:
                    last_text_user_idx = i
                    break

        if last_text_user_idx == -1:
            return tool_calls

        # Look at all messages from the user query onwards (including toolResult messages)
        recent_messages = self.agent.messages[last_text_user_idx:]

        # First pass: collect tool results by toolUseId
        for message in recent_messages:
            if "content" in message:
                for content_item in message["content"]:
                    if isinstance(content_item, dict) and "toolResult" in content_item:
                        tool_result = content_item["toolResult"]
                        tool_use_id = tool_result.get("toolUseId")
                        if tool_use_id:
                            tool_results[tool_use_id] = tool_result

        # Second pass: collect tool uses and match with results
        for message in recent_messages:
            if "content" in message:
                for content_item in message["content"]:
                    if isinstance(content_item, dict) and "toolUse" in content_item:
                        tool_use = content_item["toolUse"]
                        tool_use_id = tool_use.get("toolUseId")

                        # Get matching result
                        result = tool_results.get(tool_use_id)

                        tool_calls.append({
                            "tool": tool_use["name"],
                            "args": tool_use["input"],
                            "result": result
                        })

        return tool_calls

    def get_charts_from_last_response(self) -> List[str]:
        """
        Extract Plotly chart JSONs from tool results in the LAST response only.

        Returns:
            List of Plotly figure JSON strings
        """
        import json
        charts = []

        # Find the last user message with actual text content (not toolResult)
        # This marks the start of the current turn
        last_text_user_idx = -1
        for i in range(len(self.agent.messages) - 1, -1, -1):
            if self.agent.messages[i].get("role") == "user":
                # Check if this user message has text content (not just toolResult)
                content = self.agent.messages[i].get("content", [])
                has_text = any(isinstance(c, dict) and "text" in c for c in content)
                if has_text:
                    last_text_user_idx = i
                    break

        if last_text_user_idx == -1:
            return charts

        # Look at all messages from the user query onwards (including toolResult messages)
        for i in range(last_text_user_idx, len(self.agent.messages)):
            message = self.agent.messages[i]
            if "content" in message:
                for content_item in message["content"]:
                    if isinstance(content_item, dict) and "toolResult" in content_item:
                        tool_result = content_item["toolResult"]

                        # Extract chart from ToolResult content
                        if "content" in tool_result and isinstance(tool_result["content"], list):
                            for content in tool_result["content"]:
                                if isinstance(content, dict) and "text" in content:
                                    try:
                                        text_data = json.loads(content["text"])
                                        if isinstance(text_data, dict) and "figure_json" in text_data:
                                            charts.append(text_data["figure_json"])
                                    except:
                                        pass

        return charts

    def reset_memory(self):
        """Clear conversation memory"""
        self.agent.messages = []

    @property
    def messages(self):
        """Access to conversation history"""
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
