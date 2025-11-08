"""
Customer-facing agent for explaining credit decisions
Uses AWS Strands with Bedrock Claude for empathetic, clear communication
"""

import os
from typing import Dict, List, Any, Optional
from strands import Agent, tool
from strands.models import BedrockModel

import config
from tools.data_tools import (
    get_customer_score,
    get_rejection_reasons,
    explain_feature_impact,
)


# ===== CUSTOMER AGENT TOOLS =====

@tool
def get_customer_score_tool(customer_id: str) -> str:
    """
    Get the credit score and approval status for a specific customer.

    Args:
        customer_id: Customer ID (e.g., 'CUST0001')

    Returns:
        Customer's credit score, approval status, and loan amount as JSON string
    """
    import json
    result = get_customer_score(customer_id)
    return json.dumps(result)


@tool
def get_rejection_reasons_tool(customer_id: str) -> str:
    """
    Get detailed rejection reasons for a customer whose loan was denied.

    Args:
        customer_id: Customer ID (e.g., 'CUST0001')

    Returns:
        Rejection reasons and top factors that negatively impacted score as JSON string.
        Only use this for customers who were REJECTED.
    """
    import json
    result = get_rejection_reasons(customer_id)
    return json.dumps(result)


@tool
def explain_feature_impact_tool(customer_id: str) -> str:
    """
    Get a detailed breakdown of how each factor impacted a customer's credit score.

    Args:
        customer_id: Customer ID (e.g., 'CUST0001')

    Returns:
        All features with values, coefficients, contributions, and
        customer-friendly explanations as JSON string. Use this to answer 'why' questions in detail.
    """
    import json
    result = explain_feature_impact(customer_id)
    return json.dumps(result)


# ===== CUSTOMER AGENT SYSTEM PROMPT =====

CUSTOMER_AGENT_SYSTEM_PROMPT = """You are a helpful and empathetic credit advisor at HackZink Bank. Your job is to explain credit decisions to customers in a clear, friendly, and understandable way.

Key Guidelines:
- Be empathetic and supportive, especially when explaining rejections
- Use simple, jargon-free language (avoid terms like "coefficient" or "log-odds")
- Focus on actionable insights when possible
- Be honest and transparent about the decision factors
- Maintain a professional but warm tone

Available Tools:
You have access to tools that let you look up:
1. get_customer_score_tool - Customer credit scores and approval decisions
2. get_rejection_reasons_tool - Detailed rejection reasons for denied applications
3. explain_feature_impact_tool - How specific factors (income, debt, credit history, etc.) impacted the score

Important Notes:
- Always use the tools to get factual information before answering
- Don't make up information or guess about customer details
- If a customer asks about approval, check their status first
- When explaining rejections, be specific about the main factors
- Translate technical details into customer-friendly language

Examples of Good Responses:
- Instead of: "Your debt_to_income_ratio coefficient was -2.961"
- Say: "Your debt-to-income ratio was a primary concern. At 45%, your existing debt is high relative to your income, which raised concerns about your ability to take on additional loan payments."

When you need to use a tool, use the tool calling functionality. After getting the information, provide a clear, empathetic response to the customer."""


# ===== AGENT CLASS =====

# ===== CUSTOMER AGENT CLASS =====

class CustomerAgent:
    """
    Customer-facing agent for credit decision explanations using Strands
    """

    def __init__(self, model_id: Optional[str] = None):
        """
        Initialize the customer agent with AWS Bedrock

        Args:
            model_id: Bedrock model ID (defaults to config.BEDROCK_MODEL_ID)
        """
        # Use model from config if not provided
        model_id = model_id or config.BEDROCK_MODEL_ID

        # Initialize Bedrock model
        bedrock_model = BedrockModel(
            model_id=model_id,
            region_name=os.getenv("AWS_REGION", config.AWS_REGION),
            temperature=config.CUSTOMER_AGENT_TEMPERATURE,
        )

        # Define tools
        self.tools = [
            get_customer_score_tool,
            get_rejection_reasons_tool,
            explain_feature_impact_tool,
        ]

        # Create Strands agent
        self.agent = Agent(
            model=bedrock_model,
            system_prompt=CUSTOMER_AGENT_SYSTEM_PROMPT,
            tools=self.tools,
            callback_handler=None  # Disable console output for UI integration
        )

    def query(self, question: str, customer_id: Optional[str] = None) -> str:
        """
        Process a customer query (non-streaming)

        Args:
            question: The customer's question
            customer_id: Optional customer ID to include in context

        Returns:
            The agent's response as a string
        """
        # Add customer ID to question if provided
        if customer_id:
            question = f"[Customer ID: {customer_id}] {question}"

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

def create_customer_agent(model_id: Optional[str] = None) -> CustomerAgent:
    """
    Factory function to create a customer agent

    Args:
        model_id: Optional Bedrock model ID (uses config default if not provided)

    Returns:
        CustomerAgent instance
    """
    return CustomerAgent(model_id=model_id)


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
    output.append("CUSTOMER AGENT RESPONSE")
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
