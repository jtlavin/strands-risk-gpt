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

    def query(self, question: str, customer_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a customer query (non-streaming)

        Args:
            question: The customer's question
            customer_id: Optional customer ID to include in context

        Returns:
            Dictionary with answer and intermediate steps for traceability
        """
        # Add customer ID to question if provided
        if customer_id:
            question = f"[Customer ID: {customer_id}] {question}"

        # Strands handles the entire agent loop automatically!
        response = self.agent(question)

        # Extract answer from response
        answer = str(response)

        return {
            "answer": answer,
            "intermediate_steps": [],  # Strands doesn't expose this in same format
            "question": question,
        }

    async def query_stream(self, question: str, customer_id: Optional[str] = None):
        """
        Process a customer query with streaming support using Strands

        Args:
            question: The customer's question
            customer_id: Optional customer ID to include in context

        Yields:
            Chunks of the response as they're generated (compatible with Streamlit UI)
        """
        # Add customer ID to question if provided
        if customer_id:
            full_question = f"[Customer ID: {customer_id}] {question}"
        else:
            full_question = question

        # Track response data
        accumulated_response = ""
        intermediate_steps = []

        # Stream response from Strands agent
        async for event in self.agent.stream_async(full_question):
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
                    tool_args = tool_args_raw.copy()  # Make a copy to avoid modifying original
                    # Inject customer_id if missing and available
                    if customer_id and "customer_id" not in tool_args:
                        tool_args["customer_id"] = customer_id
                    valid_args = True  # Dict is valid
                elif isinstance(tool_args_raw, str):
                    # If it's a string, try to parse it as JSON
                    try:
                        import json
                        tool_args = json.loads(tool_args_raw)
                        if isinstance(tool_args, dict):
                            if customer_id and "customer_id" not in tool_args:
                                tool_args["customer_id"] = customer_id
                            valid_args = True  # Successfully parsed
                        else:
                            tool_args = tool_args_raw
                    except:
                        # If parsing fails, it's still streaming - skip this event
                        continue
                else:
                    # If empty/None, create dict with customer_id
                    tool_args = {"customer_id": customer_id} if customer_id else {}
                    valid_args = bool(tool_args)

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
