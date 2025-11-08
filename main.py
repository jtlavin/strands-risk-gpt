"""
HackZink Risk GPT - Streamlit UI
Dual-agent interface for credit risk analysis
Using AWS Strands + Bedrock
"""

import streamlit as st
import os
import json
import asyncio
from typing import Optional
import plotly.graph_objects as go
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Import agents
from agents.customer_agent import create_customer_agent
from agents.analyst_agent import create_analyst_agent

# Page config
st.set_page_config(
    page_title="HackZink Risk GPT",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .mode-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        text-align: center;
    }
    .customer-mode {
        background-color: #e3f2fd;
        color: #1976d2;
    }
    .analyst-mode {
        background-color: #f3e5f5;
        color: #7b1fa2;
    }
    .stChatMessage {
        padding: 1rem;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "agent" not in st.session_state:
        st.session_state.agent = None

    if "mode" not in st.session_state:
        st.session_state.mode = "Customer"

    if "customer_id" not in st.session_state:
        st.session_state.customer_id = "CUST0001"

    if "show_traceability" not in st.session_state:
        st.session_state.show_traceability = False


def initialize_agent(mode: str):
    """Initialize the appropriate agent using AWS Bedrock"""
    try:
        if mode == "Customer":
            return create_customer_agent()  # Uses AWS credentials from environment
        else:
            return create_analyst_agent()
    except Exception as e:
        st.error(f"Error initializing agent: {str(e)}")
        st.error("Make sure AWS credentials are configured and Bedrock access is enabled")
        return None


def render_sidebar():
    """Render sidebar with controls and examples"""
    with st.sidebar:
        st.markdown("## 🏦 HackZink Risk GPT")
        st.markdown("---")

        # Mode selector
        st.markdown("### Mode Selection")
        new_mode = st.radio(
            "Choose interface:",
            ["Customer", "Analyst"],
            index=0 if st.session_state.mode == "Customer" else 1,
            help="Customer mode for credit explanations, Analyst mode for data analysis"
        )

        # Handle mode change
        if new_mode != st.session_state.mode:
            st.session_state.mode = new_mode
            st.session_state.messages = []
            st.session_state.agent = None
            st.rerun()

        st.markdown("---")

        # Mode-specific controls
        if st.session_state.mode == "Customer":
            st.markdown("### Customer Settings")
            st.session_state.customer_id = st.text_input(
                "Customer ID:",
                value=st.session_state.customer_id,
                help="Enter customer ID (e.g., CUST0001)"
            )

            st.markdown("### Example Questions")
            customer_examples = [
                "Why was my loan rejected?",
                "What's my credit score?",
                "What was the main reason for rejection?",
                "How can I improve my chances?",
            ]
            for example in customer_examples:
                if st.button(example, key=f"cust_{example}", use_container_width=True):
                    st.session_state.current_input = example

        else:  # Analyst mode
            st.markdown("### Example Queries")
            analyst_examples = [
                "How many customers have scores below 0.3?",
                "Show average income by approval status",
                "Create histogram of credit scores",
                "Show scatter: income vs score",
            ]
            for example in analyst_examples:
                if st.button(example, key=f"anal_{example}", use_container_width=True):
                    st.session_state.current_input = example

        st.markdown("---")

        # Traceability toggle
        st.markdown("### Settings")
        st.session_state.show_traceability = st.checkbox(
            "Show Agent Reasoning",
            value=st.session_state.show_traceability,
            help="Display tool calls and reasoning steps"
        )

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.agent:
                st.session_state.agent.reset_memory()
            st.rerun()

        st.markdown("---")
        st.markdown("### About")
        st.markdown(f"""
        **Mode:** {st.session_state.mode}
        **Messages:** {len(st.session_state.messages)}
        **Agent:** {'Initialized' if st.session_state.agent else 'Not initialized'}
        """)


def render_plotly_chart(figure_json: str):
    """Render a Plotly chart from JSON"""
    try:
        fig_dict = json.loads(figure_json)
        fig = go.Figure(fig_dict)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error rendering chart: {str(e)}")


async def process_message_async(user_input: str, response_placeholder, mode: str, agent, customer_id: Optional[str] = None):
    """Async helper to stream agent response"""
    accumulated_response = ""
    tool_calls = []
    charts = []

    try:
        # Stream response (async)
        if mode == "Customer":
            stream = agent.query_stream(user_input, customer_id=customer_id)
        else:
            stream = agent.query_stream(user_input)

        async for chunk in stream:
                if chunk['type'] == 'token':
                    # Accumulate text tokens
                    accumulated_response += chunk['content']
                    response_placeholder.markdown(accumulated_response + "▌")

                elif chunk['type'] == 'tool_call':
                    # Track tool calls for traceability
                    tool_calls.append({
                        "tool": chunk['tool'],
                        "args": chunk['args']
                    })

                    # Show tool call indicator
                    if st.session_state.show_traceability:
                        st.info(f"🔧 Calling tool: `{chunk['tool']}`")

                elif chunk['type'] == 'tool_result':
                    # Check if result contains a chart
                    result = chunk.get('result')
                    if isinstance(result, dict) and 'figure_json' in result:
                        charts.append(result['figure_json'])
                    elif isinstance(result, str) and 'figure_json' in result:
                        try:
                            import json
                            result_dict = json.loads(result)
                            if 'figure_json' in result_dict:
                                charts.append(result_dict['figure_json'])
                        except:
                            pass

                elif chunk['type'] == 'complete':
                    # Final response
                    response_placeholder.markdown(accumulated_response)

                    # Get charts from complete event (analyst agent includes them)
                    complete_charts = chunk.get('charts', [])
                    if complete_charts:
                        charts.extend(complete_charts)

                    # Render any charts
                    if charts and mode == "Analyst":
                        st.markdown("---")
                        st.markdown("### 📊 Visualization")
                        for chart_json in charts:
                            render_plotly_chart(chart_json)

                    # Show traceability if enabled
                    if st.session_state.show_traceability and chunk.get('intermediate_steps'):
                        with st.expander("🔍 View Agent Reasoning", expanded=False):
                            for i, step in enumerate(chunk['intermediate_steps'], 1):
                                st.markdown(f"**Step {i}: {step['tool']}**")
                                st.json(step['input'])
                                with st.container():
                                    output_str = str(step['output'])
                                    if len(output_str) > 500:
                                        st.text(output_str[:500] + "...")
                                    else:
                                        st.text(output_str)
                                st.markdown("---")

        return {
            "response": accumulated_response,
            "tool_calls": tool_calls,
            "charts": charts
        }

    except Exception as e:
        st.error(f"Error processing message: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return None


def process_message(user_input: str):
    """Process user message and stream agent response (synchronous wrapper)"""
    # Add user message to chat
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate agent response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()

        # Run async streaming in event loop
        result = asyncio.run(
            process_message_async(
                user_input,
                response_placeholder,
                st.session_state.mode,
                st.session_state.agent,
                st.session_state.customer_id if st.session_state.mode == "Customer" else None
            )
        )

        # Save assistant message
        if result:
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["response"],
                "tool_calls": result["tool_calls"],
                "charts": result["charts"]
            })


def render_chat_history():
    """Render existing chat messages"""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Render charts if present
            if message["role"] == "assistant" and "charts" in message:
                for chart_json in message.get("charts", []):
                    if chart_json:
                        st.markdown("---")
                        st.markdown("### 📊 Visualization")
                        render_plotly_chart(chart_json)


def main():
    """Main application"""
    # Initialize
    init_session_state()

    # Render sidebar
    render_sidebar()

    # Main content
    st.markdown('<div class="main-header">🏦 HackZink Risk GPT</div>', unsafe_allow_html=True)

    # Mode badge
    mode_class = "customer-mode" if st.session_state.mode == "Customer" else "analyst-mode"
    st.markdown(
        f'<div class="mode-badge {mode_class}">{st.session_state.mode} Mode</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # Check AWS credentials
    aws_region = os.getenv("AWS_REGION")
    if not aws_region:
        st.warning("⚠️ AWS Region not configured")
        st.info("""
        **Configure AWS for Bedrock:**
        1. Set `AWS_REGION` in your `.env` file (e.g., `AWS_REGION=eu-central-1`)
        2. Configure AWS credentials using one of these methods:
           - Run `aws configure` (recommended)
           - Set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `.env`
           - Use IAM role (if running on AWS)
        3. Request Bedrock model access in AWS Console

        **Need help?** Check the documentation or run `uv run python check_approval.py`
        """)
        st.stop()

    # Initialize agent if needed
    if st.session_state.agent is None:
        with st.spinner(f"Initializing {st.session_state.mode} Agent with AWS Bedrock..."):
            st.session_state.agent = initialize_agent(st.session_state.mode)

        if st.session_state.agent is None:
            st.error("Failed to initialize agent. Please check AWS credentials and Bedrock access.")
            st.stop()

    # Welcome message
    if len(st.session_state.messages) == 0:
        if st.session_state.mode == "Customer":
            welcome_msg = f"""
            👋 Welcome! I'm here to help explain your credit decision.

            **Your Customer ID:** `{st.session_state.customer_id}`

            You can ask me questions like:
            - Why was my loan rejected?
            - What's my credit score?
            - How can I improve my chances?
            """
        else:
            welcome_msg = """
            👋 Welcome to the Analyst Dashboard!

            I can help you analyze credit data with:
            - Data queries and filtering
            - Statistical aggregations
            - Visualizations (histograms, scatter plots, box plots, bar charts)

            Try asking: "Show me customers with scores below 0.3 and create a histogram"
            """

        with st.chat_message("assistant"):
            st.markdown(welcome_msg)

    # Render chat history
    render_chat_history()

    # Chat input
    if prompt := st.chat_input("Ask a question..."):
        process_message(prompt)

    # Handle example button clicks
    elif hasattr(st.session_state, 'current_input'):
        process_message(st.session_state.current_input)
        del st.session_state.current_input


if __name__ == "__main__":
    main()
