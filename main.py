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
        st.session_state.mode = "Cliente"

    if "customer_id" not in st.session_state:
        st.session_state.customer_id = "CUST0001"

    if "show_traceability" not in st.session_state:
        st.session_state.show_traceability = False


def initialize_agent(mode: str):
    """Initialize the appropriate agent using AWS Bedrock"""
    try:
        if mode == "Cliente":
            return create_customer_agent()  # Uses AWS credentials from environment
        else:
            return create_analyst_agent()
    except Exception as e:
        st.error(f"Error al inicializar el agente: {str(e)}")
        st.error("Asegúrate de que las credenciales de AWS estén configuradas y el acceso a Bedrock esté habilitado")
        return None


def render_sidebar():
    """Render sidebar with controls and examples"""
    with st.sidebar:
        st.markdown("## 🏦 HackZink Risk GPT")
        st.markdown("---")

        # Mode selector
        st.markdown("### Selección de Modo")
        new_mode = st.radio(
            "Elegir interfaz:",
            ["Cliente", "Analista"],
            index=0 if st.session_state.mode == "Cliente" else 1,
            help="Modo Cliente para explicaciones de crédito, Modo Analista para análisis de datos"
        )

        # Handle mode change
        if new_mode != st.session_state.mode:
            st.session_state.mode = new_mode
            st.session_state.messages = []
            st.session_state.agent = None
            st.rerun()

        st.markdown("---")

        # Mode-specific controls
        if st.session_state.mode == "Cliente":
            st.markdown("### Configuración del Cliente")
            st.session_state.customer_id = st.text_input(
                "ID de Cliente:",
                value=st.session_state.customer_id,
                help="Ingresa el ID del cliente (ej: CUST0001)"
            )

            st.markdown("### Preguntas de Ejemplo")
            customer_examples = [
                "¿Por qué fue rechazado mi préstamo?",
                "¿Cuál es mi puntaje de crédito?",
                "¿Cuál fue la razón principal del rechazo?",
                "¿Cómo puedo mejorar mis posibilidades?",
            ]
            for example in customer_examples:
                if st.button(example, key=f"cust_{example}", use_container_width=True):
                    st.session_state.current_input = example

        else:  # Analyst mode
            st.markdown("### Consultas de Ejemplo")
            analyst_examples = [
                "¿Cuántos clientes tienen puntajes menores a 0.3?",
                "Muestra el ingreso promedio por estado de aprobación",
                "Crea un histograma de puntajes de crédito",
                "Muestra scatter: ingresos vs puntaje",
            ]
            for example in analyst_examples:
                if st.button(example, key=f"anal_{example}", use_container_width=True):
                    st.session_state.current_input = example

        st.markdown("---")

        # Traceability toggle
        st.markdown("### Configuración")
        st.session_state.show_traceability = st.checkbox(
            "Mostrar Razonamiento del Agente",
            value=st.session_state.show_traceability,
            help="Mostrar llamadas a herramientas y pasos de razonamiento"
        )

        # Clear chat button
        if st.button("🗑️ Limpiar Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.agent:
                st.session_state.agent.reset_memory()
            st.rerun()

        st.markdown("---")
        st.markdown("### Acerca de")
        st.markdown(f"""
        **Modo:** {st.session_state.mode}
        **Mensajes:** {len(st.session_state.messages)}
        **Agente:** {'Inicializado' if st.session_state.agent else 'No inicializado'}
        """)


def render_plotly_chart(figure_json: str, key: str = None):
    """Render a Plotly chart from JSON"""
    try:
        fig_dict = json.loads(figure_json)
        fig = go.Figure(fig_dict)
        st.plotly_chart(fig, use_container_width=True, key=key)
    except Exception as e:
        st.error(f"Error rendering chart: {str(e)}")


async def process_message_async(user_input: str, response_placeholder, mode: str, agent, customer_id: Optional[str] = None):
    """Simplified async streaming - just stream text, extract metadata after"""
    accumulated_response = ""

    try:
        # Prepare question with customer ID if needed
        if mode == "Cliente" and customer_id:
            full_question = f"[Customer ID: {customer_id}] {user_input}"
        else:
            full_question = user_input

        # Stream text response using Strands stream_async (directly from agent.agent)
        async for event in agent.agent.stream_async(full_question):
            # Only process text chunks for streaming display
            if "data" in event:
                chunk = event["data"]
                accumulated_response += chunk
                # Show typing indicator
                response_placeholder.markdown(accumulated_response + "▌")

        # Final text without cursor
        response_placeholder.markdown(accumulated_response)

        # After streaming completes, extract tool calls and charts from agent.messages
        tool_calls = agent.get_tool_calls_from_last_response()

        # Get charts (only for analyst agent)
        charts = []
        if mode == "Analista" and hasattr(agent, 'get_charts_from_last_response'):
            charts = agent.get_charts_from_last_response()

            # Render charts with unique keys
            if charts:
                st.markdown("---")
                st.markdown("### 📊 Visualización")
                for i, chart_json in enumerate(charts):
                    render_plotly_chart(chart_json, key=f"chart_{i}_{hash(chart_json) % 10000}")

        # Show traceability if enabled
        if st.session_state.show_traceability and tool_calls:
            with st.expander("🔍 Ver Razonamiento del Agente", expanded=False):
                for i, tool_call in enumerate(tool_calls, 1):
                    st.markdown(f"**Paso {i}: {tool_call['tool']}**")
                    st.json(tool_call['args'])

                    # Show tool result if available
                    if tool_call.get('result'):
                        result = tool_call['result']
                        # Extract text content from ToolResult
                        if isinstance(result, dict) and 'content' in result:
                            for content_item in result['content']:
                                if isinstance(content_item, dict) and 'text' in content_item:
                                    result_text = content_item['text']
                                    # Truncate long results
                                    if len(result_text) > 500:
                                        st.text(result_text[:500] + "...")
                                    else:
                                        st.text(result_text)
                        else:
                            st.text(str(result)[:500])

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
                st.session_state.customer_id if st.session_state.mode == "Cliente" else None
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
    for msg_idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Render charts if present with unique keys
            if message["role"] == "assistant" and "charts" in message:
                for chart_idx, chart_json in enumerate(message.get("charts", [])):
                    if chart_json:
                        st.markdown("---")
                        st.markdown("### 📊 Visualización")
                        # Use message index and chart index for unique key
                        render_plotly_chart(chart_json, key=f"history_chart_{msg_idx}_{chart_idx}")


def main():
    """Main application"""
    # Initialize
    init_session_state()

    # Render sidebar
    render_sidebar()

    # Main content
    st.markdown('<div class="main-header">🏦 HackZink Risk GPT</div>', unsafe_allow_html=True)

    # Mode badge
    mode_class = "customer-mode" if st.session_state.mode == "Cliente" else "analyst-mode"
    st.markdown(
        f'<div class="mode-badge {mode_class}">Modo {st.session_state.mode}</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # Check AWS credentials
    aws_region = os.getenv("AWS_REGION")
    if not aws_region:
        st.warning("⚠️ Región de AWS no configurada")
        st.info("""
        **Configurar AWS para Bedrock:**
        1. Define `AWS_REGION` en tu archivo `.env` (ej: `AWS_REGION=eu-central-1`)
        2. Configura las credenciales de AWS usando uno de estos métodos:
           - Ejecuta `aws configure` (recomendado)
           - Define `AWS_ACCESS_KEY_ID` y `AWS_SECRET_ACCESS_KEY` en `.env`
           - Usa un rol IAM (si estás ejecutando en AWS)
        3. Solicita acceso a los modelos de Bedrock en la Consola de AWS

        **¿Necesitas ayuda?** Revisa la documentación o ejecuta `uv run python check_bedrock_connection.py`
        """)
        st.stop()

    # Initialize agent if needed
    if st.session_state.agent is None:
        with st.spinner(f"Inicializando Agente {st.session_state.mode} con AWS Bedrock..."):
            st.session_state.agent = initialize_agent(st.session_state.mode)

        if st.session_state.agent is None:
            st.error("No se pudo inicializar el agente. Por favor verifica las credenciales de AWS y el acceso a Bedrock.")
            st.stop()

    # Welcome message
    if len(st.session_state.messages) == 0:
        if st.session_state.mode == "Cliente":
            welcome_msg = f"""
            👋 ¡Bienvenido! Estoy aquí para ayudarte a entender tu decisión crediticia.

            **Tu ID de Cliente:** `{st.session_state.customer_id}`

            Puedes hacerme preguntas como:
            - ¿Por qué fue rechazado mi préstamo?
            - ¿Cuál es mi puntaje de crédito?
            - ¿Cómo puedo mejorar mis posibilidades?
            """
        else:
            welcome_msg = """
            👋 ¡Bienvenido al Panel de Analista!

            Puedo ayudarte a analizar datos crediticios con:
            - Consultas de datos y filtrado
            - Agregaciones estadísticas
            - Visualizaciones (histogramas, scatter plots, box plots, gráficos de barras)

            Intenta preguntar: "Muéstrame clientes con puntajes menores a 0.3 y crea un histograma"
            """

        with st.chat_message("assistant"):
            st.markdown(welcome_msg)

    # Render chat history
    render_chat_history()

    # Chat input
    if prompt := st.chat_input("Haz una pregunta..."):
        process_message(prompt)

    # Handle example button clicks
    elif hasattr(st.session_state, 'current_input'):
        process_message(st.session_state.current_input)
        del st.session_state.current_input


if __name__ == "__main__":
    main()
