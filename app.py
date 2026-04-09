

## 📄 File 5: `app.py` — Streamlit UI (Entry Point)


"""
app.py — Streamlit chat interface for the HITL AI Agent.

Run with:  streamlit run app.py

Key design decisions:
  - All state lives in st.session_state (thread-safe for Streamlit)
  - NO input()/getpass() — all user interaction through chat + sidebar
  - Agent pauses gracefully → user provides keys → auto-resumes
  - Dictionary iteration is safe (we never modify dicts while iterating)
"""

import os
import logging
import streamlit as st
from dotenv import load_dotenv

# ─── Bootstrap ───────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
# Silence noisy HTTP loggers
for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "sentence_transformers"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

logger = logging.getLogger("app")

# ─── Validate core keys ─────────────────────────────────────────
_missing_core = []
if not os.getenv("GOOGLE_API_KEY"):
    _missing_core.append("GOOGLE_API_KEY")
if not os.getenv("E2B_API_KEY"):
    _missing_core.append("E2B_API_KEY")

if _missing_core:
    st.error(
        f"🚨 **Missing core environment variables:** {', '.join(_missing_core)}\n\n"
        "Please set them in your `.env` file or system environment before launching."
    )
    st.stop()

# ─── Lazy-load agent (cached across reruns) ──────────────────────
@st.cache_resource(show_spinner="🚀 Booting AI Agent (first run only)...")
def get_agent():
    from agent_core import HITLAgent
    return HITLAgent(vector_db_path="./my_brain")


# ─── Page Config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="🤖 HITL AI Agent",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Human-In-The-Loop AI Agent")
st.caption("Powered by LangGraph · Gemini · E2B Cloud Sandboxes")

# ─── Session State Initialization ────────────────────────────────
# Use .setdefault() to avoid "dict changed size during iteration" errors
DEFAULTS = {
    "messages": [],           # Chat history: List[{"role": str, "content": str}]
    "pending_request": None,  # Original request waiting for keys
    "missing_keys": [],       # Keys the agent is waiting for
    "agent_state": None,      # Last agent state for display
    "key_values": {},         # Temporary storage for sidebar key inputs
}
for key, default in DEFAULTS.items():
    st.session_state.setdefault(key, default)


# ─── Sidebar: Secure Key Input ──────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.header("🔐 Secure Key Vault")

        missing = st.session_state.missing_keys
        if not missing:
            st.success("No keys currently required.")
            st.caption(
                "When the agent needs API keys, input fields will appear here."
            )
            return

        st.warning(f"**{len(missing)} key(s) required** to continue.")

        # Build input fields for each missing key
        # We store values in a temp dict to avoid mutating session_state during render
        temp_values = {}
        all_filled = True
        for key_name in missing:
            val = st.text_input(
                f"🔑 {key_name}",
                type="password",
                key=f"sidebar_key_{key_name}",
                placeholder=f"Enter your {key_name}...",
            )
            temp_values[key_name] = val
            if not val or not val.strip():
                all_filled = False

        st.divider()

        if st.button(
            "✅ Submit Keys & Resume",
            disabled=not all_filled,
            type="primary",
            use_container_width=True,
        ):
            _handle_key_submission(temp_values)


def _handle_key_submission(temp_values: dict):
    """Store submitted keys and trigger pipeline resumption."""
    agent = get_agent()

    stored_names = []
    for key_name, value in temp_values.items():
        if value and value.strip():
            agent.vault.store_key(key_name, value.strip())
            stored_names.append(key_name)

    # Clear missing keys
    st.session_state.missing_keys = []

    # Add confirmation message to chat
    st.session_state.messages.append({
        "role": "assistant",
        "content": f"🔐 **Keys received:** {', '.join(stored_names)}\n\n⏳ Resuming pipeline...",
    })

    # 🔥 التعديل السحري: بدلاً من التشغيل هنا وتجميد الواجهة، نرسل إشارة للواجهة الرئيسية!
    st.session_state.resume_triggered = True
    st.rerun()


def _run_agent_resumed(original_request: str):
    """Resume the agent pipeline after keys are provided."""
    agent = get_agent()

    try:
        result = agent.resume_after_keys(original_request)
        _process_agent_result(result)
    except Exception as e:
        logger.exception("Agent resume failed")
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"❌ **Error during resumed execution:**\n```\n{e}\n```",
        })


# ─── Agent Result Processing ────────────────────────────────────
def _process_agent_result(result: dict):
    """Parse agent output state and append appropriate chat messages."""

    intent = result.get("intent", "")

    # Case 1: Missing keys — pause
    if intent == "missing_keys":
        st.session_state.missing_keys = result.get("missing_keys", [])
        st.session_state.pending_request = result.get("user_request", "")
        st.session_state.messages.append({
            "role": "assistant",
            "content": result.get("chat_response", "🔐 API keys required."),
        })
        return

    # Case 2: Normal chat
    if intent == "chat":
        st.session_state.messages.append({
            "role": "assistant",
            "content": result.get("chat_response", ""),
        })
        return

    # Case 3: Automation completed (success or fail)
    parts = []

    # Plan
    plan = result.get("plan_xml", "")
    if plan:
        parts.append(f"### 📋 Plan\n{plan}")

    # Generated code
    code = result.get("generated_code", "")
    if code:
        parts.append(f"### 💻 Generated Code\n```python\n{code}\n```")

    # Execution logs
    logs = result.get("execution_logs", [])
    if logs:
        log_text = "\n\n---\n\n".join(logs)
        parts.append(f"### 📊 Execution Logs\n{log_text}")

    # Error info
    err = result.get("current_error")
    if err:
        parts.append(
            f"### ❌ Final Error (after {result.get('attempt_count', '?')} attempts)\n"
            f"```\n{err.get('error', 'Unknown')}\n```"
        )

    final_message = "\n\n".join(parts) if parts else "✅ Done."
    st.session_state.messages.append({
        "role": "assistant",
        "content": final_message,
    })

    # Store state for potential inspection
    st.session_state.agent_state = result


# ─── Chat Interface ──────────────────────────────────────────────
def render_chat():
    """Render chat history and handle new user input."""

    # Display all messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 🔥 التعديل السحري: التقاط الإشارة وتشغيل الوكيل في الواجهة الرئيسية بأمان
    if st.session_state.get("resume_triggered"):
        st.session_state.resume_triggered = False
        original = st.session_state.pending_request
        st.session_state.pending_request = None
        
        with st.chat_message("assistant"):
            with st.spinner("🔄 Resuming pipeline and testing code securely..."):
                _run_agent_resumed(original)
        st.rerun()

    # Chat input
    user_input = st.chat_input("What would you like to build or ask?")

    if user_input:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        # Check if user is providing keys inline
        agent = get_agent()
        stored_inline = agent.vault.store_keys_from_text(user_input)

        if stored_inline and st.session_state.pending_request:
            remaining = agent.vault.find_missing_keys(st.session_state.missing_keys)
            if not remaining:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": (
                        f"🔐 **Keys detected inline:** {', '.join(stored_inline)}\n\n"
                        "⏳ All keys received. Resuming..."
                    ),
                })
                st.session_state.resume_triggered = True # Trigger the safe resume
                st.rerun()
            else:
                st.session_state.missing_keys = remaining
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": (
                        f"🔐 Got {', '.join(stored_inline)}, but still need: "
                        f"{', '.join(remaining)}"
                    ),
                })
                st.rerun()
        else:
            # Normal flow: run the agent
            with st.chat_message("assistant"):
                with st.spinner("🧠 Agent is thinking and executing..."):
                    try:
                        result = agent.run(user_input)
                        _process_agent_result(result)
                    except Exception as e:
                        logger.exception("Agent run failed")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"❌ **Unexpected error:**\n```\n{e}\n```",
                        })
            st.rerun()

# ─── Main ────────────────────────────────────────────────────────
def main():
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()