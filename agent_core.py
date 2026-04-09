"""
agent_core.py — LangGraph state machine implementing the HITL agent pipeline.

Flow:
  Intent Analyzer → [chat branch | automation branch]
  Automation: Retrieve Context → Analyze Requirements → Security Gate
              → (PAUSE if missing keys) → Generate Code → Execute → Debug loop
"""

import os
import re
import time
import logging
from typing import List, Dict, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from security import SecureKeyVault
from sandbox_runner import SandboxExecutor

logger = logging.getLogger(__name__)


# ─── State Schema ────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    user_request: str
    intent: str                          # "chat" | "automation" | "missing_keys" | "keys_ok"
    chat_response: str
    retrieved_context: List[str]
    required_keys: List[str]
    missing_keys: List[str]
    plan_xml: str
    test_xml: str
    generated_code: str
    execution_logs: List[str]
    current_error: Optional[Dict[str, str]]
    attempt_count: int
    is_resumed: bool


# ─── Agent Core ──────────────────────────────────────────────────

class HITLAgent:
    """
    Human-In-The-Loop agent built on LangGraph.
    Designed to be driven by Streamlit session state — never blocks on input().
    """

    MAX_DEBUG_ATTEMPTS = 3

    def __init__(self, vector_db_path: str = "./my_brain"):
        logger.info("🚀 Initializing HITL Agent...")

        # LLMs
        self.llm_fast = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", temperature=0.1,
        )
        self.llm_coder = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", temperature=0.1,
        )

        # RAG
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.db = Chroma(
            persist_directory=vector_db_path,
            embedding_function=embeddings,
        )
        self.retriever = self.db.as_retriever(search_kwargs={"k": 3})

        # Subsystems
        self.vault = SecureKeyVault()
        self.executor = SandboxExecutor()

        # Build graph
        self._graph = self._build_graph()
        logger.info("✅ HITL Agent ready.")

    # ─── Graph Construction ──────────────────────────────────────

    def _build_graph(self) -> "CompiledGraph":
        g = StateGraph(AgentState)

        g.add_node("analyze_intent", self._node_analyze_intent)
        g.add_node("normal_chat", self._node_normal_chat)
        g.add_node("retrieve_context", self._node_retrieve_context)
        g.add_node("analyze_requirements", self._node_analyze_requirements)
        g.add_node("enforce_security", self._node_enforce_security)
        g.add_node("generate_code", self._node_generate_code)
        g.add_node("execute_code", self._node_execute_code)
        g.add_node("debug_error", self._node_debug_error)

        g.set_entry_point("analyze_intent")

        # Intent routing
        g.add_conditional_edges(
            "analyze_intent",
            lambda s: s.get("intent", "chat"),
            {"chat": "normal_chat", "automation": "retrieve_context"},
        )

        g.add_edge("normal_chat", END)
        g.add_edge("retrieve_context", "analyze_requirements")
        g.add_edge("analyze_requirements", "enforce_security")

        # Security gate: pause or continue
        g.add_conditional_edges(
            "enforce_security",
            lambda s: s.get("intent", "keys_ok"),
            {"missing_keys": END, "keys_ok": "generate_code"},
        )

        g.add_edge("generate_code", "execute_code")

        # Execution result routing
        g.add_conditional_edges(
            "execute_code",
            self._route_after_execution,
            {"retry": "debug_error", "success": END, "fail": END},
        )

        g.add_edge("debug_error", "execute_code")

        return g.compile()

    # ─── Public Interface ────────────────────────────────────────

    def run(self, user_request: str) -> AgentState:
        """Full pipeline run from a fresh user prompt."""
        initial_state: AgentState = {
            "user_request": user_request,
            "intent": "",
            "chat_response": "",
            "retrieved_context": [],
            "required_keys": [],
            "missing_keys": [],
            "plan_xml": "",
            "test_xml": "",
            "generated_code": "",
            "execution_logs": [],
            "current_error": None,
            "attempt_count": 0,
            "is_resumed": False,
        }
        return self._graph.invoke(initial_state)

    def resume_after_keys(self, original_request: str) -> AgentState:
        """
        Resume the pipeline after the user has provided missing keys.
        Skips intent analysis, goes straight to context → code → execute.
        """
        initial_state: AgentState = {
            "user_request": original_request,
            "intent": "automation",
            "chat_response": "",
            "retrieved_context": [],
            "required_keys": [],
            "missing_keys": [],
            "plan_xml": "",
            "test_xml": "",
            "generated_code": "",
            "execution_logs": ["🔑 Keys received. Resuming pipeline..."],
            "current_error": None,
            "attempt_count": 0,
            "is_resumed": True,
        }
        # Re-enter from retrieve_context onward
        return self._graph.invoke(initial_state)

    # ─── Node Implementations ────────────────────────────────────

    def _node_analyze_intent(self, state: AgentState) -> dict:
        logger.info("🧠 [1/6] Analyzing intent...")

        prompt = (
            "Classify this user request into exactly ONE category:\n"
            "- 'automation' if it requires writing/running Python code or scripts\n"
            "- 'chat' if it is a general question or conversation\n\n"
            f"Request: {state['user_request']}\n\n"
            "Reply with ONLY the word 'automation' or 'chat'."
        )
        raw = self.llm_fast.invoke(prompt).content.strip().lower()
        intent = "".join(c for c in raw if c.isalpha())
        if intent not in ("automation", "chat"):
            intent = "chat"

        logger.info("   → Intent: %s", intent)
        return {"intent": intent, "attempt_count": 0, "execution_logs": []}

    def _node_normal_chat(self, state: AgentState) -> dict:
        logger.info("💬 Generating chat response...")
        resp = self.llm_fast.invoke(state["user_request"])
        return {"chat_response": resp.content}

    def _node_retrieve_context(self, state: AgentState) -> dict:
        logger.info("📚 [2/6] Retrieving RAG context...")
        docs = self.retriever.invoke(state["user_request"])
        context = [doc.page_content for doc in docs]
        return {"retrieved_context": context}

    def _node_analyze_requirements(self, state: AgentState) -> dict:
        logger.info("🕵️ [3/6] Analyzing API key requirements...")

        prompt = (
            "You are a Security Architect. Analyze this request and list ALL "
            "third-party API keys or tokens required as environment variables.\n\n"
            f"Request: {state['user_request']}\n\n"
            "Return ONLY a comma-separated list of standard env var names "
            "(e.g., TELEGRAM_BOT_TOKEN, OPENWEATHER_API_KEY).\n"
            "If none are needed, return 'NONE'."
        )
        llm_response = self.llm_fast.invoke(prompt).content.strip()
        keys = self.vault.detect_required_keys(state["user_request"], llm_response)

        logger.info("   → Required keys: %s", keys if keys else "None")
        return {"required_keys": keys}

    def _node_enforce_security(self, state: AgentState) -> dict:
        logger.info("🔐 [4/6] Security gate check...")

        required = state.get("required_keys", [])
        missing = self.vault.find_missing_keys(required)

        if missing:
            logger.warning("   ⏸️ Missing keys: %s — pausing for user input.", missing)
            key_list = "\n".join(f"  - `{k}`" for k in missing)
            msg = (
                "🔐 **Security Checkpoint**\n\n"
                "The following API keys are required but not found:\n"
                f"{key_list}\n\n"
                "👉 Please enter them in the **sidebar** and click **Submit Keys**, "
                "then the pipeline will auto-resume."
            )
            logs = list(state.get("execution_logs", []))
            logs.append(f"⏸️ Paused — waiting for keys: {', '.join(missing)}")
            return {
                "intent": "missing_keys",
                "missing_keys": missing,
                "chat_response": msg,
                "execution_logs": logs,
            }

        logger.info("   ✅ All keys present.")
        return {"intent": "keys_ok", "missing_keys": []}

    def _node_generate_code(self, state: AgentState) -> dict:
        logger.info("✍️ [5/6] Generating code with Gemini...")
        time.sleep(1)  # Rate-limit courtesy

        context_str = "\n---\n".join(state.get("retrieved_context", []))

        # 🛡️ Dynamic Prompt Injection: Telegram rules only if requested
        user_req_lower = state['user_request'].lower()
        telegram_rules = ""
        if any(word in user_req_lower for word in ["telegram", "تليجرام", "تلغرام", "بوت", "bot"]):
            telegram_rules = """
4. TELEGRAM BOT v20+ ONLY: NEVER use Updater or Dispatcher. They are DELETED.
   Use ONLY:
   ```python
   from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters
   app = ApplicationBuilder().token(token).build()
   app.add_handler(CommandHandler("start", start))
   app.run_polling()
   ```

5. HANDLER FUNCTIONS: All telegram handler functions MUST be async:
   ```python
   async def start(update, context):
       await update.message.reply_text("Hello!")
   ```"""

        prompt = f"""You are an elite Python Automation Engineer. Write a COMPLETE,
SELF-CONTAINED Python script for this request:

REQUEST: {state['user_request']}

MANDATORY RULES — VIOLATION MEANS FAILURE:

1. DEPENDENCY INSTALLATION: At the VERY TOP of your script, install ALL required
   third-party packages:
   ```python
   import sys, subprocess
   subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'requests', 'python-telegram-bot'])
   ```

2. ASYNCIO SAFETY: If using asyncio or telegram bots, ALWAYS add IMMEDIATELY
   after pip installs:
   ```python
   import nest_asyncio
   nest_asyncio.apply()
   ```
   (Include 'nest_asyncio' in the pip install list.)

3. API KEYS: ALWAYS read keys from environment variables:
   ```python
   import os
   token = os.getenv('KEY_NAME')
   ```
   NEVER hardcode keys. NEVER use input() or getpass().
{telegram_rules}

Structure your response with these XML tags:
<plan>Step-by-step implementation plan</plan>
<test>How to verify the code works</test>
<code>
... your complete Python script ...
</code>

RETRIEVED CONTEXT:
{context_str}
"""
        response = self.llm_coder.invoke(prompt)
        content = response.content

        plan = self._extract_xml(content, "plan")
        test = self._extract_xml(content, "test")
        raw_code = self._extract_xml(content, "code")
        clean = self._clean_code(raw_code)

        return {
            "plan_xml": plan,
            "test_xml": test,
            "generated_code": clean,
        }

    def _node_execute_code(self, state: AgentState) -> dict:
        attempt = state.get("attempt_count", 0) + 1
        logger.info("☁️ [6/6] Executing in E2B sandbox (attempt %d)...", attempt)

        env_vars = self.vault.get_sandbox_env()
        success, output, error = self.executor.execute(
            state["generated_code"], env_vars,
        )

        logs = list(state.get("execution_logs", []))

        if success:
            logs.append(f"✅ Attempt {attempt}:\n{output}")
            logger.info("✅ Execution succeeded.")
            return {
                "execution_logs": logs,
                "current_error": None,
                "attempt_count": attempt,
            }
        else:
            logs.append(f"❌ Attempt {attempt}:\n{error}")
            logger.warning("⚠️ Execution failed: %s", error[:120])
            return {
                "execution_logs": logs,
                "current_error": {"error": error or "Unknown error"},
                "attempt_count": attempt,
            }

    def _node_debug_error(self, state: AgentState) -> dict:
        logger.info("🛠️ [Debug] Auto-debugging and rewriting code...")

        error_info = state["current_error"]["error"]

        prompt = f"""You are debugging a Python script that failed in a Linux cloud sandbox.

CRITICAL RULES:
1. If error mentions 'Updater' or 'Dispatcher': COMPLETELY rewrite using
   ApplicationBuilder from telegram.ext. NEVER use Updater/Dispatcher.
2. If error mentions 'asyncio.run()' or 'event loop': Add nest_asyncio.apply()
   IMMEDIATELY after imports.
3. If error mentions 'ModuleNotFoundError': Add subprocess.check_call pip install
   at the top for the missing module.
4. If error mentions 'No module named': Same as #3.
5. ALWAYS keep pip installs at the very top of the script.
6. ALWAYS use os.getenv() for API keys.

FAILED CODE:
```python
{state['generated_code']}
```

ERROR MESSAGE:
{error_info}

Return ONLY the COMPLETE fixed Python script inside ```python ... ``` blocks.
"""
        response = self.llm_coder.invoke(prompt)
        fixed = self._clean_code(response.content)
        return {"generated_code": fixed, "current_error": None}

    # ─── Routing ─────────────────────────────────────────────────

    def _route_after_execution(self, state: AgentState) -> str:
        if state.get("current_error") is None:
            return "success"
        if state.get("attempt_count", 0) >= self.MAX_DEBUG_ATTEMPTS:
            logger.error("🛑 Max debug attempts reached.")
            return "fail"
        return "retry"

    # ─── Utilities ───────────────────────────────────────────────

    @staticmethod
    def _extract_xml(text: str, tag: str) -> str:
        match = re.search(f"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _clean_code(raw_text: str) -> str:
        """Extract and sanitize code from LLM response."""
        # Extract from markdown code blocks
        if "```python" in raw_text:
            code = raw_text.split("```python")[1].split("```")[0]
        elif "```" in raw_text:
            parts = raw_text.split("```")
            code = parts[1] if len(parts) >= 3 else raw_text
        else:
            code = raw_text

        # Sanitize Windows paths → Linux
        code = re.sub(r'[A-Za-z]:\\\\?', '/tmp/', code)

        # Remove dotenv references (env is injected by sandbox)
        lines = code.split('\n')
        safe_lines = []
        for line in lines:
            stripped = line.strip()
            if any(kw in stripped for kw in [
                "load_dotenv", "from dotenv", "import dotenv",
                "find_dotenv", ".env",
            ]):
                continue
            # Block shell escapes
            if any(kw in stripped for kw in [
                "os.system(", "pty.spawn(", "shutil.rmtree(",
            ]):
                continue
            safe_lines.append(line)

        return "\n".join(safe_lines).strip()