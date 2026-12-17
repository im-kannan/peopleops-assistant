from langchain.agents import AgentState

# ============================================================
# Custom state for Tools to be used during runtime
# ============================================================

class CustomState(AgentState):
    employee_id: str | None = None
    session_id: str | None = None


