"""LangGraph wiring: receive_question -> redact -> agent -> (tools | await_approval | respond)."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent import nodes
from agent.config import Settings
from agent.nodes import WRITE_TOOL, Ctx
from agent.redact import redact


class AgentState(TypedDict):
    question: str
    messages: list[dict]
    fetched: list[str]  # note IDs returned by get_note or get_transcript
    found: list[str]  # first note IDs of the latest search, which the model is told to read
    pending: list[dict]  # validated tool calls from the last model reply
    cursor: int  # index of the next pending call
    model_calls: int
    answer: str
    sources: list[str]
    error: str
    reask: bool  # approval resume value was not yes or no


def start_input(question: str) -> dict:
    """Graph input for a new run. The checkpointer saves it before any node runs, so redact here."""
    return {"question": redact(question)}


def _next_step(state: AgentState) -> str:
    if state["cursor"] >= len(state["pending"]):
        return "agent"
    if state["pending"][state["cursor"]]["name"] == WRITE_TOOL:
        return "await_approval"
    return "tools"


def _after_agent(state: AgentState) -> str:
    if state["error"]:
        return END
    if not state["pending"]:
        return "respond"
    return _next_step(state)


def _after_tools(state: AgentState) -> str:
    return _next_step(state)


def _after_approval(state: AgentState) -> str:
    if state["error"]:
        return END
    if state["reask"]:
        return "await_approval"
    return _next_step(state)


def _node(settings: Settings, client: Any, fn):
    def run(state, config):
        ctx = Ctx(settings, client, config["configurable"]["thread_id"])
        return fn(state, ctx)

    return run


def build_graph(settings: Settings, client: Any, checkpointer):
    graph = StateGraph(AgentState)
    graph.add_node("receive_question", _node(settings, client, nodes.receive_question))
    graph.add_node("redact", _node(settings, client, nodes.redact_question))
    graph.add_node("agent", _node(settings, client, nodes.agent))
    graph.add_node("tools", _node(settings, client, nodes.run_read_tool))
    graph.add_node("await_approval", _node(settings, client, nodes.await_approval))
    graph.add_node("respond", _node(settings, client, nodes.respond))

    graph.add_edge(START, "receive_question")
    graph.add_edge("receive_question", "redact")
    graph.add_edge("redact", "agent")
    graph.add_conditional_edges(
        "agent", _after_agent,
        {"tools": "tools", "await_approval": "await_approval", "respond": "respond", END: END},
    )
    graph.add_conditional_edges(
        "tools", _after_tools,
        {"tools": "tools", "await_approval": "await_approval", "agent": "agent"},
    )
    graph.add_conditional_edges(
        "await_approval", _after_approval,
        {"tools": "tools", "await_approval": "await_approval", "agent": "agent", END: END},
    )
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)
