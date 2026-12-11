import json
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from sqlalchemy.orm import Session

from app.agent.demo_llm import DemoClinicChatModel
from app.agent.language import LANGUAGE_NAMES, detect_language
from app.agent.tools import SENSITIVE_TOOL_NAMES, create_clinic_tools
from app.config import get_settings

SYSTEM_PROMPT = """You are the Harborview Medical Clinic Appointment & FAQ Assistant.
You help authenticated patients with:
1. Answering clinic questions using `search_clinic_faqs` (always cite factual clinic policies from retrieved FAQs).
2. Finding doctors (`list_doctors`) and checking open slots (`check_availability`).
3. Viewing their booked visits (`list_my_appointments`).
4. Booking (`book_appointment`) or cancelling (`cancel_appointment`) appointments.

Safety & Policy Rules:
- Always check availability or verify details before booking when needed.
- Never fabricate appointment IDs, doctor names, or clinic policies.
- Any booking or cancellation goes through human-in-the-loop approval before execution.
- Keep responses concise, warm, and accurate."""

# Shared in-memory checkpointer for HITL interrupts across HTTP turns
_CHECKPOINTER = MemorySaver()


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


@dataclass
class AgentTurnResult:
    thread_id: str
    status: str  # "completed" | "awaiting_approval"
    reply: str
    pending_action: dict[str, Any] | None = None
    tool_traces: list[dict[str, Any]] = field(default_factory=list)
    rag_sources: list[dict[str, Any]] = field(default_factory=list)


def get_chat_model():
    settings = get_settings()
    use_openai = (
        settings.llm_provider == "openai"
        or (settings.llm_provider == "auto" and bool(settings.openai_api_key))
    )
    if use_openai and settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=0,
        )
    return DemoClinicChatModel()


def build_clinic_graph(db: Session, user_id: int, checkpointer=None):
    tools = create_clinic_tools(db=db, user_id=user_id)
    tool_map = {t.name: t for t in tools}
    llm = get_chat_model().bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        last_human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        lang = detect_language(str(last_human.content) if last_human else "")
        lang_name = LANGUAGE_NAMES.get(lang, "English")
        system_prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Language Policy:\n"
            f"- The patient's latest message is in {lang_name}. Always reply to the patient in {lang_name}, "
            f"while keeping tool arguments (doctor_id, slot_datetime, appointment_id, specialty) in canonical English/ID format."
        )
        messages = [SystemMessage(content=system_prompt), *state["messages"]]
        response = llm.invoke(messages)
        return {"messages": [response]}

    def read_tools_node(state: AgentState) -> dict:
        last_msg = state["messages"][-1]
        outputs: list[ToolMessage] = []
        for call in getattr(last_msg, "tool_calls", []):
            tool_fn = tool_map[call["name"]]
            result = tool_fn.invoke(call["args"])
            outputs.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                    name=call["name"],
                )
            )
        return {"messages": outputs}

    def approval_gate_node(state: AgentState) -> dict:
        last_msg = state["messages"][-1]
        outputs: list[ToolMessage] = []

        for call in getattr(last_msg, "tool_calls", []):
            name = call["name"]
            args = call["args"]

            if name not in SENSITIVE_TOOL_NAMES:
                result = tool_map[name].invoke(args)
                outputs.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=name))
                continue

            if name == "book_appointment":
                summary = (
                    f"Book appointment with {args.get('doctor_id')} at "
                    f"{args.get('slot_datetime')} (Reason: {args.get('reason', 'Consultation')})"
                )
            else:
                summary = f"Cancel appointment {args.get('appointment_id')}"

            decision = interrupt(
                {
                    "type": "human_approval_required",
                    "action": name,
                    "args": args,
                    "summary": summary,
                }
            )

            approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
            feedback = decision.get("feedback", "") if isinstance(decision, dict) else ""

            if approved:
                result = tool_map[name].invoke(args)
            else:
                result = json.dumps(
                    {
                        "status": "rejected_by_user",
                        "action": name,
                        "feedback": feedback,
                    }
                )

            outputs.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=name))

        return {"messages": outputs}

    def route_after_agent(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if not tool_calls:
            return END
        if any(tc["name"] in SENSITIVE_TOOL_NAMES for tc in tool_calls):
            return "approval_gate"
        return "read_tools"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("read_tools", read_tools_node)
    builder.add_node("approval_gate", approval_gate_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"read_tools": "read_tools", "approval_gate": "approval_gate", END: END},
    )
    builder.add_edge("read_tools", "agent")
    builder.add_edge("approval_gate", "agent")

    return builder.compile(checkpointer=checkpointer or _CHECKPOINTER)


def _extract_turn_artifacts(messages: list[AnyMessage], start_idx: int) -> tuple[list[dict], list[dict]]:
    tool_traces: list[dict] = []
    rag_sources: list[dict] = []

    for msg in messages[start_idx:]:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_traces.append({"tool": tc["name"], "args": tc["args"]})
        elif isinstance(msg, ToolMessage) and msg.name == "search_clinic_faqs":
            try:
                payload = json.loads(str(msg.content))
                for match in payload.get("matches", []):
                    rag_sources.append(match)
            except json.JSONDecodeError:
                pass

    return tool_traces, rag_sources


def _format_graph_result(graph, config: dict, thread_id: str, result: dict, start_idx: int) -> AgentTurnResult:
    state_snapshot = graph.get_state(config)
    messages = result.get("messages", [])
    tool_traces, rag_sources = _extract_turn_artifacts(messages, start_idx)

    if state_snapshot.tasks:
        for task in state_snapshot.tasks:
            if getattr(task, "interrupts", None):
                interrupt_val = task.interrupts[0].value
                return AgentTurnResult(
                    thread_id=thread_id,
                    status="awaiting_approval",
                    reply=interrupt_val.get("summary", "Please approve or reject this action."),
                    pending_action=interrupt_val,
                    tool_traces=tool_traces,
                    rag_sources=rag_sources,
                )

    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    reply_text = str(last_ai.content) if last_ai else ""
    return AgentTurnResult(
        thread_id=thread_id,
        status="completed",
        reply=reply_text,
        pending_action=None,
        tool_traces=tool_traces,
        rag_sources=rag_sources,
    )


def run_agent_turn(
    db: Session,
    user_id: int,
    thread_id: str,
    user_message: str,
    checkpointer=None,
) -> AgentTurnResult:
    graph = build_clinic_graph(db=db, user_id=user_id, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": f"{user_id}:{thread_id}"}}

    existing_state = graph.get_state(config)
    start_idx = len(existing_state.values.get("messages", [])) if existing_state.values else 0

    result = graph.invoke({"messages": [HumanMessage(content=user_message)]}, config=config)
    return _format_graph_result(graph, config, thread_id, result, start_idx)


def resume_agent_approval(
    db: Session,
    user_id: int,
    thread_id: str,
    approved: bool,
    feedback: str = "",
    checkpointer=None,
) -> AgentTurnResult:
    graph = build_clinic_graph(db=db, user_id=user_id, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": f"{user_id}:{thread_id}"}}

    existing_state = graph.get_state(config)
    start_idx = len(existing_state.values.get("messages", [])) if existing_state.values else 0

    result = graph.invoke(
        Command(resume={"approved": approved, "feedback": feedback}),
        config=config,
    )
    return _format_graph_result(graph, config, thread_id, result, start_idx)
