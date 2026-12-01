"""Rule-based support-ticket routing demo implemented with LangGraph."""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


CATEGORY_KEYWORDS = {
    "billing": {
        "invoice", "bill", "billing", "charge", "payment", "refund",
        "subscription", "pricing", "price", "credit card", "transaction",
    },
    "hr": {
        "hr", "human resources", "leave", "salary", "payroll", "benefits",
        "employee", "sick leave", "paid leave", "vacation", "onboarding",
    },
    "hiring": {
        "interview", "job application", "hiring", "candidate", "recruiter",
        "job offer", "resume", "cv", "vacancy",
    },
}


class TicketState(TypedDict, total=False):
    ticket: str
    matched_categories: list[str]
    category: str
    response: str


def classify_ticket(ticket: str) -> tuple[str, list[str]]:
    """Classify by keyword matches; ambiguous and unknown tickets go to general."""
    normalized = ticket.casefold()
    matches = [
        category
        for category, keywords in CATEGORY_KEYWORDS.items()
        if any(keyword in normalized for keyword in keywords)
    ]
    category = matches[0] if len(matches) == 1 else "general"
    return category, matches


def _classify_node(state: TicketState) -> TicketState:
    category, matches = classify_ticket(state["ticket"])
    return {"category": category, "matched_categories": matches}


def _response_node(state: TicketState) -> TicketState:
    category = state["category"]
    matches = state["matched_categories"]
    if len(matches) > 1:
        response = (
            "This ticket is ambiguous because it mentions multiple teams, so "
            "it is routed to general support for review."
        )
    elif not matches:
        response = "No routing keywords matched; this ticket is routed to general support."
    else:
        response = f"This ticket is routed to the {category} team."
    return {"response": response}


_builder = StateGraph(TicketState)
_builder.add_node("classify", _classify_node)
_builder.add_node("respond", _response_node)
_builder.add_edge(START, "classify")
_builder.add_edge("classify", "respond")
_builder.add_edge("respond", END)
_ticket_graph = _builder.compile()


def route_support_ticket(ticket: str) -> TicketState:
    """Run the LangGraph workflow for one ticket and return its routing result."""
    return _ticket_graph.invoke({"ticket": ticket})
