"""LangGraph workflow that pauses for a person twice.

read report -> person confirms the values -> check -> score -> answer
                                              ^                 |
                                              '-- person adds the suggested test <-- unsure

The probability always comes from the trained model, never from a language model.
"""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .predict import LABELS, blank, predict, suggest, validate
from .report import read_report


class State(TypedDict, total=False):
    report_text: str
    use_llm: bool
    extracted: dict
    patient: dict
    skipped: list
    errors: list
    result: dict
    next_tests: list
    done: bool
    summary: str


def read(s):
    return {"extracted": read_report(s["report_text"], s.get("use_llm", False))}


def confirm(s):
    answer = interrupt({"type": "confirm", **s["extracted"]})
    return {"patient": {**(s.get("patient") or {}), **answer}}


def check(s):
    return {"errors": validate(s["patient"])}


def score(s):
    r = predict(s["patient"])
    nxt = suggest(s["patient"], skip=s.get("skipped") or []) if r["zone"] == "refer" else []
    return {"result": r, "next_tests": nxt}


def ask(s):
    """Pause for the most useful missing test. Answer {test: value}, {test: None} to skip it, or {"stop": True}."""
    answer = interrupt({"type": "ask_test", "probability": s["result"]["probability"], "tests": s["next_tests"]})
    if answer.get("stop"):
        return {"done": True}
    return {"patient": {**s["patient"], **{k: v for k, v in answer.items() if not blank(v)}},
            "skipped": (s.get("skipped") or []) + [k for k, v in answer.items() if blank(v)]}


def reject(s):
    return {"summary": "Cannot score this patient:\n" + "\n".join(f"- {e}" for e in s["errors"])}


def finish(s):
    r = s["result"]
    head = {"unlikely": "Coronary artery disease unlikely", "likely": "Coronary artery disease likely",
            "refer": "Not sure. Refer to a cardiologist"}[r["zone"]]
    lines = [f"{head} ({r['probability']:.0%})."]
    lines += [f"- {LABELS[k]}: {'raises' if v > 0 else 'lowers'} the risk" for k, v in r["reasons"][:4]]
    if r["missing"]:
        lines.append("Missing: " + ", ".join(LABELS[k] for k in r["missing"]))
    if r["stage"] == 2:
        lines.append("Uses heart scan results. That step was only tested on patients from one hospital.")
    lines.append("Research demo. A doctor must confirm any diagnosis.")
    return {"summary": "\n".join(lines)}


def build(checkpointer=None):
    g = StateGraph(State)
    for f in (read, confirm, check, score, ask, reject, finish):
        g.add_node(f.__name__, f)
    g.add_conditional_edges(START, lambda s: "read" if s.get("report_text") else "check", ["read", "check"])
    g.add_edge("read", "confirm")
    g.add_edge("confirm", "check")
    g.add_conditional_edges("check", lambda s: "reject" if s["errors"] else "score", ["reject", "score"])
    g.add_conditional_edges("score", lambda s: "ask" if s["next_tests"] else "finish", ["ask", "finish"])
    g.add_conditional_edges("ask", lambda s: "finish" if s.get("done") else "check", ["finish", "check"])
    g.add_edge("reject", END)
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
