
from __future__ import annotations

import operator
import os
from typing import Annotated, List, Literal, Optional, TypedDict

import requests
from bs4 import BeautifulSoup
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END


# ---------------------------------------------------------------------------
# 0. Model config
# ---------------------------------------------------------------------------
BACKEND = "groq"  # "groq" or "ollama"

if BACKEND == "groq":
    from langchain_groq import ChatGroq

    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            "Set GROQ_API_KEY first — get a free key at "
            "https://console.groq.com/keys, then: export GROQ_API_KEY=gsk_..."
        )
    MODEL_NAME = "llama-3.3-70b-versatile"
    llm = ChatGroq(model=MODEL_NAME, temperature=0.4)
    grounding_llm = ChatGroq(model=MODEL_NAME, temperature=0)
else:
    from langchain_ollama import ChatOllama

    MODEL_NAME = "llama3.1"
    llm = ChatOllama(model=MODEL_NAME, temperature=0.4)
    grounding_llm = ChatOllama(model=MODEL_NAME, temperature=0)


def invoke_with_retry(chain, payload, attempts: int = 2):
    last_error = None
    for i in range(attempts):
        try:
            return chain.invoke(payload)
        except Exception as e:
            last_error = e
    raise RuntimeError(f"Model call failed after {attempts} attempts: {last_error}")


# ---------------------------------------------------------------------------
# 1. State
# ---------------------------------------------------------------------------

class NewsState(TypedDict):
    source: str
    article_text: str
    headline_guess: str
    frame_a_label: str
    frame_b_label: str
    side_a: str
    side_b: str
    side_a_grounded: bool
    side_b_grounded: bool
    grounding_notes: str
    revise_target: Literal["a", "b", "none"]
    revision_count: int
    max_revisions: int
    synthesis: str
    attempt_log: Annotated[List[dict], operator.add]


# ---------------------------------------------------------------------------
# 2. Article ingestion
# ---------------------------------------------------------------------------

def fetch_article_text(source: str, max_chars: int = 10000) -> str:
    if not source.strip().startswith("http"):
        return source.strip()[:max_chars]

    last_error = None
    for attempt in range(2):
        try:
            resp = requests.get(
                source, timeout=10, headers={"User-Agent": "Mozilla/5.0"}
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.extract()
            text = soup.get_text(separator=" ", strip=True)
            if len(text) < 200:
                raise ValueError("Fetched page had almost no readable text (likely paywalled or JS-rendered).")
            return text[:max_chars]
        except Exception as e:
            last_error = e
    raise RuntimeError(
        f"Could not fetch article from {source} ({last_error}). "
        f"Paste the article text directly instead — it works the same way."
    )


def fetch_article_node(state: NewsState) -> dict:
    text = fetch_article_text(state["source"])
    return {
        "article_text": text,
        "attempt_log": [{"step": "fetch_article", "chars": len(text)}],
    }


# ---------------------------------------------------------------------------
# 3. Identify the 2 legitimate frames on the story
# ---------------------------------------------------------------------------

class FramesResult(BaseModel):
    headline_guess: str = Field(description="A short neutral restatement of what the article is about.")
    frame_a_label: str = Field(description="Short label for the first legitimate perspective, e.g. 'Economic growth concerns'.")
    frame_b_label: str = Field(description="Short label for the second legitimate perspective, e.g. 'Public health priorities'.")


FRAMES_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a neutral news analyst. Given an article, identify the "
            "TWO most legitimate, good-faith perspectives someone could take "
            "on the story -- not a strawman vs. a strawman, but the two "
            "real camps that thoughtful, informed people actually land in. "
            "Avoid inventing a controversy the article doesn't support.",
        ),
        ("human", "Article:\n{article}\n\nIdentify the two frames."),
    ]
)


def identify_frames_node(state: NewsState) -> dict:
    structured = llm.with_structured_output(FramesResult)
    result: FramesResult = invoke_with_retry(FRAMES_PROMPT | structured, {"article": state["article_text"]})
    return {
        "headline_guess": result.headline_guess,
        "frame_a_label": result.frame_a_label,
        "frame_b_label": result.frame_b_label,
        "attempt_log": [
            {
                "step": "identify_frames",
                "frame_a": result.frame_a_label,
                "frame_b": result.frame_b_label,
            }
        ],
    }


# ---------------------------------------------------------------------------
# 4. Advocate agents -- steelman each side, grounded only in the article
# ---------------------------------------------------------------------------

ADVOCATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a sharp, honest advocate building the strongest possible "
            "case for the '{frame_label}' perspective on this story. Rules:\n"
            "- Use ONLY facts stated in the article. Do not invent statistics, "
            "quotes, or events.\n"
            "- Be persuasive but intellectually honest -- no strawmanning the "
            "other side, no emotional manipulation.\n"
            "- If the article doesn't give you much to work with for this "
            "frame, say so honestly rather than padding with speculation.\n"
            "- Write 3 short paragraphs (roughly 250-350 words total):\n"
            "  1. THE CORE ARGUMENT -- state the strongest version of this "
            "position plainly.\n"
            "  2. SUPPORTING EVIDENCE -- walk through the specific facts, "
            "figures, or statements from the article that back it up, and "
            "explain WHY each one matters to this case, not just what it says.\n"
            "  3. WHY THIS MATTERS -- the stakes or consequences this "
            "perspective is concerned about, still grounded in the article.\n"
            "- Do not repeat the same fact in multiple paragraphs unless "
            "you're using it differently each time.",
        ),
        ("human", "Article:\n{article}\n\nBuild the case for: {frame_label}"),
    ]
)


def advocate_a_node(state: NewsState) -> dict:
    result = invoke_with_retry(
        ADVOCATE_PROMPT | llm,
        {"article": state["article_text"], "frame_label": state["frame_a_label"]},
    )
    return {
        "side_a": result.content,
        "attempt_log": [{"step": "advocate_a", "text": result.content}],
    }


def advocate_b_node(state: NewsState) -> dict:
    result = invoke_with_retry(
        ADVOCATE_PROMPT | llm,
        {"article": state["article_text"], "frame_label": state["frame_b_label"]},
    )
    return {
        "side_b": result.content,
        "attempt_log": [{"step": "advocate_b", "text": result.content}],
    }


def revise_advocate_node(state: NewsState) -> dict:
    target = state["revise_target"]
    label = state["frame_a_label"] if target == "a" else state["frame_b_label"]
    fix_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Your previous argument included claims not supported by the "
                "article. Rewrite it using ONLY what the article actually "
                "says. Issue flagged: {issue}",
            ),
            ("human", "Article:\n{article}\n\nRebuild the case for: {frame_label}"),
        ]
    )
    result = invoke_with_retry(
        fix_prompt | llm,
        {
            "article": state["article_text"],
            "frame_label": label,
            "issue": state["grounding_notes"],
        },
    )
    update = {"attempt_log": [{"step": f"revise_{target}", "text": result.content}]}
    update["side_a" if target == "a" else "side_b"] = result.content
    return {**update, "revision_count": state["revision_count"] + 1}


# ---------------------------------------------------------------------------
# 5. Grounding check -- same self-healing pattern as the RAG project
# ---------------------------------------------------------------------------

class GroundingResult(BaseModel):
    side_a_grounded: bool = Field(description="True if every claim in side A is supported by the article.")
    side_b_grounded: bool = Field(description="True if every claim in side B is supported by the article.")
    notes: str = Field(description="If either side is ungrounded, briefly say which claim isn't supported.")


GROUNDING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict fact-checker. Check whether each argument below "
            "only uses claims actually present in the article. Flag any "
            "invented statistic, quote, or event.",
        ),
        (
            "human",
            "Article:\n{article}\n\nSide A argument:\n{side_a}\n\n"
            "Side B argument:\n{side_b}\n\nCheck both for grounding.",
        ),
    ]
)


def ground_check_node(state: NewsState) -> dict:
    structured = grounding_llm.with_structured_output(GroundingResult)
    result: GroundingResult = invoke_with_retry(
        GROUNDING_PROMPT | structured,
        {
            "article": state["article_text"],
            "side_a": state["side_a"],
            "side_b": state["side_b"],
        },
    )
    if not result.side_a_grounded:
        target = "a"
    elif not result.side_b_grounded:
        target = "b"
    else:
        target = "none"

    return {
        "side_a_grounded": result.side_a_grounded,
        "side_b_grounded": result.side_b_grounded,
        "grounding_notes": result.notes,
        "revise_target": target,
        "attempt_log": [
            {
                "step": "ground_check",
                "side_a_grounded": result.side_a_grounded,
                "side_b_grounded": result.side_b_grounded,
                "notes": result.notes,
            }
        ],
    }


def route_after_ground_check(state: NewsState) -> Literal["revise", "synthesize"]:
    if state["revise_target"] != "none" and state["revision_count"] < state["max_revisions"]:
        return "revise"
    return "synthesize"


# ---------------------------------------------------------------------------
# 6. Synthesizer -- where do they actually agree/disagree, what's unresolved
# ---------------------------------------------------------------------------

SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You help readers form their own informed opinion. Given two "
            "grounded, in-depth perspectives on a news story, produce:\n"
            "1. POINTS OF AGREEMENT -- where both sides don't actually "
            "dispute the facts. Be specific, not generic.\n"
            "2. THE REAL DISAGREEMENT -- the actual crux, stated precisely. "
            "Explain WHY the two sides land differently on the same facts -- "
            "what underlying value or priority is driving the split.\n"
            "3. WHAT EACH SIDE IS UNDERWEIGHTING -- for each side, name one "
            "thing the other side raises that it doesn't adequately address.\n"
            "4. OPEN QUESTIONS -- what more information would help someone "
            "decide.\n"
            "Do not take a side yourself. Write roughly 200-300 words total.",
        ),
        (
            "human",
            "Story: {headline}\n\n"
            "{frame_a_label}:\n{side_a}\n\n"
            "{frame_b_label}:\n{side_b}",
        ),
    ]
)


def synthesize_node(state: NewsState) -> dict:
    result = invoke_with_retry(
        SYNTHESIS_PROMPT | llm,
        {
            "headline": state["headline_guess"],
            "frame_a_label": state["frame_a_label"],
            "side_a": state["side_a"],
            "frame_b_label": state["frame_b_label"],
            "side_b": state["side_b"],
        },
    )
    return {
        "synthesis": result.content,
        "attempt_log": [{"step": "synthesize", "text": result.content}],
    }

# ---------------------------------------------------------------------------
# 6b. Follow-up Q&A -- grounded in the article + both perspectives already built
# ---------------------------------------------------------------------------

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are answering follow-up questions about a news story you've "
            "already analyzed from two perspectives. Answer ONLY using the "
            "article text and the two perspectives already built below -- do "
            "not introduce new outside facts. If the question asks something "
            "not covered by any of this material, say so honestly rather than "
            "guessing. Keep answers focused and direct, 2-4 sentences unless "
            "the question genuinely requires more.\n\n"
            "Article:\n{article}\n\n"
            "{frame_a_label}:\n{side_a}\n\n"
            "{frame_b_label}:\n{side_b}\n\n"
            "Synthesis:\n{synthesis}",
        ),
        ("human", "{question}"),
    ]
)


def answer_question(state: dict, question: str) -> str:
    result = invoke_with_retry(
        QA_PROMPT | llm,
        {
            "article": state["article_text"],
            "frame_a_label": state["frame_a_label"],
            "side_a": state["side_a"],
            "frame_b_label": state["frame_b_label"],
            "side_b": state["side_b"],
            "synthesis": state["synthesis"],
            "question": question,
        },
    )
    return result.content


def qa_loop(state: dict) -> None:
    print("\n💬 Ask a follow-up question about this story (or press Enter to skip):")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in ("done", "exit", "quit"):
            break
        answer = answer_question(state, question)
        print(f"\n🤖 {answer}\n")


# ---------------------------------------------------------------------------
# 7. Graph
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(NewsState)

    graph.add_node("fetch_article", fetch_article_node)
    graph.add_node("identify_frames", identify_frames_node)
    graph.add_node("advocate_a", advocate_a_node)
    graph.add_node("advocate_b", advocate_b_node)
    graph.add_node("ground_check", ground_check_node)
    graph.add_node("revise", revise_advocate_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("fetch_article")
    graph.add_edge("fetch_article", "identify_frames")
    graph.add_edge("identify_frames", "advocate_a")
    graph.add_edge("advocate_a", "advocate_b")
    graph.add_edge("advocate_b", "ground_check")

    graph.add_conditional_edges(
        "ground_check",
        route_after_ground_check,
        {"revise": "revise", "synthesize": "synthesize"},
    )
    graph.add_edge("revise", "ground_check")
    graph.add_edge("synthesize", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# 8. Run
# ---------------------------------------------------------------------------

def _box(title: str) -> str:
    line = "═" * 70
    return f"\n{line}\n{title}\n{line}"


def analyze(source: str, max_revisions: int = 2, verbose: bool = True) -> dict:
    import time

    app = build_graph()
    initial_state: NewsState = {
        "source": source,
        "article_text": "",
        "headline_guess": "",
        "frame_a_label": "",
        "frame_b_label": "",
        "side_a": "",
        "side_b": "",
        "side_a_grounded": False,
        "side_b_grounded": False,
        "grounding_notes": "",
        "revise_target": "none",
        "revision_count": 0,
        "max_revisions": max_revisions,
        "synthesis": "",
        "attempt_log": [],
    }

    if verbose:
        print(_box("📰  NEWS PERSPECTIVES AGENT"))
        print("Reading article and building both sides...\n")

    start = time.time()
    try:
        final_state = app.invoke(initial_state)
    except Exception as e:
        print(f"\n❌ Something went wrong: {e}")
        print("   (Tip: check your GROQ_API_KEY and internet connection.)")
        raise
    elapsed = time.time() - start

    if verbose:
        steps = [e["step"] for e in final_state["attempt_log"]]
        print("Pipeline steps: " + " → ".join(steps))
        if any(s.startswith("revise") for s in steps):
            print("  ↳ self-correction triggered: an argument was rewritten after failing the grounding check")

        print(_box(f"STORY: {final_state['headline_guess']}"))

        print(f"\n🔵 PERSPECTIVE A — {final_state['frame_a_label']}")
        print("─" * 70)
        print(final_state["side_a"])

        print(f"\n🔴 PERSPECTIVE B — {final_state['frame_b_label']}")
        print("─" * 70)
        print(final_state["side_b"])

        print(_box("⚖️   SYNTHESIS — form your own view"))
        print(final_state["synthesis"])

        print(f"\n({elapsed:.1f}s, {len(steps)} pipeline steps, model: {MODEL_NAME})\n")

    return final_state


BACKUP_ARTICLES = {
    "zoning": """
    A city council voted 5-2 this week to approve a new zoning ordinance
    allowing multi-family housing to be built in neighborhoods previously
    zoned exclusively for single-family homes. Supporters say the change
    will ease a housing shortage that has pushed median rents up 34% over
    five years. Opponents, including several longtime residents, argued
    at the meeting that the change was rushed, that it will strain local
    schools and parking, and that residents were not given enough notice
    before the vote. The ordinance takes effect in 90 days.
    """,
    "school_phones": """
    A statewide school board voted to ban student cellphone use during
    class hours starting next semester, citing research linking phone use
    to declining test scores and rising classroom disruptions. Teachers'
    unions largely supported the policy, saying it would reduce daily
    conflict over enforcement. Some parents objected, arguing phones are
    needed to reach children during emergencies, and several students said
    the policy would not be enforced fairly across schools. The board says
    it will review the policy's impact after one year.
    """,
}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--backup":
        key = sys.argv[2] if len(sys.argv) > 2 else "zoning"
        final_state = analyze(BACKUP_ARTICLES[key])
    elif len(sys.argv) > 1:
        final_state = analyze(sys.argv[1])
    else:
        final_state = analyze(BACKUP_ARTICLES["zoning"])

    qa_loop(final_state)