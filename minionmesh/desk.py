"""MinionMesh pipeline: Coordinator -> Researcher -> Critic -> Coordinator.

The three agents are OpenMinion ``Agent`` objects configured from the
project-local ``openminion/agents.json`` (Ollama provider, local model).
Researcher and Critic are created with the SDK's ``subagent()`` helper as
delegated children of the Coordinator, so the run exercises OpenMinion's
delegation/lineage machinery, not just three independent prompts.

Usage:
    python -m minionmesh.desk "Your research question"
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from openminion import Agent, subagent

from .tools import list_sources, read_source

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "openminion" / ".openminion" / "agents.json"

DEFAULT_QUESTION = (
    "How did the modern bicycle emerge, why is it stable and efficient, "
    "and which popular claims about bicycles should be treated with caution?"
)

RESEARCHER_INSTRUCTIONS = (
    "You are the Researcher in a small research desk. You MUST use your tools "
    "to read the corpus before answering: first call list_sources, then call "
    "read_source for 01_origins.md, 02_physics.md and 03_city_use.md. "
    "Then answer with: (1) a numbered list of factual claims, one claim per "
    "line, each ending with the source file name in brackets, e.g. "
    "'1. Karl Drais demonstrated a pedal-less two-wheeler in 1817 "
    "[01_origins.md]'; give 8-10 claims. (2) a short paragraph headed "
    "'SUMMARY:' summarising the answer to the question. Do not invent facts "
    "that are not in the sources."
)

CRITIC_INSTRUCTIONS = (
    "You are the Critic in a small research desk. You check claims against "
    "the corpus. Use read_source to re-read any source you need, including "
    "04_common_claims.md. For each claim you are given, output one line: "
    "'CLAIM <n>: SUPPORTED' or 'CLAIM <n>: UNSUPPORTED' or "
    "'CLAIM <n>: CONTRADICTED' followed by a one-sentence reason naming the "
    "source file you relied on. Also check the five popular claims A-E in "
    "04_common_claims.md against sources 01-03 and output 'POPULAR A:' ... "
    "'POPULAR E:' lines in the same format. Be strict: a claim is only "
    "SUPPORTED if a source in 01-03 actually states it."
)

COORDINATOR_INSTRUCTIONS = (
    "You are the Coordinator of a small research desk. You merge a "
    "Researcher's findings and a Critic's verdicts into a final brief. "
    "Only keep claims the Critic marked SUPPORTED. Mention every popular "
    "claim the Critic marked UNSUPPORTED or CONTRADICTED in a 'Treat with "
    "caution' section. Write clean Markdown with a title, a short intro, "
    "bullet points for the findings, and the caution section."
)


def _log(section: str, text: str) -> None:
    print(f"\n===== {section} =====\n{text}", flush=True)


def run_desk(question: str) -> str:
    started = time.time()
    _log("QUESTION", question)

    coordinator = Agent(
        instructions=COORDINATOR_INSTRUCTIONS,
        config_path=str(CONFIG_PATH),
        agent_id="coordinator",
        name="coordinator",
        session_id="minionmesh-coordinator",
    )

    researcher = subagent(
        coordinator,
        instructions=RESEARCHER_INSTRUCTIONS,
        tools=[list_sources, read_source],
        name="researcher",
        timeout_seconds=1800,
    )
    t0 = time.time()
    research = researcher.run(
        f"Research question: {question}\n"
        "Read the corpus with your tools, then produce the claims list and SUMMARY."
    )
    _log(f"RESEARCHER (session={research.session_id}, {time.time()-t0:.0f}s)",
         research.text)

    critic = subagent(
        coordinator,
        instructions=CRITIC_INSTRUCTIONS,
        tools=[list_sources, read_source],
        name="critic",
        timeout_seconds=1800,
    )
    t0 = time.time()
    verdicts = critic.run(
        "Check these claims from the Researcher:\n\n"
        f"{research.text}\n\n"
        "Also check popular claims A-E from 04_common_claims.md."
    )
    _log(f"CRITIC (session={verdicts.session_id}, {time.time()-t0:.0f}s)",
         verdicts.text)

    t0 = time.time()
    brief_result = coordinator.run(
        "Write the final research brief from these materials.\n\n"
        f"RESEARCHER OUTPUT:\n{research.text}\n\n"
        f"CRITIC VERDICTS:\n{verdicts.text}\n\n"
        f"The brief answers this question: {question}"
    )
    _log(f"COORDINATOR BRIEF (session={brief_result.session_id}, {time.time()-t0:.0f}s)",
         brief_result.text)

    # Session-continuity probe: same Coordinator session, follow-up question
    # that can only be answered from the conversation above.
    t0 = time.time()
    follow = coordinator.run(
        "From our work above: which popular claims (letters) did the Critic "
        "mark as UNSUPPORTED or CONTRADICTED? Answer with just the letters "
        "and one word each."
    )
    _log(f"COORDINATOR FOLLOW-UP, SAME SESSION ({time.time()-t0:.0f}s)", follow.text)

    out_dir = PROJECT_ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    brief_path = out_dir / "brief.md"
    brief_path.write_text(brief_result.text, encoding="utf-8")
    _log("DONE", f"Brief written to {brief_path} in {time.time()-started:.0f}s total.")
    return brief_result.text


def main(argv: list[str]) -> int:
    question = " ".join(argv[1:]).strip() or DEFAULT_QUESTION
    run_desk(question)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
