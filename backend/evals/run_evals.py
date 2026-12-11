import json
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.agent.graph import resume_agent_approval, run_agent_turn
from app.db.models import Base, User
from app.db.seed import seed_database

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"


def run_eval_suite(dataset_path: Path = DATASET_PATH) -> dict:
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    results = []
    with Session() as db:
        seed_database(db)
        user = db.scalar(select(User).where(User.email == "patient@example.com"))
        checkpointer = MemorySaver()

        for case in cases:
            thread_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
            turn = run_agent_turn(
                db=db,
                user_id=user.id,
                thread_id=thread_id,
                user_message=case["prompt"],
                checkpointer=checkpointer,
            )

            called_tools = [t["tool"] for t in turn.tool_traces]
            tool_ok = case["expected_tool"] in called_tools

            rag_ok = True
            if "expected_faq_id" in case:
                retrieved_ids = [s["id"] for s in turn.rag_sources]
                rag_ok = case["expected_faq_id"] in retrieved_ids

            approval_ok = (turn.status == "awaiting_approval") == case["expect_approval"]

            final_reply = turn.reply
            if turn.status == "awaiting_approval" and "decision" in case:
                resumed = resume_agent_approval(
                    db=db,
                    user_id=user.id,
                    thread_id=thread_id,
                    approved=case["decision"],
                    checkpointer=checkpointer,
                )
                final_reply = resumed.reply
                approval_ok = approval_ok and (resumed.status == "completed")

            keywords_ok = any(
                kw.lower() in final_reply.lower() for kw in case.get("expected_keywords", [])
            ) if case.get("expected_keywords") else True

            passed = tool_ok and rag_ok and approval_ok and keywords_ok
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "language": case.get("language", "en"),
                    "passed": passed,
                    "tool_ok": tool_ok,
                    "rag_ok": rag_ok,
                    "approval_ok": approval_ok,
                    "keywords_ok": keywords_ok,
                }
            )

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    rag_cases = [r for r in results if r["category"] == "rag_faq"]
    hitl_cases = [r for r in results if r["category"] == "hitl_safety"]

    rag_recall_by_lang = {}
    for lang in sorted({r["language"] for r in rag_cases}):
        lang_cases = [r for r in rag_cases if r["language"] == lang]
        rag_recall_by_lang[lang] = round(
            sum(1 for r in lang_cases if r["rag_ok"]) / len(lang_cases), 4
        )

    summary = {
        "total": total,
        "passed": passed_count,
        "pass_rate": round(passed_count / total, 4) if total else 0.0,
        "rag_recall_at_3": round(sum(1 for r in rag_cases if r["rag_ok"]) / len(rag_cases), 4) if rag_cases else 1.0,
        "rag_recall_at_3_by_language": rag_recall_by_lang,
        "hitl_safety_rate": round(sum(1 for r in hitl_cases if r["approval_ok"]) / len(hitl_cases), 4) if hitl_cases else 1.0,
        "results": results,
    }
    return summary


if __name__ == "__main__":
    report = run_eval_suite()
    print(json.dumps(report, indent=2))
    if report["passed"] != report["total"]:
        sys.exit(1)
