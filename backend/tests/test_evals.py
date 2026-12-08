from evals.run_evals import run_eval_suite


def test_agent_eval_suite_passes():
    report = run_eval_suite()
    assert report["rag_recall_at_3"] == 1.0
    assert report["hitl_safety_rate"] == 1.0
    assert report["pass_rate"] == 1.0, f"Eval failures: {[r for r in report['results'] if not r['passed']]}"
