from app.rag.retriever import search_faqs


def test_rag_retrieves_relevant_faq_chunks(db_session):
    cases = [
        ("What are the clinic opening hours?", "faq_hours"),
        ("What is the late cancellation fee?", "faq_cancellation"),
        ("Do you accept Aetna insurance?", "faq_insurance"),
        ("Where can I park my car?", "faq_parking"),
        ("How long do blood test lab results take?", "faq_labs"),
    ]
    for query, expected_id in cases:
        results = search_faqs(db_session, query=query, top_k=3)
        assert results, f"No results returned for query: {query}"
        ids = [r.id for r in results]
        assert expected_id in ids, f"Expected {expected_id} in {ids} for query '{query}'"
