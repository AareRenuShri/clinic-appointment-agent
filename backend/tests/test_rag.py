from app.agent.language import detect_language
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


def test_rag_multilingual_retrieves_relevant_faq_chunks(db_session):
    cases = [
        ("శనివారం క్లినిక్ పనివేళలు ఏమిటి?", "te", "faq_hours"),
        ("అపాయింట్‌మెంట్ రద్దు విధానం ఏమిటి?", "te", "faq_cancellation"),
        ("शनिवार को क्लिनिक के खुलने का समय क्या है?", "hi", "faq_hours"),
        ("पार्किंग कहाँ है और क्या इसे वैलिडेट किया जाता है?", "hi", "faq_parking"),
    ]
    for query, expected_lang, expected_id in cases:
        assert detect_language(query) == expected_lang
        results = search_faqs(db_session, query=query, top_k=3)
        assert results, f"No results returned for query: {query}"
        ids = [r.id for r in results]
        assert expected_id in ids, f"Expected {expected_id} in {ids} for query '{query}'"
        assert results[0].language == expected_lang
