def _auth_headers(client) -> dict[str, str]:
    res = client.post(
        "/api/auth/login",
        json={"email": "patient@example.com", "password": "ClinicDemo123!"},
    )
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_agent_faq_uses_rag_without_approval(client):
    headers = _auth_headers(client)
    res = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "What is your cancellation policy?"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert data["pending_action"] is None
    assert any(t["tool"] == "search_clinic_faqs" for t in data["tool_traces"])
    assert any(s["id"] == "faq_cancellation" for s in data["rag_sources"])
    assert "24 hours" in data["reply"]


def test_agent_booking_requires_approval_and_respects_rejection(client):
    headers = _auth_headers(client)

    before_count = len(client.get("/api/appointments", headers=headers).json()["appointments"])

    chat_res = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "Book an appointment with dr_chen on 2026-12-09T09:00"},
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["status"] == "awaiting_approval"
    assert body["pending_action"]["action"] == "book_appointment"

    # While awaiting approval, no appointment should be created yet
    mid_count = len(client.get("/api/appointments", headers=headers).json()["appointments"])
    assert mid_count == before_count

    # Reject the action
    reject_res = client.post(
        "/api/chat/approve",
        headers=headers,
        json={"thread_id": body["thread_id"], "approved": False, "feedback": "Wrong time"},
    )
    assert reject_res.status_code == 200
    assert reject_res.json()["status"] == "completed"
    assert "did not proceed" in reject_res.json()["reply"].lower()

    after_count = len(client.get("/api/appointments", headers=headers).json()["appointments"])
    assert after_count == before_count


def test_agent_booking_and_cancellation_with_approval(client):
    headers = _auth_headers(client)

    # 1. Book with approval
    chat_res = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "Book an appointment with dr_chen on 2026-12-09T10:30"},
    )
    body = chat_res.json()
    assert body["status"] == "awaiting_approval"

    approve_res = client.post(
        "/api/chat/approve",
        headers=headers,
        json={"thread_id": body["thread_id"], "approved": True},
    )
    assert approve_res.status_code == 200
    assert approve_res.json()["status"] == "completed"
    assert "confirmed" in approve_res.json()["reply"].lower()

    apts = client.get("/api/appointments", headers=headers).json()["appointments"]
    new_apt = next((a for a in apts if a["slot_datetime"] == "2026-12-09T10:30"), None)
    assert new_apt is not None

    # 2. Cancel with approval
    cancel_chat = client.post(
        "/api/chat",
        headers=headers,
        json={"message": f"Cancel my appointment {new_apt['appointment_id']}"},
    )
    cancel_body = cancel_chat.json()
    assert cancel_body["status"] == "awaiting_approval"
    assert cancel_body["pending_action"]["action"] == "cancel_appointment"

    cancel_approve = client.post(
        "/api/chat/approve",
        headers=headers,
        json={"thread_id": cancel_body["thread_id"], "approved": True},
    )
    assert cancel_approve.status_code == 200
    assert "cancelled" in cancel_approve.json()["reply"].lower()

    apts_after = client.get("/api/appointments", headers=headers).json()["appointments"]
    assert all(a["appointment_id"] != new_apt["appointment_id"] for a in apts_after)
