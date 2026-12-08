def _login_demo(client) -> str:
    res = client.post(
        "/api/auth/login",
        json={"email": "patient@example.com", "password": "ClinicDemo123!"},
    )
    assert res.status_code == 200
    return res.json()["access_token"]


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_register_login_and_me(client):
    reg = client.post(
        "/api/auth/register",
        json={
            "email": "newpatient@example.com",
            "full_name": "Jordan Lee",
            "password": "StrongPassword1!",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "newpatient@example.com"
    assert me.json()["full_name"] == "Jordan Lee"


def test_protected_endpoints_require_jwt(client):
    assert client.get("/api/appointments").status_code == 401
    assert client.post("/api/chat", json={"message": "hello"}).status_code == 401


def test_list_doctors_and_appointments(client):
    docs = client.get("/api/doctors?specialty=Cardiology")
    assert docs.status_code == 200
    assert len(docs.json()["doctors"]) == 1
    assert docs.json()["doctors"][0]["doctor_id"] == "dr_chen"

    token = _login_demo(client)
    apts = client.get("/api/appointments", headers={"Authorization": f"Bearer {token}"})
    assert apts.status_code == 200
    assert any(a["appointment_id"] == "APT-DEMO01" for a in apts.json()["appointments"])
