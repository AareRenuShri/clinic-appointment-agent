from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Appointment, Doctor, User
from app.rag.retriever import ingest_faqs
from app.services.auth import hash_password

SEED_DOCTORS = [
    {
        "id": "dr_chen",
        "name": "Dr. Maya Chen",
        "specialty": "Cardiology",
        "location": "Suite 302, West Wing",
        "bio": "Board-certified cardiologist specializing in preventive heart care, hypertension, and lipid management.",
        "available_slots": [
            "2026-12-09T09:00",
            "2026-12-09T10:30",
            "2026-12-09T14:00",
            "2026-12-10T09:30",
            "2026-12-10T15:00",
            "2026-12-11T11:00",
        ],
    },
    {
        "id": "dr_patel",
        "name": "Dr. Arjun Patel",
        "specialty": "Dermatology",
        "location": "Suite 204, East Wing",
        "bio": "Clinical dermatologist focusing on eczema, acne, skin cancer screenings, and allergy evaluations.",
        "available_slots": [
            "2026-12-09T10:00",
            "2026-12-09T13:30",
            "2026-12-10T11:00",
            "2026-12-10T16:00",
            "2026-12-11T09:00",
        ],
    },
    {
        "id": "dr_rivera",
        "name": "Dr. Elena Rivera",
        "specialty": "General Medicine",
        "location": "Suite 101, Main Floor",
        "bio": "Primary care physician offering annual physicals, acute sick visits, and chronic care coordination.",
        "available_slots": [
            "2026-12-09T08:30",
            "2026-12-09T11:30",
            "2026-12-09T15:30",
            "2026-12-10T08:30",
            "2026-12-10T14:00",
            "2026-12-11T10:00",
        ],
    },
    {
        "id": "dr_kim",
        "name": "Dr. Daniel Kim",
        "specialty": "Pediatrics",
        "location": "Suite 210, Family Wing",
        "bio": "Pediatrician dedicated to infant wellness, childhood immunizations, and adolescent health.",
        "available_slots": [
            "2026-12-09T09:00",
            "2026-12-09T14:30",
            "2026-12-10T10:00",
            "2026-12-11T13:00",
        ],
    },
]


def seed_database(db: Session) -> None:
    for doc_data in SEED_DOCTORS:
        existing = db.get(Doctor, doc_data["id"])
        if not existing:
            db.add(Doctor(**doc_data))
        else:
            existing.available_slots = doc_data["available_slots"]

    demo_user = db.scalar(select(User).where(User.email == "patient@example.com"))
    if not demo_user:
        demo_user = User(
            email="patient@example.com",
            full_name="Alex Morgan",
            hashed_password=hash_password("ClinicDemo123!"),
        )
        db.add(demo_user)
        db.flush()

    existing_apt = db.get(Appointment, "APT-DEMO01")
    if not existing_apt:
        db.add(
            Appointment(
                id="APT-DEMO01",
                user_id=demo_user.id,
                doctor_id="dr_rivera",
                slot_datetime="2026-12-10T14:00",
                reason="Annual wellness physical",
                status="confirmed",
            )
        )

    db.commit()
    ingest_faqs(db)
