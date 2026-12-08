import json
from langchain_core.tools import tool
from sqlalchemy.orm import Session

from app.rag.retriever import search_faqs
from app.services import clinic_api

SENSITIVE_TOOL_NAMES = {"book_appointment", "cancel_appointment"}


def create_clinic_tools(db: Session, user_id: int) -> list:
    @tool
    def list_doctors(specialty: str | None = None) -> str:
        """List available clinic doctors, optionally filtered by specialty (e.g. Cardiology, Dermatology, Pediatrics, General Medicine)."""
        doctors = clinic_api.list_doctors(db, specialty=specialty)
        return json.dumps({"doctors": doctors})

    @tool
    def check_availability(doctor_id: str, date: str | None = None) -> str:
        """Check open appointment slots for a specific doctor_id (e.g. 'dr_chen'), optionally filtered by YYYY-MM-DD date."""
        try:
            result = clinic_api.check_availability(db, doctor_id=doctor_id, date=date)
            return json.dumps(result)
        except clinic_api.ClinicAPIError as exc:
            return json.dumps({"error": str(exc)})

    @tool
    def list_my_appointments() -> str:
        """List all confirmed appointments for the currently authenticated patient."""
        appointments = clinic_api.list_user_appointments(db, user_id=user_id)
        return json.dumps({"appointments": appointments})

    @tool
    def search_clinic_faqs(query: str) -> str:
        """Search Harborview Medical Clinic FAQs using semantic vector search (hours, insurance, parking, cancellation policy, telehealth, labs, etc.)."""
        matches = search_faqs(db, query=query, top_k=3)
        return json.dumps(
            {
                "matches": [
                    {
                        "id": m.id,
                        "category": m.category,
                        "question": m.question,
                        "answer": m.answer,
                        "score": m.score,
                    }
                    for m in matches
                ]
            }
        )

    @tool
    def book_appointment(doctor_id: str, slot_datetime: str, reason: str) -> str:
        """Book an appointment for the patient. Requires human approval before execution."""
        try:
            booked = clinic_api.book_appointment(
                db,
                user_id=user_id,
                doctor_id=doctor_id,
                slot_datetime=slot_datetime,
                reason=reason,
            )
            return json.dumps({"status": "booked", "appointment": booked})
        except clinic_api.ClinicAPIError as exc:
            return json.dumps({"error": str(exc)})

    @tool
    def cancel_appointment(appointment_id: str, reason: str | None = None) -> str:
        """Cancel an existing appointment by appointment_id (e.g. 'APT-DEMO01'). Requires human approval before execution."""
        try:
            cancelled = clinic_api.cancel_appointment(
                db,
                user_id=user_id,
                appointment_id=appointment_id,
                reason=reason,
            )
            return json.dumps({"status": "cancelled", "appointment": cancelled})
        except clinic_api.ClinicAPIError as exc:
            return json.dumps({"error": str(exc)})

    return [
        list_doctors,
        check_availability,
        list_my_appointments,
        search_clinic_faqs,
        book_appointment,
        cancel_appointment,
    ]
