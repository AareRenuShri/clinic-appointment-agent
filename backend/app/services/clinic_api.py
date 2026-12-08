import uuid
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Appointment, Doctor


class ClinicAPIError(ValueError):
    """Domain error raised by the mock clinic API."""


def list_doctors(db: Session, specialty: str | None = None) -> list[dict]:
    stmt = select(Doctor)
    if specialty:
        stmt = stmt.where(Doctor.specialty.ilike(f"%{specialty.strip()}%"))
    doctors = db.scalars(stmt.order_by(Doctor.name)).all()
    return [
        {
            "doctor_id": d.id,
            "name": d.name,
            "specialty": d.specialty,
            "location": d.location,
            "bio": d.bio,
        }
        for d in doctors
    ]


def check_availability(db: Session, doctor_id: str, date: str | None = None) -> dict:
    doctor = db.get(Doctor, doctor_id)
    if not doctor:
        raise ClinicAPIError(f"Doctor '{doctor_id}' not found.")

    booked_slots = set(
        db.scalars(
            select(Appointment.slot_datetime).where(
                Appointment.doctor_id == doctor_id,
                Appointment.status == "confirmed",
            )
        ).all()
    )

    open_slots = [s for s in doctor.available_slots if s not in booked_slots]
    if date:
        open_slots = [s for s in open_slots if s.startswith(date.strip())]

    return {
        "doctor_id": doctor.id,
        "doctor_name": doctor.name,
        "specialty": doctor.specialty,
        "date_filter": date,
        "available_slots": open_slots,
    }


def list_user_appointments(db: Session, user_id: int, include_cancelled: bool = False) -> list[dict]:
    stmt = select(Appointment, Doctor).join(Doctor, Appointment.doctor_id == Doctor.id).where(
        Appointment.user_id == user_id
    )
    if not include_cancelled:
        stmt = stmt.where(Appointment.status == "confirmed")
    rows = db.execute(stmt.order_by(Appointment.slot_datetime)).all()
    return [
        {
            "appointment_id": apt.id,
            "doctor_id": doc.id,
            "doctor_name": doc.name,
            "specialty": doc.specialty,
            "location": doc.location,
            "slot_datetime": apt.slot_datetime,
            "reason": apt.reason,
            "status": apt.status,
        }
        for apt, doc in rows
    ]


def book_appointment(
    db: Session,
    user_id: int,
    doctor_id: str,
    slot_datetime: str,
    reason: str,
) -> dict:
    doctor = db.get(Doctor, doctor_id)
    if not doctor:
        raise ClinicAPIError(f"Doctor '{doctor_id}' not found.")

    if slot_datetime not in doctor.available_slots:
        raise ClinicAPIError(
            f"Slot '{slot_datetime}' is not in {doctor.name}'s schedule. "
            f"Available slots: {', '.join(doctor.available_slots[:5])}"
        )

    conflict = db.scalar(
        select(Appointment).where(
            Appointment.doctor_id == doctor_id,
            Appointment.slot_datetime == slot_datetime,
            Appointment.status == "confirmed",
        )
    )
    if conflict:
        raise ClinicAPIError(f"Slot '{slot_datetime}' with {doctor.name} is already booked.")

    apt_id = f"APT-{uuid.uuid4().hex[:6].upper()}"
    appointment = Appointment(
        id=apt_id,
        user_id=user_id,
        doctor_id=doctor_id,
        slot_datetime=slot_datetime,
        reason=reason.strip() or "General consultation",
        status="confirmed",
    )
    db.add(appointment)
    db.commit()
    db.refresh(appointment)

    return {
        "appointment_id": appointment.id,
        "doctor_id": doctor.id,
        "doctor_name": doctor.name,
        "specialty": doctor.specialty,
        "location": doctor.location,
        "slot_datetime": appointment.slot_datetime,
        "reason": appointment.reason,
        "status": appointment.status,
    }


def cancel_appointment(
    db: Session,
    user_id: int,
    appointment_id: str,
    reason: str | None = None,
) -> dict:
    appointment = db.scalar(
        select(Appointment).where(
            Appointment.id == appointment_id.strip().upper(),
            Appointment.user_id == user_id,
        )
    )
    if not appointment:
        raise ClinicAPIError(f"Appointment '{appointment_id}' not found for your account.")
    if appointment.status == "cancelled":
        raise ClinicAPIError(f"Appointment '{appointment_id}' is already cancelled.")

    appointment.status = "cancelled"
    if reason:
        appointment.reason = f"{appointment.reason} (Cancelled: {reason.strip()})"
    db.commit()
    db.refresh(appointment)

    doctor = db.get(Doctor, appointment.doctor_id)
    return {
        "appointment_id": appointment.id,
        "doctor_name": doctor.name if doctor else appointment.doctor_id,
        "slot_datetime": appointment.slot_datetime,
        "status": appointment.status,
    }
