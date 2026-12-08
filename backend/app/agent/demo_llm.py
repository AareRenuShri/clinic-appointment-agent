import json
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

DOCTOR_ALIASES = {
    "chen": "dr_chen",
    "maya": "dr_chen",
    "cardiology": "dr_chen",
    "cardiologist": "dr_chen",
    "patel": "dr_patel",
    "arjun": "dr_patel",
    "dermatology": "dr_patel",
    "dermatologist": "dr_patel",
    "rivera": "dr_rivera",
    "elena": "dr_rivera",
    "general": "dr_rivera",
    "primary": "dr_rivera",
    "kim": "dr_kim",
    "daniel": "dr_kim",
    "pediatrics": "dr_kim",
    "pediatrician": "dr_kim",
}


class DemoClinicChatModel(BaseChatModel):
    """Deterministic tool-calling ChatModel for offline, CI, and zero-key demo runs."""

    bound_tools: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "demo-clinic-chat"

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "DemoClinicChatModel":
        return DemoClinicChatModel(bound_tools=list(tools))

    def _extract_doctor_id(self, text: str) -> str | None:
        explicit = re.search(r"\b(dr_[a-z]+)\b", text.lower())
        if explicit:
            return explicit.group(1)
        lowered = text.lower()
        for key, doc_id in DOCTOR_ALIASES.items():
            if key in lowered:
                return doc_id
        return None

    def _format_tool_response(self, tool_msg: ToolMessage) -> str:
        try:
            data = json.loads(str(tool_msg.content))
        except json.JSONDecodeError:
            return str(tool_msg.content)

        if "error" in data:
            return f"I couldn't complete that request: {data['error']}"

        if data.get("status") == "rejected_by_user":
            feedback = data.get("feedback")
            extra = f" Note: {feedback}" if feedback else ""
            return f"Understood — I did not proceed with that action.{extra} Let me know if you'd like to choose another option."

        if data.get("status") == "booked":
            apt = data["appointment"]
            return (
                f"Your appointment is confirmed! Reference ID: **{apt['appointment_id']}** with "
                f"**{apt['doctor_name']}** ({apt['specialty']}) on **{apt['slot_datetime']}** at {apt['location']}."
            )

        if data.get("status") == "cancelled":
            apt = data["appointment"]
            return (
                f"Appointment **{apt['appointment_id']}** with {apt['doctor_name']} "
                f"on {apt['slot_datetime']} has been cancelled."
            )

        if "matches" in data:
            matches = data["matches"]
            if not matches:
                return "I couldn't find a matching clinic FAQ for that question. Please call our front desk for details."
            top = matches[0]
            return f"{top['answer']} (Source: `{top['id']}`)"

        if "doctors" in data:
            docs = data["doctors"]
            if not docs:
                return "No doctors matched that specialty."
            lines = [f"- **{d['name']}** (`{d['doctor_id']}`) — {d['specialty']}, {d['location']}" for d in docs]
            return "Here are our available clinic physicians:\n" + "\n".join(lines)

        if "available_slots" in data:
            slots = data["available_slots"]
            if not slots:
                return f"{data['doctor_name']} has no open slots matching your filter."
            return f"Open slots for **{data['doctor_name']}** (`{data['doctor_id']}`): {', '.join(slots)}"

        if "appointments" in data:
            apts = data["appointments"]
            if not apts:
                return "You currently have no confirmed upcoming appointments."
            lines = [
                f"- **{a['appointment_id']}**: {a['doctor_name']} ({a['specialty']}) on {a['slot_datetime']} — {a['reason']}"
                for a in apts
            ]
            return "Your upcoming appointments:\n" + "\n".join(lines)

        return json.dumps(data)

    def _plan_tool_call(self, text: str) -> tuple[str, dict[str, Any]] | None:
        lowered = text.lower()

        apt_match = re.search(r"\b(apt-[a-z0-9]+)\b", lowered)
        if any(w in lowered for w in ["cancel", "cancellation"]) and apt_match:
            return ("cancel_appointment", {"appointment_id": apt_match.group(1).upper(), "reason": "Patient requested"})

        slot_match = re.search(r"\b(20\d{2}-\d{2}-\d{2}t\d{2}:\d{2})\b", lowered)
        doc_id = self._extract_doctor_id(text)
        if any(w in lowered for w in ["book", "schedule", "reserve", "make an appointment"]) and (doc_id or slot_match):
            return (
                "book_appointment",
                {
                    "doctor_id": doc_id or "dr_chen",
                    "slot_datetime": slot_match.group(1).upper() if slot_match else "2026-12-09T09:00",
                    "reason": "Clinic consultation",
                },
            )

        if any(w in lowered for w in ["my appointment", "my booking", "what appointments", "upcoming appointment"]):
            return ("list_my_appointments", {})

        if any(w in lowered for w in ["available", "availability", "slots", "openings", "when is dr"]):
            date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", lowered)
            return (
                "check_availability",
                {
                    "doctor_id": doc_id or "dr_chen",
                    "date": date_match.group(1) if date_match else None,
                },
            )

        if any(w in lowered for w in ["doctor", "doctors", "specialist", "physicians", "who works"]):
            specialty = None
            for spec in ["Cardiology", "Dermatology", "Pediatrics", "General Medicine"]:
                if spec.lower() in lowered:
                    specialty = spec
                    break
            return ("list_doctors", {"specialty": specialty})

        faq_keywords = [
            "hour", "open", "close", "insurance", "aetna", "cigna", "medicare", "park", "parking",
            "cancel", "policy", "fee", "telehealth", "video", "virtual", "lab", "blood", "result",
            "prescription", "refill", "emergency", "911", "pediatric", "vaccine", "copay", "pay",
            "record", "new patient", "bring", "faq",
        ]
        if any(k in lowered for k in faq_keywords):
            return ("search_clinic_faqs", {"query": text})

        return None

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_msg = messages[-1]

        if isinstance(last_msg, ToolMessage):
            reply = self._format_tool_response(last_msg)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        user_text = str(last_human.content) if last_human else ""

        planned = self._plan_tool_call(user_text)
        if planned is not None:
            tool_name, args = planned
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool_name,
                        "args": args,
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=(
                            "I'm the Harborview Clinic assistant. I can help you:\n"
                            "- Answer clinic FAQs (hours, insurance, parking, telehealth, cancellation policy)\n"
                            "- List doctors and check appointment availability\n"
                            "- Book or cancel appointments (with your explicit approval before any change)"
                        )
                    )
                )
            ]
        )
