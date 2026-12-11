import json
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.agent.language import detect_language

DOCTOR_ALIASES = {
    "chen": "dr_chen",
    "maya": "dr_chen",
    "cardiology": "dr_chen",
    "cardiologist": "dr_chen",
    "కార్డియాలజీ": "dr_chen",
    "हृदय": "dr_chen",
    "कार्डियोलॉजी": "dr_chen",
    "patel": "dr_patel",
    "arjun": "dr_patel",
    "dermatology": "dr_patel",
    "dermatologist": "dr_patel",
    "చర్మ": "dr_patel",
    "त्वचा": "dr_patel",
    "rivera": "dr_rivera",
    "elena": "dr_rivera",
    "general": "dr_rivera",
    "primary": "dr_rivera",
    "kim": "dr_kim",
    "daniel": "dr_kim",
    "pediatrics": "dr_kim",
    "pediatrician": "dr_kim",
    "పీడియాట్రిక్స్": "dr_kim",
    "बाल": "dr_kim",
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

    def _format_tool_response(self, tool_msg: ToolMessage, lang: str = "en") -> str:
        try:
            data = json.loads(str(tool_msg.content))
        except json.JSONDecodeError:
            return str(tool_msg.content)

        if "error" in data:
            if lang == "te":
                return f"ఆ అభ్యర్థనను పూర్తి చేయలేకపోయాను: {data['error']}"
            if lang == "hi":
                return f"मैं यह अनुरोध पूरा नहीं कर सका: {data['error']}"
            return f"I couldn't complete that request: {data['error']}"

        if data.get("status") == "rejected_by_user":
            feedback = data.get("feedback")
            if lang == "te":
                extra = f" గమనిక: {feedback}" if feedback else ""
                return f"సరే — నేను ఆ చర్యను కొనసాగించలేదు.{extra} మీరు మరొక ఎంపికను ఎంచుకోవాలనుకుంటే తెలియజేయండి."
            if lang == "hi":
                extra = f" नोट: {feedback}" if feedback else ""
                return f"समझ गया — मैंने वह कार्रवाई आगे नहीं बढ़ाई।{extra} यदि आप कोई अन्य विकल्प चुनना चाहते हैं तो बताएं।"
            extra = f" Note: {feedback}" if feedback else ""
            return f"Understood — I did not proceed with that action.{extra} Let me know if you'd like to choose another option."

        if data.get("status") == "booked":
            apt = data["appointment"]
            if lang == "te":
                return (
                    f"మీ అపాయింట్‌మెంట్ నిర్ధారించబడింది! రిఫరెన్స్ ID: **{apt['appointment_id']}** — "
                    f"**{apt['doctor_name']}** ({apt['specialty']}) తో **{apt['slot_datetime']}** న {apt['location']} వద్ద."
                )
            if lang == "hi":
                return (
                    f"आपकी अपॉइंटमेंट कन्फर्म हो गई है! संदर्भ ID: **{apt['appointment_id']}** — "
                    f"**{apt['doctor_name']}** ({apt['specialty']}) के साथ **{apt['slot_datetime']}** को {apt['location']} पर।"
                )
            return (
                f"Your appointment is confirmed! Reference ID: **{apt['appointment_id']}** with "
                f"**{apt['doctor_name']}** ({apt['specialty']}) on **{apt['slot_datetime']}** at {apt['location']}."
            )

        if data.get("status") == "cancelled":
            apt = data["appointment"]
            if lang == "te":
                return (
                    f"**{apt['doctor_name']}** తో {apt['slot_datetime']} న ఉన్న అపాయింట్‌మెంట్ "
                    f"**{apt['appointment_id']}** రద్దు చేయబడింది."
                )
            if lang == "hi":
                return (
                    f"**{apt['doctor_name']}** के साथ {apt['slot_datetime']} की अपॉइंटमेंट "
                    f"**{apt['appointment_id']}** रद्द कर दी गई है।"
                )
            return (
                f"Appointment **{apt['appointment_id']}** with {apt['doctor_name']} "
                f"on {apt['slot_datetime']} has been cancelled."
            )

        if "matches" in data:
            matches = data["matches"]
            if not matches:
                if lang == "te":
                    return "ఆ ప్రశ్నకు సరిపోయే క్లినిక్ FAQ దొరకలేదు. దయచేసి వివరాల కోసం మా ఫ్రంట్ డెస్క్‌కు కాల్ చేయండి."
                if lang == "hi":
                    return "उस प्रश्न के लिए कोई संबंधित क्लिनिक FAQ नहीं मिला। कृपया विवरण के लिए हमारे फ्रंट डेस्क पर कॉल करें।"
                return "I couldn't find a matching clinic FAQ for that question. Please call our front desk for details."
            top = matches[0]
            source_label = "మూలం" if lang == "te" else "स्रोत" if lang == "hi" else "Source"
            return f"{top['answer']} ({source_label}: `{top['id']}`)"

        if "doctors" in data:
            docs = data["doctors"]
            if not docs:
                if lang == "te":
                    return "ఆ విభాగంలో డాక్టర్లు ఎవరూ లేరు."
                if lang == "hi":
                    return "उस विशेषज्ञता के लिए कोई डॉक्टर नहीं मिला।"
                return "No doctors matched that specialty."
            lines = [f"- **{d['name']}** (`{d['doctor_id']}`) — {d['specialty']}, {d['location']}" for d in docs]
            if lang == "te":
                return "అందుబాటులో ఉన్న మా క్లినిక్ వైద్యులు:\n" + "\n".join(lines)
            if lang == "hi":
                return "हमारे उपलब्ध क्लिनिक चिकित्सक:\n" + "\n".join(lines)
            return "Here are our available clinic physicians:\n" + "\n".join(lines)

        if "available_slots" in data:
            slots = data["available_slots"]
            if not slots:
                if lang == "te":
                    return f"{data['doctor_name']} కు మీ ఫిల్టర్‌కు సరిపోయే ఖాళీ స్లాట్లు లేవు."
                if lang == "hi":
                    return f"{data['doctor_name']} के पास आपके फ़िल्टर के अनुसार कोई खाली स्लॉट नहीं है।"
                return f"{data['doctor_name']} has no open slots matching your filter."
            if lang == "te":
                return f"**{data['doctor_name']}** (`{data['doctor_id']}`) కోసం ఖాళీ స్లాట్లు: {', '.join(slots)}"
            if lang == "hi":
                return f"**{data['doctor_name']}** (`{data['doctor_id']}`) के लिए उपलब्ध स्लॉट: {', '.join(slots)}"
            return f"Open slots for **{data['doctor_name']}** (`{data['doctor_id']}`): {', '.join(slots)}"

        if "appointments" in data:
            apts = data["appointments"]
            if not apts:
                if lang == "te":
                    return "ప్రస్తుతం మీకు నిర్ధారించబడిన రాబోయే అపాయింట్‌మెంట్లు లేవు."
                if lang == "hi":
                    return "वर्तमान में आपकी कोई कन्फर्म आगामी अपॉइंटमेंट नहीं है।"
                return "You currently have no confirmed upcoming appointments."
            lines = [
                f"- **{a['appointment_id']}**: {a['doctor_name']} ({a['specialty']}) on {a['slot_datetime']} — {a['reason']}"
                for a in apts
            ]
            if lang == "te":
                return "మీ రాబోయే అపాయింట్‌మెంట్లు:\n" + "\n".join(lines)
            if lang == "hi":
                return "आपकी आगामी अपॉइंटमेंट्स:\n" + "\n".join(lines)
            return "Your upcoming appointments:\n" + "\n".join(lines)

        return json.dumps(data)

    def _plan_tool_call(self, text: str) -> tuple[str, dict[str, Any]] | None:
        lowered = text.lower()

        apt_match = re.search(r"\b(apt-[a-z0-9]+)\b", lowered)
        if any(w in lowered for w in ["cancel", "cancellation", "రద్దు", "रद्द", "कैंसल"]) and apt_match:
            return ("cancel_appointment", {"appointment_id": apt_match.group(1).upper(), "reason": "Patient requested"})

        slot_match = re.search(r"\b(20\d{2}-\d{2}-\d{2}t\d{2}:\d{2})\b", lowered)
        doc_id = self._extract_doctor_id(text)
        if any(
            w in lowered
            for w in ["book", "schedule", "reserve", "make an appointment", "బుక్", "అపాయింట్మెంట్", "బुक", "अपॉइंटमेंट", "बुक"]
        ) and (doc_id or slot_match):
            return (
                "book_appointment",
                {
                    "doctor_id": doc_id or "dr_chen",
                    "slot_datetime": slot_match.group(1).upper() if slot_match else "2026-12-09T09:00",
                    "reason": "Clinic consultation",
                },
            )

        if any(
            w in lowered
            for w in [
                "my appointment", "my booking", "what appointments", "upcoming appointment",
                "నా అపాయింట్మెంట్", "मेरे अपॉइंटमेंट", "मेरी अपॉइंटमेंट",
            ]
        ):
            return ("list_my_appointments", {})

        if any(
            w in lowered
            for w in [
                "available", "availability", "slots", "openings", "when is dr",
                "ఖాళీ", "స్లాట్", "उपलब्ध", "स्लॉट",
            ]
        ):
            date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", lowered)
            return (
                "check_availability",
                {
                    "doctor_id": doc_id or "dr_chen",
                    "date": date_match.group(1) if date_match else None,
                },
            )

        if any(
            w in lowered
            for w in [
                "doctor", "doctors", "specialist", "physicians", "who works",
                "డాక్టర్", "వైద్యులు", "डॉक्टर", "चिकित्सक",
            ]
        ):
            specialty = None
            spec_map = {
                "Cardiology": ["cardiology", "కార్డియాలజీ", "कार्डियोलॉजी", "हृदय"],
                "Dermatology": ["dermatology", "చర్మ", "त्वचा"],
                "Pediatrics": ["pediatrics", "పీడియాట్రిక్స్", "बाल"],
                "General Medicine": ["general medicine", "సాధారణ", "सामान्य"],
            }
            for spec, keywords in spec_map.items():
                if any(kw in lowered for kw in keywords):
                    specialty = spec
                    break
            return ("list_doctors", {"specialty": specialty})

        faq_keywords = [
            "hour", "open", "close", "insurance", "aetna", "cigna", "medicare", "park", "parking",
            "cancel", "policy", "fee", "telehealth", "video", "virtual", "lab", "blood", "result",
            "prescription", "refill", "emergency", "911", "pediatric", "vaccine", "copay", "pay",
            "record", "new patient", "bring", "faq",
            # Telugu FAQ keywords
            "సమయం", "గంటలు", "పనివేళలు", "రద్దు", "రుసుము", "బీమా", "ఇన్సూరెన్స్",
            "పార్కింగ్", "వాలిడేషన్", "టెలిహెల్త్", "ల్యాబ్", "రక్త", "ఫలితాలు",
            "ప్రిస్క్రిప్షన్", "రీఫిల్", "అత్యవసర", "పిల్లల", "టీకా", "కోపే", "చెల్లింపు",
            "రికార్డు", "కొత్త రోగి", "శనివారం",
            # Hindi FAQ keywords
            "समय", "घंटे", "खुलने", "रद्द", "शुल्क", "बीमा", "इंश्योरेंस",
            "पार्किंग", "वैलिडेट", "टेलीहेल्थ", "लैब", "खून", "रिपोर्ट", "परिणाम",
            "प्रिस्क्रिप्शन", "रिफिल", "आपातकाल", "बच्चों", "टीका", "कोपे", "भुगतान",
            "रिकॉर्ड", "नए मरीज", "शनिवार",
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
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        user_text = str(last_human.content) if last_human else ""
        lang = detect_language(user_text)

        if isinstance(last_msg, ToolMessage):
            reply = self._format_tool_response(last_msg, lang=lang)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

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

        if lang == "te":
            greeting = (
                "నేను హార్బర్‌వ్యూ క్లినిక్ సహాయకుడిని. నేను మీకు వీటిలో సహాయం చేయగలను:\n"
                "- క్లినిక్ FAQ లకు సమాధానాలు (పనివేళలు, బీమా, పార్కింగ్, టెలిహెల్త్, రద్దు విధానం)\n"
                "- డాక్టర్ల జాబితా మరియు అపాయింట్‌మెంట్ స్లాట్లు చూడటం\n"
                "- అపాయింట్‌మెంట్ బుక్ చేయడం లేదా రద్దు చేయడం (మీ అనుమతితో మాత్రమే)"
            )
        elif lang == "hi":
            greeting = (
                "मैं हार्बरव्यू क्लिनिक सहायक हूँ। मैं आपकी इन कामों में मदद कर सकता हूँ:\n"
                "- क्लिनिक से जुड़े FAQ के उत्तर (समय, बीमा, पार्किंग, टेलीहेल्थ, रद्दीकरण नीति)\n"
                "- डॉक्टरों की सूची और उपलब्ध अपॉइंटमेंट स्लॉट देखना\n"
                "- अपॉइंटमेंट बुक या रद्द करना (किसी भी बदलाव से पहले आपकी स्पष्ट अनुमति के साथ)"
            )
        else:
            greeting = (
                "I'm the Harborview Clinic assistant. I can help you:\n"
                "- Answer clinic FAQs (hours, insurance, parking, telehealth, cancellation policy)\n"
                "- List doctors and check appointment availability\n"
                "- Book or cancel appointments (with your explicit approval before any change)"
            )

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=greeting))])
