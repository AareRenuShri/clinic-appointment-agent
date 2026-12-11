LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "te": "Telugu (తెలుగు)",
    "hi": "Hindi (हिन्दी)",
}


def detect_language(text: str) -> str:
    """Detect user language ('te', 'hi', or 'en') from Unicode script ranges."""
    if not text:
        return "en"

    telugu_chars = sum(1 for ch in text if "\u0c00" <= ch <= "\u0c7f")
    hindi_chars = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")

    if telugu_chars > 0 and telugu_chars >= hindi_chars:
        return "te"
    if hindi_chars > 0:
        return "hi"
    return "en"
