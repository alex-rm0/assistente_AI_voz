"""Voice commands and diagnostics exposed to the conversation Core."""

from collections.abc import Callable
from dataclasses import dataclass

from assistant.response_language import ENGLISH_GB, normalize_response_language, response_language_status


@dataclass(frozen=True)
class VoiceControl:
    set_active_voice: Callable[[str], object] | None = None
    diagnostics: Callable[[], dict] | None = None
    handle_voice_command: Callable[[str], object] | None = None

    @classmethod
    def from_manager(cls, manager) -> "VoiceControl":
        return cls(
            set_active_voice=getattr(manager, "set_active_voice", None),
            diagnostics=getattr(manager, "diagnostics", None),
            handle_voice_command=getattr(manager, "handle_voice_command", None),
        )

    def coordinate_language(self, language: str) -> None:
        setter = self.set_active_voice
        if not callable(setter):
            return
        target = "english_british_primary" if normalize_response_language(language) == ENGLISH_GB else "portuguese_ptpt_primary"
        try:
            setter(target)
        except Exception:
            pass

    def status_summary(self, language: str) -> str:
        english = normalize_response_language(language) == ENGLISH_GB
        diagnostics = self.diagnostics
        if not callable(diagnostics):
            return "TTS is not connected in this session." if english else "TTS: não está ligado nesta sessão."
        try:
            data = diagnostics()
        except Exception:
            return "TTS: I couldn't check availability." if english else "TTS: não consegui verificar a disponibilidade."
        available = bool(data.get("available"))
        active_voice_id = str(data.get("active_voice_id") or "")
        resolved = str(data.get("resolved_voice_name") or data.get("resolved_voice_id") or "")
        slots = data.get("logical_slots") if isinstance(data.get("logical_slots"), list) else []
        slot_lines = []
        for slot in slots:
            if not isinstance(slot, dict):
                continue
            usable = ("available" if slot.get("usable") else "unavailable") if english else ("disponível" if slot.get("usable") else "indisponível")
            slot_lines.append(f"- {slot.get('raw_id')}: {usable}")
        language_label = response_language_status(language)
        if english:
            header = (f"Response language: {language_label}.\n"
                      f"TTS: {'available' if available else 'no compatible local voice'}.\n"
                      f"Active voice: {active_voice_id or 'none'}.\nResolved voice: {resolved or 'none'}.")
            return header + ("\n" + "\n".join(slot_lines) if slot_lines else "")
        header = (
            f"Idioma da resposta: {language_label}.\n"
            f"TTS: {'disponível' if available else 'não encontrei uma voz local compatível'}.\n"
            f"Voz ativa: {active_voice_id or 'nenhuma'}.\n"
            f"Voz resolvida: {resolved or 'nenhuma'}."
        )
        if slot_lines:
            return header + "\n" + "\n".join(slot_lines)
        return header

    def try_command(self, user_message: str) -> str | None:
        handler = self.handle_voice_command
        if not callable(handler):
            return None
        result = handler(user_message)
        if not getattr(result, "handled", False):
            return None
        return str(getattr(result, "message", "") or "Está feito.")
