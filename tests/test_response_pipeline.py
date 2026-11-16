from __future__ import annotations

from pathlib import Path

import pytest

from assistant.conversation import AssistantEngine
from assistant.desktop_actions import DesktopActionResult
from assistant.memory import ConversationMemory
from assistant.presence_manager import PresenceManager
from assistant.prompts import get_base_system_prompt
from assistant.tool_registry import ToolRegistry
from assistant.tools import get_open_windows, open_url
from assistant.system_health import not_measured_replies


@pytest.mark.parametrize("raw,expected", [
    ("Acabei de verificar que voc\u00ea j\u00e1 me disse isso anteriormente.", "Acabei de verificar que tu j\u00e1 me disseste isso anteriormente."),
    ("Tu j\u00e1 me disse isso.", "Tu j\u00e1 me disseste isso."),
    ("Que recorda\u00e7\u00f5es agrad\u00e1veis voc\u00ea deve ter da sua inf\u00e2ncia, pintando com a sua av\u00f3!",
     "Que recorda\u00e7\u00f5es agrad\u00e1veis tu deves ter da tua inf\u00e2ncia, pintando com a tua av\u00f3!"),
    ("Pode conversar \u00e0 vontade.", "Podes conversar \u00e0 vontade."),
    ("Como v\u00ea o seu projeto Atlas?", "Como v\u00eas o teu projeto Atlas?"),
    ("A tua av\u00f3 te ensinou a pintar.", "A tua av\u00f3 ensinou-te a pintar."),
    ('Disseste: "voc\u00ea j\u00e1 me disse". Tu j\u00e1 me disse isso.', 'Disseste: "voc\u00ea j\u00e1 me disse". Tu j\u00e1 me disseste isso.'),
    ("O Jo\u00e3o disse que a tua av\u00f3 te ensinou.", "O Jo\u00e3o disse que a tua av\u00f3 te ensinou."),
    ("Ela pode conversar. A tua av\u00f3 n\u00e3o te disse isso.", "Ela pode conversar. A tua av\u00f3 n\u00e3o te disse isso."),
    ("`voc\u00ea j\u00e1 me disse`", "`voc\u00ea j\u00e1 me disse`"),
    ("Voc\u00ea deve ter da sua inf\u00e2ncia boas recorda\u00e7\u00f5es. A Maria fala com a sua av\u00f3.",
     "Tu deves ter da tua inf\u00e2ncia boas recorda\u00e7\u00f5es. A Maria fala com a sua av\u00f3."),
])
def test_ptpt_address_correction_respects_concordance_ownership_and_quotes(raw, expected):
    from assistant.conversation import _normalize_pt_pt_vocabulary
    assert _normalize_pt_pt_vocabulary(raw) == expected


@pytest.mark.parametrize("detector,message,response", [
    ("activity", "", "I was just waiting for you to bring up your emails again"),
    ("activity", "", "just the usual system checks"),
    ("activity", "", "I was running system checks."),
    ("memory", "", "I remember your email preferences."),
    ("workspace", "Open the email", "I opened the email."),
])
def test_english_ungrounded_claim_markers(detector, message, response):
    from assistant.conversation import (
        _detect_ungrounded_activity_claim,
        _detect_ungrounded_memory_claim,
        _detect_ungrounded_workspace_operation_claim,
    )

    checks = {
        "activity": lambda: _detect_ungrounded_activity_claim(response),
        "memory": lambda: _detect_ungrounded_memory_claim(response),
        "workspace": lambda: _detect_ungrounded_workspace_operation_claim(message, response),
    }
    assert checks[detector]()


@pytest.mark.parametrize("response", [
    "I can help you write the email",
    "You said you were working from home",
])
def test_english_legitimate_statements_are_not_ungrounded_claims(response):
    from assistant.conversation import (
        _detect_ungrounded_activity_claim,
        _detect_ungrounded_memory_claim,
        _detect_ungrounded_workspace_operation_claim,
    )

    assert not _detect_ungrounded_activity_claim(response)
    assert not _detect_ungrounded_memory_claim(response)
    assert not _detect_ungrounded_workspace_operation_claim("Open the email", response)


class PipelineLLM:
    def __init__(self, reply: str = "Isso parece estar a pesar-te. O que se passa?") -> None:
        self.reply = reply
        self.chat_calls = 0
        self.choose_tool_calls = 0
        self.embed_calls = 0

    def choose_tool(self, user_message, tools_description, profile_name=None, active_contexts=None):
        self.choose_tool_calls += 1
        return {"tool": None, "arguments": {}, "reason": "sem ferramenta"}

    def chat(self, user_message, history=None, system_prompt=None, response_format=None):
        self.chat_calls += 1
        return self.reply

    def embed(self, text: str):
        self.embed_calls += 1
        return None


@pytest.mark.parametrize("reply", [
    "Here's your email inbox, Sir.",
    "Your email inbox has 17 unread messages, with 5 notifications from the university.",
    "I accessed the information from your email account.",
    "Your email account is set to your university email address, 'invented@example.test'.",
    "I'm accessing the Codex remotely. This is your personal project folder.",
    "A tua caixa de email tem 17 mensagens por ler.",
    "Acedi a tua conta de email.",
])
def test_live_session_external_access_claims_are_blocked_without_execution(tmp_path, reply):
    engine, _, _, _ = make_engine(tmp_path)
    engine._set_response_language("en-GB")
    result = engine._finalize_response("A do mail, por favor.", reply, "RESPONSE_COMPOSER",
                                       selected_path="GENERAL_CONVERSATION")
    assert result != reply
    assert "haven't accessed" in result
    assert engine._last_response_blocked


@pytest.mark.parametrize("reply", [
    "I can help you write the email.",
    "I haven't accessed your email account.",
    "You said your inbox has 17 unread messages.",
    'The draft says: "Your email inbox has 17 unread messages."',
    "How many unread messages are in your inbox?",
])
def test_external_access_guard_preserves_denials_drafts_and_attributed_information(reply):
    from assistant.action_claims import guard_external_access_claim
    assert guard_external_access_claim(reply, "en-GB") == reply


def test_unrelated_tool_does_not_authorize_mailbox_claims():
    from assistant.action_claims import guard_external_access_claim
    reply = "Your inbox has 17 unread messages."
    assert guard_external_access_claim(reply, "en-GB", tools_used=("get_open_windows",)) != reply


class PipelineMemory:
    def __init__(self) -> None:
        self.preferences: dict[str, str] = {}
        self.context_for_calls = 0

    def get_preference(self, key: str, default: str = "") -> str:
        return self.preferences.get(key, default)

    def set_preference(self, key: str, value: str) -> None:
        self.preferences[key] = value

    def context_for(self, query: str, limit: int = 5) -> str:
        self.context_for_calls += 1
        return ""

    def pending_tasks(self, *args, **kwargs) -> str:
        return ""


class PipelineRunner:
    def __init__(self) -> None:
        self.opened_urls: list[str] = []

    def open_application(self, app_key, executable, uri=None):
        raise AssertionError("Não devia abrir aplicações neste teste.")

    def open_path(self, path: Path):
        raise AssertionError("Não devia abrir caminhos neste teste.")

    def open_project(self, editor_executable, project_path: Path):
        raise AssertionError("Não devia abrir projetos neste teste.")

    def open_url(self, url: str):
        self.opened_urls.append(url)
        return DesktopActionResult(True, f"Abri o URL: {url}")


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "open_url",
        "Abre URLs permitidos.",
        ("desktop:open_url", "confirmation-required"),
        remember_result=False,
    )(open_url)
    registry.register(
        "get_open_windows",
        "Lista janelas abertas.",
        ("context:windows",),
        remember_result=False,
    )(get_open_windows)
    return registry


def make_engine(tmp_path: Path, llm: PipelineLLM | None = None):
    data = tmp_path / "data"
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    runner = PipelineRunner()
    memory = PipelineMemory()
    engine = AssistantEngine(
        llm=llm or PipelineLLM(),
        memory=ConversationMemory(data, "history.json", 20),
        long_term_memory=memory,
        tools=make_registry(),
        workspace_path=workspace,
        base_system_prompt=get_base_system_prompt(),
        presence_manager=PresenceManager(),
        desktop_action_runner=runner,
    )
    return engine, engine.llm, memory, runner


def assert_no_capability_leak(response: str) -> None:
    lowered = response.lower()
    forbidden = ("ajudar", "aplicação", "aplicacoes", "ficheiro", "workspace", "ferramenta", "capacidades")
    assert not any(word in lowered for word in forbidden)
    assert "você" not in lowered
    assert "seu" not in lowered
    assert "sua" not in lowered


def assert_social_response_is_contained(response: str) -> None:
    lowered = response.lower()
    forbidden = (
        "sabe?",
        "voce",
        "voc\u00ea",
        "seus",
        "sua",
        "quais sao as datas",
        "quais s\u00e3o as datas",
        "atividade de remar",
        "a praia e um lugar perfeito",
        "a praia \u00e9 um lugar perfeito",
        "e bom saber que estas bem",
        "\u00e9 bom saber que est\u00e1s bem",
    )
    assert not any(phrase in lowered for phrase in forbidden)
    assert response.count("?") <= 1
    assert sum(response.count(mark) for mark in ".!?") <= 2


def test_viva_como_estas_uses_social_fast_path_without_agent_or_context(tmp_path: Path) -> None:
    engine, llm, memory, runner = make_engine(tmp_path)

    response = engine.respond("Viva, como estás?")

    assert any(response.startswith(line) for line in not_measured_replies("pt-PT"))
    assert response.count("?") <= 1
    assert_no_capability_leak(response)
    assert llm.chat_calls == 0
    assert llm.choose_tool_calls == 0
    assert memory.context_for_calls == 0
    assert runner.opened_urls == []
    assert engine.last_cognitive_strategy is None
    assert not engine.agent.has_pending_confirmation()


def test_ola_is_short_social_fast_path(tmp_path: Path) -> None:
    engine, llm, memory, _runner = make_engine(tmp_path)

    response = engine.respond("Olá")

    assert response == "Olá! Como estás?"
    assert llm.chat_calls == 0
    assert llm.choose_tool_calls == 0
    assert memory.context_for_calls == 0


def test_viva_tudo_bem_contigo_uses_natural_social_reply(tmp_path: Path) -> None:
    engine, llm, memory, runner = make_engine(tmp_path)

    response = engine.respond("Viva, tudo bem contigo?")

    assert any(response.startswith(line) for line in not_measured_replies("pt-PT"))
    assert response.count("?") <= 1
    assert_social_response_is_contained(response)
    assert llm.chat_calls == 0
    assert llm.choose_tool_calls == 0
    assert memory.context_for_calls == 0
    assert runner.opened_urls == []


def test_tambem_estou_bem_does_not_start_interview(tmp_path: Path) -> None:
    engine, llm, memory, runner = make_engine(tmp_path)

    response = engine.respond("Tamb\u00e9m estou bem.")

    assert response == "Ainda bem."
    assert_social_response_is_contained(response)
    assert llm.chat_calls == 0
    assert llm.choose_tool_calls == 0
    assert memory.context_for_calls == 0
    assert runner.opened_urls == []


def test_casual_weekend_share_does_not_activate_planning(tmp_path: Path) -> None:
    engine, llm, memory, runner = make_engine(tmp_path)

    response = engine.respond("No fim de semana penso ir \u00e0 praia com uns amigos e remar.")

    assert response == "Parece um bom fim de semana. Praia, amigos e ir remar combinam bem."
    assert_social_response_is_contained(response)
    assert "plano" not in response.lower()
    assert "organizar" not in response.lower()
    assert llm.chat_calls == 0
    assert llm.choose_tool_calls == 0
    assert memory.context_for_calls == 0
    assert runner.opened_urls == []
    assert engine.last_cognitive_strategy is None


def test_real_casual_share_gets_short_specific_response(tmp_path: Path) -> None:
    engine, llm, memory, runner = make_engine(tmp_path)

    response = engine.respond(
        "Foi pac\u00edfica por acaso, correu tudo bem. "
        "Estive a trabalhar em ti, neste projeto, no Echo. "
        "No fim de semana penso que vou \u00e0 praia com uns amigos e remar."
    )

    assert response == (
        "Então tiveste uma semana tranquila, apesar de a passares parcialmente a corrigir-me. "
        "E esse fim de semana parece bem escolhido."
    )
    assert_social_response_is_contained(response)
    assert "quais" not in response.lower()
    assert llm.chat_calls == 0
    assert llm.choose_tool_calls == 0
    assert memory.context_for_calls == 0
    assert runner.opened_urls == []
    assert engine.last_cognitive_strategy is None


def test_greeting_with_emotional_content_is_not_consumed_as_pure_social(tmp_path: Path) -> None:
    engine, llm, _memory, runner = make_engine(tmp_path)

    response = engine.respond("Olá, estou preocupado com uma coisa.")

    assert response == "Isso parece estar a pesar-te. O que se passa?"
    assert llm.chat_calls >= 1
    assert llm.choose_tool_calls == 0
    assert runner.opened_urls == []
    assert not engine.agent.has_pending_confirmation()


def test_document_help_does_not_announce_tools_or_open_files(tmp_path: Path) -> None:
    llm = PipelineLLM("Claro. O que se passa com o documento?")
    engine, llm, _memory, runner = make_engine(tmp_path, llm)

    response = engine.respond("Preciso de ajuda com um documento.")

    assert response == "Claro. O que se passa com o documento?"
    assert "ficheiro" not in response.lower()
    assert "workspace" not in response.lower()
    assert llm.choose_tool_calls == 0
    assert runner.opened_urls == []


def test_open_google_still_uses_tool_confirmation(tmp_path: Path) -> None:
    engine, llm, memory, runner = make_engine(tmp_path)

    response = engine.respond("Abre o Google.")

    assert "Queres que abra este URL? https://www.google.com" in response
    assert engine.agent.has_pending_confirmation()
    assert llm.chat_calls == 0
    assert llm.choose_tool_calls == 0
    assert memory.context_for_calls == 0
    assert runner.opened_urls == []
