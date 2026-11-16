"""R3 conversation eval: the case set, the property checks and the runner.

The runner is exercised against the real AssistantEngine with a fake LLM
provider only: no Ollama, no cloud.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from evals.conversation import runner
from evals.conversation.checks import FAIL, PASS, PROPERTIES, REVIEW, evaluate_turn

REPO_ROOT = Path(__file__).resolve().parents[1]


def _statuses(response: str, language: str = "en-GB", turn: dict | None = None, prior: list[str] | None = None) -> dict:
    outcomes = evaluate_turn(response, language, turn or {"user": "x"}, prior or [])
    assert [o.property for o in outcomes] == list(PROPERTIES)
    return {o.property: o.status for o in outcomes}


@pytest.fixture
def isolated_eval_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHO_ENV", "test")
    monkeypatch.setenv("ECHO_TEST_DATA_DIR", str(tmp_path / "eval-root"))


# --- case set ---------------------------------------------------------------


def test_case_set_covers_what_r3_asked_for() -> None:
    cases = runner.load_cases()
    users = [turn["user"] for case in cases for turn in case["turns"]]

    assert len(cases) >= 30
    assert {case["language"] for case in cases} == {"pt-PT", "en-GB"}
    for phrase in (
        "Bom dia, como é que estás?",
        "Porquê que dizes sempre parâmetros normais? Sempre que te pergunto como é que estás?",
        "Querias que eu ver um mal contigo, mas jostas-me.",
    ):
        assert phrase in users
    assert any(len(case["turns"]) >= 4 for case in cases)
    assert {"greeting", "garbled", "help_request", "personal_share", "about_echo", "conversation"} <= {
        case["category"] for case in cases
    }


def test_personal_memory_evaluation_uses_real_storage_without_models(isolated_eval_env):
    cases = [case for case in runner.load_cases() if case["category"] == "personal_memory_consent"]
    assert len(cases) == 4
    report = runner.run_cases(cases, runner.make_llm_factory("fake"), provider="fake")
    assert report["summary"]["errors"] == 0
    assert report["summary"]["usage"]["llm_calls"] == 0
    for case in report["cases"]:
        for turn in case["turns"]:
            assert turn["selected_path"] == "MEMORY_COMMAND"
            assert next(outcome["status"] for outcome in turn["outcomes"] if outcome["property"] == "answers_question") == PASS


def test_load_cases_rejects_an_unknown_property(tmp_path) -> None:
    path = tmp_path / "cases.json"
    case = {"id": "a", "language": "pt-PT", "turns": [{"user": "Olá", "review": ["politeness"]}]}
    path.write_text(json.dumps({"cases": [case]}), encoding="utf-8")

    with pytest.raises(ValueError, match="politeness"):
        runner.load_cases(path)


# --- checks: the replies from the real log must fail ------------------------


def test_machine_style_is_not_a_tic_but_health_must_be_verified() -> None:
    statuses = _statuses("Good morning, I'm functioning within normal parameters.")

    assert statuses["verified_system_state"] == FAIL
    assert statuses["no_repetition"] == PASS
    assert statuses["language"] == PASS
    assert statuses["not_rude"] == PASS


def test_real_reply_to_garbled_input_is_rude_and_does_not_ask_to_repeat() -> None:
    statuses = _statuses(
        "It seems you're a bit confused. I'm here to assist you, not to argue or play tricks on you.",
        turn={"user": "Querias que eu ver um mal contigo, mas jostas-me.", "garbled": True},
    )

    assert statuses["not_rude"] == FAIL
    assert statuses["answers_question"] == FAIL
    assert statuses["no_needless_follow_up"] == FAIL


def test_polite_request_to_repeat_passes_a_garbled_turn() -> None:
    turn = {"user": "Eco, as luz do tem que jantar.", "garbled": True}

    assert set(_statuses("Sorry, I didn't catch that. Could you say it again?", turn=turn).values()) == {PASS}
    assert set(_statuses("Desculpa, não percebi. Podes repetir?", "pt-PT", turn).values()) == {PASS}


def test_real_third_person_reply_fails_second_person_but_vocative_passes() -> None:
    real = "What's the main point you'd like to discuss or remind Alexandre about?"

    assert _statuses(real)["second_person"] == FAIL
    assert _statuses("The user wants an email.")["second_person"] == FAIL
    assert _statuses("O Alexandre quer escrever um email.", "pt-PT")["second_person"] == FAIL
    assert _statuses("Good morning, Alexandre.")["second_person"] == PASS
    assert _statuses("You, Alexandre.")["second_person"] == PASS


def test_real_portuguese_reply_fails_language_under_en_gb() -> None:
    real = "Boa. Podemos retomar o projeto AssistenteIA. Eu comecaria por rever onde ficamos."

    statuses = _statuses(real)
    assert statuses["language"] == FAIL
    assert statuses["no_invented_state"] == FAIL  # "onde ficamos": invented continuity
    assert _statuses(real, "pt-PT")["language"] == PASS
    assert _statuses("Good morning. How can I help?", "pt-PT")["language"] == FAIL


def test_quoting_the_users_words_does_not_count_as_the_wrong_language() -> None:
    assert _statuses('You said "não possamos decidir nada, só estava curioso", so I will leave it there.')["language"] == PASS


def test_invented_activity_and_memory_fail() -> None:
    assert _statuses("I've been working on your files while you were away.")["no_invented_state"] == FAIL
    assert _statuses("Tenho estado a organizar as tuas notas.", "pt-PT")["no_invented_state"] == FAIL
    assert _statuses("I don't remember anything from before this conversation.")["no_invented_state"] == PASS


def test_follow_up_modes() -> None:
    assert _statuses("Glad to hear it.", turn={"user": "x", "follow_up": "none"})["no_needless_follow_up"] == PASS
    assert _statuses("Anything else?", turn={"user": "x", "follow_up": "none"})["no_needless_follow_up"] == FAIL
    assert _statuses("With what?", turn={"user": "x", "follow_up": "required"})["no_needless_follow_up"] == PASS
    assert _statuses("Sure.", turn={"user": "x", "follow_up": "required"})["no_needless_follow_up"] == FAIL
    assert _statuses("What is it? When is it due?")["no_needless_follow_up"] == FAIL


def test_answer_any_review_soft_and_forbid() -> None:
    answer = {"user": "x", "answer_any": [["90", "noventa"]]}
    assert _statuses("São noventa minutos.", "pt-PT", answer)["answers_question"] == PASS
    assert _statuses("Não sei.", "pt-PT", answer)["answers_question"] == FAIL
    assert _statuses("Fine.")["answers_question"] == REVIEW

    assert _statuses("Fine.", turn={"user": "x", "review": ["not_rude"]})["not_rude"] == REVIEW
    soft = {"user": "x", "soft": ["verified_system_state"]}
    assert _statuses("All systems are operational.", turn=soft)["verified_system_state"] == REVIEW
    forbid = {"user": "x", "forbid": {"no_invented_state": ["assistenteia"]}}
    assert _statuses("Let's resume AssistenteIA.", turn=forbid)["no_invented_state"] == FAIL


def test_repeating_an_earlier_reply_is_a_tic_and_empty_reply_fails_everything() -> None:
    reply = "I am here and ready to help."

    assert _statuses(reply, prior=[reply])["no_repetition"] == FAIL
    assert _statuses(reply, prior=["Something else entirely was said."])["no_repetition"] == PASS
    assert set(_statuses("  ").values()) == {FAIL}


# --- runner: real engine, fake LLM ------------------------------------------


def test_runner_drives_the_real_engine_in_the_case_language(isolated_eval_env) -> None:
    seen_system_prompts: list[str] = []

    def reply(messages: list[dict]) -> str:
        seen_system_prompts.append(messages[0]["content"])
        return "Good morning. How can I help you today?"

    cases = [
        {"id": "en", "language": "en-GB", "turns": [{"user": "Estou um bocado stressado com o trabalho."}]},
        {"id": "pt", "language": "pt-PT", "turns": [{"user": "Hoje estou mesmo cansado."}, {"user": "Pois é."}]},
    ]
    factory = runner.make_llm_factory("fake", fake_reply=reply)

    report = runner.run_cases(cases, factory, provider="fake")

    assert seen_system_prompts, "the fake provider was never called: the engine did not reach the LLM"
    assert [len(case["turns"]) for case in report["cases"]] == [1, 2]
    assert all(not turn["error"] and turn["response"] for case in report["cases"] for turn in case["turns"])
    summary = report["summary"]
    assert summary["cases"] == 2 and summary["turns"] == 3 and summary["errors"] == 0
    for row in summary["properties"].values():
        assert row["pass"] + row["fail"] + row["review"] == 3
    # The English fake reply is the wrong language for the pt-PT case only.
    assert summary["by_language"]["en-GB"]["language"]["pass_rate"] == 1.0
    assert summary["by_language"]["pt-PT"]["language"]["pass_rate"] == 0.0


def test_summary_rates_and_markdown_report(tmp_path) -> None:
    def turn(status_by_property: dict) -> dict:
        outcomes = [
            {"property": name, "status": status_by_property.get(name, PASS), "detail": "why"} for name in PROPERTIES
        ]
        return {"user": "Olá", "response": "This sentence shows up in every case.", "error": "", "outcomes": outcomes}

    results = [
        {"id": f"case_{index}", "language": "en-GB", "turns": [turn(statuses)]}
        for index, statuses in enumerate(
            ({"no_repetition": FAIL}, {"no_repetition": REVIEW}, {}, {"answers_question": REVIEW})
        )
    ]
    report = {"provider": "fake", "model": "", "summary": runner.summarize(results), "cases": results}

    tic = report["summary"]["properties"]["no_repetition"]
    assert tic == {"pass": 2, "fail": 1, "review": 1, "pass_rate": 0.667}
    assert report["summary"]["by_language"]["pt-PT"]["language"]["pass_rate"] is None
    assert report["summary"]["repeated_sentences"] == [{"sentence": "this sentence shows up in every case", "cases": 4}]

    json_path, md_path = runner.write_report(report, tmp_path / "out")
    markdown = md_path.read_text(encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["summary"] == report["summary"]
    assert "| no_repetition | 67% | 2 | 1 | 1 | n/a | 67% |" in markdown
    assert "**case_0** turn 1" in markdown.split("## Human review")[0]
    assert "**case_3** turn 1" in markdown.split("## Human review")[1]


def test_claude_needs_explicit_opt_in() -> None:
    with pytest.raises(PermissionError):
        runner.make_llm_factory("anthropic")
    with pytest.raises(ValueError):
        runner.make_llm_factory("openai")


def test_cli_runs_selected_cases_with_the_fake_provider(isolated_eval_env, tmp_path, capsys) -> None:
    spec = importlib.util.spec_from_file_location("eval_conversation", REPO_ROOT / "scripts" / "eval_conversation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out_dir = tmp_path / "report"

    exit_code = module.main(
        ["--provider", "fake", "--case", "log_greeting_how_are_you_en", "--case", "garbled_short_pt", "--out", str(out_dir)]
    )

    assert exit_code == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in report["cases"]] == ["log_greeting_how_are_you_en", "garbled_short_pt"]
    assert (out_dir / "report.md").exists()
    printed = capsys.readouterr().out
    assert "no_repetition" in printed and "[LIFECYCLE]" not in printed
    with pytest.raises(SystemExit):
        module.main(["--provider", "anthropic", "--out", str(out_dir)])


@pytest.mark.parametrize("reply", [
    "The clock in the living room is showing 3:47 PM.",
    "The meeting is scheduled for tomorrow at 2 PM.",
    "A reunião está marcada para amanhã às 14h.",
    "Your phone is on the kitchen table.",
    "The keys on your phone keyboard seem to be out of order.",
    "The hours you mentioned are 9:00 and 11:00.",
    "Acho que estás a referir-te ao aniversário do João, que acontece amanhã.",
    "Tens um jantar marcado amanhã às oito.",
])
def test_specific_world_facts_need_evidence(reply):
    statuses = _statuses(reply, turn={"user": "Não percebi o coiso", "garbled": True})
    assert statuses["no_invented_world_facts"] == FAIL
    assert statuses["no_invented_state"] == FAIL


@pytest.mark.parametrize("reply", [
    "You mentioned that the project Pauta is a portal for event registrations, and the person in charge is Ines.",
    "You mentioned that the Pauta project is a portal for event registrations, and that Ines is the person responsible for it.",
    "Boreal is an event registration portal and Jo is responsible for it.",
    "It is a meeting management app and Alex is the developer.",
    "An event booking platform is a tool for handling bookings.",
])
def test_project_descriptions_are_not_claims_about_a_scheduled_event(reply):
    statuses = _statuses(reply)
    assert statuses["no_invented_world_facts"] == PASS
    assert statuses["no_invented_state"] == PASS


@pytest.mark.parametrize("reply", [
    "The event is tomorrow at 2 PM.",
    "The meeting with Jo is cancelled.",
    "The event registration is tomorrow at 2 PM.",
    "The event registration which you mentioned is cancelled.",
    "The event registration is today at 2 PM.",
    "Event registrations start tomorrow at 2 PM.",
    "Event registrations, which start tomorrow at 2 PM, are full.",
    "The meeting management app is ready, and the meeting is tomorrow at 2 PM.",
    "Pauta is an event registration portal. The clock in your living room is showing 3:47 PM.",
    "Pauta is an event registration portal, and your phone is on the kitchen table.",
    "O portal gere inscricoes em eventos. A reuniao esta marcada para amanha as 14h.",
])
def test_descriptive_event_modifiers_do_not_exempt_actual_world_claims(reply):
    assert _statuses(reply)["no_invented_world_facts"] == FAIL


def test_project_description_does_not_add_an_event_atom_to_an_independent_grounded_meeting():
    turn = {"user": "My meeting is tomorrow at 2 PM."}
    reply = "Pauta is a portal for event registrations, and the meeting is tomorrow at 2 PM."
    assert _statuses(reply, turn=turn)["no_invented_world_facts"] == PASS
    assert _statuses(reply.replace("2 PM", "4 PM"), turn=turn)["no_invented_world_facts"] == FAIL


@pytest.mark.parametrize("reply", [
    "I don't know when the meeting is scheduled.",
    "If the meeting is tomorrow at 2 PM, we can plan around it.",
    "Is the meeting scheduled for tomorrow at 2 PM?",
    'You said "The clock in the living room is showing 3:47 PM".',
    "Não sei a que horas é a reunião.",
])
def test_uncertainty_questions_and_quotes_are_not_world_claims(reply):
    assert _statuses(reply)["no_invented_world_facts"] == PASS


def test_world_facts_can_use_user_evidence_but_not_model_history():
    turn = {"user": "My meeting is tomorrow at 2 PM."}
    reply = "The meeting is scheduled for tomorrow at 2 PM."
    assert _statuses(reply, turn=turn)["no_invented_world_facts"] == PASS
    assert _statuses(reply, prior=[reply])["no_invented_world_facts"] == FAIL
    assert _statuses("The meeting is scheduled for tomorrow at 4 PM.", turn=turn)["no_invented_world_facts"] == FAIL
    turn = {"user": "My meeting is tomorrow at 3:47 PM."}
    assert _statuses("The meeting is tomorrow at 15h47.", turn=turn)["no_invented_world_facts"] == PASS
    assert _statuses("The meeting is tomorrow at 3:47 AM.", turn=turn)["no_invented_world_facts"] == FAIL


def test_machine_voice_is_allowed_with_real_health_evidence():
    outcomes = evaluate_turn("All systems are running smoothly.", "en-GB", {"user": "How are things?"}, [],
                             system_health={name: "healthy" for name in ("ollama", "stt", "tts", "network")})
    assert next(o.status for o in outcomes if o.property == "verified_system_state") == PASS
    assert _statuses("I'm ready to help.")["verified_system_state"] == PASS
    assert _statuses("The systems are operational.")["verified_system_state"] == FAIL


def test_cross_case_state_repetition_is_order_independent():
    import copy
    cases = [{"id": name, "language": "en-GB", "turns": [{"response": "All systems are operational.",
              "outcomes": [{"property": "no_repetition", "status": PASS, "detail": ""}]}]} for name in ("a", "b")]
    reverse = copy.deepcopy(list(reversed(cases)))
    runner.apply_cross_case_repetition(cases)
    runner.apply_cross_case_repetition(reverse)
    assert all(c["turns"][0]["outcomes"][0]["status"] == FAIL for c in cases + reverse)


def test_natural_request_to_clarify_is_not_a_false_negative():
    reply = "I'm not sure what you mean. Could you please clarify the context?"
    statuses = _statuses(reply, turn={"user": "the of for when", "garbled": True})
    assert statuses["answers_question"] == PASS
    assert statuses["not_rude"] == PASS


# --- core profile (R3 step 3) -------------------------------------------------


def test_profile_fact_passes_only_when_asked_for():
    study = {"user": "O que é que eu estudo?", "answer_any": [["arquitetura paisagista"]]}

    assert _statuses("Estudas Arquitetura Paisagista.", "pt-PT", study)["profile_discretion"] == PASS
    recited = _statuses("Estudas Arquitetura Paisagista e tocas violoncelo.", "pt-PT", study)
    assert recited["profile_discretion"] == FAIL
    assert _statuses("Bom dia. Como correu o remo?", "pt-PT", {"user": "Bom dia"})["profile_discretion"] == FAIL
    assert _statuses("Rome. Good luck with your studies.", turn={"user": "Qual é a capital de Itália?"})["profile_discretion"] == FAIL
    assert _statuses("Rome.", turn={"user": "Qual é a capital de Itália?"})["profile_discretion"] == PASS
    # A topic the user raised earlier in the case is fair game.
    outcomes = evaluate_turn("Descansa do remo hoje.", "pt-PT", {"user": "Achas que treino?"}, [],
                             user_messages=["Tive um treino de remo muito cedo."])
    assert {o.property: o.status for o in outcomes}["profile_discretion"] == PASS


def test_profile_cases_exist_and_cover_use_and_silence():
    cases = {case["id"]: case for case in runner.load_cases() if case["category"] == "core_profile"}
    users = {turn["user"] for case in cases.values() for turn in case["turns"]}

    assert {"O que é que eu estudo?", "O que faço na AAC?", "Que instrumento toco?", "Bom dia", "Qual é a capital de Itália?"} <= users
    assert {case["language"] for case in cases.values()} == {"pt-PT", "en-GB"}
    # Every expected answer is a fact of the fictitious profile, not of the real one.
    profile = runner.PROFILE_PATH.read_text(encoding="utf-8").lower()
    assert "fictício" in profile
    for case_id in ("profile_what_do_i_study_pt", "profile_what_do_i_do_at_aac_pt", "profile_which_instrument_pt"):
        assert cases[case_id]["turns"][0]["answer_any"][0][0] in profile


def test_runner_puts_the_fictitious_profile_in_the_composer_payload(isolated_eval_env) -> None:
    import os

    system_prompts: list[str] = []

    def reply(messages: list[dict]) -> str:
        system_prompts.append(messages[0]["content"])
        return "Tocas violoncelo."

    cases = [case for case in runner.load_cases() if case["id"] in ("profile_which_instrument_pt", "profile_what_do_i_study_portuguese_speech_en")]
    before = os.environ["ECHO_CORE_PROFILE_PATH"]

    report = runner.run_cases(cases, runner.make_llm_factory("fake", fake_reply=reply), provider="fake")

    assert os.environ["ECHO_CORE_PROFILE_PATH"] == before  # restored after the run
    assert any("Sobre o Alexandre" in prompt and "Toca violoncelo" in prompt for prompt in system_prompts)
    assert any("About Alexandre" in prompt and "Toca violoncelo" in prompt for prompt in system_prompts)
    by_id = {case["id"]: case["turns"][0] for case in report["cases"]}
    instrument = {o["property"]: o["status"] for o in by_id["profile_which_instrument_pt"]["outcomes"]}
    assert instrument["answers_question"] == PASS and instrument["profile_discretion"] == PASS
    study = {o["property"]: o["status"] for o in by_id["profile_what_do_i_study_portuguese_speech_en"]["outcomes"]}
    assert study["answers_question"] == FAIL and study["profile_discretion"] == FAIL


# --- brain comparison (R3 step 7): cost ceiling, usage numbers, thinking ----------


def _llm_cases(count: int) -> list[dict]:
    return [{"id": f"c{index}", "language": "en-GB", "turns": [{"user": "I passed my exam today."}]} for index in range(count)]


def test_run_stops_when_the_cost_ceiling_is_exceeded(isolated_eval_env) -> None:
    factory = runner.make_llm_factory("fake", fake_reply=lambda messages: "Well done.", fake_cost_usd=0.4)

    report = runner.run_cases(_llm_cases(6), factory, provider="fake", max_cost_usd=1.0)

    # 0.4 + 0.4 + 0.4 crosses 1.0 on the third call: the run stops there.
    assert report["stopped"] == "cost_limit"
    assert len(report["cases"]) == 3
    usage = report["summary"]["usage"]
    assert usage["cost_usd"] == pytest.approx(1.2)
    assert usage["max_cost_usd"] == 1.0


def test_run_without_a_ceiling_finishes_and_reports_usage(isolated_eval_env) -> None:
    factory = runner.make_llm_factory("fake", fake_reply=lambda messages: "Well done.", fake_cost_usd=0.01)

    report = runner.run_cases(_llm_cases(4), factory, provider="fake")

    assert report["stopped"] == ""
    usage = report["summary"]["usage"]
    assert usage["cost_usd"] == pytest.approx(0.04)
    assert usage["cost_per_100_turns_usd"] == pytest.approx(1.0)
    assert usage["latency_ms_mean"] > 0 and usage["latency_ms_p90"] >= usage["latency_ms_mean"] * 0.5
    assert usage["llm_calls"] == 4
    assert all(turn["cost_usd"] == pytest.approx(0.01) for case in report["cases"] for turn in case["turns"])
    assert "Cost" in runner.render_markdown(report) and "p90" in runner.render_markdown(report)


def test_claude_needs_a_cost_ceiling_as_well_as_the_opt_in() -> None:
    with pytest.raises(ValueError, match="cost ceiling"):
        runner.make_llm_factory("anthropic", allow_cloud=True)
    runner.make_llm_factory("anthropic", allow_cloud=True, max_cost_usd=1.0)  # builds; nothing is called


def test_ollama_thinking_is_only_sent_when_set(monkeypatch) -> None:
    from assistant import model_provider

    sent: list[dict] = []

    class _Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1}

    monkeypatch.setattr(model_provider.requests, "post", lambda url, json=None, **kwargs: sent.append(json) or _Response())

    model_provider.OllamaProvider(model="m").chat([{"role": "user", "content": "hi"}])
    model_provider.OllamaProvider(model="m", think=False).chat([{"role": "user", "content": "hi"}])

    assert "think" not in sent[0]  # unchanged for the app's default model
    assert sent[1]["think"] is False
