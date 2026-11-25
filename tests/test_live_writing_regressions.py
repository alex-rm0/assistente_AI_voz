from __future__ import annotations

import pytest

from tests.test_automatic_routing_regressions import make_engine


def english_engine(tmp_path, replies=None):
    engine, _, local, _ = make_engine(tmp_path, mode="local", ollama_replies=replies)
    engine._set_response_language("en-GB")
    return engine, local


def test_task_display_after_restart_does_not_turn_old_email_text_into_a_live_inbox(tmp_path):
    engine, local = english_engine(tmp_path)
    engine.memory.append_pair("Vamos escrever um mail.", "Your inbox has 17 unread messages.")
    response = engine.respond("Ja nao me lembro o que estavamos a fazer. Consegues mostrar-me uma tarefa de cada vez?")
    assert "no task" in response.lower()
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    response = engine.respond("A do mail, por favor.")
    assert "email" in response.lower() and "inbox" not in response.lower()
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    assert local.calls == []


def test_one_task_at_a_time_and_elliptical_email_reference_use_real_artifacts(tmp_path):
    engine, local = english_engine(tmp_path)
    email_id = collected_email(engine)
    email = engine._pending_writing_task
    original = (email.recipient, email.purpose, email.subject, email.awaiting_field)
    engine.respond("Vamos preparar umas ferias em Estocolmo.")
    trip_id = engine._work_session.active_task.active_artifact_id
    engine.respond("Consegues mostrar-me uma tarefa de cada vez?")
    assert engine._work_session.attention.focus_object_id == trip_id
    response = engine.respond("A do mail, por favor.")
    assert engine._work_session.attention.focus_object_id == email_id
    assert (email.recipient, email.purpose, email.subject, email.awaiting_field) == original
    assert "inbox" not in response.lower()
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    assert local.calls == []


@pytest.mark.parametrize("message", ["A do mail, por favor.", "The email one, please."])
def test_elliptical_email_selection_displays_the_existing_draft(tmp_path, message):
    draft = "Subject: Meeting\n\nDear Francisca and Karina,\n\nCan you attend this week at 21:30?\n\nAlexandre"
    engine, local = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    assert engine.respond("Escreve o rascunho.") == draft
    calls = len(local.calls)
    assert engine.respond(message) == draft
    assert engine._work_session.attention.focus_object_id == artifact
    assert len(local.calls) == calls


@pytest.mark.parametrize("message", ["Nao mostres uma tarefa de cada vez.", "Don't show one task at a time."])
def test_task_display_does_not_execute_a_negated_request(tmp_path, message):
    from assistant.writing_continuity import try_written_email_reference
    engine, _ = english_engine(tmp_path)
    assert try_written_email_reference(engine, message) is None
    assert engine._work_session.attention is None


@pytest.mark.parametrize("message,reply", [
    ("Agora preciso que guardes isso num fecheiro, num workspace, por favor.", "I've saved the note in a workspace."),
    ("Qual é o nome do fecheiro?", 'It\'s saved in a workspace named "Reunião da Semana".'),
    ("Porquê que aparece ainda a task no ecrã?", "The task was saved, but it's still visible because it's been added to the current day's schedule."),
    ("Então acrescenta mais um e-mail para ver como fica no ecrã.", "I've added the new email to the workspace."),
])
def test_unexecuted_write_claim_is_not_shown(tmp_path, message, reply):
    engine, local = english_engine(tmp_path)
    response = engine._complete_turn(message, reply, "RESPONSE_COMPOSER", selected_path="GENERAL_CONVERSATION")
    assert response != reply
    assert engine._last_response_blocked is True
    assert local.calls == []


@pytest.mark.parametrize("reply", [
    "I can help you save the email.",
    "You said you saved the file yesterday.",
    'The example says: "I have saved the note in a workspace."',
])
def test_nonexecuting_or_attributed_text_is_not_a_false_action(tmp_path, reply):
    engine, _ = english_engine(tmp_path)
    assert engine._complete_turn("Explica isso.", reply, "RESPONSE_COMPOSER", selected_path="GENERAL_CONVERSATION") == reply


def test_email_body_is_not_mistaken_for_assistant_execution(tmp_path):
    engine, _ = english_engine(tmp_path)
    email = "Subject: Update\n\nHi Ana,\n\nI've saved the note in a workspace.\n\nAlexandre"
    assert engine._complete_turn("Escreve o email.", email, "WRITING_WORKFLOW", technical=True, selected_path="WRITING_TASK") == email


def collected_email(engine):
    engine.respond("Por acaso preciso ajudar a escrever um mail?")
    artifact = engine._pending_writing_task.active_artifact_id
    engine.respond("Francisca e Karina")
    engine.respond("Queria perguntar se podem vir à reunião desta semana que é às 9h30 da noite.")
    return artifact


@pytest.mark.parametrize("separator", [". ", ", ", " "])
def test_first_recipient_answer_with_spelling_correction_stays_in_workflow(tmp_path, separator):
    engine, local = english_engine(tmp_path)
    engine.respond("Cheguei agora da reunião de direção. Queria já preparar um mail contigo.")
    task = engine._pending_writing_task
    artifact = task.active_artifact_id
    response = engine.respond("Francisca e Karina" + separator + "Karina é com C.")
    assert engine._pending_writing_task is task
    assert task.active_artifact_id == artifact
    assert task.recipient == "Francisca e Carina"
    assert task.awaiting_field == "purpose"
    assert engine.get_last_turn_telemetry()["selected_path"] == "WRITING_TASK"
    assert "comment" not in response.lower()
    assert engine._work_session.objects[artifact].payload["recipient"] == task.recipient
    engine.respond("O email é para saber se vêm à reunião da próxima semana.")
    assert not task.missing_fields
    assert "próxima semana" in (task.subject or task.purpose)
    assert engine._work_session.objects[artifact].payload["status"] == "ready_to_draft"
    assert local.calls == []


@pytest.mark.parametrize("message", [
    "Francisca e Karina. Joana é com C.",
    "Francisca e Karina. Abre o terminal.",
])
def test_compound_recipient_does_not_invent_a_correction_or_store_an_instruction(message):
    from assistant.conversation import _extract_contextual_writing_recipient
    assert _extract_contextual_writing_recipient(message) == ""


@pytest.mark.parametrize("recipient", ["João d’Ávila", "Ana-Maria", "João M. Carvalho", "ana.silva+equipa@example.com"])
def test_recipient_intake_preserves_names_initials_and_addresses(recipient):
    from assistant.conversation import _extract_contextual_writing_recipient
    assert _extract_contextual_writing_recipient(recipient).casefold() == recipient.casefold()


@pytest.mark.parametrize("voice", [False, True])
def test_exact_voice_log_email_flow_keeps_canonical_fields_until_generation_and_save(tmp_path, voice):
    from assistant.turn_input import TurnInput
    draft = "Subject: Meeting next week\n\nDear Francisca and Carina,\n\nCan you attend the meeting next week?\n\nBest regards,\nAlexandre"
    engine, local = english_engine(tmp_path, [draft])
    engine.respond("Cheguei agora da reunião de direção. Queria já preparar um mail contigo.")
    task = engine._pending_writing_task
    artifact = task.active_artifact_id
    for message in (
        "Francisca e Karina. Karina é com C.",
        "O email é para saber se vêm à reunião da próxima semana.",
        "Volte então à preparação do email.",
        "Não, apenas perguntar se elas podem vir à reunião.",
    ):
        incoming = TurnInput(text=message, source="voice", capture_id=message[:15], session_id="log-12-11",
                             capture_mode="active", stt_model="large-v3-turbo", avg_logprob=-0.3) if voice else message
        engine.respond(incoming)
        telemetry = engine.get_last_turn_telemetry()
        assert telemetry["selected_path"] in {"WRITING_TASK", "TASK_RESUME"}
        assert telemetry["llm_calls"] == 0
        assert engine._pending_writing_task is task
        assert task.active_artifact_id == artifact
        assert "Volte" not in (task.subject + task.purpose)
    assert task.recipient == "Francisca e Carina"
    assert "próxima semana" in task.subject + task.purpose
    assert "apenas perguntar" in task.subject + task.purpose
    response = engine.respond("Podes escrever o rascunho.")
    assert response == draft
    assert len(local.calls) == 1
    assert engine.get_last_turn_telemetry()["selected_path"] == "WRITING_TASK"
    assert engine._work_session.objects[artifact].payload["draft_content"] == draft
    response = engine.respond("Guarda o rascunho num ficheiro na workspace.")
    filename = engine._work_session.objects[artifact].payload["saved_file"].removeprefix("workspace/")
    assert (engine.workspace_path / filename).read_text(encoding="utf-8") == draft
    assert filename in response
    assert len(local.calls) == 1


@pytest.mark.parametrize("message", [
    "Não quero escrever o email.", "Não, apenas comparar Samsung com Apple.",
    "Não, apenas preparar umas férias.",
    "Não, apenas perguntar que horas são.",
])
def test_purpose_clarification_does_not_capture_negation_or_other_activities(tmp_path, message):
    from assistant.writing_continuity import clarify_pending_email_purpose
    engine, _ = english_engine(tmp_path)
    collected_email(engine)
    task = engine._pending_writing_task
    before = (task.subject, task.purpose, list(task.known_facts))
    assert clarify_pending_email_purpose(engine, message) is None
    assert (task.subject, task.purpose, task.known_facts) == before


@pytest.mark.parametrize("message", [
    "Pois é, preciso que corrijas umas coisas no email. Consegues abrir a tarefa?",
    "Quero pegar na tarefa do mail. Abro uma tarefa com o mail.",
    "Vamos continuar aqui a tarefa do mail, por favor.",
])
def test_live_email_reference_resumes_same_workflow_without_tools(tmp_path, message):
    engine, local = english_engine(tmp_path)
    artifact = collected_email(engine)
    before = engine._pending_writing_task.recipient
    response = engine.respond(message)
    assert engine._pending_writing_task.active_artifact_id == artifact
    assert engine._pending_writing_task.recipient == before
    assert "gmail" not in response.lower()
    assert engine._work_session.attention.focus_object_id == artifact
    assert not engine.agent.has_pending_confirmation()
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    assert local.calls == []


@pytest.mark.parametrize("message", [
    "Consegues ler o mail, por favor?", "Consejo me ler o mail, por favor?",
    "Read the email draft, please.",
])
def test_live_read_email_uses_canonical_draft_not_filename(tmp_path, message):
    draft = "Subject: Meeting\n\nDear Francisca and Karina,\n\nCan you attend this week at 21:30?\n\nAlexandre"
    engine, local = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    engine.respond("Guarda isso num ficheiro.")
    calls_before = len(local.calls)
    response = engine.respond(message)
    assert draft in response
    assert engine._work_session.attention.focus_object_id == artifact
    assert engine._work_session.objects[artifact].payload["draft_content"] == draft
    assert "workspace_search" not in engine.get_last_turn_telemetry()["tools_used"]
    assert len(local.calls) == calls_before


@pytest.mark.parametrize("message", [
    "abre o Gmail", "abre o mail no browser", "lê o ficheiro email_resumo_novo.txt",
    "não abras a tarefa do email", "Don't read the email draft",
])
def test_email_reference_does_not_capture_apps_files_or_negation(message):
    from assistant.writing_continuity import is_email_resume_request, is_email_read_request
    assert not is_email_resume_request(message)
    assert not is_email_read_request(message)


@pytest.mark.parametrize("resume_first", [False, True])
def test_saved_email_survives_trip_and_can_resume_and_read_without_model(tmp_path, resume_first):
    draft = "Subject: Meeting\n\nDear Francisca and Karina,\n\nCan you attend this week at 21:30?\n\nAlexandre"
    engine, local = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    engine.respond("Guarda isso num ficheiro.")
    saved = engine._work_session.objects[artifact].payload["saved_file"]
    engine.respond("Vamos também preparar umas férias em Estocolmo.")
    trip = engine._work_session.active_task
    trip_fields = (dict(trip.entities), dict(trip.parameters), list(trip.collected_facts))
    calls = len(local.calls)
    if resume_first:
        response = engine.respond("volta ao email")
        assert engine.get_last_turn_telemetry()["llm_calls"] == 0
        assert engine._work_session.attention.focus_object_id == artifact
        assert "trip" not in response.lower()
    for message in ("Lê o mail, por favor.", "Consegues ler o mail, por favor?"):
        assert draft in engine.respond(message)
        assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    assert len(local.calls) == calls
    assert engine._work_session.objects[artifact].payload["saved_file"] == saved
    assert (dict(trip.entities), dict(trip.parameters), list(trip.collected_facts)) == trip_fields


@pytest.mark.parametrize("target", ["gmail", "www.youtube.com", "https://www.google.com"])
def test_external_site_with_existing_workspace_objects_still_requires_confirmation(tmp_path, target):
    engine, local = english_engine(tmp_path)
    collected_email(engine)
    engine.respond("Vamos também preparar umas férias em Estocolmo.")
    response = engine.respond("abre " + target)
    assert engine.agent.has_pending_confirmation()
    assert response.startswith("Would you like me to open")
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    assert "cancelled" in engine.respond("Não.")
    assert not engine.agent.has_pending_confirmation()
    assert local.calls == []


def test_name_spelling_correction_stays_in_workflow(tmp_path):
    engine, local = english_engine(tmp_path)
    artifact = collected_email(engine)
    response = engine.respond("Escreveste mal Karina. Karina é com C.")
    assert "Carina" in response
    assert engine._pending_writing_task.recipient == "Francisca e Karina"
    response = engine.respond("Exatamente. Quero que corrijas, por favor.")
    assert engine._pending_writing_task.recipient == "Francisca e Carina"
    assert engine._pending_writing_task.active_artifact_id == artifact
    assert engine._work_session.objects[artifact].payload["recipient"] == "Francisca e Carina"
    assert engine.get_last_turn_telemetry()["selected_path"] == "WRITING_TASK"
    assert local.calls == []


def test_real_log_flow_saves_canonical_email_and_adds_another(tmp_path):
    draft = "Subject: Meeting this week\n\nDear Francisca and Carina,\n\nCan you attend the meeting this week at 9:30 PM?\n\nBest regards,\nAlexandre"
    engine, local = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    engine.respond("Escreveste mal Karina. Karina é com C.")
    engine.respond("Exatamente. Quero que corrijas, por favor.")
    response = engine.respond("Agora preciso que guardes isso num fecheiro, num workspace, por favor.")
    assert "Saved" in response
    assert engine._work_session.objects[artifact].payload["draft_content"] == draft
    assert len(local.calls) == 1
    saved_name = engine._work_session.objects[artifact].payload["saved_file"]
    assert (engine.workspace_path / saved_name.removeprefix("workspace/")).read_text(encoding="utf-8") == draft
    assert engine._last_fast_tools_used == ("create_workspace_file",)
    response = engine.respond("Qual é o nome do fecheiro?")
    assert saved_name in response
    response = engine.respond("Porquê que aparece ainda a task no ecrã? Obrigado.")
    assert "open" in response
    assert "schedule" not in response
    engine.respond("Então acrescenta mais um e-mail para ver como é que fica no ecrã.")
    assert engine._pending_writing_task.active_artifact_id != artifact
    assert len([obj for obj in engine._work_session.objects.values() if obj.kind == "writing_task"]) == 2
    assert engine._work_session.objects[artifact].payload["draft_content"] == draft
    assert len(local.calls) == 1


def test_failed_draft_generation_never_writes_a_file(tmp_path):
    engine, _ = english_engine(tmp_path, ["I've saved the email in the workspace."])
    artifact = collected_email(engine)
    response = engine.respond("Guarda isso num ficheiro chamado teste.txt")
    assert "couldn't" in response
    assert not (engine.workspace_path / "teste.txt").exists()
    assert engine._pending_writing_task.active_artifact_id == artifact
    assert not engine._work_session.objects[artifact].payload.get("draft_content")


def test_recipient_spelling_proposal_can_be_declined(tmp_path):
    engine, local = english_engine(tmp_path)
    artifact = collected_email(engine)
    engine.respond("Karina é com C.")
    engine.respond("Não.")
    assert engine._pending_writing_task.recipient == "Francisca e Karina"
    assert engine._pending_writing_task.proposed_recipient_correction is None
    assert engine._pending_writing_task.active_artifact_id == artifact
    assert local.calls == []


def test_failed_save_has_no_success_receipt(tmp_path):
    draft = "Subject: Meeting\n\nHi Francisca and Karina,\n\nCan you attend this week at 21:30?\n\nAlexandre"
    engine, _ = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    engine.respond("Guarda isso num ficheiro.")
    engine.respond("Guarda o rascunho em existing.txt")
    before = (engine.workspace_path / "existing.txt").read_text(encoding="utf-8")
    engine.respond("Guarda o rascunho em existing.txt")
    assert (engine.workspace_path / "existing.txt").read_text(encoding="utf-8") == before
    assert engine._work_session.objects[artifact].payload["saved_file"] == "workspace/existing.txt"


def test_machine_footer_does_not_become_email_content(tmp_path):
    draft = "Subject: Meeting\n\nHi Francisca and Karina,\n\nCan you attend?\n\nAlexandre\n\nSystem checks: All circuits awake."
    engine, _ = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    engine.respond("Guarda isso num ficheiro.")
    assert engine._pending_writing_task is not None
    assert not engine._work_session.objects[artifact].payload.get("draft_content")


@pytest.mark.parametrize("instruction,expected", [
    ("às 9h30 da noite", 21 * 60 + 30),
    ("às 9h30 da manhã", 9 * 60 + 30),
    ("at 9:30 PM", 21 * 60 + 30),
    ("às 3h15 da tarde", 15 * 60 + 15),
])
def test_explicit_time_period_is_preserved(instruction, expected):
    from assistant.conversation import _requested_writing_clock
    assert _requested_writing_clock(instruction) == expected


def test_initial_email_with_missing_period_cannot_be_exported(tmp_path):
    draft = "Subject: Meeting\n\nDear Francisca and Karina,\n\nCan you attend this week at 9:30?\n\nAlexandre"
    engine, local = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    response = engine.respond("Guarda o rascunho em meeting.txt")
    assert "couldn't" in response
    assert not engine._work_session.objects[artifact].payload.get("draft_content")
    assert not (engine.workspace_path / "meeting.txt").exists()
    assert "21:30" in str(local.calls[0]["messages"])


def test_initial_email_accepts_equivalent_twenty_four_hour_time(tmp_path):
    draft = "Subject: Meeting\n\nDear Francisca and Karina,\n\nCan you attend this week at 21:30?\n\nAlexandre"
    engine, local = english_engine(tmp_path, [draft])
    artifact = collected_email(engine)
    engine.respond("Guarda o rascunho em meeting.txt")
    assert engine._work_session.objects[artifact].payload["draft_content"] == draft
    assert len(local.calls) == 1


def test_automatic_names_do_not_overwrite_existing_files(tmp_path):
    from assistant.conversation import _automatic_export_filename
    (tmp_path / "ferias_estocolmo.txt").write_text("original", encoding="utf-8")
    assert _automatic_export_filename(tmp_path, "Férias: Estocolmo") == "ferias_estocolmo_2.txt"
    assert (tmp_path / "ferias_estocolmo.txt").read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("title", ["../../C:\\Windows\\notes", "CON", "...", "A" * 250])
def test_automatic_export_name_is_a_safe_local_text_filename(tmp_path, title):
    from assistant.conversation import _automatic_export_filename
    filename = _automatic_export_filename(tmp_path, title)
    assert filename.endswith(".txt") and len(filename) < 100
    assert "/" not in filename and "\\" not in filename and ":" not in filename
    assert filename.split(".")[0].upper() != "CON"

@pytest.mark.parametrize("message", ["Agora minimiza esta tarefa.", "Quero que minimize a tarefa."])
def test_spoken_minimize_targets_the_visible_email(tmp_path, message):
    engine, _ = english_engine(tmp_path, [
        "Subject: Meeting\n\nDear Francisca and Karina,\n\nCan you attend this week at 21:30?\n\nAlexandre"
    ])
    artifact = collected_email(engine)
    engine.respond("Escreve o rascunho.")
    engine.respond(message)
    assert engine._work_session.attention.object_states[artifact] == "minimized"

def test_short_email_correction_recovers_the_writing_request(tmp_path):
    engine, _ = english_engine(tmp_path, ["What would you like help with?"])
    engine.respond("Aqui quero escrever um mel.")
    response = engine.respond("Um e-mail.")
    assert response == "Who is the email for?"
