from assistant.memory import ConversationMemory
from tests.test_response_pipeline import make_engine


def test_new_engine_keeps_saved_history_for_recall_but_not_live_dialogue(tmp_path):
    memory = ConversationMemory(tmp_path / "data", "history.json", 20)
    memory.append_pair("Vamos escrever um mail.", "Shall I open the summer tasks?")
    before = memory.load()
    saved_bytes = (tmp_path / "data" / "history.json").read_bytes()
    engine, _, _, _ = make_engine(tmp_path)
    assert engine.memory.load() == before
    assert engine._recent_conversation_history("Como estas?") == []
    assert engine._work_session.objects == {}
    assert (tmp_path / "data" / "history.json").read_bytes() == saved_bytes


def test_session_history_survives_persistent_history_eviction(tmp_path):
    memory = ConversationMemory(tmp_path / "data", "history.json", 4)
    memory.append_pair("Old task", "Shall I open it?")
    memory.begin_current_conversation()
    for number in range(4):
        memory.append_pair(f"Current {number}", f"Reply {number}")
    assert memory.load_current_conversation() == memory.load()
    assert memory.load_current_conversation()[0]["content"] == "Current 2"


def test_old_questions_do_not_block_first_social_reciprocity(tmp_path):
    memory = ConversationMemory(tmp_path / "data", "history.json", 20)
    memory.append_pair("Earlier", "Which project?")
    memory.append_pair("Another", "What shall we do?")
    engine, _, _, _ = make_engine(tmp_path)
    engine._set_response_language("en-GB")
    assert "?" in engine.respond("Como estas?")
    assert len(engine.memory.load()) == 6


def test_source_challenge_excludes_the_challenged_assistant_claim_before_composition(tmp_path):
    engine, _, _, _ = make_engine(tmp_path)
    engine.memory.append_pair("A do mail.", "Your inbox has 17 unread messages.")
    for challenge in ("Onde e que foste buscar essa informacao?", "Where did you get that information?",
                      "Nao consigo ver.", "Esse nao e meu?", "That isn't mine."):
        history = engine._recent_conversation_history(challenge)
        assert not any(m["role"] == "assistant" for m in history)
        assert history[0] == {"role": "user", "content": "A do mail."}


def test_refusal_in_a_previous_session_does_not_close_the_new_conversation(tmp_path):
    from assistant.conversation_guidance import question_discipline_guidance
    memory = ConversationMemory(tmp_path / "data", "history.json", 20)
    memory.append_pair("Nao me apetece falar de pintura hoje.", "Of course.")
    engine, _, _, _ = make_engine(tmp_path)
    instruction, _, allowed = question_discipline_guidance(engine, "Quero conversar um pouco.")
    assert allowed
    assert "DECLINED_TOPIC:" not in instruction
    engine.memory.append_pair("Nao me apetece falar de pintura hoje.", "Of course.")
    instruction, _, allowed = question_discipline_guidance(engine, "Quero conversar um pouco.")
    assert not allowed
    assert "DECLINED_TOPIC:" in instruction


def test_saved_project_facts_are_still_available_to_explicit_recall(tmp_path):
    memory = ConversationMemory(tmp_path / "data", "history.json", 20)
    memory.append_pair("Ha tres meses comecamos o projeto Echo.", "Certo.")
    engine, _, _, _ = make_engine(tmp_path)
    assert engine._recent_conversation_history() == []
    answer = engine._try_project_history_recall("Ha quanto tempo estamos a trabalhar no projeto Echo?")
    assert "tres meses" in answer.lower()
    assert engine.memory.load() == memory.load()


def test_topic_boundary_keeps_new_turns_after_history_window_fills(tmp_path):
    memory = ConversationMemory(tmp_path / "data", "history.json", 20)
    memory.append_pair("Older session", "Old reply")
    engine, _, _, _ = make_engine(tmp_path)
    for number in range(12):
        engine.memory.append_pair(f"Before {number}", "Understood.")
    engine.respond("Muda de tema.")
    for number in range(12):
        engine.memory.append_pair(f"After {number}", "New reply")
    history = engine._recent_conversation_history()
    assert history
    assert any(m["content"] == "After 11" for m in history)
    assert not any("Before" in m["content"] for m in history)


def test_agent_receives_only_current_dialogue_not_saved_task_instructions(tmp_path, monkeypatch):
    from assistant.agent import AgentResult
    import assistant.conversation as conversation
    memory = ConversationMemory(tmp_path / "data", "history.json", 20)
    memory.append_pair("Old request", "Open the summer tasks and minimise the inbox.")
    engine, _, _, _ = make_engine(tmp_path)
    seen = []
    def run(user_message, context):
        seen.append(context.history)
        return AgentResult("I see.")
    monkeypatch.setattr(engine.agent, "run", run)
    monkeypatch.setattr(conversation, "_should_answer_without_agent", lambda strategy: False)
    engine.respond("Preciso de analisar um problema.")
    assert seen == [[]]
    assert len(engine.memory.load()) == 4


def test_history_provenance_indexes_still_refer_to_the_saved_window(tmp_path):
    memory = ConversationMemory(tmp_path / "data", "history.json", 20)
    memory.append_pair("Old request", "Old reply")
    engine, _, _, _ = make_engine(tmp_path)
    engine.memory.append_pair("Current request", "Current reply")
    engine._turn_trace = {}
    engine._recent_conversation_history()
    assert engine._turn_trace["history_context_turn_ids"] == [2, 3]
