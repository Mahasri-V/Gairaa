from langgraph_ai.conversation import ConversationRegistry


def test_conversation_binding_reuses_same_batch_and_resets_on_batch_switch():
    registry = ConversationRegistry()
    first, fresh = registry.resolve(None, "batch-a")
    assert fresh
    same, fresh = registry.resolve(first, "batch-a")
    assert same == first and not fresh
    changed, fresh = registry.resolve(first, "batch-b")
    assert fresh and changed != first


def test_unknown_client_id_is_not_used_as_a_graph_thread_id():
    registry = ConversationRegistry()
    resolved, fresh = registry.resolve("caller-controlled-thread", "batch-a")
    assert fresh and resolved != "caller-controlled-thread"


def test_expired_conversations_are_reported_for_checkpoint_cleanup():
    now = [0.0]
    registry = ConversationRegistry(ttl_seconds=60, clock=lambda: now[0])
    conversation_id, _ = registry.resolve(None, "batch-a")
    now[0] = 61.0
    assert registry.purge() == [conversation_id]
