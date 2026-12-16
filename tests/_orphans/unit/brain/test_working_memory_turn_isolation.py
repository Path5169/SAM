from brain.memory.working import WorkingMemory


def test_agent_tool_observations_do_not_leak_into_next_user_turn():
    wm = WorkingMemory()
    wm.add_turn("user", "Create SAM_TEST on my Desktop")
    wm.add_turn("tool", "created C:/Users/Parth/Desktop/SAM_TEST", {"source": "agent_loop"})
    wm.add_turn("assistant", "folder created")

    assert wm.clear_transient_tool_observations() == 1
    history = wm.conversation_history()
    assert all(turn["role"] != "tool" for turn in history)
    assert [turn["content"] for turn in history] == [
        "Create SAM_TEST on my Desktop",
        "folder created",
    ]
