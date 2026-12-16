from core.model_orchestrator.gateway import ModelGateway

def test_gateway_exposes_single_model_surface():
    g = ModelGateway(registry=object(), resource_manager=object(), lifecycle=object(), router=object(), ecosystem=object())
    async def chat(*args): return "ok"
    async def tool(*args): return "tool"
    g.register_callers(chat=chat, tool=tool)
    assert g.chat_caller is chat
    assert g.tool_caller is tool
    assert g.status()["chat_caller"] is True
    assert g.status()["tool_caller"] is True
