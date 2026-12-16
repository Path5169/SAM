from application.composition.compose import compose_application


def test_visual_cortex_is_composed_and_registered():
    app = compose_application(':memory:')
    assert app.visual is not None
    assert 'visual' in app.adapters

    health = app.adapters['visual'].health_check()
    assert health.status.value in {'healthy', 'degraded'}


def test_visual_cortex_tools_are_on_shared_tool_registry():
    app = compose_application(':memory:')
    registry = (app.agent_system_components or {}).get('registry')
    assert registry is not None

    expected = {
        'visual.create', 'visual.modify', 'visual.render_preview',
        'visual.inspect', 'visual.export', 'visual.undo', 'visual.redo',
    }
    assert expected.issubset({spec.name for spec in registry.all()})
