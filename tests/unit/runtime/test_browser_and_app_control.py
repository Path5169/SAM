"""Desktop launch failures must surface; browser tools must work against a real headless page."""
import asyncio

import pytest

import runtime.windows.apps_and_processes as apps
from agent_system.browser_tools import register_browser_tools
from agent_system.desktop_tools import register_desktop_tools
from agent_system.registry import ToolRegistry


def test_unconfirmed_launch_is_an_error(monkeypatch):
    monkeypatch.setattr(apps, "open_app", lambda name, **kw: apps.WindowsActionResult(
        success=False, action="open_app", error="not confirmed"))
    registry = ToolRegistry()
    register_desktop_tools(registry)
    with pytest.raises(RuntimeError, match="not confirmed"):
        asyncio.run(registry.invoke("desktop.open_app", app="notepad"))


def test_browser_tools_on_real_page(tmp_path):
    async def scenario():
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(channel="msedge", headless=True)
            page = await browser.new_page()
            await page.set_content(
                "<label>Name <input></label><label>Key <input type=password></label><p>hello</p>")

            class Session:
                async def page(self):
                    return page

            registry = ToolRegistry()
            register_browser_tools(registry, Session())
            assert "hello" in await registry.invoke("browser.read")
            assert "Filled" in await registry.invoke("browser.fill", label="Name", value="SAM")
            with pytest.raises(RuntimeError, match="passwords"):
                await registry.invoke("browser.fill", label="Key", value="x")
            await browser.close()

    asyncio.run(scenario())
