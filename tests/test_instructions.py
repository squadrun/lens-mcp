"""The server instructions name only tools this server has.

Clients show the instructions before any tool call, so a renamed or removed tool
left in them sends the model to a tool that does not exist.

Run: uv run python tests/test_instructions.py
"""

import asyncio
import os
import re
import sys

os.environ.setdefault("LENS_BASE_URL", "http://localhost")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lens_mcp.server import _CLIENT_NOTES, mcp

DISCOVERED = asyncio.run(mcp.list_tools())
TOOLS = {t.name for t in DISCOVERED}


def test_every_named_tool_exists():
    instructions = mcp.instructions or ""
    named = set(re.findall(r"`([a-z_]+)`", instructions))
    assert named, "the instructions name no tools"
    assert named <= TOOLS, f"unknown tools: {sorted(named - TOOLS)}"


def test_disabled_search_is_absent_from_discovery_and_model_guidance():
    assert "search_spans" not in TOOLS
    assert {"list_calls", "get_call_spans", "count_spans", "search_trace_logs"} <= TOOLS
    for text in (mcp.instructions or "", _CLIENT_NOTES, *(t.description or "" for t in DISCOVERED)):
        assert "search_spans" not in text


def test_heavy_tools_say_they_share_a_budget():
    # The backend meters these three together (rate_limit("heavy") in squadrun/lens), so a
    # parallel batch of them is refused. A model has to read that before it sends the batch.
    descriptions = {t.name: t.description or "" for t in DISCOVERED}
    for name in ("count_spans", "search_trace_logs", "slowest_calls"):
        assert "one at a time" in descriptions[name], name
        assert f"`{name}`" in (mcp.instructions or ""), name
    assert "one at a time" in (mcp.instructions or "")
    assert "one at a time" in _CLIENT_NOTES
    assert "full match count" in descriptions["list_calls"]


if __name__ == "__main__":
    test_every_named_tool_exists()
    test_disabled_search_is_absent_from_discovery_and_model_guidance()
    test_heavy_tools_say_they_share_a_budget()
    print("ok")
