"""Every tool must ship annotations, and only the download_* and export_* tools may be non-read-only.

Without annotations a client has to assume a tool can write, so every lens call
stops for a permission prompt. This is the guard against that regressing.

Run: uv run python tests/test_annotations.py
"""

import asyncio
import os
import sys

os.environ.setdefault("LENS_BASE_URL", "http://localhost")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lens_mcp.server import mcp

WRITERS = {
    "download_entity_logs",
    "download_trace_logs",
    "download_prompts",
    "export_spans",
    "export_turn_latency",
}

TOOLS = asyncio.run(mcp.list_tools())


def test_every_tool_is_annotated():
    missing = [t.name for t in TOOLS if t.annotations is None]
    assert not missing, f"tools with no annotations: {missing}"


def test_only_the_download_tools_are_not_read_only():
    writers = {t.name for t in TOOLS if not t.annotations.readOnlyHint}
    assert writers == WRITERS, f"expected {WRITERS}, got {writers}"


def test_nothing_is_destructive_and_everything_is_open_world():
    for t in TOOLS:
        a = t.annotations
        assert a.destructiveHint is False, f"{t.name} claims destructive"
        # An export writes a new file per call, so only it may be non-idempotent.
        idempotent = not t.name.startswith("export_")
        assert a.idempotentHint is idempotent, f"{t.name} idempotentHint should be {idempotent}"
        assert a.openWorldHint is True, f"{t.name} is not marked open-world"


def test_discovery_footprint_stays_within_budget():
    import json

    total_chars = sum(len(json.dumps(t.model_dump())) for t in TOOLS)
    # Guard against accidental docstring bloat creeping back into every client turn.
    assert total_chars <= 65_000, f"discovery payload grew to {total_chars} chars"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"ok   {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {name}: {e}")
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)
