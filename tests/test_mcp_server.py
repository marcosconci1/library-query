"""Protocol tests for the installed private-demo MCP console entry point."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("mcp", reason="install library-query[mcp] to run MCP protocol tests")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ITEM_ID = "item-9c7e5d3b1a48f6e2c0d9b7a5f3e18642"
TITLE = "The Clockwork Tide"
ATTACHMENT = {"path": "Books/the-clockwork-tide.md", "role": "source"}
SERVER_COMMAND = str(Path(sys.executable).with_name("library-query-mcp"))


@asynccontextmanager
async def mcp_session(env=None):
    parameters = StdioServerParameters(command=SERVER_COMMAND, env=env)
    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream, read_timeout_seconds=10) as session:
            await session.initialize()
            yield session


def structured(result):
    assert not result.is_error
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    payload = json.loads(result.content[0].text)
    assert isinstance(payload, dict)
    return payload


def test_stdio_lists_read_only_tools():
    async def exercise():
        async with mcp_session() as session:
            response = await session.list_tools()

        assert {tool.name for tool in response.tools} == {"library_browse", "library_inspect"}
        assert len(response.tools) == 2
        tools = {tool.name: tool for tool in response.tools}
        for tool in tools.values():
            assert tool.annotations is not None
            assert tool.annotations.model_dump(by_alias=True)["readOnlyHint"] is True
            assert tool.input_schema["type"] == "object"

        browse_schema = tools["library_browse"].input_schema
        assert set(browse_schema["properties"]) == {"search"}
        assert "required" not in browse_schema
        inspect_schema = tools["library_inspect"].input_schema
        assert set(inspect_schema["properties"]) == {"item_id"}
        assert inspect_schema["properties"]["item_id"]["type"] == "string"
        assert inspect_schema["required"] == ["item_id"]

    asyncio.run(exercise())


def test_stdio_browse_then_inspect():
    async def exercise():
        async with mcp_session() as session:
            browse_result = structured(await session.call_tool("library_browse", {"search": TITLE}))
            assert browse_result["total_matches"] == 1
            assert len(browse_result["items"]) == 1
            item = browse_result["items"][0]
            assert item["title"] == TITLE
            assert item["item_id"] == ITEM_ID

            inspect_result = structured(
                await session.call_tool("library_inspect", {"item_id": item["item_id"]})
            )
            assert inspect_result["item"]["title"] == TITLE
            assert inspect_result["item"]["item_id"] == ITEM_ID
            assert ATTACHMENT in inspect_result["item"]["attachments"]

            empty_result = structured(
                await session.call_tool("library_browse", {"search": "No Such Fictional Work"})
            )
            assert empty_result["items"] == []
            assert empty_result["total_matches"] == 0

    asyncio.run(exercise())


def test_stdio_ignores_ambient_corpus_config(tmp_path):
    decoy_root = tmp_path / "alternative-library"
    (decoy_root / "Books").mkdir(parents=True)
    (decoy_root / "Metadata").mkdir()
    decoy_id = "item-00000000000000000000000000000001"
    decoy_title = "Ambient Corpus Decoy"
    (decoy_root / "Books" / "decoy.md").write_text(f"# {decoy_title}\n")
    (decoy_root / "Metadata" / f"{decoy_id}.md").write_text(
        "---\n"
        "schema_version: 1\n"
        f"item_id: {decoy_id}\n"
        "type: book\n"
        f"title: {decoy_title}\n"
        "attachments:\n"
        "  - path: Books/decoy.md\n"
        "    role: source\n"
        "---\n"
    )
    dotenv = tmp_path / "hostile.env"
    dotenv.write_text(
        f"LIBRARY_ROOT={decoy_root}\n"
        "QDRANT_TIMEOUT=dotenv-not-a-timeout\n"
        "EMBEDDING_DIM=dotenv-not-a-dimension\n"
        "OPENROUTER_API_KEY=fake-dotenv-credential\n"
    )
    env = {
        "LIBRARY_QUERY_ENV_FILE": str(dotenv),
        "LIBRARY_ROOT": str(decoy_root),
        "LIBRARY_QUERY_STATE": str(tmp_path / "alternative-state"),
        "LIBRARY_QUERY_COLLECTION": "hostile-nonexistent-index",
        "LIBRARY_QUERY_RESEARCH_TIMEOUT": "not-a-timeout",
        "QDRANT_URL": "http://127.0.0.1:1/hostile-index",
        "QDRANT_TIMEOUT": "not-a-timeout",
        "LIBRARY_QUERY_QDRANT_MAX_BATCH_BYTES": "not-a-size",
        "EMBEDDING_BASE_URL": "http://127.0.0.1:1/fake-embeddings",
        "EMBEDDING_MODEL": "fake-model",
        "EMBEDDING_DIM": "not-a-dimension",
        "OPENROUTER_API_KEY": "fake-credential",
        "ZOTERO_BBT_URL": "http://127.0.0.1:1/fake-zotero",
        "ZOTERO_BBT_TIMEOUT": "not-a-timeout",
    }

    async def exercise():
        async with mcp_session(env=env) as session:
            inventory = structured(await session.call_tool("library_browse", {}))
            assert inventory["total_matches"] == 1
            assert [(item["item_id"], item["title"]) for item in inventory["items"]] == [
                (ITEM_ID, TITLE)
            ]
            assert decoy_title not in json.dumps(inventory)

            decoy = structured(await session.call_tool("library_browse", {"search": decoy_title}))
            assert decoy["items"] == []
            assert decoy["total_matches"] == 0

    asyncio.run(exercise())


def test_stdio_inspect_returns_bounded_errors(tmp_path):
    invalid_id = "/private/operator/library/not-an-item-id"
    unknown_id = "item-00000000000000000000000000000000"

    async def exercise():
        async with mcp_session() as session:
            invalid_result = await session.call_tool("library_inspect", {"item_id": invalid_id})
            invalid = structured(invalid_result)
            assert invalid["item"] is None
            assert invalid["error"] == "invalid_item_id"
            assert "library_browse" in invalid["guidance"]
            assert "title search" in invalid["guidance"]

            unknown_result = await session.call_tool("library_inspect", {"item_id": unknown_id})
            unknown = structured(unknown_result)
            assert unknown["item"] is None
            assert unknown["error"] == "unknown_item_id"
            assert "library_browse" in unknown["guidance"]
            assert "available items" in unknown["guidance"]

            browse = structured(await session.call_tool("library_browse", {}))
            assert "item_id" in browse["guidance"]
            assert "library_inspect" in browse["guidance"]

            for result in (invalid_result, unknown_result):
                rendered = result.model_dump_json()
                for forbidden in (invalid_id, unknown_id, str(tmp_path), "Traceback", "LibraryQueryError"):
                    assert forbidden not in rendered

    asyncio.run(exercise())
