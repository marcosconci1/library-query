"""Private synthetic MCP demo: read-only browse/inspect over a bundled fixture.

Importing this module is inert: it pulls in neither the MCP SDK nor the
retrieval modules and never touches process configuration. The
``library-query-mcp`` console entry point first isolates the environment —
pinning the env file to /dev/null and dropping ambient library, index, and
credential variables that ``config`` would otherwise parse at import time —
and only then lazily imports the retrieval modules, so the server answers
solely from its packaged fictional fixture regardless of the caller's
settings, dotenv, or credentials.
"""
import hashlib
import json
import os
import re
from importlib import resources
from pathlib import Path

FIXTURE_NAME = "private_demo"
ITEM_ID_PATTERN = r"item-[0-9a-f]{32}"
CATALOG_ID_PATTERN = r"catalog-[0-9a-f]{32}"
MAX_SEARCH_CHARS = 200
MAX_ITEMS = 25
MAX_ATTACHMENTS = 100
MAX_WARNINGS = 10
MAX_RESULT_CHARS = 12000

#: Ambient variables the demo server must never consult: ``config`` parses
#: several of them at import time, and the rest would only matter to
#: real-corpus paths this server never calls.
AMBIENT_CONFIG_VARS = (
    "LIBRARY_ROOT",
    "LIBRARY_QUERY_STATE",
    "LIBRARY_QUERY_COLLECTION",
    "LIBRARY_QUERY_RESEARCH_TIMEOUT",
    "QDRANT_URL",
    "QDRANT_TIMEOUT",
    "LIBRARY_QUERY_QDRANT_MAX_BATCH_BYTES",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "OPENROUTER_API_KEY",
    "ZOTERO_BBT_URL",
    "ZOTERO_BBT_TIMEOUT",
)

INVALID_INSPECT_GUIDANCE = (
    "library_inspect accepts only canonical item-<32 hex> item_id values. "
    "Call library_browse with a title search to discover valid item IDs."
)
UNKNOWN_INSPECT_GUIDANCE = (
    "Unknown item_id: no fixture item matches. "
    "Call library_browse to list the available items and their item_id values."
)
BROWSE_GUIDANCE = (
    "Bundled fictional fixture, not a real corpus. Pass an item's item_id to "
    "library_inspect for its catalog metadata and attachment references."
)


def fixture_root() -> Path:
    """Filesystem path of the packaged fictional fixture library."""
    return Path(str(resources.files("library_query") / "fixtures" / FIXTURE_NAME))


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _bounded(records, limit):
    """Keep at most `limit` records under a serialized-size ceiling."""
    kept, omitted = [], 0
    for record in records:
        trial = kept + [record]
        if len(trial) > limit or len(_encode(trial)) > MAX_RESULT_CHARS:
            omitted += 1
        else:
            kept = trial
    return kept, omitted


def _catalog_id(item: dict) -> str:
    """Keep a stable, opaque reference for catalog rows that lack a record ID."""
    source = item["sources"][0]
    if item["legacy"]:
        # Legacy groups are keyed by shelf and item directory in the inventory.
        identity = "directory:" + "/".join(source.split("/", 2)[:2])
    else:
        identity = "file:" + source
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return f"catalog-{digest[:32]}"


def create_server(root=None, *, token_verifier=None, auth=None, fictional=None):
    """Build the read-only MCP server over a fixture or configured catalog."""
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    from . import browse, errors, inspection

    fictional = root is None if fictional is None else fictional
    fixture = Path(root) if root is not None else fixture_root()
    catalog = "bundled fictional fixture" if fictional else "configured catalog"
    browse_guidance = (
        BROWSE_GUIDANCE if fictional else
        "Configured catalog. Pass an item's item_id to library_inspect for its catalog "
        "metadata and attachment references."
    )
    unknown_guidance = (
        UNKNOWN_INSPECT_GUIDANCE if fictional else
        "Unknown item_id: no catalog item matches. Call library_browse to list the "
        "available items and their item_id values."
    )
    valid_ids = ITEM_ID_PATTERN if fictional else f"(?:{ITEM_ID_PATTERN}|{CATALOG_ID_PATTERN})"
    server = MCPServer(
        name="library-query",
        title="Library Query (private demo)" if fictional else "Library Query (owner-only)",
        description=(
            "Read-only browse and inspect over a bundled fictional fixture library."
            if fictional else "Read-only browse and inspect over a configured catalog."
        ),
        token_verifier=token_verifier,
        auth=auth,
    )

    @server.tool(
        name="library_browse",
        description=f"Discover title matches in the {catalog}'s bounded metadata. "
        "Resolve ambiguous titles before selecting works; budget_omitted reports hidden matches.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def library_browse(search: str | None = None) -> dict:
        """Browse items, optionally filtered by a title, author, or subject."""
        if search is not None and (
            not isinstance(search, str) or not search.strip() or len(search) > MAX_SEARCH_CHARS
        ):
            return {
                "schema_version": 1,
                "items": [],
                "total_matches": 0,
                "error": "invalid_search",
                "guidance": "search must be a non-empty string of at most 200 characters",
            }
        result = browse.browse_json(fixture, search.strip() if search else None)
        if not fictional:
            for item in result["items"]:
                if item["item_id"] is None:
                    item["item_id"] = _catalog_id(item)
        kept, omitted = _bounded(result["items"], MAX_ITEMS)
        return {
            "schema_version": 1,
            "items": kept,
            "total_matches": len(result["items"]),
            "budget_omitted": omitted,
            "warnings": result["warnings"][:MAX_WARNINGS],
            "guidance": browse_guidance,
        }

    @server.tool(
        name="library_inspect",
        description=f"Inspect one exact {'fixture' if fictional else 'configured catalog'} work's "
        "bounded catalog metadata and attachment "
        "references by opaque item_id. Never pass titles or file paths; "
        "call library_browse to discover item IDs.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def library_inspect(item_id: str) -> dict:
        """Return catalog metadata and attachment references for one item."""
        if not isinstance(item_id, str) or not re.fullmatch(valid_ids, item_id):
            return {
                "schema_version": 1,
                "item": None,
                "error": "invalid_item_id",
                "guidance": INVALID_INSPECT_GUIDANCE if fictional else
                "Pass the exact item_id returned by library_browse.",
            }
        try:
            if item_id.startswith("catalog-"):
                result = browse.browse_json(fixture)
                matches = [
                    item for item in result["items"]
                    if item["item_id"] is None and _catalog_id(item) == item_id
                ]
                if len(matches) != 1:
                    raise errors.LibraryQueryError("target_not_found", "Selected item was not found")
                item = matches[0]
                item["item_id"] = item_id
                item["attachments"] = [
                    {"path": path, "role": role}
                    for role, field in (
                        ("source", "sources"),
                        ("supplement", "supplements"),
                        ("note", "notes"),
                    )
                    for path in item[field]
                ]
                result["item"] = item
            else:
                result = inspection.inspect_item(item_id, fixture)
        except errors.LibraryQueryError as exc:
            if exc.category == "target_not_found":
                return {
                    "schema_version": 1,
                    "item": None,
                    "error": "unknown_item_id",
                    "guidance": unknown_guidance,
                }
            raise
        item = result["item"]
        attachments, omitted = _bounded(item.get("attachments") or [], MAX_ATTACHMENTS)
        item = {**item, "attachments": attachments}
        return {
            "schema_version": 1,
            "item": item,
            "budget_omitted": omitted,
            "warnings": result["warnings"][:MAX_WARNINGS],
        }

    return server


def _isolate_environment() -> None:
    """Pin config away from ambient dotenv/credentials before retrieval imports."""
    os.environ["LIBRARY_QUERY_ENV_FILE"] = os.devnull
    for name in AMBIENT_CONFIG_VARS:
        os.environ.pop(name, None)


def main() -> None:
    """Console entry point: isolate the process, then serve the fixture over stdio."""
    _isolate_environment()
    try:
        import mcp  # noqa: F401
    except ImportError:
        raise SystemExit(
            "library-query-mcp requires the optional MCP dependency: install library-query[mcp]"
        ) from None
    create_server().run(transport="stdio")
