"""Owner-only OAuth tests over the installed MCP SDK HTTP application."""
import asyncio
import base64
import json
import time

import pytest

pytest.importorskip("mcp", reason="install library-query[mcp] to run MCP protocol tests")
jwt = pytest.importorskip("jwt", reason="install library-query[mcp] to run OAuth tests")
pytest.importorskip("cryptography", reason="install library-query[mcp] to run OAuth tests")

from cryptography.hazmat.primitives.asymmetric import rsa
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from library_query import browse, inspection
from library_query.mcp_owner import (
    JWKS_CACHE_SECONDS,
    LOCAL_RESOURCE_URL,
    OwnerOAuthSettings,
    OwnerTokenVerifier,
    create_owner_app,
    validate_unix_socket_parent,
)

ISSUER = "https://issuer.example/"
RESOURCE = "https://connector.example/v1/mcp/test-tunnel"
JWKS_URL = "https://issuer.example/.well-known/jwks.json"
OWNER_SUB = "auth0|immutable-owner"
ITEM_ID = "item-10000000000000000000000000000001"
TITLE = "Controlled OAuth Catalog Work"
METADATA_PATH = "/.well-known/oauth-protected-resource/mcp"
METADATA_URL = "http://localhost" + METADATA_PATH
PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PUBLIC_JWK = jwt.algorithms.RSAAlgorithm.to_jwk(PRIVATE_KEY.public_key(), as_dict=True)
PUBLIC_JWK.update({"kid": "controlled-key", "use": "sig", "alg": "RS256"})
DROP = object()


@pytest.fixture(autouse=True)
def controlled_jwks(monkeypatch):
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: {"keys": [PUBLIC_JWK]})


def settings(**overrides):
    values = {
        "issuer_url": ISSUER,
        "resource_url": RESOURCE,
        "jwks_url": JWKS_URL,
        "owner_sub": OWNER_SUB,
    }
    values.update(overrides)
    return OwnerOAuthSettings(**values)


def token(key=PRIVATE_KEY, **overrides):
    claims = {
        "iss": ISSUER,
        "aud": RESOURCE,
        "sub": OWNER_SUB,
        "exp": int(time.time()) + 300,
        "scope": "profile library:read",
    }
    for name, value in overrides.items():
        if value is DROP:
            claims.pop(name, None)
        else:
            claims[name] = value
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "controlled-key"})


def unsigned_token():
    def encode(value):
        raw = json.dumps(value, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    header = encode({"alg": "none", "kid": "controlled-key"})
    claims = encode({"iss": ISSUER, "aud": RESOURCE, "sub": OWNER_SUB, "exp": int(time.time()) + 300})
    return f"{header}.{claims}."


def initialize_request():
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "oauth-test", "version": "1"},
        },
    }


def structured(result):
    assert not result.is_error
    assert len(result.content) == 1
    return json.loads(result.content[0].text)


def make_catalog(tmp_path):
    root = tmp_path / "controlled-catalog"
    (root / "Books").mkdir(parents=True)
    (root / "Metadata").mkdir()
    (root / "Books" / "controlled.md").write_text(f"# {TITLE}\n")
    (root / "Metadata" / f"{ITEM_ID}.md").write_text(
        "---\n"
        "schema_version: 1\n"
        f"item_id: {ITEM_ID}\n"
        "type: book\n"
        f"title: {TITLE}\n"
        "attachments:\n"
        "  - path: Books/controlled.md\n"
        "    role: source\n"
        "---\n"
    )
    return root


def test_protected_resource_metadata_and_challenge():
    async def exercise():
        transport = httpx2.ASGITransport(app=create_owner_app(settings()))
        async with httpx2.AsyncClient(transport=transport, base_url="http://localhost") as client:
            metadata = await client.get(METADATA_PATH)
            assert metadata.status_code == 200
            assert metadata.json()["resource"] == LOCAL_RESOURCE_URL
            assert metadata.json()["authorization_servers"] == [ISSUER]
            assert metadata.json()["scopes_supported"] == ["library:read"]

            challenge = await client.post("/mcp", json=initialize_request())
            assert challenge.status_code == 401
            assert challenge.json() == {
                "error": "invalid_token",
                "error_description": "Authentication required",
            }
            assert f'resource_metadata="{METADATA_URL}"' in challenge.headers["www-authenticate"]

    asyncio.run(exercise())


def test_public_audience_is_pinned_separately_from_local_metadata():
    async def exercise():
        verifier = OwnerTokenVerifier(settings())
        accepted = await verifier.verify_token(token())
        assert accepted is not None
        assert accepted.resource == RESOURCE
        assert accepted.subject == OWNER_SUB
        assert await verifier.verify_token(token(aud=LOCAL_RESOURCE_URL)) is None
        assert await verifier.verify_token(token(aud=RESOURCE + "/")) is None

    asyncio.run(exercise())


def test_owner_can_browse_then_inspect(tmp_path):
    root = make_catalog(tmp_path)
    legacy_dir = root / "Books" / "Orwell_1999_Legacy-Sample"
    legacy_dir.mkdir()
    (legacy_dir / "legacy-sample.md").write_text("# Legacy sample\n")
    (root / "Books" / "flat-example.md").write_text("# Flat example\n")
    app = create_owner_app(settings(), root=root)

    async def exercise():
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            headers = {"Authorization": f"Bearer {token()}"}
            async with httpx2.AsyncClient(
                transport=transport, base_url="http://localhost", headers=headers
            ) as client:
                async with streamable_http_client(
                    "http://localhost/mcp", http_client=client
                ) as (read_stream, write_stream):
                    async with ClientSession(
                        read_stream, write_stream, read_timeout_seconds=10
                    ) as session:
                        await session.initialize()
                        tools = await session.list_tools()
                        assert {tool.name for tool in tools.tools} == {
                            "library_browse",
                            "library_inspect",
                        }
                        assert all("configured catalog" in tool.description for tool in tools.tools)

                        found = structured(
                            await session.call_tool("library_browse", {"search": TITLE})
                        )
                        assert found["total_matches"] == 1
                        assert found["items"][0]["item_id"] == ITEM_ID
                        assert found["items"][0]["title"] == TITLE

                        inspected = structured(
                            await session.call_tool("library_inspect", {"item_id": ITEM_ID})
                        )
                        assert inspected["item"]["title"] == TITLE
                        assert inspected["item"]["attachments"] == [
                            {"path": "Books/controlled.md", "role": "source"}
                        ]

                        prior_ids = {ITEM_ID}
                        for search, path in (
                            ("Legacy sample", "Books/Orwell_1999_Legacy-Sample/legacy-sample.md"),
                            ("Flat example", "Books/flat-example.md"),
                        ):
                            found = structured(
                                await session.call_tool("library_browse", {"search": search})
                            )
                            assert found["total_matches"] == 1
                            item_id = found["items"][0]["item_id"]
                            assert item_id.startswith("catalog-")
                            assert item_id not in prior_ids
                            prior_ids.add(item_id)
                            inspected = structured(
                                await session.call_tool("library_inspect", {"item_id": item_id})
                            )
                            assert inspected["item"]["item_id"] == item_id
                            assert inspected["item"]["title"] == found["items"][0]["title"]
                            assert inspected["item"]["attachments"] == [{"path": path, "role": "source"}]

    asyncio.run(exercise())


def test_unauthorized_tokens_cannot_access_catalog(monkeypatch, tmp_path):
    root = make_catalog(tmp_path)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("catalog access reached before authorization")

    monkeypatch.setattr(browse, "browse_json", forbidden)
    monkeypatch.setattr(inspection, "inspect_item", forbidden)
    app = create_owner_app(settings(), root=root)
    cases = [
        (None, 401),
        ("not-a-jwt", 401),
        (unsigned_token(), 401),
        (token(sub="auth0|genuine-signed-other-account"), 401),
        (token(key=OTHER_KEY), 401),
        (token(exp=int(time.time()) - 60), 401),
        (token(exp=DROP), 401),
        (token(iss="https://attacker.example/"), 401),
        (token(aud="https://connector.example/v1/mcp/other-tunnel"), 401),
        (token(scope="profile"), 403),
        (token(scope=DROP), 403),
        (token(scope="library:write"), 403),
        (token(scope=["library:read"]), 401),
    ]

    async def exercise():
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://localhost") as client:
            for candidate, expected_status in cases:
                headers = {} if candidate is None else {"Authorization": f"Bearer {candidate}"}
                response = await client.post("/mcp", json=initialize_request(), headers=headers)
                assert response.status_code == expected_status
                assert f'resource_metadata="{METADATA_URL}"' in response.headers["www-authenticate"]
                assert "Traceback" not in response.text
                if candidate is not None:
                    assert candidate not in response.text

        assert calls == []

    asyncio.run(exercise())


def test_jwks_errors_fail_closed(monkeypatch):
    def unavailable(self):
        raise RuntimeError("internal JWKS failure must not escape")

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", unavailable)
    assert asyncio.run(OwnerTokenVerifier(settings()).verify_token(token())) is None


def test_jwks_set_cache_refreshes_without_indefinite_key_cache(monkeypatch):
    fetches = []

    def fetch(self):
        fetches.append(self.uri)
        return {"keys": [PUBLIC_JWK]}

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", fetch)
    clock = [1000.0]
    monkeypatch.setattr("jwt.jwk_set_cache.time.monotonic", lambda: clock[0])
    verifier = OwnerTokenVerifier(settings())
    assert not hasattr(verifier._jwks.get_signing_key, "cache_info")
    assert verifier._jwks.jwk_set_cache.lifespan == JWKS_CACHE_SECONDS

    verifier._jwks.get_jwk_set()
    verifier._jwks.get_jwk_set()
    assert len(fetches) == 1
    clock[0] += JWKS_CACHE_SECONDS + 1
    verifier._jwks.get_jwk_set()
    assert len(fetches) == 2


def test_unix_socket_parent_must_be_private(tmp_path):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    private.chmod(0o700)
    validate_unix_socket_parent(private / "mcp.sock")

    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    public.chmod(0o755)
    with pytest.raises(ValueError, match="caller-owned directory"):
        validate_unix_socket_parent(public / "mcp.sock")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("issuer_url", "http://issuer.example/"),
        ("resource_url", "https://localhost/v1/mcp/test"),
        ("jwks_url", "https://127.0.0.1/jwks.json"),
        ("jwks_url", "https://issuer.example/jwks.json?key=value"),
        ("issuer_url", "https://user@issuer.example/"),
        ("owner_sub", ""),
    ],
)
def test_configuration_rejects_untrusted_or_missing_values(field, value):
    with pytest.raises(ValueError):
        settings(**{field: value})
