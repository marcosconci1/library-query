"""Owner-only OAuth resource server for private Streamable HTTP MCP access."""
import argparse
import asyncio
from dataclasses import dataclass
import ipaddress
import os
from pathlib import Path
import stat
from urllib.parse import urlsplit

LOCAL_RESOURCE_URL = "http://localhost/mcp"
REQUIRED_SCOPE = "library:read"
JWKS_TIMEOUT_SECONDS = 5.0
JWKS_CACHE_SECONDS = 300.0
MAX_TOKEN_CHARS = 8192


def _public_https_url(name: str, value: str) -> str:
    error = f"{name} must be an absolute public HTTPS URL without credentials, query, or fragment"
    if not isinstance(value, str) or not value or any(ord(char) < 33 or ord(char) == 127 for char in value):
        raise ValueError(error)
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError(error) from None
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError(error)
    hostname = parsed.hostname
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError(error)
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if not address.is_global:
            raise ValueError(error)
    return value


@dataclass(frozen=True)
class OwnerOAuthSettings:
    issuer_url: str
    resource_url: str
    jwks_url: str
    owner_sub: str

    def __post_init__(self):
        _public_https_url("issuer URL", self.issuer_url)
        _public_https_url("resource URL", self.resource_url)
        _public_https_url("JWKS URL", self.jwks_url)
        if (
            not isinstance(self.owner_sub, str)
            or not self.owner_sub
            or self.owner_sub != self.owner_sub.strip()
            or len(self.owner_sub) > 1024
            or any(ord(char) < 32 or ord(char) == 127 for char in self.owner_sub)
        ):
            raise ValueError("owner subject must be a non-empty string without whitespace or control characters")


class OwnerTokenVerifier:
    def __init__(self, settings: OwnerOAuthSettings):
        import jwt

        self.settings = settings
        self._jwt = jwt
        self._jwks = jwt.PyJWKClient(
            settings.jwks_url,
            cache_keys=False,
            cache_jwk_set=True,
            lifespan=JWKS_CACHE_SECONDS,
            timeout=JWKS_TIMEOUT_SECONDS,
        )

    async def verify_token(self, token: str):
        from mcp.server.auth.provider import AccessToken

        if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_CHARS:
            return None
        try:
            header = self._jwt.get_unverified_header(token)
            if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str) or not header["kid"]:
                return None
            key = await asyncio.to_thread(self._jwks.get_signing_key_from_jwt, token)
            claims = self._jwt.decode(
                token,
                key=key.key,
                algorithms=["RS256"],
                issuer=self.settings.issuer_url,
                audience=self.settings.resource_url,
                subject=self.settings.owner_sub,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
            scope = claims.get("scope", "")
            if not isinstance(scope, str):
                return None
            scopes = [part for part in scope.split(" ") if part]
            return AccessToken(
                token=token,
                client_id=claims["sub"],
                subject=claims["sub"],
                scopes=scopes,
                expires_at=int(claims["exp"]),
                resource=self.settings.resource_url,
                claims={"iss": claims["iss"], "sub": claims["sub"]},
            )
        except Exception:
            return None


def create_owner_app(settings: OwnerOAuthSettings, root=None, *, token_verifier=None):
    from mcp.server.auth.settings import AuthSettings
    from mcp.server.transport_security import TransportSecuritySettings

    from .mcp_server import create_server, fixture_root

    fictional = root is None
    server = create_server(
        fixture_root() if fictional else Path(root),
        token_verifier=token_verifier if token_verifier is not None else OwnerTokenVerifier(settings),
        auth=AuthSettings(
            issuer_url=settings.issuer_url,
            resource_server_url=LOCAL_RESOURCE_URL,
            required_scopes=[REQUIRED_SCOPE],
            validate_token_resource=False,
        ),
        fictional=fictional,
    )
    return server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        host="localhost",
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["localhost", "localhost:*"],
            allowed_origins=["http://localhost", "http://localhost:*"],
        ),
    )


def validate_unix_socket_parent(path) -> None:
    error = "Unix socket parent must be an existing caller-owned directory with no group or other permissions"
    try:
        info = os.lstat(Path(path).parent)
    except OSError:
        raise ValueError(error) from None
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) & 0o077
    ):
        raise ValueError(error)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="library-query-mcp-http",
        description="Serve owner-only read-only MCP over a private Unix socket",
    )
    parser.add_argument("--issuer-url", required=True, help="exact OAuth issuer URL expected in JWT iss")
    parser.add_argument(
        "--resource-url",
        required=True,
        help="exact public connector-facing resource URL expected in JWT aud",
    )
    parser.add_argument("--jwks-url", required=True, help="static public HTTPS JWKS URL")
    parser.add_argument("--owner-sub", required=True, help="immutable owner subject expected in JWT sub")
    parser.add_argument("--unix-socket", required=True, help="private Unix socket path; no TCP listener is created")
    parser.add_argument(
        "--catalog-root",
        help="explicit catalog root; defaults to the bundled fictional fixture and never follows request input",
    )
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = OwnerOAuthSettings(
            issuer_url=args.issuer_url,
            resource_url=args.resource_url,
            jwks_url=args.jwks_url,
            owner_sub=args.owner_sub,
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_unix_socket_parent(args.unix_socket)
    except ValueError as exc:
        parser.error(str(exc))

    from .mcp_server import _isolate_environment

    _isolate_environment()
    try:
        import jwt  # noqa: F401
        import mcp  # noqa: F401
        import uvicorn
    except ImportError:
        raise SystemExit(
            "library-query-mcp-http requires the optional MCP dependency: install library-query[mcp]"
        ) from None

    app = create_owner_app(settings, root=args.catalog_root)
    os.umask(0o077)
    config = uvicorn.Config(
        app,
        uds=args.unix_socket,
        proxy_headers=False,
        access_log=False,
        server_header=False,
    )
    uvicorn.Server(config).run()
