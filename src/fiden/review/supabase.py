"""Sign in to a shared review server with Google (or another provider) through a Supabase project.

The server runs the whole OAuth flow itself (PKCE), so the page needs no script and fiden needs no
dependency: `/auth/google` sends the browser to Supabase with a code challenge, Supabase sends it back
to `/auth/callback?code=...`, and the server trades the code and its verifier for the person's
account. Only the project URL and its public anon key are needed; neither is a secret (both are in
every browser that signs in to the project).

Signing in proves who someone is; `[review] allow` decides who may review. An entry is an email
address or `@domain.com` for everyone at a domain. Unconfirmed emails never pass."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlencode

from fiden.tracing.http_api import safe_urlopen


class SignInError(Exception):
    """Sign-in did not work; the message is meant for the person signing in."""


@dataclass(frozen=True)
class Person:
    email: str
    name: str


def _allow_entry(entry: str) -> str:
    entry = entry.strip().lower()
    if not entry or entry.count("@") != 1 or entry.endswith("@") or " " in entry:
        raise ValueError(f"[review] allow: {entry!r} is not an email address or @domain")
    return entry


@dataclass(frozen=True)
class SupabaseAuth:
    url: str
    anon_key: str
    allow: tuple[str, ...] = ()
    provider: str = "google"
    timeout: float = 15.0

    def __post_init__(self):
        if not self.url.startswith(("https://", "http://")):
            raise ValueError(f"[review.supabase] url must be the project URL, got {self.url!r}")
        if not self.anon_key:
            raise ValueError("[review.supabase] needs anon_key (Project settings -> API keys)")
        object.__setattr__(self, "url", self.url.rstrip("/"))
        object.__setattr__(self, "allow", tuple(_allow_entry(e) for e in self.allow))

    def allowed(self, email: str) -> bool:
        email = email.strip().lower()
        domain = "@" + email.rsplit("@", 1)[-1]
        return email in self.allow or domain in self.allow

    def start(self, redirect_to: str) -> tuple[str, str]:
        """The URL to send the browser to, and the verifier to keep (in a cookie) until it returns."""
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=")
        query = urlencode(
            {
                "provider": self.provider,
                "redirect_to": redirect_to,
                "code_challenge": challenge.decode(),
                "code_challenge_method": "s256",
            }
        )
        return f"{self.url}/auth/v1/authorize?{query}", verifier

    def finish(self, code: str, verifier: str) -> Person:
        """Trade the code from the callback for the person; raises SignInError when they may not in."""
        if not code or not verifier:
            raise SignInError("Sign-in took too long or started in another browser. Try again.")
        req = urllib.request.Request(  # noqa: S310 - safe_urlopen refuses every scheme but http(s)
            f"{self.url}/auth/v1/token?grant_type=pkce",
            data=json.dumps({"auth_code": code, "code_verifier": verifier}).encode(),
            headers={"apikey": self.anon_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with safe_urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            raise SignInError(f"Sign-in was refused: {_reason(exc)}. Try again.") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise SignInError(f"Could not reach the sign-in service ({exc}). Try again.") from exc
        user = data.get("user") or {}
        email = str(user.get("email") or "").strip().lower()
        if not email:
            raise SignInError("That account has no email address, so it cannot be checked against the list.")
        if not (user.get("email_confirmed_at") or user.get("confirmed_at")):
            raise SignInError(f"{email} is not confirmed yet. Confirm it, then sign in again.")
        if not self.allowed(email):
            raise SignInError(
                f"{email} is not on this review server's list. Ask whoever runs it to add it to "
                "[review] allow in fiden.toml."
            )
        meta = user.get("user_metadata") or {}
        name = str(meta.get("full_name") or meta.get("name") or email).strip()[:64]
        return Person(email, name)


def _reason(exc: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(exc.read() or b"{}")
    except (json.JSONDecodeError, OSError):
        body = {}
    return str(body.get("error_description") or body.get("msg") or body.get("message") or f"HTTP {exc.code}")
