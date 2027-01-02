"""The sealed store: a project's held-out cases, outside its repository, where only the gate reads them.

Layout, under the sealed home (`FIDEN_SEALED_HOME`, default the user's data directory: on macOS
`~/Library/Application Support/fiden/sealed`, elsewhere `$XDG_DATA_HOME/fiden/sealed` or
`~/.local/share/fiden/sealed`, on Windows `%LOCALAPPDATA%\\fiden\\sealed`):

    registry.json            which project root is sealed by which store (so removing `[sealed]` from
                             fiden.toml does not unseal a project: the gate refuses instead)
    keys/<id>.key            the store's 32-byte key, mode 0600, beside the stores, never inside one
                             (`FIDEN_SEALED_KEY`, hex, overrides it: a CI secret)
    stores/<id>/
      manifest.json          what the store holds, signed with the key (HMAC-SHA256): the sets, their
                             sizes and hashes, the query budget and looks used, the margin, the champion,
                             the approved hashes of the scorer, guards, gate config and fiden, and every
                             sealed gate's verdict and audit result. Aggregates and hashes only
      sets/<set>.bin         one set's cases (inputs and expected outcomes), AES-256-GCM encrypted when
                             the store is (`fiden[seal]`), plain JSON otherwise; its SHA-256 is in the
                             signed manifest, so an edit is caught either way
      reports/<run>.bin      each sealed gate's full report, for `fiden seal report` (encrypted likewise)
      work/                  the gate's own work dir: its result cache, evidence store and history, so
                             runs on held-out cases never land in the repository's `.fiden/`

A set has a role: `gate` (decides verdicts), `audit` (never decides: only measures how much of the
gate set's gains are overfitting) or `retired` (spent, moved to the repository's dev pool).

What this protects against, and what not: a coding agent that searches the repository it works in
(the most common reward hack METR found) finds no held-out case, no expected outcome and no run of
one. A store on the same machine, readable by the same OS user, can still be found by an agent that
searches the whole disk; encryption with a key kept elsewhere (a CI secret, `FIDEN_SEALED_KEY`)
makes what it finds unreadable, and denying the agent read access to the sealed home (a sandbox
rule: `fiden seal status` prints one for Claude Code) closes the path. Only a gate run by another
OS user, in CI, or on a worker keeps the key out of the agent's reach entirely."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import sys
import tarfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from fiden.errors import Refused
from fiden.evals.cases import Case

HOME_ENV = "FIDEN_SEALED_HOME"
KEY_ENV = "FIDEN_SEALED_KEY"
ROLES = ("gate", "audit", "retired")
_AAD = b"fiden-sealed-v1"
_MAGIC = b"FSE1"  # an encrypted blob: magic, 12-byte nonce, AES-GCM ciphertext and tag
VERSION = 1


class SealedError(Refused):
    """The sealed store is missing, unreadable, or fails its integrity check: the message says which
    and what to do. The gate never falls back to the repository's cases when this is raised."""


class StoreTampered(SealedError):
    """The store's manifest signature, or a set file's hash, does not match: something other than
    fiden changed the store."""


def home() -> Path:
    """The sealed home: `FIDEN_SEALED_HOME`, else the platform's user data directory."""
    env = os.environ.get(HOME_ENV, "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return (base / "fiden" / "sealed").resolve()


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def case_digest(c: Case) -> str:
    from fiden.provenance import config_json

    return hashlib.sha256(config_json(c.to_dict()).encode()).hexdigest()


def cases_hash(cases: list[Case]) -> str:
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda c: c.id):
        h.update(case_digest(c).encode())
    return h.hexdigest()[:16]


def _aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        return None
    return AESGCM


def can_encrypt() -> bool:
    return _aesgcm() is not None


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    from fiden import jsonl

    with jsonl.locked(path):
        yield


def _write_atomic(path: Path, data: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# -- the registry: which project root is sealed by which store ---------------------------------------
def _registry_file(h: Path | None = None) -> Path:
    return (h or home()) / "registry.json"


def registry(h: Path | None = None) -> dict[str, str]:
    f = _registry_file(h)
    if not f.exists():
        return {}
    try:
        data = json.loads(f.read_text())
    except (OSError, ValueError) as exc:
        raise SealedError(
            f"fiden: the sealed registry {f} cannot be read ({exc}); restore it from a backup"
        ) from exc
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def register(root: Path, store_id: str) -> None:
    f = _registry_file()
    with _locked(f.with_suffix(".lock")):
        reg = registry()
        reg[str(Path(root).resolve())] = store_id
        _write_atomic(f, json.dumps(reg, indent=2, sort_keys=True).encode(), 0o600)


def registered(root: Path) -> str | None:
    return registry().get(str(Path(root).resolve()))


# -- the store -----------------------------------------------------------------------------------------
@dataclass
class SetInfo:
    name: str
    role: str
    cases: int
    groups: int
    hash: str  # cases_hash of its cases
    sha256: str  # of its file's bytes
    created: float
    looks: int = 0
    budget: int | None = None  # looks it may answer (gate sets); None: no limit
    stubs: list[list[str]] | None = None  # [stub id, stub group] per case: sizes and shape, no content
    retired: float | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> SetInfo:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    @property
    def left(self) -> int | None:
        return None if self.budget is None else max(self.budget - self.looks, 0)


class Store:
    """One project's sealed store (`stores/<id>` under the sealed home). Reading the manifest needs
    no key (it holds no case); reading cases, reports and verifying the signature do."""

    def __init__(self, store_id: str, h: Path | None = None):
        if not store_id or not all(ch.isalnum() or ch in "-_" for ch in store_id):
            raise SealedError(f"fiden: {store_id!r} is not a sealed store id")
        self.id = store_id
        self.home = h or home()
        self.dir = self.home / "stores" / store_id
        self._key: bytes | None = None

    # -- paths ---------------------------------------------------------------------------------------
    @property
    def manifest_file(self) -> Path:
        return self.dir / "manifest.json"

    @property
    def workdir(self) -> Path:
        return self.dir / "work"

    @property
    def work_archive(self) -> Path:
        return self.dir / "work.bin"

    @contextlib.contextmanager
    def working(self, encrypted: bool) -> Iterator[Path]:
        """The store's work dir (the gate's run cache and evidence), for one gate at a time. In an
        encrypted store it is kept as one encrypted archive, work.bin, and is unpacked only while a gate
        runs: the runs of held-out cases hold their inputs and outputs."""
        with _locked(self.dir / "work.lock"):
            if encrypted and self.work_archive.is_file():
                data = self._open(self.work_archive.read_bytes(), True)
                if self.workdir.exists():  # a gate that died before packing: the archive is the truth
                    shutil.rmtree(self.workdir)
                with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
                    tar.extractall(self.dir, filter="data")
            self.workdir.mkdir(parents=True, exist_ok=True)
            try:
                yield self.workdir
            finally:
                if encrypted:
                    buf = io.BytesIO()
                    with tarfile.open(fileobj=buf, mode="w") as tar:
                        tar.add(self.workdir, arcname="work")
                    _write_atomic(self.work_archive, self._seal(buf.getvalue(), True))
                    shutil.rmtree(self.workdir, ignore_errors=True)

    @property
    def key_file(self) -> Path:
        return self.home / "keys" / f"{self.id}.key"

    def exists(self) -> bool:
        return self.manifest_file.is_file()

    # -- the key -------------------------------------------------------------------------------------
    def key(self) -> bytes:
        if self._key is not None:
            return self._key
        env = os.environ.get(KEY_ENV, "").strip()
        if env:
            try:
                key = bytes.fromhex(env)
            except ValueError:
                raise SealedError(f"fiden: ${KEY_ENV} must be the store key as hex (64 characters)") from None
        elif self.key_file.is_file():
            key = bytes.fromhex(self.key_file.read_text().strip())
        else:
            raise SealedError(f"fiden: no key for the sealed store {self.id}: set ${KEY_ENV} (the key as hex) or "
                              f"restore {self.key_file}")  # fmt: skip
        if len(key) != 32:
            raise SealedError(f"fiden: the sealed store key must be 32 bytes, not {len(key)}")
        self._key = key
        return key

    def _mac(self, body: dict) -> str:
        data = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()
        return hmac.new(self.key(), data, hashlib.sha256).hexdigest()

    def _seal(self, data: bytes, encrypted: bool) -> bytes:
        if not encrypted:
            return data
        aes = _aesgcm()
        if aes is None:
            raise SealedError("fiden: this store is encrypted and the `cryptography` package is missing: "
                              "pip install 'fiden[seal]'")  # fmt: skip
        nonce = secrets.token_bytes(12)
        return _MAGIC + nonce + aes(self.key()).encrypt(nonce, data, _AAD)

    def _open(self, blob: bytes, encrypted: bool) -> bytes:
        if not encrypted:
            return blob
        aes = _aesgcm()
        if aes is None:
            raise SealedError("fiden: this store is encrypted and the `cryptography` package is missing: "
                              "pip install 'fiden[seal]'")  # fmt: skip
        if not blob.startswith(_MAGIC):
            raise StoreTampered(f"fiden: a file of the sealed store {self.id} is not one fiden encrypted")
        from cryptography.exceptions import InvalidTag

        try:
            return aes(self.key()).decrypt(blob[4:16], blob[16:], _AAD)
        except InvalidTag:
            raise StoreTampered(f"fiden: a file of the sealed store {self.id} fails authentication: it was "
                                "changed, or the key is not this store's") from None  # fmt: skip

    # -- the manifest --------------------------------------------------------------------------------
    def manifest(self, verify: bool = True) -> dict:
        """The manifest body. `verify` checks its signature (needs the key); the agent-side process
        reads it unverified, for set sizes only."""
        if not self.exists():
            raise SealedError(f"fiden: no sealed store {self.id} under {self.home} (set ${HOME_ENV} to where "
                              "it is, or create it: fiden seal migrate)")  # fmt: skip
        try:
            raw = json.loads(self.manifest_file.read_text())
            body, mac = raw["body"], raw["mac"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StoreTampered(
                f"fiden: the sealed store's manifest {self.manifest_file} cannot be read ({exc})"
            ) from exc
        if verify and not hmac.compare_digest(self._mac(body), str(mac)):
            raise StoreTampered(f"fiden: the sealed store's manifest {self.manifest_file} fails its signature check: "
                                "it was edited outside fiden, or the key is not this store's")  # fmt: skip
        return body

    def _save(self, body: dict) -> None:
        body = {**body, "updated": time.time()}
        data = json.dumps({"body": body, "mac": self._mac(body)}, indent=1, sort_keys=True, default=str)
        _write_atomic(self.manifest_file, data.encode())

    @contextlib.contextmanager
    def editing(self) -> Iterator[dict]:
        """The manifest, verified, locked for read-modify-write across processes; saved on exit."""
        with _locked(self.dir / "lock"):
            body = self.manifest()
            yield body
            self._save(body)

    @classmethod
    def create(cls, store_id: str | None = None, *, project: str, root: Path, encrypted: bool,
               policy: dict) -> Store:  # fmt: skip
        """A new, empty store with a new key (written 0600 under keys/, unless $FIDEN_SEALED_KEY is set)."""
        if encrypted and not can_encrypt():
            raise SealedError("fiden: --encrypt needs the `cryptography` package: pip install 'fiden[seal]'")
        store = cls(store_id or ("s-" + secrets.token_hex(8)))
        if store.exists():
            raise SealedError(f"fiden: the sealed store {store.id} already exists")
        if _within(store.dir, root):
            raise SealedError(f"fiden: the sealed home {store.home} is inside the project ({root}): a coding agent "
                              f"working there could read it. Set ${HOME_ENV} outside the repository")  # fmt: skip
        if not os.environ.get(KEY_ENV, "").strip():
            _write_atomic(store.key_file, secrets.token_bytes(32).hex().encode(), 0o600)
        store.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            os.chmod(store.home, 0o700)
        body = {"version": VERSION, "id": store.id, "project": project, "root": str(Path(root).resolve()),
                "created": time.time(), "encrypted": bool(encrypted), "policy": dict(policy), "sets": {},
                "active": {}, "approved": {}, "champion": None, "gates": [], "audits": [], "counter": 0}  # fmt: skip
        store._save(body)
        return store

    def encrypt(self) -> dict:
        """Encrypt this (unencrypted) store in place with its own key: every set, every gate's report
        and the gate's work dir (packed into work.bin). Returns what was encrypted, by kind.

        The manifest is the commit point: each file's encrypted copy is written beside it first
        (`*.encrypting`), then the manifest is saved with `encrypted` and the copies' hashes, then the
        copies replace the originals. Interrupted before the manifest is saved, nothing changed (the
        copies are removed on the next run); after, the next run finishes the replacing."""
        if not can_encrypt():
            raise SealedError("fiden: encrypting needs the `cryptography` package: pip install 'fiden[seal]'")
        done = {"sets": 0, "reports": 0, "work": 0}
        with _locked(self.dir / "lock"):
            body = self.manifest()
            pending = sorted(self.dir.glob("*/*.encrypting"))
            if body.get("encrypted"):  # encrypted already, or a run interrupted after its commit point
                for tmp in pending:
                    os.replace(tmp, tmp.with_suffix(""))
                    done["reports" if tmp.parent.name == "reports" else "sets"] += 1
            else:
                for tmp in pending:  # a run interrupted before its commit point: start over
                    tmp.unlink()
                staged: list[tuple[Path, Path]] = []

                def stage(path: Path, want: str | None, what: str) -> str:
                    blob = path.read_bytes()
                    if want and hashlib.sha256(blob).hexdigest() != want:
                        raise StoreTampered(
                            f"fiden: the {what} of store {self.id} changed since fiden wrote it"
                        )
                    tmp = path.with_name(path.name + ".encrypting")
                    enc = self._seal(blob, True)
                    _write_atomic(tmp, enc)
                    staged.append((tmp, path))
                    return hashlib.sha256(enc).hexdigest()

                for name, info in sorted(body.get("sets", {}).items()):
                    if self.set_file(name).is_file():
                        info["sha256"] = stage(self.set_file(name), info.get("sha256"), f"sealed set {name}")
                        done["sets"] += 1
                for g in body.get("gates") or []:
                    f = self.report_file(str(g.get("run")))
                    if f.is_file():
                        g["report_sha256"] = stage(
                            f, g.get("report_sha256"), f"report of sealed gate {g.get('run')}"
                        )
                        done["reports"] += 1
                body["encrypted"] = True
                self._save(body)  # the commit point
                for tmp, path in staged:
                    os.replace(tmp, path)
        if self.workdir.is_dir():
            done["work"] = 1
        with self.working(True):  # packs a plain work dir into the encrypted work.bin
            pass
        return done

    # -- sets ----------------------------------------------------------------------------------------
    def set_file(self, name: str) -> Path:
        return self.dir / "sets" / f"{name}.bin"

    def write_set(self, body: dict, name: str, role: str, cases: list[Case], budget: int | None = None,
                  extra: dict | None = None) -> SetInfo:  # fmt: skip
        """Write a set's cases (encrypted when the store is) and record it in `body` (the manifest
        being edited). `extra` is kept with the cases (e.g. the expectation versions moved out)."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        payload = json.dumps({"cases": [c.to_dict() for c in cases], **(extra or {})}, default=str).encode()
        blob = self._seal(payload, body.get("encrypted", False))
        _write_atomic(self.set_file(name), blob)
        groups: dict[str, str] = {}
        stubs = []
        for c in sorted(cases, key=lambda c: c.id):
            g = groups.setdefault(
                c.group, "sealed-g" + hashlib.sha256(f"{name}:{c.group}".encode()).hexdigest()[:10]
            )
            stubs.append(["sealed-" + hashlib.sha256(f"{name}:{c.id}".encode()).hexdigest()[:12], g])
        info = SetInfo(name, role, len(cases), len(groups), cases_hash(cases), hashlib.sha256(blob).hexdigest(),
                       time.time(), budget=budget, stubs=stubs)  # fmt: skip
        body["sets"][name] = info.to_dict()
        return info

    def read_set(self, name: str, body: dict | None = None) -> tuple[list[Case], dict]:
        """(cases, extra) of a set, after checking its file against the signed manifest."""
        body = body if body is not None else self.manifest()
        info = body["sets"].get(name)
        if info is None:
            raise SealedError(f"fiden: the sealed store {self.id} has no set {name!r}")
        blob = self.set_file(name).read_bytes() if self.set_file(name).exists() else b""
        if hashlib.sha256(blob).hexdigest() != info["sha256"]:
            raise StoreTampered(
                f"fiden: the sealed set {name} of store {self.id} changed since fiden wrote it"
            )
        data = json.loads(self._open(blob, body.get("encrypted", False)))
        cases = [Case.from_dict(d) for d in data.pop("cases")]
        if cases_hash(cases) != info["hash"]:
            raise StoreTampered(f"fiden: the sealed set {name} of store {self.id} does not hold the cases it was "
                                "written with")  # fmt: skip
        return cases, data

    @staticmethod
    def active(body: dict, role: str) -> SetInfo | None:
        name = (body.get("active") or {}).get(role)
        return SetInfo.from_dict(body["sets"][name]) if name and name in body.get("sets", {}) else None

    @staticmethod
    def next_name(body: dict, role: str) -> str:
        body["counter"] = int(body.get("counter") or 0) + 1
        return f"{role}-{body['counter']}"

    # -- reports ---------------------------------------------------------------------------------------
    def report_file(self, run_id: str) -> Path:
        return self.dir / "reports" / f"{run_id}.bin"

    def write_report(self, run_id: str, report: dict, encrypted: bool) -> str:
        blob = self._seal(json.dumps(report, default=str).encode(), encrypted)
        _write_atomic(self.report_file(run_id), blob)
        return hashlib.sha256(blob).hexdigest()

    def read_report(self, run_id: str, body: dict | None = None) -> dict:
        body = body if body is not None else self.manifest()
        rec = next((g for g in body.get("gates", []) if g.get("run") == run_id), None)
        if rec is None or not self.report_file(run_id).exists():
            raise SealedError(f"fiden: no sealed gate {run_id} in store {self.id}")
        blob = self.report_file(run_id).read_bytes()
        if rec.get("report_sha256") and hashlib.sha256(blob).hexdigest() != rec["report_sha256"]:
            raise StoreTampered(f"fiden: the report of sealed gate {run_id} changed since fiden wrote it")
        return json.loads(self._open(blob, body.get("encrypted", False)))


def for_settings(st) -> Store | None:
    """The sealed store of the project `st` (fiden.toml) describes, or None when it is not sealed.

    fiden.toml's `[sealed] id` names the store; the registry knows which roots were sealed, so a
    fiden.toml whose `[sealed]` was removed (or renamed) for a sealed root raises instead of quietly
    gating on the repository's cases."""
    sealed = dict(getattr(st, "sealed", None) or {})
    root = Path(getattr(st, "root", None) or Path.cwd())
    named = str(sealed.get("id") or "").strip() or None
    try:
        known = registered(root) if getattr(st, "path", None) is not None else None
    except SealedError:
        known = None
    if named is None and known is None:
        return None
    if known is not None and named != known:
        raise StoreTampered(f"fiden: {root} is sealed by store {known}, but fiden.toml names "
                            f"{'no sealed store' if named is None else named!r}: restore `[sealed] id = \"{known}\"` "
                            "(only a person unseals a project: fiden seal unseal, in a terminal)")  # fmt: skip
    return Store(named or known or "")
