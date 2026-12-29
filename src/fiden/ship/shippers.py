"""How `fiden loop` hands an accepted change to people: a local branch, or a pull request.

Both write the new config into the file your project reads its base config from (`config_file`,
e.g. `agent_config.json`), on a new branch, with the optimizer's report as the commit message body.
A code change's branch starts from its commit (`report.best_code`), so it carries the code diff too.
Merging is always a person's decision; the loop only notices when it happened."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from fiden.ship import commit_branch
from fiden.ship.github import _request


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=check)  # noqa: S603, S607 - argument list, no shell; the program is fiden's own choice; git/claude from PATH, as the user's shell finds them


def _title(report) -> str:
    g = report.gate
    changed = sorted(k for k, v in report.best_config.items() if report.base_config.get(k) != v)
    if getattr(report, "best_code", None):
        changed = [*(report.best_code.get("files") or ["code"]), *changed]
    what = ", ".join(changed[:3]) + (" and more" if len(changed) > 3 else "")
    gain = f" ({g.primary.baseline:.0%} -> {g.primary.candidate:.0%} on unseen cases)" if g else ""
    return f"fiden: change {what}{gain}"


class BranchShipper:
    """A local branch per accepted change. Nothing is pushed."""

    def __init__(self, repo: str | Path, config_file: str, base: str | None = None):
        self.repo, self.config_file = Path(repo), config_file
        self.base = base

    def _branch(self) -> str:
        return "fiden/" + time.strftime("%Y%m%d-%H%M%S")

    def _commit(self, report, paths) -> str:
        branch = self._branch()
        body = Path(paths["report"]).read_text()
        files = {self.config_file: json.dumps(report.best_config, indent=2) + "\n"}
        code = getattr(report, "best_code", None) or {}
        commit_branch(self.repo, branch, files, f"{_title(report)}\n\n{body}", parent=code.get("commit"))
        return branch

    def ship(self, report, paths) -> dict:
        return {"kind": "branch", "branch": self._commit(report, paths), "state": "open"}

    def status(self, change: dict) -> str:
        branch = change["branch"]
        if _git(self.repo, "rev-parse", "--verify", "--quiet", branch, check=False).returncode:
            return "closed"  # deleted without merging (a merged branch is caught below first)
        base = self.base or _git(self.repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        merged = _git(self.repo, "merge-base", "--is-ancestor", branch, base, check=False).returncode == 0
        return "merged" if merged else "open"


class GitHubShipper(BranchShipper):
    """The branch, pushed to `remote`, with a pull request against `base` on `repo` (owner/name).
    Uses the worker's own git credentials to push and `token` for the GitHub API."""

    def __init__(self, repo: str | Path, config_file: str, github_repo: str, token: str, base: str = "main",
                 remote: str = "origin", api: str = "https://api.github.com"):  # fmt: skip
        super().__init__(repo, config_file, base)
        self.github_repo, self.token, self.remote, self.api = github_repo, token, remote, api.rstrip("/")

    def ship(self, report, paths) -> dict:
        branch = self._commit(report, paths)
        _git(self.repo, "push", self.remote, f"{branch}:{branch}")
        body = Path(paths["report"]).read_text()
        pr = _request("POST", f"{self.api}/repos/{self.github_repo}/pulls", self.token,
                      {"title": _title(report), "head": branch, "base": self.base, "body": body,
                       "maintainer_can_modify": True})  # fmt: skip
        return {"kind": "pull_request", "branch": branch, "url": pr.get("html_url"), "number": pr.get("number"),
                "state": "open"}  # fmt: skip

    def status(self, change: dict) -> str:
        if change.get("kind") != "pull_request":
            return super().status(change)
        pr = _request("GET", f"{self.api}/repos/{self.github_repo}/pulls/{change['number']}", self.token)
        if pr.get("merged_at") or pr.get("merged"):
            return "merged"
        return "closed" if pr.get("state") == "closed" else "open"
