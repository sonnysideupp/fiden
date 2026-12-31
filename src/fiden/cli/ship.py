"""`fiden comment`: the gate's pull-request comment."""

from __future__ import annotations

import os
from pathlib import Path

from fiden.cli._common import existing_file


def cmd_comment(a) -> int:
    """Post (or update) the gate's comment on the pull request this CI run is for."""

    from fiden.ship.github import pr_from_env, upsert_comment

    body = Path(a.file).read_text()
    target = (a.repo, a.pr) if a.repo and a.pr else pr_from_env()
    if target is None:
        if a.optional:
            print("not a pull-request run (no GITHUB_REPOSITORY / event): comment not posted")
            return 0
        raise SystemExit("fiden comment: not a pull-request run (no GITHUB_REPOSITORY / event): pass --repo and "
                         "--pr, or --optional to skip outside a pull request")  # fmt: skip
    token = os.environ.get(a.token_env)
    if not token:
        raise SystemExit(f"${a.token_env} is not set")
    out = upsert_comment(target[0], target[1], body, token, a.api)
    print(f"{out['action']} the fiden comment on {target[0]}#{target[1]}: {out['url']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("comment", help="post or update the gate's comment on this CI run's pull request")
    p.add_argument("file", type=existing_file, help="markdown written by `fiden gate --comment FILE`")
    p.add_argument("--repo", help="owner/repo (default: from the GitHub Actions environment)")
    p.add_argument("--pr", type=int, help="pull-request number (default: from the Actions event)")
    p.add_argument(
        "--token-env",
        default="GITHUB_TOKEN",
        help="environment variable with a GitHub token that can comment",
    )
    p.add_argument(
        "--api", default="https://api.github.com", help="the GitHub API URL (for GitHub Enterprise)"
    )
    p.add_argument("--optional", action="store_true", help="exit 0 when not in a pull-request run")
    p.set_defaults(fn=cmd_comment)
