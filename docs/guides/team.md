# One system for a team

`fiden init` writes a `fiden.toml` naming the project, the traces, the test and label stores
and the drafting model; every command reads it from the nearest parent directory, so most commands
need no arguments.

- **`fiden review`** is a local page (bound to 127.0.0.1, host-checked, writes need a per-session
  token) with three sections: tests to confirm, outputs to label blind to the judge, and a dashboard
  of score over time, open failure types, gate verdicts, ground-truth cost and judge agreement.
  It is keyboard-driven (`?` lists the keys) and has light and dark themes.
- **A shared review server.** `fiden reviewers add "Ana Li"` makes a personal access key (shown once;
  only its hash is stored, in `.fiden/reviewers.json`). `fiden review --host 0.0.0.0` then requires
  everyone to sign in; each decision is recorded under the signed-in name, whatever the page sends,
  and a decision on a test someone else changed since it was opened is refused rather than
  overruling them. `fiden reviewers remove` ends access on the next request. Several reviewers, a
  drafting run and the collector can write the same files at once (records are appended under a
  file lock). Behind HTTPS, pass `--secure-cookie`; `--allow-host` limits the host names it answers.
  Sessions are kept in `.fiden/review_sessions.json` (hashes only), so a restart keeps people
  signed in.
- **Google sign-in.** Instead of (or as well as) access keys, point the server at a Supabase project
  with Google enabled, and list who may review:

  ```toml
  [review]
  allow = ["ana@acme.com", "@acme.com"]      # emails, or everyone at a domain
  [review.supabase]
  url = "https://<project-ref>.supabase.co"  # or $FIDEN_SUPABASE_URL
  anon_key = "..."                           # the public key; or $FIDEN_SUPABASE_ANON_KEY
  ```

  The server runs the OAuth flow itself (PKCE, no script, no extra dependency). Add
  `<server address>/auth/callback` to the project's redirect URLs (Authentication -> URL
  configuration); behind a proxy, pass `--url https://review.acme.com`. Unconfirmed emails and
  addresses not on the list are refused; taking someone off the list ends their session.
- **Docker.** `docker build -t fiden .`, then `docker run -v "$PWD:/work" fiden reviewers add NAME`
  and `docker run -d -p 8765:8765 -v "$PWD:/work" fiden` for the review server. The container runs as
  uid 1000; on Linux add `--user "$(id -u):$(id -g)"` so files it writes stay yours.
- **Run history.** `eval`, `optimize`, `gate` and `checks ci` append a record (with the git commit)
  to `.fiden/history.jsonl`; the dashboard reads it.
- **Pull-request comments.** `fiden gate --comment gate.md` writes the verdict as markdown, and
  `fiden comment gate.md` posts it to the pull request in GitHub Actions, editing its earlier
  comment instead of adding one per push. The gate workflow template does both; it needs only
  `pull-requests: write` and the built-in `GITHUB_TOKEN`.
