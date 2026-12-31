# Security policy

fiden runs your agent's code, reads traces that can hold customer data, and sends parts of them to
the models you name. Reports of anything that weakens those boundaries are welcome.

## Reporting a vulnerability

Please report it privately, through GitHub's private vulnerability reporting: the repository's
**Security** tab, then **Report a vulnerability**
(<https://github.com/sonnysideupp/fiden/security/advisories/new>). Do not open a public issue, pull
request or discussion for it.

Include what you can of:

- the fiden version (`fiden --version`) and how it was installed;
- what an attacker controls (a trace file, a config, a server fiden talks to, a pull request) and
  what they gain;
- steps or a proof of concept, with fake data only: never a real key or real customer data.

fiden has one maintainer, who aims to acknowledge a report within a week and to say what will be
done about it soon after. A fix is released as a new version, with a GitHub security advisory
crediting you (unless you would rather not be named), once users have a version to upgrade to.

## Supported versions

fiden is before 1.0: fixes go into the newest release only. Upgrade to it to get them.

## In scope

- Secrets or personal data reaching a model or a log despite the privacy filter (`fiden.redact`,
  `[privacy]` in fiden.toml), or a credential sent to an origin it was not meant for.
- Code execution from data: a trace, an export, a review page or an MCP request that runs code
  fiden was not told to run.
- The review server (`fiden review`), the OTLP collector (`fiden collect`) and the MCP server
  (`fiden mcp`) accepting what they should refuse.
- A gate that can be made to say ACCEPTED for a change that was not shown better (a tampered cache,
  ledger or test set that goes unnoticed).

Out of scope: what your own project code does when fiden runs it, and models' answers.
