"""The release workflow and the files a public repository needs: pinned actions, least privilege, the
release checks, and the CHANGELOG section that becomes the GitHub release's notes."""

import re
from pathlib import Path

import pytest
from scripts_support import script

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
changelog = script("changelog_section")


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


@pytest.mark.parametrize(
    "path",
    [WORKFLOWS / "ci.yml", WORKFLOWS / "release.yml", *sorted((ROOT / "templates" / "github").glob("*.yml"))],
    ids=lambda p: p.name,
)
def test_every_action_is_pinned_by_sha_with_its_version(path):
    # the CI templates too: a copied workflow runs a moved tag's new code with the model keys
    uses = re.findall(r"uses: (\S+)(.*)", path.read_text())
    assert uses
    for action, rest in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+(/[\w.-]+)*@[0-9a-f]{40}", action), action
        assert re.search(r"# v\d+\.\d+\.\d+", rest), f"{action}: say the version in a comment"


def test_the_release_runs_with_least_privilege_and_checks_the_tag():
    wf = _load("release.yml")
    assert wf["permissions"] == {"contents": "read"}
    jobs = wf["jobs"]
    assert jobs["test"]["strategy"]["matrix"]["python"] == ["3.12", "3.13", "3.14"]
    assert set(jobs["build"]["needs"]) == {"check", "test"}
    steps = " ".join(s.get("name", "") + s.get("run", "") for s in jobs["check"]["steps"])
    assert "merge-base --is-ancestor" in steps and "origin/main" in steps  # the tag is on main
    assert "CHANGELOG.md" in steps and "[0-9]{4}-[0-9]{2}-[0-9]{2}" in steps  # its section is dated
    assert jobs["publish"]["permissions"] == {"id-token": "write"}
    assert jobs["github-release"]["permissions"] == {"contents": "write"}
    assert "gh release create" in jobs["github-release"]["steps"][-1]["run"]


def test_a_manual_run_rehearses_on_testpypi_and_never_publishes():
    wf = _load("release.yml")
    assert "workflow_dispatch" in wf[True]  # yaml reads `on:` as True
    jobs = wf["jobs"]
    assert jobs["rehearse"]["if"] == "github.event_name == 'workflow_dispatch'"
    assert jobs["rehearse"]["steps"][-1]["with"]["repository-url"] == "https://test.pypi.org/legacy/"
    assert jobs["publish"]["if"] == "github.event_name == 'push'"


def test_the_changelog_section_is_the_release_notes():
    text = "# Changelog\n\n## [0.2.0] - 2027-01-05\n\n### Fixed\n\n- a fix\n\n## [0.1.0]\n\nfirst\n\n[0.2.0]: https://x\n"
    assert changelog.section(text, "0.2.0") == "### Fixed\n\n- a fix"
    assert changelog.section(text, "0.1.0") == "first"  # the link references are not part of it
    assert changelog.section(text, "9.9.9") is None
    assert changelog.section((ROOT / "CHANGELOG.md").read_text(), "0.2.0").startswith("### ")


def test_the_changelog_has_no_blank_line_inside_a_list_and_links_every_version():
    text = (ROOT / "CHANGELOG.md").read_text()
    assert not re.search(r"\n  \S[^\n]*\n\n- ", text)  # a blank line splitting a list in two
    versions = re.findall(r"^## \[([^\]]+)\]", text, re.M)
    links = re.findall(r"^\[([^\]]+)\]: https://github\.com/sonnysideupp/fiden/", text, re.M)
    assert versions and sorted(versions) == sorted(links)


@pytest.mark.parametrize(
    "path",
    ["SECURITY.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", ".github/ISSUE_TEMPLATE/bug.yml",
     ".github/ISSUE_TEMPLATE/feature.yml", ".github/ISSUE_TEMPLATE/config.yml",
     ".github/pull_request_template.md", ".github/dependabot.yml"],
)  # fmt: skip
def test_the_community_files_are_there(path):
    assert (ROOT / path).is_file()
    if path.endswith(".yml"):
        yaml.safe_load((ROOT / path).read_text())


def test_a_bug_report_asks_for_fiden_doctor():
    form = yaml.safe_load((ROOT / ".github" / "ISSUE_TEMPLATE" / "bug.yml").read_text())
    doctor = next(b for b in form["body"] if b.get("id") == "doctor")
    assert "fiden doctor" in doctor["attributes"]["description"] and doctor["validations"]["required"]


def test_the_dockerfile_pins_uv_by_digest_and_the_ignore_files_have_no_old_names():
    uv = re.search(r"COPY --from=(\S+) /uv", (ROOT / "Dockerfile").read_text())
    assert uv and re.fullmatch(r"ghcr\.io/astral-sh/uv:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", uv.group(1))
    for name in (".gitignore", ".dockerignore"):
        assert "proofloop" not in (ROOT / name).read_text()  # fiden's name before 0.1.0


def test_ci_measures_child_processes_and_runs_the_integrations():
    import tomllib

    run = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["coverage"]["run"]
    assert run["patch"] == ["subprocess"] and run["parallel"] and run["source"] == ["fiden"]
    jobs = _load("ci.yml")["jobs"]
    steps = " ".join(s.get("run", "") for s in jobs["coverage"]["steps"])
    assert "coverage run -m pytest" in steps and "coverage combine" in steps
    steps = " ".join(s.get("run", "") for s in jobs["integrations"]["steps"])
    for framework in ("openai-agents", "pydantic-ai-slim", "smolagents"):
        assert f"--with {framework}" in steps
    assert "import agents, pydantic_ai, smolagents" in steps  # installed, so none of their tests skips
