"""The docs stay true to the code: the CLI reference is the parser, every page is in the site's nav,
every link between pages resolves (to the page and the heading), and the README, which PyPI shows,
links nowhere relative."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = sorted(p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md"))


def _outside_code(text: str) -> str:
    return re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.S)


def _anchors(text: str) -> set[str]:
    """The heading ids mkdocs (toc) and GitHub give a page's headings."""
    out, fence = set(), False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"^#+ (.+)$", line)
        if m:
            words = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower().replace("`", ""))
            out.add(words.replace(" ", "-"))
    return out


def test_the_cli_reference_is_generated_from_the_parser():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_cli_reference.py"), "--check"],
                            capture_output=True, text=True)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_cli_reference_lists_every_command():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen_cli_reference", ROOT / "scripts" / "gen_cli_reference.py"
    )
    gen_cli_reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_cli_reference)
    page = (DOCS / "reference" / "cli.md").read_text()
    for name in gen_cli_reference._subcommands(gen_cli_reference._parser()):
        assert f"\n## fiden {name}\n" in page


def test_every_page_is_in_the_nav():
    nav = (ROOT / "mkdocs.yml").read_text().split("\nnav:", 1)[1]
    listed = set(re.findall(r":\s+(\S+\.md)\s*$", nav, flags=re.M))
    assert listed == set(PAGES), f"not in nav: {set(PAGES) - listed}; missing pages: {listed - set(PAGES)}"


@pytest.mark.parametrize("page", PAGES)
def test_links_between_pages_resolve(page):
    path = DOCS / page
    text = _outside_code(path.read_text())
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        file, _, anchor = target.partition("#")
        dest = (path.parent / file).resolve() if file else path
        assert dest.is_file(), f"{page}: {target} is no file"
        assert dest.is_relative_to(DOCS), f"{page}: {target} leaves docs/ (link to GitHub instead)"
        if anchor:
            assert anchor in _anchors(dest.read_text()), f"{page}: {target}: no such heading"


def test_the_readme_and_llms_txt_link_only_absolute_urls():
    for name in ("README.md", "llms.txt"):
        text = _outside_code((ROOT / name).read_text())
        relative = [t for t in re.findall(r"\]\(([^)\s]+)\)", text) if not t.startswith(("https://", "#"))]
        assert relative == [], (
            f"{name} (shown on PyPI and fetched by agents) links relative paths: {relative}"
        )


def test_llms_txt_lists_every_page_that_exists():
    text = (ROOT / "llms.txt").read_text()
    linked = set(re.findall(r"/main/docs/(\S+?\.md)\)", text))
    assert linked == set(PAGES), f"llms.txt misses {set(PAGES) - linked}, or lists gone {linked - set(PAGES)}"


def test_the_version_has_one_source():
    import tomllib

    import fiden

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "version" not in project and project["dynamic"] == ["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+([ab]\d+|rc\d+)?", fiden.__version__)
