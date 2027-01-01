"""install.sh, driven as `curl ... | sh` would run it: POSIX sh, a temporary HOME, and stand-ins
for uv and pipx that record what they were asked to do. Nothing reaches the network (uv's installer
is a file:// URL, and PyPI is never asked) and nothing touches the developer's own HOME."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "install.sh"

FAKE_UV = r"""#!/bin/sh
echo "uv $*" >> "$HOME/calls.log"
bin="$HOME/.local/bin"
case "$1 $2" in
  "tool dir") echo "$bin" ;;
  "tool install")
    mkdir -p "$bin"
    printf '#!/bin/sh\necho "fiden $*" >> "$HOME/calls.log"\n[ "$1" = --version ] && echo "fiden 0.2.0"\nexit 0\n' > "$bin/fiden"
    chmod +x "$bin/fiden"; touch "$HOME/.fiden-installed" ;;
  "tool list") [ -f "$HOME/.fiden-installed" ] && echo "fiden v0.2.0" ;;
  "tool uninstall") rm -f "$bin/fiden" "$HOME/.fiden-installed" ;;
esac
exit 0
"""

FAKE_PIPX = r"""#!/bin/sh
echo "pipx $*" >> "$HOME/calls.log"
if [ "$1" = install ]; then
  mkdir -p "$HOME/.local/bin"
  printf '#!/bin/sh\necho "fiden 0.2.0"\n' > "$HOME/.local/bin/fiden"; chmod +x "$HOME/.local/bin/fiden"
fi
exit 0
"""


@pytest.fixture
def box(tmp_path):
    home, bin_dir = tmp_path / "home", tmp_path / "bin"
    home.mkdir()
    bin_dir.mkdir()
    installer = tmp_path / "uv-installer.sh"  # what astral.sh/uv/install.sh does, in miniature
    installer.write_text(
        'echo "uv-installer UV_NO_MODIFY_PATH=$UV_NO_MODIFY_PATH" >> "$HOME/calls.log"\n'
        f'mkdir -p "$HOME/.local/bin" && cp "{bin_dir}/.uv" "$HOME/.local/bin/uv" && chmod +x "$HOME/.local/bin/uv"\n'
    )
    (bin_dir / ".uv").write_text(FAKE_UV)

    class Box:
        def __init__(self):
            self.home, self.bin = home, bin_dir

        def tool(self, name, text):
            p = bin_dir / name
            p.write_text(text)
            p.chmod(0o755)

        def run(self, *args, **env):
            e = {
                "HOME": str(home),
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "UV_INSTALLER_URL": installer.as_uri(),
                **env,
            }
            return subprocess.run(
                ["sh", str(SCRIPT), *args], env=e, capture_output=True, text=True, timeout=60
            )

        def calls(self):
            log = home / "calls.log"
            return log.read_text().splitlines() if log.exists() else []

    return Box()


def _install_line(b):
    return next(c for c in b.calls() if c.startswith("uv tool install"))


def test_with_uv_it_installs_from_git_until_fiden_is_on_pypi_then_says_what_next(box):
    box.tool("uv", FAKE_UV)
    r = box.run()
    assert r.returncode == 0, r.stderr
    assert _install_line(box) == (
        "uv tool install --force --upgrade --python >=3.12 fiden[mcp] @ git+https://github.com/sonnysideupp/fiden"
    )
    assert (
        "fiden 0.2.0 is installed" in r.stdout
        and "fiden setup" in r.stdout
        and "/fiden-instrument" in r.stdout
    )
    assert "is not on your PATH" in r.stdout and 'export PATH="' in r.stdout
    again = box.run()  # idempotent: the same install, in place
    assert (
        again.returncode == 0
        and [c for c in box.calls() if c.startswith("uv tool install")].count(_install_line(box)) == 2
    )
    for rc in (".bashrc", ".zshrc", ".profile", ".bash_profile", ".config/fish"):
        assert not (box.home / rc).exists()  # a shell's startup files are the user's


def test_pypi_metadata_never_decides_the_source_only_the_release_flag_does(box):
    # a squatter can upload `fiden` with this repository's URL in its metadata: the script must still
    # install from git until a release of this project flips ON_PYPI
    box.tool("uv", FAKE_UV)
    assert box.run().returncode == 0
    assert _install_line(box).endswith("fiden[mcp] @ git+https://github.com/sonnysideupp/fiden")
    (box.home / "calls.log").unlink()
    assert box.run(FIDEN_ON_PYPI="1").returncode == 0
    assert _install_line(box).endswith(" fiden[mcp]")


def test_ref_extras_and_source_choose_what_is_installed(box, tmp_path):
    box.tool("uv", FAKE_UV)
    assert box.run("--ref", "v0.3.0", "--extras", "mcp,otlp").returncode == 0
    assert _install_line(box).endswith("fiden[mcp,otlp] @ git+https://github.com/sonnysideupp/fiden@v0.3.0")
    (box.home / "calls.log").unlink()
    assert box.run("--extras=", f"--source={ROOT}").returncode == 0
    assert _install_line(box).endswith(f"fiden @ file://{ROOT}")
    bad = box.run("--extras", "mcp;rm -rf ~")
    assert bad.returncode == 1 and "--extras takes names" in bad.stderr
    assert box.run("--bogus").returncode == 1


def test_without_uv_it_installs_uv_first_without_touching_the_shell_profile(box):
    r = box.run()
    assert r.returncode == 0, r.stderr
    calls = box.calls()
    assert calls[0] == "uv-installer UV_NO_MODIFY_PATH=1"
    assert any(c.startswith("uv tool install") for c in calls)
    assert "installing it first" in r.stdout and (box.home / ".local" / "bin" / "uv").is_file()


def test_without_uv_pipx_is_the_fallback_and_without_either_it_says_how_by_hand(box):
    box.tool("pipx", FAKE_PIPX)
    r = box.run("--no-uv")
    assert r.returncode == 0, r.stderr
    assert box.calls() == ["pipx install --force fiden[mcp] @ git+https://github.com/sonnysideupp/fiden"]
    (box.bin / "pipx").unlink()
    r = box.run(FIDEN_NO_UV="1")
    assert r.returncode == 1
    assert "neither uv nor pipx" in r.stderr and "python3 -m venv ~/.fiden-venv" in r.stderr


def test_a_failed_uv_bootstrap_falls_back(box, tmp_path):
    box.tool("pipx", FAKE_PIPX)
    r = box.run(UV_INSTALLER_URL=(tmp_path / "missing.sh").as_uri())
    assert r.returncode == 0 and "could not download uv's installer" in r.stderr
    assert box.calls()[-1].startswith("pipx install")


def test_uninstall_removes_the_global_agent_config_then_the_tool(box):
    box.tool("uv", FAKE_UV)
    box.run()
    (box.home / "calls.log").unlink()
    r = box.run("--uninstall")
    assert r.returncode == 0, r.stderr
    calls = box.calls()
    assert "fiden setup --uninstall --global" in calls and "uv tool uninstall fiden" in calls
    assert calls.index("fiden setup --uninstall --global") < calls.index("uv tool uninstall fiden")
    assert "fiden setup --uninstall" in r.stdout  # what a project keeps, and how to remove it
    again = box.run("--uninstall")
    assert again.returncode == 0 and "nothing to remove" in again.stdout


def test_it_refuses_to_run_as_root_unless_told(box):
    box.tool("id", "#!/bin/sh\necho 0\n")
    r = box.run()
    assert r.returncode == 1 and "not root" in r.stderr


def test_help(box):
    r = box.run("--help")
    assert r.returncode == 0 and "--uninstall" in r.stdout and "--extras" in r.stdout


def test_the_script_is_shellcheck_clean():
    exe = shutil.which("shellcheck") or str(Path(sys.executable).parent / "shellcheck")
    if not os.path.exists(exe):
        pytest.skip("shellcheck is not installed (uv sync installs shellcheck-py)")
    r = subprocess.run([exe, "-s", "sh", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
