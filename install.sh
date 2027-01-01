#!/bin/sh
# Install fiden (https://github.com/sonnysideupp/fiden) as a command-line tool:
#
#   curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh -s -- --uninstall
#
# fiden goes into its own environment with `uv tool install` (uv is installed first if it is missing,
# into ~/.local/bin, without touching your shell's startup files), so it never conflicts with an
# agent project's packages. Without uv, pipx is used. Nothing here needs sudo, and running it again
# upgrades fiden in place. Options: `sh -s -- --help`, or usage() below.
#
# UV_INSTALLER_URL and FIDEN_PYPI_URL change where uv's installer and PyPI's metadata come from.

set -eu

REPO_URL="https://github.com/sonnysideupp/fiden"
PYPI_URL="${FIDEN_PYPI_URL:-https://pypi.org/pypi/fiden/json}"
UV_INSTALLER_URL="${UV_INSTALLER_URL:-https://astral.sh/uv/install.sh}"
REF="${FIDEN_REF:-}"
EXTRAS="${FIDEN_EXTRAS-mcp}"
SOURCE="${FIDEN_INSTALL_SOURCE:-}"
NO_UV="${FIDEN_NO_UV:-}"
ACTION=install

say() { printf '%s\n' "$*"; }
step() { printf '==> %s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<EOF
Install fiden ($REPO_URL) as a command-line tool, with uv (or pipx).

  curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh -s -- [OPTIONS]

Options:
  --uninstall      remove fiden, and the skills and MCP entries 'fiden setup --global' added
  --ref REF        install this branch, tag or commit of the git repository
  --extras LIST    extras, comma-separated (default: mcp, for coding agents; --extras '' for none)
  --source SPEC    pypi, git, a local checkout or wheel, or a URL
                   (default: PyPI once fiden is released there, the git repository until then)
  --no-uv          do not install uv when it is missing (use pipx, or stop)
  -h, --help       this text

Environment: FIDEN_REF, FIDEN_EXTRAS, FIDEN_INSTALL_SOURCE, FIDEN_NO_UV=1 (the same as the options).
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --uninstall) ACTION=uninstall ;;
        --ref | --extras | --source)
            [ $# -ge 2 ] || die "$1 needs a value"
            case "$1" in
                --ref) REF="$2" ;;
                --extras) EXTRAS="$2" ;;
                *) SOURCE="$2" ;;
            esac
            shift
            ;;
        --ref=*) REF="${1#--ref=}" ;;
        --extras=*) EXTRAS="${1#--extras=}" ;;
        --source=*) SOURCE="${1#--source=}" ;;
        --no-uv) NO_UV=1 ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
    shift
done

if [ "$(id -u)" = 0 ] && [ -z "${FIDEN_ALLOW_ROOT:-}" ]; then
    die "run this as yourself, not root: fiden installs into your home directory (FIDEN_ALLOW_ROOT=1 to insist)"
fi
[ -n "${HOME:-}" ] || die "HOME is not set"
case "$EXTRAS" in
    *[!a-z0-9,_-]*) die "--extras takes names separated by commas, e.g. mcp,otlp (got: $EXTRAS)" ;;
esac
case "$REF" in
    *[!A-Za-z0-9._/-]*) die "--ref takes a branch, tag or commit (got: $REF)" ;;
esac

TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t fiden-install)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

# fetch URL FILE: 0 when FILE holds the body of a successful response
fetch() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 --connect-timeout 10 "$1" -o "$2" 2>/dev/null
    elif command -v wget >/dev/null 2>&1; then
        wget -q -T 10 -O "$2" "$1" 2>/dev/null
    else
        return 1
    fi
}

# -- uv ---------------------------------------------------------------------------------------------

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    for candidate in "${XDG_BIN_HOME:-$HOME/.local/bin}/uv" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
        if [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

bootstrap_uv() {
    step "uv is not installed: installing it first (https://docs.astral.sh/uv)"
    if ! fetch "$UV_INSTALLER_URL" "$TMP_DIR/uv-install.sh"; then
        warn "could not download uv's installer from $UV_INSTALLER_URL"
        return 1
    fi
    # UV_NO_MODIFY_PATH: leave the shell's startup files alone; next_steps says what to add
    if ! UV_NO_MODIFY_PATH=1 sh "$TMP_DIR/uv-install.sh" >"$TMP_DIR/uv-install.log" 2>&1; then
        warn "uv's installer failed:"
        sed 's/^/    /' "$TMP_DIR/uv-install.log" >&2
        return 1
    fi
    find_uv >/dev/null
}

# -- what to install --------------------------------------------------------------------------------

# 0 when PyPI's `fiden` is this project (its metadata links this repository): before the first
# release the name could be anyone's, and this script must not install someone else's package
on_pypi() {
    fetch "$PYPI_URL" "$TMP_DIR/pypi.json" || return 1
    grep -q '"https://github.com/sonnysideupp/fiden"' "$TMP_DIR/pypi.json"
}

with_extras() {
    if [ -n "$EXTRAS" ]; then
        printf 'fiden[%s]' "$EXTRAS"
    else
        printf 'fiden'
    fi
}

git_spec() {
    printf '%s @ git+%s' "$(with_extras)" "$REPO_URL${REF:+@$REF}"
}

resolve_spec() {
    case "$SOURCE" in
        "")
            if [ -z "$REF" ] && on_pypi; then
                with_extras
            else
                git_spec
            fi
            ;;
        pypi) with_extras ;;
        git) git_spec ;;
        http://* | https://* | git+* | file://*) printf '%s @ %s' "$(with_extras)" "$SOURCE" ;;
        *)
            if [ -d "$SOURCE" ]; then
                where="$(cd "$SOURCE" && pwd)"
            elif [ -f "$SOURCE" ]; then # a wheel or an sdist
                where="$(cd "$(dirname "$SOURCE")" && pwd)/$(basename "$SOURCE")"
            else
                die "--source $SOURCE: no such file or directory (or: pypi, git, a URL)"
            fi
            printf '%s @ file://%s' "$(with_extras)" "$where"
            ;;
    esac
}

# -- after ------------------------------------------------------------------------------------------

on_path() {
    case ":$PATH:" in
        *":$1:"*) return 0 ;;
        *) return 1 ;;
    esac
}

next_steps() {
    bin_dir="$1"
    version="$("$bin_dir/fiden" --version 2>/dev/null || true)"
    [ -n "$version" ] || die "fiden was installed but does not run: $bin_dir/fiden --version failed"
    say ""
    say "$version is installed: $bin_dir/fiden"
    if ! on_path "$bin_dir"; then
        say ""
        say "$bin_dir is not on your PATH. Add it here, and in your shell's startup file:"
        say "    export PATH=\"$bin_dir:\$PATH\""
        if [ -n "${UV:-}" ]; then
            say "(or let uv add it for you: uv tool update-shell)"
        fi
    fi
    say ""
    say "Next, in your agent's repository:"
    say "    fiden setup            fiden's skills and MCP server for Claude Code, Codex, Cursor, OpenCode"
    say "then, in your coding agent:"
    say "    /fiden-instrument      trace your agent, and see the ways it fails (Codex: \$fiden-instrument)"
    say "No coding agent? fiden start --demo shows a first verdict on bundled traces."
}

# -- install / uninstall ----------------------------------------------------------------------------

install_with_uv() {
    step "installing $1"
    # --python: uv fetches a Python when the machine has no 3.12 or later; --upgrade: running this
    # again brings fiden (and a git ref) up to date
    "$UV" tool install --force --upgrade --python '>=3.12' "$1" || return 1
    next_steps "$("$UV" tool dir --bin)"
}

install_with_pipx() {
    step "installing $1 with pipx"
    pipx install --force "$1" || return 1
    next_steps "${PIPX_BIN_DIR:-$HOME/.local/bin}"
}

manual() {
    {
        say ""
        say "Install it by hand, in a virtual environment with Python 3.12 or later:"
        say "    python3 -m venv ~/.fiden-venv && ~/.fiden-venv/bin/pip install '$1'"
        say "or install uv (https://docs.astral.sh/uv) and run this script again."
    } >&2
    exit 1
}

do_install() {
    UV="$(find_uv || true)"
    if [ -z "$UV" ] && [ -z "$NO_UV" ] && bootstrap_uv; then
        UV="$(find_uv)"
    fi
    spec="$(resolve_spec)"
    if [ -n "$UV" ]; then
        install_with_uv "$spec" || die "uv tool install failed (the output above says why)"
    elif command -v pipx >/dev/null 2>&1; then
        install_with_pipx "$spec" || manual "$spec"
    else
        warn "neither uv nor pipx is available"
        manual "$spec"
    fi
}

do_uninstall() {
    UV="$(find_uv || true)"
    fiden=""
    if [ -n "$UV" ] && [ -x "$("$UV" tool dir --bin 2>/dev/null)/fiden" ]; then
        fiden="$("$UV" tool dir --bin)/fiden"
    elif command -v fiden >/dev/null 2>&1; then
        fiden="$(command -v fiden)"
    fi
    if [ -n "$fiden" ]; then
        step "removing the skills and MCP entries fiden setup --global added"
        "$fiden" setup --uninstall --global || warn "fiden setup --uninstall --global failed; going on"
    fi
    removed=""
    if [ -n "$UV" ] && "$UV" tool list 2>/dev/null | grep -q '^fiden '; then
        step "uv tool uninstall fiden"
        "$UV" tool uninstall fiden
        removed=1
    fi
    if command -v pipx >/dev/null 2>&1 && pipx list --short 2>/dev/null | grep -q '^fiden '; then
        step "pipx uninstall fiden"
        pipx uninstall fiden
        removed=1
    fi
    if [ -z "$removed" ]; then
        say "fiden is not installed as a uv or pipx tool: nothing to remove"
        if [ -n "$fiden" ]; then
            say "(the fiden at $fiden was installed another way: remove it the same way)"
        fi
        return 0
    fi
    say ""
    say "fiden is uninstalled. A repository where you ran fiden setup keeps its project files"
    say "(.claude/skills/fiden*, the fiden entry in .mcp.json, ...); to remove them, run there:"
    say "    uvx --from 'fiden @ git+$REPO_URL' fiden setup --uninstall"
}

if [ "$ACTION" = uninstall ]; then
    do_uninstall
else
    do_install
fi
