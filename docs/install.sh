#!/bin/sh
# Installs Genesis Forge Studio on macOS or Linux, or updates it:
#
#   curl -LsSf https://docs.genesisforge.io/en/latest/install.sh | sh
#
# It installs uv if you don't have it (https://docs.astral.sh/uv/), and uses it to install the
# studio with its own Python, apart from any other. Then it adds the studio to your apps.
#
# To uninstall, run "uv tool uninstall genesis-forge-studio" and delete the app.

set -eu

say() {
    printf '%s\n' "$1"
}

fail() {
    printf '\n%s\n' "$1" >&2
    exit 1
}

check_computer() {
    case "$(uname -s)" in
        Darwin)
            # A terminal running under Rosetta says x86_64 on Apple silicon too
            if [ "$(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null)" != 1 ]; then
                fail "Genesis Forge Studio needs a Mac with Apple silicon (M1 or newer)."
            fi
            ;;
        Linux) ;;
        *)
            fail "This installer is for macOS and Linux. On Windows, use install.ps1 in PowerShell."
            ;;
    esac
}

# Sets $uv to the uv to use
find_uv() {
    uv_folder="${UV_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}"
    if command -v uv >/dev/null 2>&1; then
        uv=$(command -v uv)
    else
        uv="$uv_folder/uv"
        if [ ! -x "$uv" ]; then
            say "Installing uv, which installs the studio..."
            curl -LsSf https://astral.sh/uv/install.sh | sh
        fi
    fi
    if [ ! -x "$uv" ]; then
        fail "uv didn't install. Install it from https://docs.astral.sh/uv/, then run this again."
    fi
    if ! "$uv" tool install --help | grep -q -e --torch-backend; then
        fail "Your uv is too old. Update it with \"uv self update\", or with what you installed it with, then run this again."
    fi
}

# Replacing the studio's files would break a run that's training
check_not_running() {
    if pgrep -f "$("$uv" tool dir)/genesis-forge-studio/" >/dev/null 2>&1; then
        fail "Genesis Forge Studio is in use. Quit it, and any AI assistant that's connected to it, then run this again."
    fi
}

wants_to_open() {
    # The script itself comes from stdin, so ask the terminal
    if [ ! -t 1 ] || ! (: </dev/tty) 2>/dev/null; then
        return 1
    fi
    printf 'Open it now? [Y/n] '
    read -r answer </dev/tty || return 1
    case "$answer" in
        [Nn]*) return 1 ;;
    esac
}

main() {
    check_computer
    find_uv
    check_not_running

    say "Installing Genesis Forge Studio. It downloads PyTorch, so this can take a few minutes..."
    # auto picks the PyTorch that matches the computer's GPU
    "$uv" tool install --upgrade --python 3.12 --torch-backend auto genesis-forge-studio
    bin_folder=$("$uv" tool dir --bin)
    studio="$bin_folder/gf-studio"
    say ""
    say "Genesis Forge Studio is installed."

    case ":$PATH:" in
        *":$bin_folder:"*) start="Start it with: gf-studio" ;;
        *)
            # uv doesn't know how to set up every shell. The full path works in all of them.
            if "$uv" tool update-shell; then
                start="Open a new terminal, then start it with: gf-studio"
            else
                start="Start it with: $studio"
            fi
            ;;
    esac

    # A training machine without a screen has nowhere to show an app
    if [ "$(uname -s)" = Linux ] && [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
        say "$start --no-browser"
        return
    fi
    "$studio" shortcut
    say "$start"
    if wants_to_open; then
        "$studio" shortcut --open
    fi
}

# On the last line, so that nothing runs if the download is cut short
main
