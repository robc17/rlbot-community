#!/usr/bin/env bash
# Sets up CSBot (first run only), checks Rocket League, and starts a match.
# Run it with:  bash Linux.sh
set -u
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

SERVER_URL="https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer"
SERVER_SHA256="fb01cc7f939a03af18a639b009b2a99be3800c5a24ec5b067085ab68ac017195"
PY=venv/bin/python

say()  { printf '\n== %s\n' "$*"; }
warn() { printf '\n[WARNING] %s\n' "$*"; }
die()  { printf '\n[ERROR] %s\n' "$*" >&2; exit 1; }

download() { # url, output file
    if command -v curl >/dev/null; then curl -fL --retry 3 -o "$2" "$1"
    elif command -v wget >/dev/null; then wget -O "$2" "$1"
    else die "Please install curl or wget, then run this again."; fi
}

# rlgym 2.0.1 needs numpy 1.x, which has no ready-made package for Python 3.13+
good_python() { "$1" -c 'import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,12))' >/dev/null 2>&1; }

server_ok() { [ -f "$1" ] && echo "$SERVER_SHA256  $1" | sha256sum -c --status; }

make_venv() {
    local p
    rm -rf venv
    for p in python3.12 python3.11 python3; do
        if good_python "$p"; then
            echo "Using $p"
            "$p" -m venv venv && return 0
            # Debian/Ubuntu without python3-venv ends up here
            rm -rf venv
        fi
    done
    echo "No usable Python 3.11 or 3.12 here, so uv (https://docs.astral.sh/uv/) will get Python 3.12."
    local uv
    uv=$(command -v uv || true)
    if [ -z "$uv" ]; then
        if [ ! -x .uv/uv ]; then
            download https://astral.sh/uv/install.sh uv-install.sh || return 1
            UV_UNMANAGED_INSTALL="$PWD/.uv" sh uv-install.sh || return 1
            rm -f uv-install.sh
        fi
        uv=.uv/uv
    fi
    "$uv" venv --seed --python 3.12 venv
}

# Prints: none | normal (open, but not in RLBot mode) | rlbot
rocket_league_state() {
    local dir args state=none
    for dir in /proc/[0-9]*; do
        args=()
        mapfile -d '' -t args 2>/dev/null <"$dir/cmdline" || continue
        # Only the game itself, not Steam/Proton wrappers that mention it
        [[ "${args[0]:-}" == *RocketLeague.exe* ]] || continue
        if [[ " ${args[*]} " == *" -rlbot "* ]]; then echo rlbot; return; fi
        state=normal
    done 2>/dev/null
    echo "$state"
}

[ -f run.py ] && [ -f requirements.txt ] || die "run.py is missing. Extract the whole CSBot.zip first."
[ "$(uname -m)" = x86_64 ] || die "RLBotServer only supports 64-bit x86 PCs."

say "Checking Python"
if ! good_python "$PY"; then
    echo "First-time setup. This can take a few minutes."
    make_venv && good_python "$PY" || die "Could not set up Python. See the README for manual setup."
fi
"$PY" --version

say "Checking Python packages"
if ! cmp -s requirements.txt venv/installed-requirements.txt; then
    "$PY" -m pip install --disable-pip-version-check -r requirements.txt ||
        die "Could not install the Python packages. Check your internet connection and try again."
    cp requirements.txt venv/installed-requirements.txt
fi
echo "OK"

say "Checking RLBotServer"
if ! server_ok RLBotServer; then
    download "$SERVER_URL" RLBotServer.part || die "Could not download RLBotServer."
    server_ok RLBotServer.part || { rm -f RLBotServer.part; die "The RLBotServer download is damaged. Try again."; }
    mv -f RLBotServer.part RLBotServer
fi
chmod +x RLBotServer
echo "OK"

say "Checking Rocket League"
while true; do
    case "$(rocket_league_state)" in
    rlbot)
        echo "Rocket League is running in RLBot mode."
        break ;;
    normal)
        warn "Rocket League is open, but not in RLBot mode, so the bot can't join."
        echo "Close Rocket League completely. CSBot will reopen it the right way."
        read -rp "Press Enter once it's closed (Ctrl+C to quit)... " || exit 1 ;;
    *)
        warn "Rocket League is not running."
        echo "You don't need to open it yourself: CSBot will start it in RLBot mode."
        echo "Make sure Steam is open and signed in."
        echo "Epic version? First set the launcher in rlbot.toml (see README.md)."
        read -rp "Press Enter to start Rocket League and the match (Ctrl+C to quit)... " || exit 1
        # They may have opened the game themselves while this was waiting
        [ "$(rocket_league_state)" = normal ] || break ;;
    esac
done

say "Starting the match: you are blue, CSBot is orange"
"$PY" run.py || die "CSBot stopped with an error (see above)."
