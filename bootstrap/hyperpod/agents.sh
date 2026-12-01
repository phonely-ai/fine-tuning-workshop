#!/usr/bin/env bash
# bootstrap/hyperpod/agents.sh: install coding agents (Claude Code and OpenAI's Codex CLI) for this
# user, so an attendee can ask one for help. connect.sh runs it; it can also be run by itself.
#
# Usage: bootstrap/hyperpod/agents.sh [all|claude|codex|none]
#
#   all (default)   install both
#   claude, codex   install one
#   none            install nothing
#
# Each agent comes from its vendor's installer and lands in ~/.local/bin (no root, no Node). One
# that is installed already is left alone, and a failed install is a warning, never an error: the
# workshop does not need an agent. Nobody is signed in: the attendee starts `claude` or `codex` in
# the checkout and signs in with their own account. Both read AGENTS.md there.
#
# Settings: INSTALL_AGENTS (the argument's default), AGENTS_TIMEOUT_S (300: per installer),
# CLAUDE_INSTALL_URL, CODEX_INSTALL_URL.
set -uo pipefail

say() { printf '%s [agents] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

WHICH=${INSTALL_AGENTS:-all}
TIMEOUT_S=${AGENTS_TIMEOUT_S:-300}
CLAUDE_INSTALL_URL=${CLAUDE_INSTALL_URL:-https://claude.ai/install.sh}
CODEX_INSTALL_URL=${CODEX_INSTALL_URL:-https://chatgpt.com/codex/install.sh}
BIN=$HOME/.local/bin

while [ $# -gt 0 ]; do
  case $1 in
    -h | --help) sed -n '2,17p' "$0"; exit 0 ;;
    all | claude | codex | none) WHICH=$1 ;;
    *) say "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
case $WHICH in
  all | claude | codex) ;;
  none | 0 | no | false) exit 0 ;;
  *) say "INSTALL_AGENTS='$WHICH' is not all, claude, codex or none" >&2; exit 2 ;;
esac

have() { command -v "$1" >/dev/null 2>&1 || [ -x "$BIN/$1" ]; }

# install NAME COMMAND URL SHELL [ENV=VALUE...]: download the vendor's installer, then run it.
install() {
  local name=$1 cmd=$2 url=$3 shell=$4 script
  shift 4
  if have "$cmd"; then
    say "$name: installed already"
    return 0
  fi
  say "$name: installing from $url"
  script=$(mktemp) || return 1
  if curl -fsSL --retry 2 --max-time 60 -o "$script" "$url" &&
    env "$@" timeout "$TIMEOUT_S" "$shell" "$script" >"$script.out" 2>&1 </dev/null && have "$cmd"; then
    say "$name: installed ($BIN/$cmd)"
    rm -f "$script" "$script.out"
    return 0
  fi
  say "$name: could not install it (the workshop works without it)$([ -s "$script.out" ] && printf ': %s' "$(tail -n 1 "$script.out" | cut -c1-200)")"
  rm -f "$script" "$script.out"
  return 1
}

command -v curl >/dev/null 2>&1 || { say "curl not found: no agent installed"; exit 0; }
installed=
if [ "$WHICH" = all ] || [ "$WHICH" = claude ]; then
  install "Claude Code" claude "$CLAUDE_INSTALL_URL" bash && installed="$installed claude"
fi
if [ "$WHICH" = all ] || [ "$WHICH" = codex ]; then
  install "Codex" codex "$CODEX_INSTALL_URL" sh CODEX_NON_INTERACTIVE=1 && installed="$installed codex"
fi
[ -n "$installed" ] || exit 0

# New terminals must find them: the installers put them in ~/.local/bin.
case ":$PATH:" in
  *":$BIN:"*) on_path=1 ;;
  *) on_path= ;;
esac
if [ -z "$on_path" ] && ! grep -qsF '.local/bin' "$HOME/.bashrc"; then
  # shellcheck disable=SC2016  # $HOME and $PATH are for the shell that reads .bashrc
  printf '\n# fine-tuning-workshop: coding agents\nexport PATH="$HOME/.local/bin:$PATH"\n' >>"$HOME/.bashrc"
fi
say "To ask an agent for help: open a new terminal, cd to the checkout, run one of:$installed"
[ -n "$on_path" ] || say "    (in this terminal, first: export PATH=\"\$HOME/.local/bin:\$PATH\")"
say "    It asks you to sign in with your own account the first time, then reads AGENTS.md here."
exit 0
