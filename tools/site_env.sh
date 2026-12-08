# shellcheck shell=bash
# site_env.sh - the shell side of the site config: the per-machine settings (ssh targets, bucket names, URLs) that are
# never committed. tools/site_config.py is the Python side; both read the same files in the same order.
#
#   . "$ROOT/tools/site_env.sh"          (bash 3.2 or later, macOS and Linux; safe under set -euo pipefail)
#
# Exports the KEY=value lines of these files, read in this order:
#   1. $HOLOMED_SITE_ENV if set, else ~/.config/holomed/site.env    (per machine, never committed)
#   2. <root>/site.env, <root> being the directory that holds tools/ (gitignored; only the Mac app build writes it)
# A variable that is already set and non-empty, in the environment or by an earlier file, is never overridden, so a
# key's value comes from: the environment, the user file, <root>/site.env, then the calling script's own fallback.
# File format: one KEY=value per line. Blank lines and lines whose first non-blank character is # are skipped, a
# leading `export ` is stripped, blanks around KEY and value are trimmed, one pair of matching single or double quotes
# around the value is stripped, and an empty value counts as unset. Within one file the last line of a key wins.
# Nothing is expanded or executed; a line whose KEY is not a shell variable name is skipped.
#
# Also defines:  site_require KEY PURPOSE    exits 1 with a one-line message on stderr naming KEY, the user file and
#                                            PURPOSE when KEY is unset or empty
# Keys: see site.env.example. Every name this file defines starts with site_ or _site_.

_site_trim() {     # _site_trim NAME: strip leading and trailing blanks from the variable NAME
    local _site_v=${!1}
    _site_v=${_site_v#"${_site_v%%[![:space:]]*}"}
    _site_v=${_site_v%"${_site_v##*[![:space:]]}"}
    printf -v "$1" '%s' "$_site_v"
}

_site_user_file() {     # the user file: $HOLOMED_SITE_ENV (a leading ~/ expanded), else ~/.config/holomed/site.env
    local _site_f=${HOLOMED_SITE_ENV:-}
    _site_trim _site_f
    case $_site_f in
        '~') _site_f=${HOME:-} ;;
        '~/'*) _site_f=${HOME:-}/${_site_f#"~/"} ;;
    esac
    printf '%s\n' "${_site_f:-${HOME:-}/.config/holomed/site.env}"
}

_site_load() {     # _site_load FILE: export its keys that are not set yet; a missing or unreadable file is skipped
    local _site_line _site_key _site_val _site_mine=' '
    [ -f "$1" ] && [ -r "$1" ] || return 0
    while IFS= read -r _site_line || [ -n "$_site_line" ]; do
        _site_line=${_site_line%$'\r'}
        _site_trim _site_line
        case $_site_line in ''|'#'*) continue ;; esac
        case $_site_line in 'export '*) _site_line=${_site_line#'export '}; _site_trim _site_line ;; esac
        case $_site_line in *=*) ;; *) continue ;; esac
        _site_key=${_site_line%%=*}
        _site_val=${_site_line#*=}
        _site_trim _site_key
        _site_trim _site_val
        case $_site_key in ''|[0-9]*|*[!A-Za-z0-9_]*|_site_*) continue ;; esac
        case $_site_val in
            \"*\"|\'*\') _site_val=${_site_val#?}; _site_val=${_site_val%?} ;;
        esac
        case $_site_mine in
            *" $_site_key "*) ;;                      # set by an earlier line of this file: the last line wins
            *)  [ -z "${!_site_key:-}" ] && [ -n "$_site_val" ] || continue
                _site_mine="$_site_mine$_site_key " ;;
        esac
        if [ -n "$_site_val" ]; then
            { printf -v "$_site_key" '%s' "$_site_val" && export "$_site_key"; } 2>/dev/null || true
        else
            unset "$_site_key" 2>/dev/null || true    # a later empty line of the same file: unset, as in site_config.py
        fi
    done < "$1"
    return 0
}

site_require() {   # site_require KEY PURPOSE: exit 1 with a message naming KEY and the user file when KEY is unset
    [ -z "${!1:-}" ] || return 0
    local _site_eg
    case $1 in
        *_BUCKET) _site_eg='<bucket name>' ;;
        HOLOMED_DEV_REMOTE|HOLOMED_THOR|HOLOMED_AGX|HOLOMED_H100) _site_eg='user@host' ;;
        *_URL) _site_eg='https://...' ;;
        *) _site_eg='<value>' ;;
    esac
    echo "$1 is not set: add $1=$_site_eg to $(_site_user_file) (or export it)${2:+; it is $2}." >&2
    exit 1
}

_site_load "$(_site_user_file)"
_site_load "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)/site.env"
