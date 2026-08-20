#!/bin/sh
# Make the ScientistOS skills discoverable by Codex.
#
# Claude Code reads .claude/skills/ from this repo automatically, and the repo is also a
# plugin marketplace (see README). Codex auto-discovers repo skills from .agents/skills,
# which is checked in here, so working inside the repo needs no install at all.
#
# This script is for using the skills from Codex on projects outside this repo. It links
# them into your global Codex skills directory. It symlinks rather than copies, so every
# client reads the same SKILL.md and the copies cannot drift apart.
#
#     sh scripts/install-skills.sh            # install
#     sh scripts/install-skills.sh --uninstall
#
# The skills describe themselves as ScientistOS-specific, so a global install should not
# misfire on unrelated projects.

set -e
root=$(cd "$(dirname "$0")/.." && pwd)
skills="research-graph evidence-first-claims research-integrity-gate"

# ~/.agents/skills is where current Codex looks. ~/.codex/skills is the older location,
# kept so this works on either version. CODEX_HOME overrides the latter.
dests="$HOME/.agents/skills ${CODEX_HOME:-$HOME/.codex}/skills"

for dest in $dests; do
    if [ "$1" = "--uninstall" ]; then
        for skill in $skills; do
            if [ -L "$dest/$skill" ]; then
                rm "$dest/$skill"
                echo "Removed $dest/$skill"
            fi
        done
        continue
    fi

    mkdir -p "$dest"
    for skill in $skills; do
        source_dir="$root/skills/$skill"
        [ -f "$source_dir/SKILL.md" ] || { echo "missing $source_dir/SKILL.md" >&2; exit 1; }

        if [ -e "$dest/$skill" ] && [ ! -L "$dest/$skill" ]; then
            echo "Refusing to replace real directory $dest/$skill" >&2
            exit 1
        fi
        rm -f "$dest/$skill"
        ln -s "$source_dir" "$dest/$skill"
        echo "Linked $dest/$skill -> $source_dir"
    done
done

[ "$1" = "--uninstall" ] && exit 0

echo
echo "Codex discovers these on its next start. Check with /skills, or invoke one with \$research-graph."
