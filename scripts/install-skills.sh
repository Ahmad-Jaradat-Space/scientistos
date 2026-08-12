#!/bin/sh
# Make the repo's skills discoverable by Codex.
#
# Claude Code reads .claude/skills/ from the repo automatically. Codex only auto-discovers
# from $CODEX_HOME/skills (default ~/.codex/skills), which is global rather than per-repo.
# This script symlinks rather than copies, so both clients read the same SKILL.md and the
# skills cannot drift apart.
#
#     sh scripts/install-skills.sh            # install
#     sh scripts/install-skills.sh --uninstall
#
# The skills describe themselves as ScientistOS-specific, so a global install should not
# misfire on unrelated projects.

set -e
root=$(cd "$(dirname "$0")/.." && pwd)
dest="${CODEX_HOME:-$HOME/.codex}/skills"
skills="research-graph evidence-first-claims research-integrity-gate"

if [ "$1" = "--uninstall" ]; then
    for skill in $skills; do
        if [ -L "$dest/$skill" ]; then
            rm "$dest/$skill"
            echo "Removed $dest/$skill"
        fi
    done
    exit 0
fi

mkdir -p "$dest"
for skill in $skills; do
    source_dir="$root/.claude/skills/$skill"
    [ -f "$source_dir/SKILL.md" ] || { echo "missing $source_dir/SKILL.md" >&2; exit 1; }

    if [ -e "$dest/$skill" ] && [ ! -L "$dest/$skill" ]; then
        echo "Refusing to replace real directory $dest/$skill" >&2
        exit 1
    fi
    rm -f "$dest/$skill"
    ln -s "$source_dir" "$dest/$skill"
    echo "Linked $dest/$skill -> $source_dir"
done

echo
echo "Codex discovers these on its next start. Check with /skills, or invoke one with \$research-graph."
