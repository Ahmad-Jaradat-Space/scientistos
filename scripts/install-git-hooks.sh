#!/bin/sh
# Install the research integrity gate as a git pre-commit hook.
#
# Claude Code gets this gate through .claude/hooks/research_integrity.py on Stop.
# Codex and plain git have no equivalent, so the pre-commit hook gives every client
# the same deterministic check. Run once per clone:
#
#     sh scripts/install-git-hooks.sh

set -e
root=$(git rev-parse --show-toplevel)
hook="$root/.git/hooks/pre-commit"

cat > "$hook" <<'EOF'
#!/bin/sh
# Refuse to commit on a broken research graph. Bypass with --no-verify only if you
# are committing the repair itself.
root=$(git rev-parse --show-toplevel)
if [ -x "$root/.venv/bin/science" ]; then
    science="$root/.venv/bin/science"
elif command -v science >/dev/null 2>&1; then
    science=science
else
    exit 0
fi

status=0
for graph in "$root"/*.db; do
    [ -e "$graph" ] || continue
    case "$graph" in *.corpus.db) continue ;; esac
    if ! "$science" integrity --db "$graph"; then
        echo "Research graph integrity failed for $graph. Repair the graph, do not weaken the check." >&2
        status=1
    fi
done
exit $status
EOF

chmod +x "$hook"
echo "Installed $hook"
