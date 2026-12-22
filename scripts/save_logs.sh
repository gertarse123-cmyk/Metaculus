#!/usr/bin/env bash
# Commit ./logs to the bot-logs branch without touching the main branch.
set -euo pipefail
[ -d logs ] || exit 0
git config user.name "forecast-bot"
git config user.email "forecast-bot@users.noreply.github.com"
git worktree prune
wt="$(mktemp -d)/wt"
repo="$(pwd)"
trap 'cd "$repo"; git worktree remove --force "$wt" 2>/dev/null || true' EXIT
if git fetch -q origin bot-logs 2>/dev/null; then
  git worktree add -q -B bot-logs "$wt" FETCH_HEAD
else
  git worktree add -q --detach "$wt"
  (cd "$wt" && git checkout -q --orphan bot-logs && git rm -rqf . )
fi
rm -rf "$wt/logs" && cp -r logs "$wt/logs"
cd "$wt"
git add logs
git commit -qm "logs $(date -u +%FT%TZ)" || exit 0
git push -q origin bot-logs
