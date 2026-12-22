#!/usr/bin/env bash
# Bring logs/ from the bot-logs branch into the working tree (if the branch exists).
git fetch -q origin bot-logs 2>/dev/null || exit 0
git checkout -q FETCH_HEAD -- logs 2>/dev/null || true
git reset -q
