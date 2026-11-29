#!/bin/bash
# One line for a report, straight from git, so no hash is ever copied by hand (fleet mechanism, the Bridge 2026-11-28):
#   commit <local HEAD>; pushed <origin/<branch>> (up to date | NOT the same)
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
B=$(git rev-parse --abbrev-ref HEAD)
L=$(git rev-parse HEAD)
git fetch -q origin "$B" 2>/dev/null
R=$(git rev-parse "origin/$B" 2>/dev/null || echo none)
[ "$L" = "$R" ] && S="up to date" || S="NOT the same"
echo "commit $L; pushed $R ($S)"
