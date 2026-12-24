#!/bin/bash
# Write one file per commit of the fork into patches/vllm, numbered in order, and check that they rebuild it.
# The number is the commit's. Which patch a commit belongs to is in its title, see profiling/PATCH_LOG.md.
# TREE is the fork's source folder, env/ft/vllm unless set.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TREE=${TREE:-$HERE/../env/ft/vllm}; BASE=0decac0d96c42b49572498019f0a0e3600f50398
rm -rf "$HERE/vllm.new"
git -C "$TREE" format-patch -q -N --zero-commit --no-signature -o "$HERE/vllm.new" "$BASE..HEAD"
n=$(git -C "$TREE" rev-list --count "$BASE..HEAD"); m=$(find "$HERE/vllm.new" -name '*.patch' | wc -l)
[ "$n" = "$m" ] || { echo "$n commits but $m files"; exit 1; }
idx=$(mktemp -u); export GIT_INDEX_FILE=$idx
git -C "$TREE" read-tree "$BASE"
for p in "$HERE"/vllm.new/*.patch; do git -C "$TREE" apply --cached "$p"; done
got=$(git -C "$TREE" write-tree); rm -f "$idx"; unset GIT_INDEX_FILE
[ "$got" = "$(git -C "$TREE" rev-parse 'HEAD^{tree}')" ] || { echo "the patches do not rebuild the fork"; exit 1; }
rm -rf "$HERE/vllm"; mv "$HERE/vllm.new" "$HERE/vllm"
echo "$n commits in $HERE/vllm rebuild $(git -C "$TREE" rev-parse --short HEAD)"
grep -q "$(git -C "$TREE" rev-parse HEAD)" "$HERE/../repro/build_ft.sh" || echo "repro/build_ft.sh still builds an older commit: update FORK_COMMIT there after pushing"
