#!/usr/bin/env bash
# fetch-llama.sh - third_party/llama.cpp for Xolotl: llama.cpp at the pinned commit + tools/xolotl/ggml/xolotl-ggml.patch.
# The engines build against its ggml (cmake -DSTRATA_GGML_DIR=$PWD/third_party/llama.cpp, or leave it unset and CMake
# fetches + patches the same commit itself); tools/vision and tools/audio build against the whole tree (mtmd).
#   bash tools/xolotl/fetch-llama.sh            (from the repo root)
set -euo pipefail
cd "$(dirname "$0")/../.."
PIN=3cf03257f219afbe7334045ff7c6a06ac68c627d
PATCH="$PWD/tools/xolotl/ggml/xolotl-ggml.patch"
DST=third_party/llama.cpp
if [ -d "$DST/.git" ]; then
    git -C "$DST" fetch -q origin "$PIN" 2>/dev/null || git -C "$DST" fetch -q origin
else
    [ -e "$DST" ] && { echo "fetch-llama: $DST exists and is not a git checkout - move it away first" >&2; exit 1; }
    git clone -q https://github.com/ggml-org/llama.cpp.git "$DST"
fi
if git -C "$DST" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "fetch-llama: $DST already carries xolotl-ggml.patch"
    exit 0
fi
# an older release's patch (or edits of your own) is in the tree: set it aside, nothing is lost - "git stash list" there shows it
if [ -n "$(git -C "$DST" status --porcelain)" ]; then
    git -C "$DST" -c user.name=fetch-llama -c user.email=fetch-llama@localhost stash push -q --include-untracked \
        -m "before xolotl-ggml.patch"
    echo "fetch-llama: the earlier changes in $DST were put aside (git -C $DST stash list)"
fi
git -C "$DST" checkout -q "$PIN"
git -C "$DST" apply "$PATCH"
echo "fetch-llama: $DST = llama.cpp $PIN + xolotl-ggml.patch"
