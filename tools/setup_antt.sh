#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
path=third_party/rattle
sha=$(git ls-tree HEAD "$path" | awk '{print $3}')
url=$(git config -f .gitmodules submodule.$path.url)
git submodule init "$path"
if ! git -C "$path" rev-parse --git-dir >/dev/null 2>&1 || [ "$(git -C "$path" rev-parse --show-toplevel)" != "$PWD/$path" ]; then
  rm -rf "$path"
  git clone --filter=blob:none --no-checkout "$url" "$path"
  git submodule absorbgitdirs "$path"
fi
git -C "$path" sparse-checkout set --no-cone --stdin <<'PATTERNS'
/*
!/*/
/antt/*
!/antt/*/
/antt/crates/
/antt/kernels/
/antt/tools/
/antt/lib/
/antt/docs/
/skills/antt/
/antt/third_party/batteries/lib/
/antt/third_party/cubical/lib/
/antt/third_party/lean4/lib/
/antt/third_party/mathlib/lib/
/antt/third_party/redtt/lib/
/antt/third_party/*/LICENSE*
/antt/third_party/*/NOTICE*
/antt/third_party/agda/crates/antt-core/built-in/nat.core.antt
/antt/third_party/agda/crates/antt-elab/src/scope/blocks.rs
/antt/third_party/agda/crates/antt-native/modules/Nat.antt
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.DeadFaces.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.Fillers.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.FoldSplit.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.IsOneBinder.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.LevelName.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.OwnEq.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.OwnPath.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.OwnSigma.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.OwnUnit.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.Pointwise.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.SharedPat.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.SplitImp.dump
/antt/third_party/agda/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.VariedLevel.dump
/antt/third_party/agda/tools/agda2antt/fixtures/glue-impostor/dumps/Impostor.Only.dump
/antt/third_party/agda/tools/agda2antt/fixtures/left-out-cubical/dumps/LeftOutCubical.dump
/antt/third_party/agda/tools/agda2antt/fixtures/left-out/dumps/LeftOut.dump
/antt/third_party/agda/tools/agda2antt/fixtures/left-out/dumps/LeftOutErased.dump
/antt/third_party/agda/tools/agda2antt/fixtures/left-out/dumps/LeftOutUse.dump
/antt/third_party/agda/tools/agda2antt/src/agda.rs
/antt/third_party/cctt/crates/antt-terms/src/interval.rs
/antt/third_party/cubical/crates/antt-core/built-in/prim.core.antt
/antt/third_party/cubical/crates/antt-elab/prelude/Derive.antt
/antt/third_party/cubical/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.RevOwn.dump
/antt/third_party/cubical/tools/agda2antt/fixtures/cubical-slips/dumps/Slip.ToEquiv.dump
/antt/third_party/cubical/tools/agda2antt/fixtures/glue-impostor/dumps/Impostor.Spoof.dump
/antt/third_party/cubical/tools/agda2antt/fixtures/glue-impostor/dumps/Impostor.Use.dump
/antt/third_party/gcd/crates/antt-tactics/src/int.rs
/antt/third_party/lean4/crates/antt/tests/small_texts/grind_found.txt
/antt/third_party/lsp-server/crates/antt-lsp/src/framing.rs
/antt/third_party/pytudes/crates/antt-terms/src/sexp.rs
/antt/third_party/redtt/crates/antt/tests/formers/Opens.antt
/antt/third_party/rust/crates/antt-elab/src/nearest.rs
/antt/third_party/sha2/crates/antt-appendvec/src/sha_ni.rs
/antt/third_party/smalltt/crates/antt-elab/tests/a_solution_that_is_a_function_can_be_shared.rs
/antt/third_party/smalltt/crates/antt/tests/meta_scaling_guard.rs
/antt/third_party/unicode/invisible_table.rs
/antt/third_party/unicode/tools/invisible-characters/invisible_characters.py
/antt/third_party/xz/crates/antt-bytes/src/hash.rs
PATTERNS
git -C "$path" cat-file -e "$sha^{commit}" 2>/dev/null || git -C "$path" fetch --filter=blob:none origin "$sha"
git -C "$path" -c advice.detachedHead=false checkout --detach "$sha"
cd "$path/antt"
rustup toolchain install
cargo build --release -p antt -p antt-core
codesign -f -s - target/release/antt target/release/antt-core
target/release/antt --version
