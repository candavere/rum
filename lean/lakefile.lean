import Lake
open Lake DSL

/-
Mathlib is pinned to the release whose lean-toolchain is leanprover/lean4:v4.19.0,
matching lean-toolchain in this directory. The transitive dependencies are pinned
to the exact revisions that Mathlib v4.19.0 was built and tested with, taken from
its committed lake-manifest.json, so the prebuilt olean cache matches these revs.
-/
require mathlib from git "https://github.com/leanprover-community/mathlib4" @ "v4.19.0"

require plausible from git "https://github.com/leanprover-community/plausible" @ "77e08eddc486491d7b9e470926b3dbe50319451a"
require LeanSearchClient from git "https://github.com/leanprover-community/LeanSearchClient" @ "25078369972d295301f5a1e53c3e5850cf6d9d4c"
require importGraph from git "https://github.com/leanprover-community/import-graph" @ "e6a9f0f5ee3ccf7443a0070f92b62f8db12ae82b"
require proofwidgets from git "https://github.com/leanprover-community/ProofWidgets4" @ "c4919189477c3221e6a204008998b0d724f49904"
require aesop from git "https://github.com/leanprover-community/aesop" @ "5d50b08dedd7d69b3d9b3176e0d58a23af228884"
require Qq from git "https://github.com/leanprover-community/quote4" @ "fa4f7f15d97591a9cf3aa7724ba371c7fc6dda02"
require batteries from git "https://github.com/leanprover-community/batteries" @ "f5d04a9c4973d401c8c92500711518f7c656f034"
require Cli from git "https://github.com/leanprover/lean4-cli" @ "02dbd02bc00ec4916e99b04b2245b30200e200d0"

package rum

@[default_target]
lean_lib Rum

@[default_target]
lean_exe rumlean where
  root := `Main
