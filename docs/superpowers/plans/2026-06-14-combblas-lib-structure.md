# CombBLAS Library Structure Redesign — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize `include/CombBLAS/` and the repo root so SpGEMM / SpMV / SpMSpV kernels, local formats, distributed containers, and internal helpers each have an obvious home — without changing any behavior and keeping `#include <CombBLAS/CombBLAS.h>` working.

**Architecture:** Two semantic phases. First **split** the mixed "Friends" files by operation into flat `kernels/*.h` files (while everything is still in one directory, so bare includes keep working). Then **relocate** every header into its layer subdirectory and rewrite all internal `#include`s to the rooted form `<CombBLAS/<subdir>/<file>>`, which resolves through the single `include/` directory already on the public include path. The build (library + `ReleaseTests` + `Applications` + `3DSpGEMM`) is the test at every step; the change must be behavior-preserving.

**Tech Stack:** C++17, CMake (Ninja), MPI, OpenMP, header-only template library + 6 compiled units.

**Reference spec:** `docs/superpowers/specs/2026-06-14-combblas-lib-structure-design.md`

---

## Conventions used throughout

- **Build command** (the "test"):
  ```bash
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=ON
  cmake --build build -j 2>&1 | tail -40
  ```
  If Ninja is unavailable, drop `-G Ninja`. A green build = exit code 0 and `ninja: no work to do`/all targets linked.
- **Behavior preservation:** This is a relocation + include-rewrite. No function body logic changes except *cutting/pasting* function bodies between files during the split. If you find yourself "fixing" an algorithm, stop — that's out of scope.
- Use `git mv` for every relocation so history is preserved.
- Commit after each task with a clean build.

---

## Target layout (from the spec)

```
include/CombBLAS/
  CombBLAS.h            # umbrella (only stable include)
  comm/        CommGrid.h CommGrid3D.h MPIType.h MPIOp.h OptBuf.h
  core/        SpMat.h SpDCCols.h dcsc.h SpCCols.h csc.h SpTuples.h
  dist/        SpParMat.h SpParMat3D.h DenseParMat.h FullyDist.h
               FullyDistVec.h FullyDistSpVec.h VecIterator.h DistEdgeList.h
  algebra/     Semirings.h Operations.h Compare.h promote.h myenableif.h
  kernels/     spgemm_local_tuples.h spgemm_local_hash.h spgemm_local_threaded.h
               spgemm_dist_summa.h spgemm_dist_summa3d.h spgemm_dist_rma.h spgemm_dist_block.h
               spmv_local.h spmv_dist.h
               spmspv_local.h spmspv_dist.h spmspv_bfs.h
  graph/       BitMap.h BitMapCarousel.h BitMapFringe.h SemanticGraph.h RefGen21.h
  io/          FileHeader.h mmio.h
  util/        Exception.h
  detail/      SpDefs.h SpHelper.h SpParHelper.h Deleter.h LocArr.h HeapEntry.h
               StackEntry.h Isect.h MemoryPool.h PreAllocatedSPA.h
               papi_combblas_globals.h hash.hpp
    impl/      csc_impl.h dcsc_impl.h SpMat_impl.h SpDCCols_impl.h SpCCols_impl.h
               SpTuples_impl.h SpParMat_impl.h SpParMat3D_impl.h SpParHelper_impl.h
               DenseParMat_impl.h DistEdgeList_impl.h FullyDistVec_impl.h
               FullyDistSpVec_impl.h VecIterator_impl.h     (14 files)
    third_party/  Tommy/  PBBS/  SequenceHeaps/
third_party/   usort/  psort-1.0/  graph500-1.2/
```

> **Correction vs. spec:** `SpImpl.h`/`SpImpl.cpp` are *consumed* by the kernel split (their `SpMXSpV` bodies fold into `kernels/spmspv_local.h`), so there is **no** `SpImpl_impl.h`. That makes 14 `impl/` files, not 15.

---

## Task 1: Establish a green baseline

**Files:** none modified.

- [ ] **Step 1: Configure and build the current tree**

Run:
```bash
cd /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=ON
cmake --build build -j 2>&1 | tail -40
```
Expected: build completes, exit code 0. All of `ReleaseTests`, `Applications`, `3DSpGEMM` targets link.

- [ ] **Step 2: Record the baseline target list**

Run:
```bash
cmake --build build --target help 2>/dev/null | grep -vE '/|^The' | sort > /tmp/combblas_targets_before.txt
wc -l /tmp/combblas_targets_before.txt
```
Expected: a non-empty list. Keep this file; the same targets must exist and build at the end.

- [ ] **Step 3: Add build dir to .gitignore if absent**

Run:
```bash
grep -qxF 'build/' .gitignore || echo 'build/' >> .gitignore
git add .gitignore && git diff --cached --stat
```

- [ ] **Step 4: Commit**

```bash
git commit -m "chore: ignore build/ dir for restructure work" || echo "nothing to commit"
```

---

## Task 2: Move compiled vendored deps under `third_party/`

**Files:**
- Move: `usort/`, `psort-1.0/`, `graph500-1.2/` → `third_party/`
- Modify: `CMakeLists.txt` (lines referencing `usort`, `graph500-1.2/generator`, `psort-1.0/include`)

- [ ] **Step 1: Relocate the three deps**

```bash
mkdir -p third_party
git mv usort third_party/usort
git mv psort-1.0 third_party/psort-1.0
git mv graph500-1.2 third_party/graph500-1.2
```

- [ ] **Step 2: Update CMakeLists.txt paths**

In `CMakeLists.txt`, change these three lines:
- `$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/psort-1.0/include>` → `.../third_party/psort-1.0/include>`
- `add_subdirectory(usort)` → `add_subdirectory(third_party/usort)`
- `add_subdirectory(graph500-1.2/generator)` → `add_subdirectory(third_party/graph500-1.2/generator)`
- `install(DIRECTORY psort-1.0/include/ ...)` → `install(DIRECTORY third_party/psort-1.0/include/ ...)`

- [ ] **Step 3: Rebuild from clean configure**

```bash
rm -rf build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=ON
cmake --build build -j 2>&1 | tail -40
```
Expected: green build (the `Usortlib` and `GraphGenlib` subdir targets now resolve under `third_party/`).

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "refactor: move compiled vendored deps under third_party/"
```

---

## Task 3: Split the mixed "Friends" files into flat `kernels/*.h`

Do this **while files are still flat** in `include/CombBLAS/` so bare `#include` keeps resolving. Each new kernel file is created in `include/CombBLAS/` (it will be relocated to `kernels/` in Task 4).

**Source → destination function map:**

| New file (in `include/CombBLAS/`) | Functions to move | From |
|---|---|---|
| `spgemm_local_tuples.h` | `Tuples_AnXBt`, `Tuples_AnXBn`, `Tuples_AtXBt`, `Tuples_AtXBn` | `Friends.h` |
| `spgemm_local_hash.h` | `LocalSpGEMM`, `LocalHybridSpGEMM`, `EstimateLocalFLOP` | `mtSpGEMM.h` |
| `spgemm_local_threaded.h` | `LocalSpGEMM` (threaded) + helpers | `ThreadedFriends.h` |
| `spgemm_dist_summa.h` | `CheckSpGEMMCompliance`, `EstimateFLOP`, `EstPerProcessNnzSUMMA`, `MemEfficientSpGEMM` (2D), `Mult_AnXBn_DoubleBuff`, `Mult_AnXBn_Synch`, `Mult_AnXBn_Overlap` | `ParFriends.h` |
| `spgemm_dist_summa3d.h` | `Mult_AnXBn_SUMMA`, 3D `MemEfficientSpGEMM` | `ParFriends.h` |
| `spgemm_dist_rma.h` | `Mult_AnXBn_ActiveTarget`, `Mult_AnXBn_PassiveTarget`, `Mult_AnXBn_Fence` | `ParFriendsExt.h` |
| `spgemm_dist_block.h` | `struct BlockSpGEMM` + members | `BlockSpGEMM.h` |
| `spmv_local.h` | `dcsc_gespmv`, `dcsc_gespmv_threaded_nosplit`, `dcsc_gespmv_threaded` | `Friends.h` |
| `spmv_dist.h` | dense-vector `SpMV` overloads, `CheckSpMVCompliance`, `EstPerProcessNnzSpMV` | `ParFriends.h` |
| `spmspv_local.h` | everything in `SpImpl.h` + `SpImpl.cpp` (the `SpMXSpV`/`SpMXSpV_HeapSort`/`SpMXSpV_Bucket` family + `struct SpImpl`) **and** the `SpMXSpV_ForThreading` wrapper from `Friends.h` | `SpImpl.h`, `SpImpl.cpp`, `Friends.h` |
| `spmspv_dist.h` | sparse-vector `SpMV` overloads, `LocalSpMV` | `ParFriends.h` |
| `spmspv_bfs.h` | `LocalSpMV` (BFS), BFS `SpMV` | `BFSFriends.h` |

> If a function's exact home is ambiguous, classify by **what it returns / operates on**: produces `SpTuples` from two local matrices → spgemm_local; `Mult_AnXBn_*`/SUMMA on `SpParMat` → spgemm_dist; matrix × dense `FullyDistVec` → spmv; matrix × sparse `FullyDistSpVec` → spmspv.

**Boilerplate for each new kernel header** (replace `SPMV_LOCAL` and the `#include`s appropriately):
```cpp
#ifndef COMBBLAS_KERNELS_SPMV_LOCAL_H
#define COMBBLAS_KERNELS_SPMV_LOCAL_H

#include "SpDefs.h"
// ...add the bare-name includes the moved code actually needs
// (e.g. "SpDCCols.h", "Semirings.h", "PreAllocatedSPA.h", <vector>, <omp.h>) ...

namespace combblas {

// <moved functions here, verbatim>

} // namespace combblas

#endif
```

- [ ] **Step 1: Create the 12 kernel headers and move the functions**

For each row of the map: create the file with the guard/namespace boilerplate, then **cut** the listed functions from the source file and paste them in. Keep includes bare (e.g. `#include "SpDCCols.h"`) — they still resolve in the flat layout. After moving, delete the now-empty source files:
```bash
git rm include/CombBLAS/SpImpl.h include/CombBLAS/SpImpl.cpp \
       include/CombBLAS/mtSpGEMM.h include/CombBLAS/ThreadedFriends.h \
       include/CombBLAS/BlockSpGEMM.h include/CombBLAS/ParFriendsExt.h \
       include/CombBLAS/BFSFriends.h
```
`Friends.h` and `ParFriends.h` are fully drained — remove them too once empty:
```bash
git rm include/CombBLAS/Friends.h include/CombBLAS/ParFriends.h
```

- [ ] **Step 2: Update the umbrella header**

In `include/CombBLAS/CombBLAS.h`, remove the includes of the deleted files (`Friends.h`, `ParFriends.h`, `ParFriendsExt.h`, `ThreadedFriends.h`, `BFSFriends.h`, `mtSpGEMM.h`, `BlockSpGEMM.h`, `SpImpl.h`) and add the 12 kernel headers, ordered so dependencies precede dependents:
```cpp
// local kernels
#include "spmspv_local.h"
#include "spmv_local.h"
#include "spgemm_local_tuples.h"
#include "spgemm_local_hash.h"
#include "spgemm_local_threaded.h"
// distributed kernels
#include "spmv_dist.h"
#include "spmspv_dist.h"
#include "spmspv_bfs.h"
#include "spgemm_dist_summa.h"
#include "spgemm_dist_summa3d.h"
#include "spgemm_dist_rma.h"
#include "spgemm_dist_block.h"
```

- [ ] **Step 3: Fix in-repo files that included the split headers directly**

Find and update every direct includer (these don't go through the umbrella):
```bash
grep -rln '#include[ ]*["<].*\(Friends\|ParFriends\|ParFriendsExt\|ThreadedFriends\|BFSFriends\|mtSpGEMM\|BlockSpGEMM\|SpImpl\)\.h' \
  include src ReleaseTests Applications 3DSpGEMM Benchmarks
```
Replace each stale include with the specific kernel header(s) that file actually uses (e.g. a file that called `Mult_AnXBn_DoubleBuff` now includes `"spgemm_dist_summa.h"`; one using `SpMXSpV` includes `"spmspv_local.h"`). When unsure, include the umbrella `"CombBLAS.h"`.

- [ ] **Step 4: Rebuild**

```bash
cmake --build build -j 2>&1 | tail -60
```
Expected: green. Compiler errors here are almost always a missing `#include` in a new kernel header or a missed direct-includer — add the needed bare include and rebuild. Iterate until clean.

- [ ] **Step 5: Confirm target set unchanged**

```bash
cmake --build build --target help 2>/dev/null | grep -vE '/|^The' | sort > /tmp/combblas_targets_after_split.txt
diff /tmp/combblas_targets_before.txt /tmp/combblas_targets_after_split.txt && echo "TARGETS UNCHANGED"
```
Expected: `TARGETS UNCHANGED`.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "refactor: split Friends/ParFriends kernels into per-operation kernel headers"
```

---

## Task 4: Relocate headers into layer subdirs and rewrite includes to rooted form

This is the mechanical move. Do it as one transform so the tree is never half-moved, then build.

**Files:**
- Create: subdirectories under `include/CombBLAS/`
- Move/rename: all headers, the 14 `.cpp` template bodies, embedded third-party dirs
- Modify: every internal `#include` of a CombBLAS header; `CombBLAS.h`; `CMakeLists.txt`
- Create (tooling, deleted at end): `scripts/reorg_includes.py`

- [ ] **Step 1: Create the destination directories**

```bash
cd include/CombBLAS
mkdir -p comm core dist algebra kernels graph io util detail/impl detail/third_party
cd -
```

- [ ] **Step 2: Move embedded third-party**

```bash
git mv include/Tommy include/CombBLAS/detail/third_party/Tommy
git mv include/CombBLAS/PBBS include/CombBLAS/detail/third_party/PBBS
git mv include/CombBLAS/SequenceHeaps include/CombBLAS/detail/third_party/SequenceHeaps
```

- [ ] **Step 3: `git mv` every header into its subdir, and rename + move the 14 template bodies**

```bash
cd include/CombBLAS

# comm/
for f in CommGrid.h CommGrid3D.h MPIType.h MPIOp.h OptBuf.h; do git mv $f comm/$f; done
# core/
for f in SpMat.h SpDCCols.h dcsc.h SpCCols.h csc.h SpTuples.h; do git mv $f core/$f; done
# dist/
for f in SpParMat.h SpParMat3D.h DenseParMat.h FullyDist.h FullyDistVec.h \
         FullyDistSpVec.h VecIterator.h DistEdgeList.h; do git mv $f dist/$f; done
# algebra/
for f in Semirings.h Operations.h Compare.h promote.h myenableif.h; do git mv $f algebra/$f; done
# kernels/  (created flat in Task 3)
for f in spgemm_local_tuples.h spgemm_local_hash.h spgemm_local_threaded.h \
         spgemm_dist_summa.h spgemm_dist_summa3d.h spgemm_dist_rma.h spgemm_dist_block.h \
         spmv_local.h spmv_dist.h spmspv_local.h spmspv_dist.h spmspv_bfs.h; do git mv $f kernels/$f; done
# graph/
for f in BitMap.h BitMapCarousel.h BitMapFringe.h SemanticGraph.h RefGen21.h; do git mv $f graph/$f; done
# io/
for f in FileHeader.h mmio.h; do git mv $f io/$f; done
# util/
git mv Exception.h util/Exception.h
# detail/
for f in SpDefs.h SpHelper.h SpParHelper.h Deleter.h LocArr.h HeapEntry.h StackEntry.h \
         Isect.h MemoryPool.h PreAllocatedSPA.h papi_combblas_globals.h hash.hpp; do git mv $f detail/$f; done
# detail/impl/  (rename .cpp -> _impl.h)
for n in csc dcsc SpMat SpDCCols SpCCols SpTuples SpParMat SpParMat3D SpParHelper \
         DenseParMat DistEdgeList FullyDistVec FullyDistSpVec VecIterator; do
  git mv ${n}.cpp detail/impl/${n}_impl.h
done
cd -
```

- [ ] **Step 4: Write the include-rewrite script**

Create `scripts/reorg_includes.py`:
```python
#!/usr/bin/env python3
import re, sys, pathlib

# basename (as written in #include) -> new rooted path under CombBLAS/
MAP = {}
def add(prefix, names):
    for n in names: MAP[n] = f"{prefix}/{n}"

add("comm", ["CommGrid.h","CommGrid3D.h","MPIType.h","MPIOp.h","OptBuf.h"])
add("core", ["SpMat.h","SpDCCols.h","dcsc.h","SpCCols.h","csc.h","SpTuples.h"])
add("dist", ["SpParMat.h","SpParMat3D.h","DenseParMat.h","FullyDist.h",
             "FullyDistVec.h","FullyDistSpVec.h","VecIterator.h","DistEdgeList.h"])
add("algebra", ["Semirings.h","Operations.h","Compare.h","promote.h","myenableif.h"])
add("kernels", ["spgemm_local_tuples.h","spgemm_local_hash.h","spgemm_local_threaded.h",
                "spgemm_dist_summa.h","spgemm_dist_summa3d.h","spgemm_dist_rma.h",
                "spgemm_dist_block.h","spmv_local.h","spmv_dist.h",
                "spmspv_local.h","spmspv_dist.h","spmspv_bfs.h"])
add("graph", ["BitMap.h","BitMapCarousel.h","BitMapFringe.h","SemanticGraph.h","RefGen21.h"])
add("io", ["FileHeader.h","mmio.h"])
add("util", ["Exception.h"])
add("detail", ["SpDefs.h","SpHelper.h","SpParHelper.h","Deleter.h","LocArr.h","HeapEntry.h",
               "StackEntry.h","Isect.h","MemoryPool.h","PreAllocatedSPA.h",
               "papi_combblas_globals.h","hash.hpp"])
# template bodies: old ".cpp" include name -> new impl path
for n in ["csc","dcsc","SpMat","SpDCCols","SpCCols","SpTuples","SpParMat","SpParMat3D",
          "SpParHelper","DenseParMat","DistEdgeList","FullyDistVec","FullyDistSpVec","VecIterator"]:
    MAP[f"{n}.cpp"] = f"detail/impl/{n}_impl.h"
# embedded third-party (directory-prefixed includes)
MAP["SequenceHeaps/knheap.C"] = "detail/third_party/SequenceHeaps/knheap.C"
MAP["PBBS/radixSort.h"]       = "detail/third_party/PBBS/radixSort.h"
MAP["Tommy/tommyhashdyn.h"]   = "detail/third_party/Tommy/tommyhashdyn.h"
# CombBLAS.h stays at root
MAP["CombBLAS.h"] = "CombBLAS.h"

# match  #include "X"   or   #include <CombBLAS/X>   for any X in MAP
inc_re = re.compile(r'#\s*include\s*([<"])(?:CombBLAS/)?([^">]+)([>"])')
def repl(m):
    name = m.group(2)
    if name in MAP:
        return f'#include <CombBLAS/{MAP[name]}>'
    return m.group(0)

roots = ["include","src","ReleaseTests","Applications","3DSpGEMM","Benchmarks"]
exts = {".h",".hpp",".cpp",".c",".C"}
changed = 0
for root in roots:
    for p in pathlib.Path(root).rglob("*"):
        if p.suffix not in exts or not p.is_file(): continue
        s = p.read_text(errors="ignore")
        n = inc_re.sub(repl, s)
        if n != s:
            p.write_text(n); changed += 1
print(f"rewrote includes in {changed} files")
```

> The regex maps both `"X"` and `<CombBLAS/X>` forms to the rooted `<CombBLAS/<newpath>>`. Files not in the map (e.g. system headers, `combblas_export.h`) are left untouched. Self-includes don't occur. Quote-anchoring (`"csc.h"` not bare `csc.h`) prevents `csc.h` matching inside `dcsc.h`.

- [ ] **Step 5: Run the rewrite**

```bash
python3 scripts/reorg_includes.py
```
Expected: `rewrote includes in N files` (N in the dozens).

- [ ] **Step 6: Update CMakeLists.txt include paths**

In `CMakeLists.txt`:
- Remove the now-wrong `PRIVATE include/CombBLAS` line from `target_include_directories` (rooted includes resolve via the `include/` BUILD_INTERFACE dir, which is already PUBLIC).
- Confirm `install(DIRECTORY include/ ...)` is unchanged — it recursively installs `detail/impl/` and `detail/third_party/` already, so no new install rule is needed.

Update the `src/` includes too (they referenced sibling headers via the removed private path):
```bash
# already handled by the script for known basenames; verify:
grep -rn '#include' src/*.cpp src/*.c | grep -vE '<CombBLAS/|<[a-z]' || true
```
Fix any remaining bare CombBLAS includes in `src/` by hand to the rooted form.

- [ ] **Step 7: Clean reconfigure and build**

```bash
rm -rf build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=ON
cmake --build build -j 2>&1 | tail -80
```
Expected: green. Typical failures and fixes:
- *"fatal error: X.h: No such file"* with bare `X.h` → a header that the script's map missed or an include written with unusual spacing; fix it to `<CombBLAS/<subdir>/X.h>`.
- A template-body `_impl.h` not found → its owning header's trailing include wasn't rewritten; check `core/`/`dist/` headers end with `#include <CombBLAS/detail/impl/<Name>_impl.h>`.
Iterate until clean.

- [ ] **Step 8: Remove the tooling script and commit**

```bash
git rm scripts/reorg_includes.py
rmdir scripts 2>/dev/null || true
git add -A
git commit -m "refactor: relocate headers into layer subdirs; rewrite includes to rooted CombBLAS paths"
```

---

## Task 5: Final verification

**Files:** none modified (verification only; small fixes if needed).

- [ ] **Step 1: Confirm the full target set still builds**

```bash
cmake --build build --target help 2>/dev/null | grep -vE '/|^The' | sort > /tmp/combblas_targets_final.txt
diff /tmp/combblas_targets_before.txt /tmp/combblas_targets_final.txt && echo "TARGETS UNCHANGED"
```
Expected: `TARGETS UNCHANGED`.

- [ ] **Step 2: Run a representative subset of ReleaseTests under MPI**

```bash
cd build
ctest --output-on-failure -j 2>&1 | tail -40 || true
cd -
```
If tests aren't registered with ctest, run a couple directly, e.g.:
```bash
mpirun -np 4 ./build/ReleaseTests/MultTest <args-from-ReleaseTests/CMakeLists.txt>
```
Expected: same pass/fail behavior as a run on the pre-refactor commit (compare against `git stash`/baseline if in doubt). No new failures.

- [ ] **Step 3: Verify the umbrella-only backward-compat contract**

Create a throwaway consumer that includes *only* the umbrella header:
```bash
cat > /tmp/compat_check.cpp <<'EOF'
#include <CombBLAS/CombBLAS.h>
int main(){ return 0; }
EOF
mpicxx -std=c++17 -DTHREADED -fopenmp \
  -I include -I third_party/psort-1.0/include \
  -c /tmp/compat_check.cpp -o /tmp/compat_check.o && echo "UMBRELLA OK"
```
Expected: `UMBRELLA OK` — downstream code needs nothing but `<CombBLAS/CombBLAS.h>`.

- [ ] **Step 4: Sanity-check the installed tree layout**

```bash
cmake --install build --prefix /tmp/combblas_install >/dev/null 2>&1
find /tmp/combblas_install/include/CombBLAS -maxdepth 2 -type d | sort
test -f /tmp/combblas_install/include/CombBLAS/detail/impl/SpParMat_impl.h && echo "IMPL INSTALLED"
test -d /tmp/combblas_install/include/CombBLAS/detail/third_party/Tommy && echo "3RDPARTY INSTALLED"
```
Expected: subdirs `comm core dist algebra kernels graph io util detail detail/impl detail/third_party`, plus `IMPL INSTALLED` and `3RDPARTY INSTALLED`.

- [ ] **Step 5: Final commit (if any fixes were made)**

```bash
git add -A
git commit -m "test: verify restructured CombBLAS builds, installs, and preserves umbrella include" || echo "nothing to commit"
```

---

## Self-review notes (addressed)

- **Spec coverage:** top-level `third_party/` (Task 2), header grouping (Task 4), `.cpp`→`detail/impl/<Name>_impl.h` (Tasks 3–4), kernel split by operation (Task 3), umbrella-only compat (Task 5 Step 3), install of detail subtree (Task 5 Step 4). All covered.
- **`SpImpl` reconciliation:** folded into `kernels/spmspv_local.h`; impl count corrected to 14 (noted above).
- **Include-collision safety:** rewrite regex anchors on quotes/`CombBLAS/` prefix, so `csc.h` ≠ `dcsc.h`.
- **Buildability:** every task ends with a green build; split (Task 3) precedes move (Task 4) so bare includes never break mid-split.
```
