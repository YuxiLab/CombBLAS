# CombBLAS Library Structure Redesign

Date: 2026-06-14
Status: Approved design — ready for implementation planning

## Goal

Reorganize the CombBLAS source tree for **clean separation of concerns**. Today
the public include directory `include/CombBLAS/` is a flat folder of 56 headers
plus 15 template-body `.cpp` files plus two vendored subfolders, and the
computational kernels (SpGEMM, SpMV, SpMSpV) are spread across opaquely named
"Friends" files that each mix multiple operations. After this redesign a reader
should be able to answer "where does X live?" by directory name alone:

- **local sparse-matrix formats** (the unified interface) → `core/`
- **distributed containers** → `dist/`
- **every compute kernel** → `kernels/<op>_<locality>_<variant>.h`
- **the semiring/algebra layer** kernels are parameterized on → `algebra/`
- **internal helpers, template bodies, embedded third-party** → `detail/`

## Scope

In scope:
1. Top-level repo layout (consolidate compiled vendored deps under `third_party/`).
2. Internal header grouping of `include/CombBLAS/`.
3. Separating the 15 `.cpp` template bodies out of the public surface.
4. **Splitting the mixed "Friends" files by operation** so each kernel function
   lands in an operation-specific file.

Out of scope:
- Build-system componentization (one library target stays; only paths change).
- Any algorithmic / behavioral change. This is a pure relocation + include rewrite.
- Renaming `Applications/`, `ReleaseTests/`, `Benchmarks/`, `3DSpGEMM/`, `matlab/`.

## Constraints

- **Backward compatibility: umbrella header only.** Downstream code that does
  `#include <CombBLAS/CombBLAS.h>` MUST keep working. Individual header paths
  (e.g. `<CombBLAS/SpParMat.h>`) are free to move — no per-header shims required.
- Single library target `CombBLAS` (header-heavy template lib + 6 compiled units).
- C++17, MPI + optional OpenMP, as today.

## Key facts established from reading the code

- `SpMat<IT,NT,DER>` (CRTP base) is the **unified local sparse-matrix interface**.
  Derived formats: `SpDCCols`/`Dcsc` (DCSC) and `SpCCols`/`Csc` (CSC). `SpTuples`
  is the triples intermediate produced by local SpGEMM.
- Template bodies are `#include`d at the bottom of their headers (classic
  header-only template pattern), e.g. `SpMat.h` ends with `#include "SpMat.cpp"`.
- The 6 truly compiled units live in `src/`: `CommGrid.cpp`, `MPIType.cpp`,
  `MPIOp.cpp`, `MemoryPool.cpp`, `hash.cpp`, `mmio.c`.
- Kernel reality (the reason for the operation split):
  - `Friends.h` mixes **local SpMV-dense** (`dcsc_gespmv`,
    `dcsc_gespmv_threaded_nosplit`, `dcsc_gespmv_threaded`), a **local SpMSpV**
    threaded wrapper (`SpMXSpV_ForThreading`), and **local SpGEMM**
    (`Tuples_AnXBn/AnXBt/AtXBn/AtXBt`).
  - `ParFriends.h` mixes **distributed SpGEMM** (`Mult_AnXBn_DoubleBuff/Synch/Overlap`,
    `MemEfficientSpGEMM`, `EstimateFLOP`, `CheckSpGEMMCompliance`, `EstPerProcessNnzSUMMA`,
    2D + 3D SUMMA), **distributed SpMV** (`SpMV` dense overloads, `CheckSpMVCompliance`,
    `EstPerProcessNnzSpMV`), and **distributed SpMSpV** (`SpMV` sparse-vector
    overloads, `LocalSpMV`).
  - `mtSpGEMM.h` = local hash SpGEMM (`LocalHybridSpGEMM`, `LocalSpGEMM`,
    `EstimateLocalFLOP`). `ThreadedFriends.h` = threaded local SpGEMM.
  - `ParFriendsExt.h` = distributed SpGEMM one-sided RMA variants
    (`Mult_AnXBn_ActiveTarget/PassiveTarget/Fence`).
  - `BlockSpGEMM.h` = blocked distributed SpGEMM. `BFSFriends.h` = BFS-specialized
    distributed SpMSpV (uses `OptBuf`).
  - `SpImpl.h`/`SpImpl.cpp` = local SpMSpV (`SpMXSpV` heapsort + bucket; CSC + DCSC).
- Embedded external code lives inside the include tree and is `#include`d into
  templates: `include/Tommy` (tommyds hashtable, used by `SpImpl.cpp`),
  `include/CombBLAS/PBBS` (radix sort), `include/CombBLAS/SequenceHeaps` (merge
  heaps). Because these are header-included into templates, they MUST ship in the
  installed include tree.
- Separately, three vendored deps are *compiled* and `add_subdirectory`'d:
  `usort/`, `psort-1.0/`, `graph500-1.2/`.

## Target top-level layout

```
CombBLAS/
├── include/CombBLAS/      # restructured (see below)
├── src/                   # 6 compiled units (kept flat; includes updated)
├── third_party/           # compiled vendored deps (moved from repo root)
│   ├── usort/
│   ├── psort-1.0/
│   └── graph500-1.2/
├── Applications/          # unchanged
├── ReleaseTests/          # unchanged
├── Benchmarks/            # unchanged
├── 3DSpGEMM/              # unchanged
├── matlab/                # unchanged
├── cmake/
├── CMakeLists.txt
└── README.md, FAQ.md, Doxyfile, MainPage.h, LICENSE  (root docs)
```

Only structural change at root: the three compiled deps move under `third_party/`
and their `add_subdirectory()` paths in `CMakeLists.txt` update accordingly.

## Target `include/CombBLAS/` layout

```
include/CombBLAS/
├── CombBLAS.h                     # umbrella — the ONLY guaranteed-stable include
│
├── comm/                         # MPI plumbing
│     CommGrid.h, CommGrid3D.h, MPIType.h, MPIOp.h, OptBuf.h
│
├── core/                         # UNIFIED LOCAL sparse-matrix interface + formats
│     SpMat.h                     #   CRTP base = unified local interface
│     SpDCCols.h, dcsc.h          #   DCSC format
│     SpCCols.h,  csc.h           #   CSC format
│     SpTuples.h                  #   triples / SpGEMM intermediate
│
├── dist/                         # DISTRIBUTED containers (data structures, no free-function kernels)
│     SpParMat.h, SpParMat3D.h, DenseParMat.h
│     FullyDist.h, FullyDistVec.h, FullyDistSpVec.h, VecIterator.h
│     DistEdgeList.h
│
├── algebra/                      # semiring / element-operation layer kernels are parameterized on
│     Semirings.h, Operations.h, Compare.h, promote.h, myenableif.h
│
├── kernels/                      # ALL compute, FLAT, named <op>_<locality>_<variant>.h
│     spgemm_local_tuples.h       ← Friends.h: Tuples_AnXBn/AnXBt/AtXBn/AtXBt
│     spgemm_local_hash.h         ← mtSpGEMM.h: LocalHybridSpGEMM, LocalSpGEMM, EstimateLocalFLOP
│     spgemm_local_threaded.h     ← ThreadedFriends.h
│     spgemm_dist_summa.h         ← ParFriends: Mult_AnXBn_DoubleBuff/Synch/Overlap,
│                                     MemEfficientSpGEMM, EstimateFLOP, CheckSpGEMMCompliance,
│                                     EstPerProcessNnzSUMMA
│     spgemm_dist_summa3d.h       ← ParFriends 3D: Mult_AnXBn_SUMMA, 3D MemEfficientSpGEMM
│     spgemm_dist_rma.h           ← ParFriendsExt: ActiveTarget/PassiveTarget/Fence
│     spgemm_dist_block.h         ← BlockSpGEMM.h
│     spmv_local.h                ← Friends.h: dcsc_gespmv, dcsc_gespmv_threaded_nosplit,
│                                     dcsc_gespmv_threaded
│     spmv_dist.h                 ← ParFriends: SpMV dense-vector overloads,
│                                     CheckSpMVCompliance, EstPerProcessNnzSpMV
│     spmspv_local.h              ← SpImpl.h (SpMXSpV heapsort/bucket, CSC+DCSC)
│                                     + Friends.h SpMXSpV_ForThreading wrapper
│     spmspv_dist.h               ← ParFriends: SpMV sparse-vector overloads, LocalSpMV
│     spmspv_bfs.h                ← BFSFriends.h (BFS-optimized SpMSpV, OptBuf path)
│
├── graph/                        # graph traversal structures + generators
│     BitMap.h, BitMapCarousel.h, BitMapFringe.h, SemanticGraph.h, RefGen21.h
│
├── io/                           # file formats / IO
│     FileHeader.h, mmio.h
│
├── util/                         # public-ish utilities
│     Exception.h
│
└── detail/                       # INTERNAL ONLY
      SpDefs.h, SpHelper.h, SpParHelper.h, Deleter.h, LocArr.h,
      HeapEntry.h, StackEntry.h, Isect.h, MemoryPool.h,
      PreAllocatedSPA.h, papi_combblas_globals.h, hash.hpp
      ├── impl/                   # 15 template bodies, renamed <Name>_impl.h
      │     csc_impl.h, dcsc_impl.h, SpMat_impl.h, SpDCCols_impl.h, SpCCols_impl.h,
      │     SpImpl_impl.h, SpTuples_impl.h, SpParMat_impl.h, SpParMat3D_impl.h,
      │     SpParHelper_impl.h, DenseParMat_impl.h, DistEdgeList_impl.h,
      │     FullyDistVec_impl.h, FullyDistSpVec_impl.h, VecIterator_impl.h
      └── third_party/            # header-included external code (ships in install tree)
            Tommy/  (from include/Tommy)
            PBBS/
            SequenceHeaps/
```

### File mapping notes

- `.cpp` template bodies are renamed `<Name>_impl.h` and moved to `detail/impl/`.
  Each owning header's trailing `#include "<Name>.cpp"` becomes
  `#include <CombBLAS/detail/impl/<Name>_impl.h>`.
- **Container vs. kernel split for the "Friends" files:** the free-function
  kernels move into `kernels/`. Member functions of containers
  (`SpParMat`, `SpParMat3D`, etc.) stay with their container in `dist/` (their
  bodies in `detail/impl/`). 3D SUMMA *free functions* go to
  `spgemm_dist_summa3d.h`; the `SpParMat3D` container itself stays in `dist/`.
- `src/*.cpp` compiled units stay in `src/`; only their `#include` paths update
  to the new header locations (`comm/`, `io/`, `detail/`).

## Migration mechanics (the real cost)

The bulk of the work is **rewriting internal `#include` directives**. Today
headers include each other by bare filename (`#include "SpMat.h"`) because they
share one directory. After splitting into subdirectories those break.

Plan:
1. `git mv` every header/impl/vendored file to its new location (preserve history).
2. Rename the 15 template bodies `.cpp` → `<Name>_impl.h`.
3. Rewrite all internal includes to be rooted at the package:
   `#include <CombBLAS/core/SpMat.h>`, `#include <CombBLAS/kernels/spgemm_dist_summa.h>`,
   `#include <CombBLAS/detail/impl/SpParMat_impl.h>`, etc.
4. **Split `Friends.h` and `ParFriends.h`** by operation into the `kernels/`
   files listed above; move `mtSpGEMM.h`, `ThreadedFriends.h`, `ParFriendsExt.h`,
   `BlockSpGEMM.h`, `BFSFriends.h`, `SpImpl.h` contents into their kernel files.
   Preserve include-ordering dependencies (kernels include the containers/formats
   they operate on, not vice versa).
5. Move `include/Tommy`, `PBBS`, `SequenceHeaps` to `detail/third_party/`; update
   their few include sites and any include directories.
6. Move `usort/`, `psort-1.0/`, `graph500-1.2/` to `third_party/`; update
   `add_subdirectory()` and `target_include_directories` in `CMakeLists.txt`.
7. Rewrite `CombBLAS.h` to include the new public paths (this is the contract
   that keeps downstream code working).
8. Update `install(DIRECTORY ...)` rules so the new tree (including
   `detail/impl/` and `detail/third_party/`) is installed.

## Testing / verification

This redesign must be **behavior-preserving**; the success criterion is a clean
build of the existing consumers against the umbrella header:

- Configure + build the library target `CombBLAS`.
- Build `ReleaseTests/` (e.g. `MultTest`, `HashSpGEMMTest`, `IndexingTest`,
  `Local_SpDCCols_Transpose_Test`) and confirm they compile and link.
- Build `Applications/` (the BFS / CC / matching drivers).
- Run a representative subset of `ReleaseTests` under MPI to confirm runtime
  behavior is unchanged.
- Confirm an out-of-tree consumer using only `#include <CombBLAS/CombBLAS.h>`
  still compiles (the backward-compatibility contract).

A clean compile of `ReleaseTests` + `Applications` is the primary gate, since the
change is purely structural.

## Risks

- **Include-cycle / ordering breakage** when splitting `ParFriends.h`: distributed
  kernels reference containers and local kernels; ordering in `CombBLAS.h` and
  per-file includes must respect the dependency direction
  (`core` → `dist` → `kernels`, all on top of `algebra`/`comm`/`detail`).
- **Missed install rules** for `detail/impl/` and `detail/third_party/` would
  break downstream template instantiation; install of the whole `include/` tree
  must be verified.
- Large mechanical diff: best executed as a scripted/agent-assisted pass with
  compilation as the continuous check, rather than by hand.
```
