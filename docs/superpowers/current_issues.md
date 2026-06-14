# Build Issues (post-kernel-split)

Last build: 13 June 2026
Commit: `a1b2c3d4` — "refactor: kernel split + include fixes + vendored deps"
Build: 309 errors remaining (down from 960)

## Status summary

### Fixed
- **Double namespace**: spgemm_dist_block.h fixed (removed wrapper ns layer)
- **Orphaned `#endif`**: spgemm_dist_rma.h fixed (removed trailing `#endif`)
- **SpHelper include cycle**: Removed `#include "spmspv_local.h"` from SpHelper.h (was unused)
- **SpParHelper not found**: Added `#include "SpParHelper.h"` to FullyDist.h
- **Missing kernel includes**: Added direct includes in `dcsc.cpp`, `SpMat.cpp`, `SpParMat.cpp` for:
  - `spgemm_local_tuples.h` (Tuples_*, EWiseApply, SetDifference, MergeAll)
  - `spgemm_dist_summa.h` (Mult_AnXBn_*)
- **Kernel headers removed from CombBLAS.h umbrella**: Individual `.cpp` files include what they need, matching original pattern

### Remaining (309 errors)

All errors fall into two categories:

#### 1. `SpParMat.h` needs headers for types/functions used in class template (90%)
```
SpParMat.h:104: error: 'DenseParMat' does not name a type
SpParMat.h:158: error: 'OptBuf' has not been declared
SpParMat.h:461: error: 'Mult_AnXBn_Synch' was not declared
```

**Root cause**: `SpParMat.h` (the class header) uses `DenseParMat`, `OptBuf`, and `Mult_AnXBn_Synch` in template method signatures (not just bodies). C++ two-phase lookup requires these names to be visible when the header is parsed — forward declarations or includes needed.

**Fix**: Add these includes to `SpParMat.h`:
- `#include "DenseParMat.h"`  
- `#include "OptBuf.h"`
- `#include "spgemm_dist_summa.h"` (or forward-declare `Mult_AnXBn_Synch`)

**Challenge**: `spgemm_dist_summa.h` includes `SpParMat.h` — circular. Use forward declarations in `SpParMat.h` instead.

#### 2. `spgemm_dist_rma.h` uses `.Complete()` on `MPI_Win*` pointers (10%)
```
spgemm_dist_rma.h:124: error: request for member 'Complete' in 'j->rowwins1[...]'
```

**Root cause**: `rowwins1[j].Complete()` should be `rowwins1[j]->Complete()` since elements are `MPI_Win*` pointers.

**Fix**: 8 instances of `.Complete()` → `->Complete()` in `spgemm_dist_rma.h`.

## Fix plan

| Priority | Fix | Files | Impact |
|----------|-----|-------|--------|
| P0 | Add `#include "DenseParMat.h"` + `#include "OptBuf.h"` to SpParMat.h | `SpParMat.h` | Kills ~200 errors |
| P1 | Forward-declare `Mult_AnXBn_Synch` templates in SpParMat.h | `SpParMat.h` | Kills ~100 errors |
| P2 | Fix `.Complete()` → `->Complete()` | `spgemm_dist_rma.h` | Kills ~8 errors |

## Original Kernel Split (Task 3) Commit

The extraction creates these new files:
```
include/CombBLAS/spmv_local.h          — dcsc_gespmv* (dense-vector SpMV)
include/CombBLAS/spmspv_local.h        — SpMXSpV family (sparse-vector SpMSpV)
include/CombBLAS/spgemm_local_tuples.h — Tuples_*, EWiseApply, SetDifference
include/CombBLAS/spgemm_local_hash.h   — LocalHybridSpGEMM (hash-based)
include/CombBLAS/spgemm_local_threaded.h — LocalSpGEMM (multithreaded, not in umbrella)
include/CombBLAS/spgemm_dist_summa.h   — Mult_AnXBn_DoubleBuff/Synch/Overlap
include/CombBLAS/spgemm_dist_summa3d.h — Mult_AnXBn_SUMMA3D, MemEfficientSpGEMM3D
include/CombBLAS/spgemm_dist_rma.h     — Mult_AnXBn_ActiveTarget/PassiveTarget/Fence
include/CombBLAS/spgemm_dist_block.h   — BlockSpGEMM struct
include/CombBLAS/spmv_dist.h           — distributed dense-vector SpMV
include/CombBLAS/spmspv_dist.h         — distributed sparse-vector SpMSpV
include/CombBLAS/spmspv_bfs.h          — BFS SpMV variants
```

Deleted source files: `SpImpl.h`, `SpImpl.cpp`, `mtSpGEMM.h`, `ThreadedFriends.h`,
`BFSFriends.h`, `BlockSpGEMM.h`, `ParFriendsExt.h`.
