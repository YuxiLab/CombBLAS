#!/usr/bin/env python3
"""Extraction v4 - NO extra namespace in kernel headers. Handles namespace-wrapped content."""

import os

HDR = "include/CombBLAS"
os.chdir("/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup")

def readf(name):
    with open(f"{HDR}/{name}") as f:
        return list(f)
def writef(name, lines):
    with open(f"{HDR}/{name}", 'w') as f:
        f.writelines(lines)

def make_header(name, includes, body_lines):
    guard = "COMBBLAS_KERNELS_" + name.upper().replace('.h','').replace('.','_') + "_H"
    incs = ''.join(f'#include "{i}"\n' for i in includes)
    return [f'#ifndef {guard}\n', f'#define {guard}\n', '\n', incs, '\n'] + body_lines + ['\n', '#endif\n']

def extract(lines, ranges):
    result = []
    for s, e in sorted(ranges, reverse=True):
        result = lines[s:e+1] + result
    return result

def remove(lines, ranges):
    for s, e in sorted(ranges, reverse=True):
        del lines[s:e+1]

# ====================================================================
# ParFriends.h - single pass
# ====================================================================
pf = readf("ParFriends.h")

pf_r = {
    'spgemm_dist_summa.h': [(159,180),(355,443),(451,776),(778,829),
        (1237,1439),(1446,1555),(1561,1689),(1696,1801)],
    'spgemm_dist_summa3d.h': [(3262,3371),(3373,3666),(3672,4166)],
    'spmv_dist.h': [(1804,1820),(1823,1834),(2365,2373),(2378,2450)],
    'spmspv_dist.h': [(1841,1873),(1883,1932),(1942,2005),(2010,2078),
        (2082,2169),(2178,2335),(2338,2343),(2345,2351),(2353,2358),(2458,2603)],
}
pf_k = [(0,48),(49,158),(184,354),(842,1226),(2611,2626),(2628,2646),
        (2648,2663),(2665,2680),(2683,2691),(2698,2781),(2787,2912),
        (2933,3007),(3034,3129),(3132,3142),(3146,3154),(3171,3175),
        (3179,3190),(3194,3258),(4168,4172)]

# Collect all ranges to extract
all_pf_ranges = []
for k, ranges in pf_r.items():
    for s, e in ranges:
        all_pf_ranges.append((k, s, e))

# Process in reverse order (highest to lowest)
all_pf_ranges.sort(key=lambda x: -x[1])

pf_removed_lines = 0
pf_kc = {}
for k, s, e in all_pf_ranges:
    chunk = pf[s:e+1]
    pf_kc.setdefault(k, []).insert(0, chunk)
    del pf[s:e+1]
    pf_removed_lines += (e - s + 1)

# Then remove non-kept lines
keep_set = set()
for s, e in pf_k:
    for i in range(s, e+1):
        keep_set.add(i)
# Adjust keep_set because we already removed extracted ranges
# Actually, we already deleted the extracted ranges from pf. Now pf only has keep lines + leftovers + blank lines.
# Let's just keep what's in keep_set (adjusted) and remove everything not extracted
# Since we already removed extracted ranges, pf should only have keep + leftover
# Let's just check what's left

writef("ParFriends.h", pf)  # Keep as is - includes non-kernel functions

# ====================================================================
# Friends.h - single pass
# ====================================================================
fs = readf("Friends.h")

fs_r = {
    'spmv_local.h': [(62,77),(80,130),(138,173),(484,558)],
    'spmspv_local.h': [(180,314),(323,442),(447,461),(466,481)],
    'spgemm_local_tuples.h': [(567,602),(610,631),(634,645),(647,658),
        (662,750),(756,832),(842,896),(898,1016),(1019,1041),(1044,1066),
        (1077,1306),(1308,1316)],
}
fs_k = [(0,61),(78,79),(131,137),(174,179),(315,322),(443,446),(462,465),
      (482,483),(559,566),(603,609),(632,633),(646,646),(659,661),
      (751,755),(833,841),(897,897),(1017,1018),(1042,1043),(1067,1076),
      (1307,1307),(1317,len(fs)-1)]

all_fs_ranges = [(k,s,e) for k, ranges in fs_r.items() for s,e in ranges]
all_fs_ranges.sort(key=lambda x: -x[1])

fs_kc = {}
for k, s, e in all_fs_ranges:
    chunk = fs[s:e+1]
    fs_kc.setdefault(k, []).insert(0, chunk)
    del fs[s:e+1]

writef("Friends.h", fs)

# Merge results
kc = dict(pf_kc)
for k, v in fs_kc.items():
    kc.setdefault(k, []).extend(v)

# ====================================================================
# Other source files (extract namespace body content)
# ====================================================================

# ParFriendsExt.h -> spgemm_dist_rma.h (namespace at line 41)
pfe = readf("ParFriendsExt.h")
kc.setdefault('spgemm_dist_rma.h', []).append(pfe[40:717])  # lines 41-717 (namespace body + close)
writef("ParFriendsExt.h", pfe[:40])

# ThreadedFriends.h -> spgemm_local_threaded.h (namespace at line 45)
tf = readf("ThreadedFriends.h")
kc.setdefault('spgemm_local_threaded.h', []).append(tf[44:183])
writef("ThreadedFriends.h", tf[:44])

# BFSFriends.h -> spmspv_bfs.h (namespace at line 45)
bfs = readf("BFSFriends.h")
kc.setdefault('spmspv_bfs.h', []).append(bfs[43:587])
writef("BFSFriends.h", bfs[:43])

# mtSpGEMM.h -> spgemm_local_hash.h (namespace at line 6)
mt = readf("mtSpGEMM.h")
# mt[0:5] = guard + include + ns open; mt[5:1441] = body up to close; mt[1441] = #endif
# Don't include the trailing #endif from the original guard
kc.setdefault('spgemm_local_hash.h', []).append(mt[5:1441])  # skip trailing #endif
writef("mtSpGEMM.h", mt[:5] + mt[1441:])

# BlockSpGEMM.h -> spgemm_dist_block.h (namespace at line 8)
block = readf("BlockSpGEMM.h")
kc.setdefault('spgemm_dist_block.h', []).append(block[7:135])
writef("BlockSpGEMM.h", block[:7] + block[135:])

# SpImpl.h -> spmspv_local.h (namespace at line 38, ending before #endif)
spih = readf("SpImpl.h")
kc.setdefault('spmspv_local.h', []).append(spih[37:201])
writef("SpImpl.h", spih[:37] + spih[201:])

# SpImpl.cpp -> spmspv_local.h (no namespace, whole file)
spic = readf("SpImpl.cpp")
kc.setdefault('spmspv_local.h', []).append(spic[:])
writef("SpImpl.cpp", [])

# ====================================================================
# Flatten and write kernel headers (NO extra namespace wrapping)
# ====================================================================
kincl = {
    "spmv_local.h": ["SpMat.h","SpHelper.h","StackEntry.h","SpDefs.h"],
    "spmspv_local.h": ["PreAllocatedSPA.h","Deleter.h","BitMap.h","StackEntry.h",
        "HeapEntry.h","SpHelper.h","SpDefs.h","Isect.h","SpMat.h","SpDCCols.h",
        "SpCCols.h","csc.h","SpTuples.h","FullyDist.h",
        "<vector>","<algorithm>","<iostream>","<cstdint>"],
    "spgemm_local_tuples.h": ["SpMat.h","SpHelper.h","SpDCCols.h","SpTuples.h",
        "SpDefs.h","Deleter.h","StackEntry.h","Isect.h",
        "<vector>","<algorithm>","<iostream>","<tuple>"],
    "spgemm_local_hash.h": ["SpMat.h","SpHelper.h","SpDCCols.h","HeapEntry.h",
        "<vector>","<algorithm>","<iostream>","<tuple>"],
    "spgemm_local_threaded.h": ["SpMat.h","SpHelper.h","SpDCCols.h","SpDefs.h",
        "HeapEntry.h","<iostream>","<vector>","<algorithm>","<tuple>"],
    "spgemm_dist_summa.h": ["SpParMat.h","SpParMat3D.h","SpParHelper.h","MPIType.h",
        "SpMat.h","SpDefs.h","Operations.h",
        "mpi.h","<iostream>","<vector>","<unistd.h>","<type_traits>"],
    "spgemm_dist_summa3d.h": ["SpParMat3D.h","SpParMat.h","SpParHelper.h","MPIType.h",
        "mpi.h","<iostream>","<vector>"],
    "spgemm_dist_rma.h": ["SpParMat.h","SpParHelper.h","MPIType.h","SpMat.h",
        "SpDefs.h","Friends.h",
        "mpi.h","<iostream>","<vector>"],
    "spgemm_dist_block.h": ["CombBLAS.h","<vector>","<cassert>"],
    "spmv_dist.h": ["SpParMat.h","SpParHelper.h","MPIType.h",
        "mpi.h","<iostream>","<vector>"],
    "spmspv_dist.h": ["SpParMat.h","SpParHelper.h","MPIType.h","OptBuf.h",
        "mpi.h","<iostream>","<vector>"],
    "spmspv_bfs.h": ["SpParMat.h","SpParHelper.h","MPIType.h","OptBuf.h",
        "BitMap.h","BitMapCarousel.h","BitMapFringe.h",
        "mpi.h","<iostream>"],
}

for kname in sorted(kc):
    # Flatten list of lists
    body = []
    for chunk in kc[kname]:
        body.extend(chunk)
    
    if not body:
        print(f"WARN: {kname} empty!")
        continue
    
    includes = kincl.get(kname, ["CombBLAS.h"])
    hdr = make_header(kname, includes, body)
    writef(kname, hdr)
    print(f"WROTE {kname} ({len(body)} lines)")

# Fix angle-bracket includes
import subprocess
for f in os.listdir(HDR):
    if f.startswith('sp') and f.endswith('.h'):
        path = os.path.join(HDR, f)
        subprocess.run(['sed', '-i', 
            '-e', 's|#include "<vector>"|#include <vector>|g',
            '-e', 's|#include "<algorithm>"|#include <algorithm>|g',
            '-e', 's|#include "<iostream>"|#include <iostream>|g',
            '-e', 's|#include "<unistd.h>"|#include <unistd.h>|g',
            '-e', 's|#include "<type_traits>"|#include <type_traits>|g',
            '-e', 's|#include "<tuple>"|#include <tuple>|g',
            '-e', 's|#include "<cstdint>"|#include <cstdint>|g',
            '-e', 's|#include "<cassert>"|#include <cassert>|g',
            path], check=False)

os.remove(f"{HDR}/SpImpl.cpp")
print("Removed SpImpl.cpp")
print("\nDone!")
