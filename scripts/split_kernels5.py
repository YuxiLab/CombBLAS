#!/usr/bin/env python3
"""Extraction v5 - fixes namespace handling: extract FROM the namespace line, not after it."""

import os, subprocess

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

def extract_and_remove(lines, name_to_ranges):
    """Extract ranges by key from lines (0-idx), removing them. Returns {key: [lines]}."""
    # Build sorted list of all ranges
    all_items = []
    for key, ranges in name_to_ranges.items():
        for s, e in ranges:
            all_items.append((key, s, e))
    all_items.sort(key=lambda x: -x[1])
    
    result = {}
    for key, s, e in all_items:
        chunk = lines[s:e+1]
        del lines[s:e+1]
        if key not in result:
            result[key] = []
        result[key] = chunk + result[key]  # prepend to maintain order
    
    return result

# ====================================================================
# ParFriends.h (namespace at line 48, 0-idx: 47)
# ====================================================================
pf = readf("ParFriends.h")
pf_ranges = {
    'spgemm_dist_summa.h': [(159,180),(355,443),(451,776),(778,829),
        (1237,1439),(1446,1555),(1561,1689),(1696,1801)],
    'spgemm_dist_summa3d.h': [(3262,3371),(3373,3666),(3672,4166)],
    'spmv_dist.h': [(1804,1820),(1823,1834),(2365,2373),(2378,2450)],
    'spmspv_dist.h': [(1841,1873),(1883,1932),(1942,2005),(2010,2078),
        (2082,2169),(2178,2335),(2338,2343),(2345,2351),(2353,2358),(2458,2603)],
}
pf_results = extract_and_remove(pf, pf_ranges)
writef("ParFriends.h", pf)

# ====================================================================
# Friends.h (namespace at line 45, 0-idx: 44)
# ====================================================================
fs = readf("Friends.h")
fs_ranges = {
    'spmv_local.h': [(62,77),(80,130),(138,173),(484,558)],
    'spmspv_local.h': [(180,314),(323,442),(447,461),(466,481)],
    'spgemm_local_tuples.h': [(567,602),(610,631),(634,645),(647,658),
        (662,750),(756,832),(842,896),(898,1016),(1019,1041),(1044,1066),
        (1077,1306),(1308,1316)],
}
fs_results = extract_and_remove(fs, fs_ranges)
# Remove remaining boilerplate (keep just includes+forward decls)
# Lines 0-61 (header+includes+namespace+forwards) + 78-79 + ...
fs = fs[:61] + fs[78:79] + fs[131:137] + fs[174:179] + fs[315:322] + \
     fs[443:446] + fs[462:465] + fs[482:483] + fs[559:566] + fs[603:609] + \
     fs[632:633] + fs[646:646] + fs[659:661] + fs[751:755] + fs[833:841] + \
     fs[897:897] + fs[1017:1018] + fs[1042:1043] + fs[1067:1076] + \
     fs[1307:1307] + fs[1317:len(fs)]
writef("Friends.h", fs)

# Merge results
kc = dict(pf_results)
for k, v in fs_results.items():
    kc.setdefault(k, []).extend(v)

# ====================================================================
# Files with namespace wrappers - extract from namespace opening
# ====================================================================

# ParFriendsExt.h -> spgemm_dist_rma.h (body lines 40-716, includes ns open at 40)
pfe = readf("ParFriendsExt.h")
# lines 40 (`namespace combblas {`) through 715 (`} `close ns)
kc.setdefault('spgemm_dist_rma.h', []).extend(pfe[39:716])
writef("ParFriendsExt.h", pfe[:39])

# ThreadedFriends.h -> spgemm_local_threaded.h (ns open at line 45)
tf = readf("ThreadedFriends.h")
kc.setdefault('spgemm_local_threaded.h', []).extend(tf[44:183])
writef("ThreadedFriends.h", tf[:44])

# BFSFriends.h -> spmspv_bfs.h (ns open at line 45)
bfs = readf("BFSFriends.h")
kc.setdefault('spmspv_bfs.h', []).extend(bfs[43:587])
writef("BFSFriends.h", bfs[:43])

# mtSpGEMM.h -> spgemm_local_hash.h (ns open at line 6, ends at 1440 `}`)
mt = readf("mtSpGEMM.h")
kc.setdefault('spgemm_local_hash.h', []).extend(mt[5:1441])  # includes `}` ns close, NOT trailing `#endif` 
# SpImpl.h -> spmspv_local.h (ns open at line 38, body 38-199 - strip its own ns markers)
spih = readf("SpImpl.h")
spih_body = spih[37:199]
# Remove the namespace open/close from SpImpl.h content (wrapper provides it)
# spih[37] = 'namespace combblas {', spih[198] = '}'
if spih_body and spih_body[0].strip() == 'namespace combblas {':
    spih_body = spih_body[1:]  # remove namespace open
if spih_body and spih_body[-1].strip() == '}':
    spih_body = spih_body[:-1]  # remove namespace close
kc.setdefault('spmspv_local.h', []).extend(spih_body)
writef("SpImpl.h", spih[:37] + spih[199:])

# SpImpl.cpp -> spmspv_local.h (strip its own ns markers too)
spic = readf("SpImpl.cpp")
spic_body = spic[30:]  # skip license + includes, keep from `namespace combblas {` onward
if spic_body and spic_body[0].strip() == 'namespace combblas {':
    spic_body = spic_body[1:]
if spic_body and spic_body[-1].strip() == '}':
    spic_body = spic_body[:-1]
kc.setdefault('spmspv_local.h', []).extend(spic_body)
writef("SpImpl.cpp", spic[:30])
kc.setdefault('spgemm_dist_block.h', []).extend(block[6:135])  # from namespace line, through `}`
writef("BlockSpGEMM.h", block[:6] + block[135:])

# SpImpl.h -> spmspv_local.h (ns open at line 38, body 38-199, then `#include "SpImpl.cpp"`)
spih = readf("SpImpl.h")
kc.setdefault('spmspv_local.h', []).extend(spih[37:199])  # ns open through `}`
writef("SpImpl.h", spih[:37] + spih[199:])

# SpImpl.cpp -> spmspv_local.h (no namespace, whole file, but skip its `#include "SpImpl.h"`)
spic = readf("SpImpl.cpp")
# Skip the license + includes (lines 0-29) and just get the namespace body
# SpImpl.cpp structure: license + includes (0-29), namespace open (30), body (31-1259), close (1261)
spic_body = spic[30:]  # skip license + `#include "SpImpl.h"`, keep `namespace combblas {` onward
kc.setdefault('spmspv_local.h', []).extend(spic_body)
writef("SpImpl.cpp", spic[:30])

# ====================================================================
# Write headers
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
    body = kc[kname]
    if not body:
        print(f"WARN: {kname} empty!")
        continue
    # Strip trailing blank lines
    while body and body[-1].strip() == '':
        body.pop()
    includes = kincl.get(kname, ["CombBLAS.h"])
    hdr = make_header(kname, includes, body)
    writef(kname, hdr)
    print(f"WROTE {kname} ({len(body)} lines, starts with {body[0].strip()[:40]})")

# Fix angle-bracket includes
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
print("\nDone!")
