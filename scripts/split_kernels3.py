#!/usr/bin/env python3
"""Complete kernel extraction - handle ParFriends.h properly with simultaneous extraction."""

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
    guard = f"COMBBLAS_KERNELS_{name.upper().replace('.h','')}_H"
    incs = ''.join(f'#include "{i}"\n' for i in includes)
    return [f'#ifndef {guard}\n', f'#define {guard}\n', '\n', incs, '\n',
            'namespace combblas {\n', '\n'] + body_lines + [
            '\n', '} // namespace combblas\n', '\n', '#endif\n']

def extract_multi(lines, all_ranges_by_key):
    """
    Extract multiple sets of ranges from a SINGLE original lines list.
    all_ranges_by_key: {key: [(start,end),...]}
    Returns {key: [extracted_lines]} and modifies lines (removing extracted ranges).
    Works by processing ranges from highest to lowest across all keys.
    """
    # Collect all ranges with their key, sorted descending by start
    all_items = []  # (start, end, key)
    for key, ranges in all_ranges_by_key.items():
        for s, e in ranges:
            all_items.append((s, e, key))
    all_items.sort(reverse=True)
    
    result = {}
    for s, e, key in all_items:
        chunk = lines[s:e+1]
        result.setdefault(key, []).insert(0, chunk)  # prepend
        del lines[s:e+1]
    
    # Flatten per key
    for key in result:
        result[key] = [line for chunk in result[key] for line in chunk]
    return result

def remove_kept(lines, keep_ranges):
    """Keep only the keep_ranges, removing everything else."""
    # Build a set of lines to keep
    keep_set = set()
    for s, e in keep_ranges:
        for i in range(s, e+1):
            keep_set.add(i)
    to_remove = sorted([i for i in range(len(lines)) if i not in keep_set], reverse=True)
    for i in to_remove:
        del lines[i]

# ====================================================================
# ParFriends.h - single-pass extraction
# ====================================================================
pf = readf("ParFriends.h")
total_pf = len(pf)

pf_extract_ranges = {
    'spgemm_dist_summa.h': [
        (159,180),(355,443),(451,776),(778,829),
        (1237,1439),(1446,1555),(1561,1689),(1696,1801)],
    'spgemm_dist_summa3d.h': [
        (3262,3371),(3373,3666),(3672,4166)],
    'spmv_dist.h': [
        (1804,1820),(1823,1834),(2365,2373),(2378,2450)],
    'spmspv_dist.h': [
        (1841,1873),(1883,1932),(1942,2005),(2010,2078),
        (2082,2169),(2178,2335),(2338,2343),(2345,2351),
        (2353,2358),(2458,2603)],
}

pf_keep = [(0,48),(49,158),(184,354),(842,1226),
        (2611,2626),(2628,2646),(2648,2663),(2665,2680),
        (2683,2691),(2698,2781),(2787,2912),(2933,3007),
        (3034,3129),(3132,3142),(3146,3154),(3171,3175),
        (3179,3190),(3194,3258),(4168,4172)]

# Verify coverage first
extracted_lines = sum(e-s+1 for sl in pf_extract_ranges.values() for s,e in sl)
kept_lines = sum(e-s+1 for s,e in pf_keep)
print(f"ParFriends.h: extract={extracted_lines}, keep={kept_lines}, total={total_pf}, overlap={extracted_lines+kept_lines-total_pf}")

# Extract all at once
results = extract_multi(pf, pf_extract_ranges)
# Now remove everything that's not in keep ranges
remove_kept(pf, pf_keep)
writef("ParFriends.h", pf)
print(f"ParFriends.h remaining: {len(pf)} lines")

for k in pf_extract_ranges:
    print(f"  {k}: {len(results.get(k,[]))} lines")

# ====================================================================
# Other files (sequential is fine since they're separate files)
# ====================================================================

# Friends.h - single-pass too!
fs = readf("Friends.h")
total_fs = len(fs)

fs_extract_ranges = {
    'spmv_local.h': [(62,77),(80,130),(138,173),(484,558)],
    'spmspv_local.h': [(180,314),(323,442),(447,461),(466,481)],
    'spgemm_local_tuples.h': [(567,602),(610,631),(634,645),(647,658),
        (662,750),(756,832),(842,896),(898,1016),(1019,1041),(1044,1066),
        (1077,1306),(1308,1316)],
}
fs_keep = [(0,61),(78,79),(131,137),(174,179),(315,322),(443,446),(462,465),
      (482,483),(559,566),(603,609),(632,633),(646,646),(659,661),
      (751,755),(833,841),(897,897),(1017,1018),(1042,1043),(1067,1076),
      (1307,1307),(1317,total_fs-1)]

fs_ext = sum(e-s+1 for sl in fs_extract_ranges.values() for s,e in sl)
fs_kept = sum(e-s+1 for s,e in fs_keep)
print(f"\nFriends.h: extract={fs_ext}, keep={fs_kept}, total={total_fs}")

results_fs = extract_multi(fs, fs_extract_ranges)
remove_kept(fs, fs_keep)
writef("Friends.h", fs)
print(f"Friends.h remaining: {len(fs)} lines")

# Merge other source results
# ParFriendsExt.h -> spgemm_dist_rma.h
pfe = readf("ParFriendsExt.h")
results.setdefault('spgemm_dist_rma.h', []).extend(pfe[40:717])
writef("ParFriendsExt.h", pfe[:40] + pfe[717:])

# ThreadedFriends.h -> spgemm_local_threaded.h
tf = readf("ThreadedFriends.h")
results.setdefault('spgemm_local_threaded.h', []).extend(tf[44:183])
writef("ThreadedFriends.h", tf[:44] + tf[183:])

# BFSFriends.h -> spmspv_bfs.h
bfs = readf("BFSFriends.h")
results.setdefault('spmspv_bfs.h', []).extend(bfs[43:587])
writef("BFSFriends.h", bfs[:43] + bfs[587:])

# mtSpGEMM.h -> spgemm_local_hash.h
mt = readf("mtSpGEMM.h")
results.setdefault('spgemm_local_hash.h', []).extend(mt[5:1442])
writef("mtSpGEMM.h", mt[:5] + mt[1442:])

# BlockSpGEMM.h -> spgemm_dist_block.h
block = readf("BlockSpGEMM.h")
results.setdefault('spgemm_dist_block.h', []).extend(block[7:135])
writef("BlockSpGEMM.h", block[:7] + block[135:])

# SpImpl.h -> spmspv_local.h
spih = readf("SpImpl.h")
results.setdefault('spmspv_local.h', []).extend(spih[37:202])
writef("SpImpl.h", spih[:37] + spih[202:])

# SpImpl.cpp -> spmspv_local.h
spic = readf("SpImpl.cpp")
results.setdefault('spmspv_local.h', []).extend(spic[:])
writef("SpImpl.cpp", [])

# Merge Friends.h results into main results
for k, v in results_fs.items():
    results.setdefault(k, []).extend(v)

# ====================================================================
# Write kernel headers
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

for kname in sorted(results):
    body = results[kname]
    if not body:
        print(f"WARN: {kname} empty!")
        continue
    includes = kincl.get(kname, ["CombBLAS.h"])
    hdr = make_header(kname, includes, body)
    writef(kname, hdr)
    print(f"WROTE {kname} ({len(body)} lines)")

# Remove the now-empty SpImpl.cpp
os.remove(f"{HDR}/SpImpl.cpp")
print("Removed SpImpl.cpp")

print("\nDone!")
