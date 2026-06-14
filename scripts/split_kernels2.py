#!/usr/bin/env python3
"""Complete kernel extraction - split Friends/ParFriends into 12 kernel headers."""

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

def extract(lines, ranges):
    result = []
    for s, e in sorted(ranges, reverse=True):
        result = lines[s:e+1] + result
    return result

def remove(lines, ranges):
    for s, e in sorted(ranges, reverse=True):
        del lines[s:e+1]

# ====================================================================
# Friends.h
# ====================================================================
fs = readf("Friends.h")
total = len(fs)

fr = {
    'spmv_local.h': [(62,77),(80,130),(138,173),(484,558)],
    'spmspv_local.h': [(180,314),(323,442),(447,461),(466,481)],
    'spgemm_local_tuples.h': [(567,602),(610,631),(634,645),(647,658),
        (662,750),(756,832),(842,896),(898,1016),(1019,1041),(1044,1066),
        (1077,1306),(1308,1316)],
}
fk = [(0,61),(78,79),(131,137),(174,179),(315,322),(443,446),(462,465),
      (482,483),(559,566),(603,609),(632,633),(646,646),(659,661),
      (751,755),(833,841),(897,897),(1017,1018),(1042,1043),(1067,1076),
      (1307,1307),(1317,total-1)]

extracted = sum(e-s+1 for sl in fr.values() for s,e in sl)
kept = sum(e-s+1 for s,e in fk)
print(f"Friends.h: {extracted}+{kept}={extracted+kept} vs {total} (off by {extracted+kept-total})")

kc = {}
for k, ranges in fr.items():
    kc.setdefault(k, []).extend(extract(fs, ranges))
    remove(fs, ranges)
writef("Friends.h", fs)
print(f"Friends.h remaining: {len(fs)} lines")

# ====================================================================
# ParFriends.h
# ====================================================================
pf = readf("ParFriends.h")
total_pf = len(pf)

pf_r = {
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
pf_k = [(0,48),(49,158),(184,354),(842,1226),
        (2611,2626),(2628,2646),(2648,2663),(2665,2680),
        (2683,2691),(2698,2781),(2787,2912),(2933,3007),
        (3034,3129),(3132,3142),(3146,3154),(3171,3175),
        (3179,3190),(3194,3258),(4168,4172)]

pf_ext = sum(e-s+1 for sl in pf_r.values() for s,e in sl)
pf_kept = sum(e-s+1 for s,e in pf_k)
print(f"ParFriends.h: {pf_ext}+{pf_kept}={pf_ext+pf_kept} vs {total_pf} (off by {pf_ext+pf_kept-total_pf})")

for k, ranges in pf_r.items():
    kc.setdefault(k, []).extend(extract(pf, ranges))
    remove(pf, ranges)
writef("ParFriends.h", pf)
print(f"ParFriends.h remaining: {len(pf)} lines")

# ====================================================================
# Other files
# ====================================================================
# ParFriendsExt.h -> spgemm_dist_rma.h
pfe = readf("ParFriendsExt.h")
pfe_r = [(40,716)]
kc.setdefault('spgemm_dist_rma.h', []).extend(extract(pfe, pfe_r))
remove(pfe, pfe_r)
writef("ParFriendsExt.h", pfe)
print(f"ParFriendsExt.h: {len(pfe)} lines")

# ThreadedFriends.h -> spgemm_local_threaded.h
tf = readf("ThreadedFriends.h")
tf_r = [(44,182)]
kc.setdefault('spgemm_local_threaded.h', []).extend(extract(tf, tf_r))
remove(tf, tf_r)
writef("ThreadedFriends.h", tf)
print(f"ThreadedFriends.h: {len(tf)} lines")

# BFSFriends.h -> spmspv_bfs.h
bfs = readf("BFSFriends.h")
bfs_r = [(43,586)]
kc.setdefault('spmspv_bfs.h', []).extend(extract(bfs, bfs_r))
remove(bfs, bfs_r)
writef("BFSFriends.h", bfs)
print(f"BFSFriends.h: {len(bfs)} lines")

# mtSpGEMM.h -> spgemm_local_hash.h
mt = readf("mtSpGEMM.h")
mt_r = [(5,1441)]
kc.setdefault('spgemm_local_hash.h', []).extend(extract(mt, mt_r))
remove(mt, mt_r)
writef("mtSpGEMM.h", mt)
print(f"mtSpGEMM.h: {len(mt)} lines")

# BlockSpGEMM.h -> spgemm_dist_block.h
block = readf("BlockSpGEMM.h")
block_r = [(7,134)]
kc.setdefault('spgemm_dist_block.h', []).extend(extract(block, block_r))
remove(block, block_r)
writef("BlockSpGEMM.h", block)
print(f"BlockSpGEMM.h: {len(block)} lines")

# SpImpl.h -> spmspv_local.h
spih = readf("SpImpl.h")
spih_r = [(37,201)]
kc.setdefault('spmspv_local.h', []).extend(extract(spih, spih_r))
remove(spih, spih_r)
writef("SpImpl.h", spih)

# SpImpl.cpp -> spmspv_local.h
spic = readf("SpImpl.cpp")
spic_r = [(0,len(spic)-1)]
kc.setdefault('spmspv_local.h', []).extend(extract(spic, spic_r))
remove(spic, spic_r)
writef("SpImpl.cpp", spic)
print(f"SpImpl files extracted")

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

for kname, body in kc.items():
    includes = kincl.get(kname, ["CombBLAS.h"])
    hdr = make_header(kname, includes, body)
    writef(kname, hdr)
    print(f"WROTE {kname} ({len(body)} lines)")

print("\nDone!")
