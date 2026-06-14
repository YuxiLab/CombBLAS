#!/usr/bin/env python3
"""Extraction v6 - FINAL. Proper namespace handling for ALL sources."""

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
    all_items = [(k,s,e) for k,rs in name_to_ranges.items() for s,e in rs]
    all_items.sort(key=lambda x: -x[1])
    result = {}
    for k, s, e in all_items:
        chunk = lines[s:e+1]
        del lines[s:e+1]
        if k not in result:
            result[k] = []
        result[k] = chunk + result[k]
    return result

def strip_ns(lines):
    """Remove outer `namespace combblas {` and matching `}` from lines if present."""
    if not lines:
        return lines
    if lines[0].strip() == 'namespace combblas {':
        lines = lines[1:]
    if lines and lines[-1].strip() == '}':
        lines = lines[:-1]
    return lines

# ====================================================================
# ParFriends.h
# ====================================================================
pf = readf("ParFriends.h")
pf_r = {'spgemm_dist_summa.h':[(159,180),(355,443),(451,776),(778,829),(1237,1439),
        (1446,1555),(1561,1689),(1696,1801)],
        'spgemm_dist_summa3d.h':[(3262,3371),(3373,3666),(3672,4166)],
        'spmv_dist.h':[(1804,1820),(1823,1834),(2365,2373),(2378,2450)],
        'spmspv_dist.h':[(1841,1873),(1883,1932),(1942,2005),(2010,2078),(2082,2169),
         (2178,2335),(2338,2343),(2345,2351),(2353,2358),(2458,2603)]}
pf_results = extract_and_remove(pf, pf_r)
writef("ParFriends.h", pf)

# ====================================================================
# Friends.h
# ====================================================================
fs = readf("Friends.h")
fs_r = {'spmv_local.h':[(62,77),(80,130),(138,173),(484,558)],
        'spmspv_local.h':[(180,314),(323,442),(447,461),(466,481)],
        'spgemm_local_tuples.h':[(567,602),(610,631),(634,645),(647,658),(662,750),
         (756,832),(842,896),(898,1016),(1019,1041),(1044,1066),(1077,1306),(1308,1316)]}
fs_results = extract_and_remove(fs, fs_r)
writef("Friends.h", fs)

# ====================================================================
# Files with namespace wrappers
# ====================================================================

# ParFriendsExt.h -> spgemm_dist_rma.h (has namespace)
pfe = readf("ParFriendsExt.h")
kc = {'spgemm_dist_rma.h': pfe[39:716]}
writef("ParFriendsExt.h", pfe[:39])

# ThreadedFriends.h -> spgemm_local_threaded.h (has namespace)
tf = readf("ThreadedFriends.h")
kc['spgemm_local_threaded.h'] = tf[44:183]
writef("ThreadedFriends.h", tf[:44])

# BFSFriends.h -> spmspv_bfs.h (has namespace)
bfs = readf("BFSFriends.h")
kc['spmspv_bfs.h'] = bfs[43:587]
writef("BFSFriends.h", bfs[:43])

# mtSpGEMM.h -> spgemm_local_hash.h (has namespace)
mt = readf("mtSpGEMM.h")
kc['spgemm_local_hash.h'] = mt[5:1441]
writef("mtSpGEMM.h", mt[:5] + mt[1441:])

# BlockSpGEMM.h -> spgemm_dist_block.h (has namespace)
block = readf("BlockSpGEMM.h")
kc['spgemm_dist_block.h'] = block[6:135]
writef("BlockSpGEMM.h", block[:6] + block[135:])

# SpImpl.h -> spmspv_local.h (strip its namespace)
spih = readf("SpImpl.h")
spih_body = strip_ns(spih[37:199])
kc.setdefault('spmspv_local.h', []).extend(spih_body)
writef("SpImpl.h", spih[:37] + spih[199:])

# SpImpl.cpp -> spmspv_local.h (strip its namespace)
spic = readf("SpImpl.cpp")
spic_body = strip_ns(spic[30:])
kc.setdefault('spmspv_local.h', []).extend(spic_body)
writef("SpImpl.cpp", spic[:30])

# ====================================================================
# Merge ParFriends/Friends results
# ====================================================================
for k, v in pf_results.items():
    kc.setdefault(k, []).extend(v)
for k, v in fs_results.items():
    kc.setdefault(k, []).extend(v)

for kname in sorted(kc):
    body = kc[kname]
    if not body:
        print(f"WARN: {kname} empty!")
        continue
    while body and body[-1].strip() == '':
        body.pop()
    
    needs_ns = not body[0].strip().startswith('namespace combblas')
    includes = kincl.get(kname, ["CombBLAS.h"])
    
    if needs_ns:
        hdr = ['#ifndef COMBBLAS_KERNELS_' + kname.upper().replace('.h','').replace('.','_') + '_H\n',
               '#define COMBBLAS_KERNELS_' + kname.upper().replace('.h','').replace('.','_') + '_H\n',
               '\n'] + [f'#include "{i}"\n' for i in includes] + ['\n',
               'namespace combblas {\n', '\n'] + body + ['\n', '} // namespace combblas\n', '\n', '#endif\n']
    else:
        hdr = ['#ifndef COMBBLAS_KERNELS_' + kname.upper().replace('.h','').replace('.','_') + '_H\n',
               '#define COMBBLAS_KERNELS_' + kname.upper().replace('.h','').replace('.','_') + '_H\n',
               '\n'] + [f'#include "{i}"\n' for i in includes] + ['\n'] + body + ['\n', '#endif\n']
    writef(kname, hdr)
    print(f"WROTE {kname} ({len(body)} lines, ns={needs_ns})")
               'namespace combblas {\n', '\n'] + body + ['\n', '} // namespace combblas\n', '\n', '#endif\n']
    else:
        hdr = make_header(kname, includes, body)
    writef(kname, hdr)
    print(f"WROTE {kname} ({len(body)} lines, ns={needs_ns})")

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
