#!/usr/bin/env python3
"""
Split function bodies from source files into per-operation kernel headers.

Strategy: For each source file, scan for namespace-scope function/struct definitions
by tracking brace depth. Classify each function by name pattern into the correct kernel.
Write new kernel headers, then remove extracted content from sources.
"""

import re, os

HDR = "include/CombBLAS"

def read_lines(path):
    with open(path) as f:
        return f.readlines()

def write_lines(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.writelines(lines)

def strip_c_comments(text):
    """Remove C++ comments from text."""
    text = re.sub(r'//.*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    return text

def make_header(name, includes, body_lines):
    """Create a kernel header with guard, includes, namespace, body."""
    guard = f"COMBBLAS_KERNELS_{name.upper().replace('.h','')}_H"
    incs = ''.join(f'#include "{i}"\n' for i in includes)
    return [
        f'#ifndef {guard}\n',
        f'#define {guard}\n',
        '\n',
        incs,
        '\n',
        'namespace combblas {\n',
        '\n',
    ] + body_lines + [
        '\n',
        '} // namespace combblas\n',
        '\n',
        '#endif\n',
    ]

def find_functions(lines, ns_open_line):
    """
    Find all top-level functions/structs in namespace starting at ns_open_line (0-indexed).
    Returns list of (start_line, end_line, content_lines, name) tuples (0-indexed, inclusive).
    """
    # Strip comments for brace counting
    raw = ''.join(lines)
    clean = strip_c_comments(raw)
    clean_lines = clean.split('\n')
    
    funcs = []
    i = ns_open_line + 1  # skip ns opening brace line
    
    while i < len(lines):
        line = clean_lines[i] if i < len(clean_lines) else ''
        stripped = line.strip()
        
        # Skip empty, #include, #define, #ifndef, #endif, comments
        if not stripped or stripped.startswith('#') or stripped.startswith('//') or stripped.startswith('/*') or stripped.startswith('*'):
            i += 1
            continue
        
        # Line ends with ; -> forward decl, skip
        if stripped.endswith(';') or stripped == '};':
            i += 1
            continue
        
        # Check if this line has opening brace -> starts a function/struct
        brace_depth = 0
        has_open = False
        start = i
        while i < len(lines):
            cl = clean_lines[i] if i < len(clean_lines) else ''
            brace_depth += cl.count('{') - cl.count('}')
            if not has_open and '{' in cl:
                has_open = True
            if has_open and brace_depth == 0:
                break
            i += 1
        
        if has_open and start < len(lines):
            # Extract function name from first meaningful line
            name = ''
            for j in range(start, min(start+5, len(lines))):
                nm = lines[j].strip()
                if nm and not nm.startswith('//') and not nm.startswith('/*') and not nm.startswith('*'):
                    # Find identifier after template<> or return type
                    m = re.search(r'(\w+)\s*\(', nm.replace('*',' ').replace('&',' '))
                    if m:
                        name = m.group(1)
                    if not name:
                        m = re.search(r'(?:struct|class)\s+(\w+)', nm)
                        if m:
                            name = m.group(1)
                    break
            funcs.append((start, i, lines[start:i+1], name))
        i += 1
    
    return funcs

def classify_function(name):
    """Return kernel header name for a function, or None to keep in source."""
    # SpGEMM local (tuples)
    if name in ('Tuples_AnXBt', 'Tuples_AnXBn', 'Tuples_AtXBt', 'Tuples_AtXBn',
                 'MergeAll', 'SetDifference'):
        return 'spgemm_local_tuples.h'
    # EWiseApply variants for Dcsc/SpDCCols
    if name == 'EWiseApply' or name.startswith('EWiseApply'):
        return 'spgemm_local_tuples.h'
    if name == 'SetDifference_NNZ':
        return 'spgemm_local_tuples.h'
    
    # SpMV local (dense vector)
    if name in ('dcsc_gespmv', 'dcsc_gespmv_threaded_nosplit', 'dcsc_gespmv_threaded',
                 'BooleanRowSplit'):
        return 'spmv_local.h'
    
    # SpMSpV local (sparse vector) - generic_gespmv*
    if name.startswith('generic_gespmv'):
        return 'spmspv_local.h'
    
    # SpGEMM local (hash)
    if name in ('prefixsum', 'estimateNNZ', 'LocalSpGEMM', 'LocalHybridSpGEMM',
                 'EstimateLocalFLOP', 'MultithreadedHeapsort', 'HeapSpGEMM'):
        return 'spgemm_local_hash.h'
    
    # SpGEMM local (threaded)
    if name in ('LocalSpGEMM',):  # ThreadedFriends.h has another LocalSpGEMM
        # this is ambiguous but ThreadedFriends.h only has one function
        return 'spgemm_local_threaded.h'
    
    # Distributed SpGEMM (SUMMA)
    if name in ('CheckSpGEMMCompliance', 'MemEfficientSpGEMM', 
                 'EstimateFLOP', 'EstPerProcessNnzSUMMA',
                 'MultiplyReturnTuples',
                 'Mult_AnXBn_DoubleBuff', 'Mult_AnXBn_Synch', 'Mult_AnXBn_Overlap',
                 'Mult_AnXBn_SUMMA'):
        return 'spgemm_dist_summa.h'
    
    # Distributed SpGEMM (RMA)
    if name in ('Mult_AnXBn_ActiveTarget', 'Mult_AnXBn_PassiveTarget', 'Mult_AnXBn_Fence'):
        return 'spgemm_dist_rma.h'
    
    # BlockSpGEMM struct
    if name == 'BlockSpGEMM':
        return 'spgemm_dist_block.h'
    
    # Distributed SpMV (dense vector)
    if name in ('CheckSpMVCompliance', 'EstPerProcessNnzSpMV', 'SpMV'):
        return 'spmv_dist.h'
    
    # Distributed SpMSpV
    if name in ('LocalSpMV',):  # Check context
        return 'spmspv_dist.h'
    
    # BFS SpMSpV
    if name.startswith('dcsc_gespmv'):  # BFS variant
        return 'spmspv_bfs.h'
    if name in ('BFSFriends_SpMV', 'CombBLAS_BFS'):
        return 'spmspv_bfs.h'
    
    return None  # keep in source

def remove_function_lines(lines, start, end):
    """Delete lines start..end (0-indexed inclusive) from lines list."""
    del lines[start:end+1]

# =========================================================================
# Process each source file
# =========================================================================

sources = [
    "Friends.h", "ParFriends.h", "ParFriendsExt.h", 
    "ThreadedFriends.h", "BFSFriends.h", "mtSpGEMM.h",
    "BlockSpGEMM.h", "SpImpl.h", "SpImpl.cpp"
]

kernel_files = {}  # name -> list of function content lines

ns_open_lines = {
    "Friends.h": 44,         # line 45: namespace combblas {
    "ParFriends.h": 47,      # line 48: namespace combblas {
    "ParFriendsExt.h": 40,   # line 41: namespace combblas {
    "ThreadedFriends.h": 44, # line 45: namespace combblas {
    "BFSFriends.h": 44,      # line 45: namespace combblas {
    "mtSpGEMM.h": 5,         # line 6: namespace combblas {
    "BlockSpGEMM.h": 7,      # line 8: namespace combblas {
    "SpImpl.h": 37,          # line 38: namespace combblas {
    "SpImpl.cpp": None,      # not in namespace; always included by SpImpl.h
}

for src_name in sources:
    src_path = f"{HDR}/{src_name}"
    if not os.path.exists(src_path):
        print(f"SKIP {src_path} not found")
        continue
    
    lines = read_lines(src_path)
    ns_line = ns_open_lines[src_name]
    
    if ns_line is not None:
        funcs = find_functions(lines, ns_line)
    else:
        funcs = []  # SpImpl.cpp is always included, no namespace to scan
    
    # Track which lines to remove (reverse order)
    to_remove = []
    
    for start, end, content, name in funcs:
        target = classify_function(name)
        if target:
            print(f"  {src_name}:{start+1}-{end+1}  {name:40s} -> {target}")
            if target not in kernel_files:
                kernel_files[target] = []
            kernel_files[target].append(content)
            to_remove.append((start, end))
        else:
            print(f"  {src_name}:{start+1}-{end+1}  {name:40s} -> KEEP")
    
    # Remove extracted functions from source
    if to_remove:
        for start, end in reversed(to_remove):
            del lines[start:end+1]
        write_lines(src_path, lines)
        print(f"  => Updated {src_name} ({len(lines)} lines remaining)")
    else:
        print(f"  => {src_name} unchanged")

# =========================================================================
# Write kernel headers
# =========================================================================

# Define includes per kernel
kernel_includes = {
    "spmv_local.h": ["SpMat.h", "SpHelper.h", "StackEntry.h", "SpDefs.h"],
    "spmspv_local.h": ["SpMat.h", "SpHelper.h", "SpDCCols.h", "SpCCols.h", "csc.h",
                       "SpTuples.h", "StackEntry.h", "HeapEntry.h", "Isect.h",
                       "Deleter.h", "PreAllocatedSPA.h", "BitMap.h", "FullyDist.h",
                       "<vector>", "<algorithm>", "<iostream>", "<cstdint>"],
    "spgemm_local_tuples.h": ["SpMat.h", "SpHelper.h", "SpDCCols.h", "SpTuples.h",
                              "SpDefs.h", "Deleter.h", "StackEntry.h", "Isect.h",
                              "<vector>", "<algorithm>", "<iostream>", "<tuple>"],
    "spgemm_local_hash.h": ["CombBLAS.h", "<vector>", "<algorithm>", "<iostream>",
                            "<tuple>", "HeapEntry.h"],
    "spgemm_local_threaded.h": ["SpMat.h", "SpHelper.h", "SpDCCols.h", "SpDefs.h",
                                "HeapEntry.h", "<iostream>", "<vector>", "<algorithm>",
                                "<tuple>"],
    "spgemm_dist_block.h": ["CombBLAS.h", "<vector>", "<cassert>"],
    "spgemm_dist_rma.h": ["SpParMat.h", "SpParHelper.h", "MPIType.h", "SpMat.h",
                          "mpi.h", "<iostream>", "<vector>"],
    "spmv_dist.h": ["SpParMat.h", "SpParMat3D.h", "SpParHelper.h", "MPIType.h",
                    "mpi.h", "<iostream>", "<vector>"],
    "spmspv_dist.h": ["SpParMat.h", "SpParHelper.h", "MPIType.h",
                      "mpi.h", "<iostream>", "<vector>"],
    "spmspv_bfs.h": ["SpParMat.h", "SpParHelper.h", "MPIType.h", "OptBuf.h",
                     "BitMap.h", "BitMapCarousel.h", "BitMapFringe.h",
                     "mpi.h", "<iostream>"],
}

for kname, contents in kernel_files.items():
    # Flatten list of function contents
    body = []
    for c in contents:
        body.extend(c)
    
    includes = kernel_includes.get(kname, ["CombBLAS.h"])
    hdr_lines = make_header(kname, includes, body)
    write_lines(f"{HDR}/{kname}", hdr_lines)
    print(f"  WROTE {kname} ({len(body)} function lines)")

print("\nDone!")
