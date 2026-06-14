# CMake generated Testfile for 
# Source directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/BipartiteMatchings
# Build directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/BipartiteMatchings
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[BPML_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/BipartiteMatchings/bpml" "er" "12" "8")
set_tests_properties([=[BPML_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/BipartiteMatchings/CMakeLists.txt;13;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/BipartiteMatchings/CMakeLists.txt;0;")
add_test([=[BPMM_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/BipartiteMatchings/bpmm" "er" "12" "8")
set_tests_properties([=[BPMM_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/BipartiteMatchings/CMakeLists.txt;14;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/BipartiteMatchings/CMakeLists.txt;0;")
