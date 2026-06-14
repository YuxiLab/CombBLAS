# CMake generated Testfile for 
# Source directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/Ordering
# Build directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/Ordering
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[RCM_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/Ordering/rcm" "er" "12")
set_tests_properties([=[RCM_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/Ordering/CMakeLists.txt;8;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/Ordering/CMakeLists.txt;0;")
