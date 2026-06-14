# CMake generated Testfile for 
# Source directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/SpMSpV-IPDPS2017
# Build directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/SpMSpV-IPDPS2017
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[SpMSpVBench_test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/SpMSpV-IPDPS2017/SpMSpVBench" "-rmat" "18")
set_tests_properties([=[SpMSpVBench_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/SpMSpV-IPDPS2017/CMakeLists.txt;8;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/SpMSpV-IPDPS2017/CMakeLists.txt;0;")
