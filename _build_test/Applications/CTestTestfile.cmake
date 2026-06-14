# CMake generated Testfile for 
# Source directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications
# Build directory: /media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[BetwCent_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/betwcent" "../TESTDATA/SCALE16BTW-TRANSBOOL/" "10" "96")
set_tests_properties([=[BetwCent_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;20;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;0;")
add_test([=[TopDownBFS_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/tdbfs" "Force" "17" "FastGen")
set_tests_properties([=[TopDownBFS_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;21;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;0;")
add_test([=[DirOptBFS_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/dobfs" "17")
set_tests_properties([=[DirOptBFS_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;22;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;0;")
add_test([=[FBFS_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/fbfs" "Gen" "16")
set_tests_properties([=[FBFS_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;23;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;0;")
add_test([=[FMIS_Test]=] "/usr/bin/mpiexec" "-n" "4" "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/_build_test/Applications/fmis" "17")
set_tests_properties([=[FMIS_Test]=] PROPERTIES  _BACKTRACE_TRIPLES "/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;24;ADD_TEST;/media/volume/mydata/code/kernels/combblas/combblas-yuxilab-cleanup/Applications/CMakeLists.txt;0;")
