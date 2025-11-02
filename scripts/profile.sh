cd tracing

export LD_LIBRARY_PATH=/public/software/compiler/rocm/dtk-25.04/lib:$LD_LIBRARY_PATH

hipprof --hip-trace ../gmres ../sparseMatrixSet/mtx1.bin 


# hipprof ./gmres ./sparseMatrixSet/mtx1.bin 

