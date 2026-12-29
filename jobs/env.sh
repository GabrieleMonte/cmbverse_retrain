# Sourced by every job, and by hand before running anything on TACC.
module reset > /dev/null 2>&1
export CMBVERSE_ENV=${CMBVERSE_ENV:-$WORK/cmbverse_env}
export CMBVERSE_WORK=${CMBVERSE_WORK:-$SCRATCH/cmbverse}
mkdir -p $CMBVERSE_WORK/logs
if [ -f $CMBVERSE_ENV/bin/activate ]; then
    module load gcc python3
    source $CMBVERSE_ENV/bin/activate
    # XLA needs the CUDA compiler files that come with the TensorFlow wheels
    NVCC=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/cuda_nvcc
    if [ -d $NVCC ]; then
        export PATH=$NVCC/bin:$PATH
        export XLA_FLAGS=--xla_gpu_cuda_data_dir=$NVCC
    fi
else
    # No separate environment: use the CLASS and TensorFlow already in ~/.local, which were
    # built with the default Intel compiler and do not import once gcc is loaded
    # TensorFlow 2.13 takes CUDA 11 from the TACC module. It needs cuDNN 8.6 or newer: TACC's is
    # 8.2 and the wheel in ~/.local is incomplete, so a full copy is kept in $WORK/cmbverse_cudnn
    # (pip install --no-deps --target $WORK/cmbverse_cudnn nvidia-cudnn-cu11==8.6.0.163).
    # XLA needs the CUDA compiler files.
    module load python3
    module load cuda/11.4 > /dev/null 2>&1  # only exists on the GPU nodes and the login nodes
    export LD_LIBRARY_PATH=${CMBVERSE_CUDNN:-$WORK/cmbverse_cudnn}/nvidia/cudnn/lib:$LD_LIBRARY_PATH
    export XLA_FLAGS=--xla_gpu_cuda_data_dir=$TACC_CUDA_DIR
fi
# CUDA keeps a cache of compiled kernels in ~/.nv and locks its index file. Home is on NFS, and on
# node c301-003 that lock never returned: training hung at startup with the GPU memory taken
# (jobs 3714836 and 3723575). Keep the cache on the node's own disk.
export CUDA_CACHE_PATH=/tmp/$USER-cuda-cache
mkdir -p $CUDA_CACHE_PATH
