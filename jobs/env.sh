# Sourced by every job, and by hand before running anything on TACC.
module reset > /dev/null 2>&1
module load gcc python3
export CMBVERSE_ENV=${CMBVERSE_ENV:-$WORK/cmbverse_env}
export CMBVERSE_WORK=${CMBVERSE_WORK:-$SCRATCH/cmbverse}
mkdir -p $CMBVERSE_WORK/logs
if [ -f $CMBVERSE_ENV/bin/activate ]; then
    source $CMBVERSE_ENV/bin/activate
    # XLA needs the CUDA compiler files that come with the TensorFlow wheels
    NVCC=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/cuda_nvcc
    if [ -d $NVCC ]; then
        export PATH=$NVCC/bin:$PATH
        export XLA_FLAGS=--xla_gpu_cuda_data_dir=$NVCC
    fi
fi
