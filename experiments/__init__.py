# One BLAS thread for reproducible results: the thread count changes the rounding of the matrix products,
# and the variable must be set before numpy is imported (python3 -m experiments.<script> imports this first).
import os as _os
_os.environ.setdefault('OMP_NUM_THREADS', '1')
_os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
_os.environ.setdefault('MKL_NUM_THREADS', '1')
