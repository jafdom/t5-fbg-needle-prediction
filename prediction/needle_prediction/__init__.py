"""Offline adapter around the byte-frozen SIM-C core. No control or GUI code."""
import os
# Small matrix solves do not benefit from one BLAS pool per CPU. Defaults apply
# to THIS process only and precede NumPy import; no machine settings are changed.
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
__version__ = '1.4.0'
from .session import PredictionSession, FrozenPosterior, predict
from .errors import PredictionError
__all__ = ['PredictionSession', 'FrozenPosterior', 'predict', 'PredictionError']
