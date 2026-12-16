"""Command-line entry point for road panorama conversion."""

import os

# Avoid dispatching every short sparse solver dot product to a large BLAS pool.
if __name__ == '__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

from conversion.pipeline import main


if __name__ == '__main__':
    raise SystemExit(main())
