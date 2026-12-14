"""The standard normal distribution, from the standard library."""

from statistics import NormalDist

import numpy as np

_N = NormalDist()
ppf = _N.inv_cdf
cdf = np.vectorize(_N.cdf, otypes=[float])
