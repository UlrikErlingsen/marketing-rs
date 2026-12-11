#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright 2026 Ulrik Øhrn Erlingsen
"""Runnable reference-only example with fixed coefficients and true observed zeros."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from statsforecast.models import TSB
from fractions import Fraction

# Complete equally spaced demand, in one declared unit.
result=TSB(alpha_d=0.25,alpha_p=0.5).forecast(
    np.array([0.0,0.0,8.0,0.0],dtype=np.float64),h=7,fitted=True)
assert result['mean'].tolist()==[2.0]*7
assert np.isnan(result['fitted'][0])
assert result['fitted'][1:].tolist()==[0.0,0.0,4.0]

# A separately supplied state, immediately before observing a real zero.
z=Fraction(7);p=Fraction(3,8);beta=Fraction(1,2)
one_step_before=p*z
p=p+beta*(0-p)
assert one_step_before==Fraction(21,8)
assert z*p==Fraction(21,16)
print('Reference example passed.')
