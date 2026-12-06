"""Module of step 5 of methods/4b_02_zebrafish_training_and_predictions.md (imported by cf_zscape.py): early-stop rule for a convergence curve (energy distance on 6 training
conditions; lower is better). The paper's CellFlow and STATE runs use fixed lengths (80,000 iterations and 28,000 steps); the
rule was used once, on the first training of each method (H1S1, seed 42), to choose these lengths (see the Notes of methods/4b_02_zebrafish_training_and_predictions.md).

  noise sigma = median(|second differences|) / (0.6745 * sqrt(6))   (for white noise Var(d2y) = 6 sigma^2; the second difference
                removes a local linear trend, so a steady decline does not count as noise)
  tol         = max(2% of the minimum so far, sigma, floor * minimum), floor = 0.094 (STATE) or 0.108 (CellFlow)
  needs >= 6 points; if sigma exceeds 3 x floor x minimum the rule does not stop (curve too noisy)
  STOP when the best value up to point n-3 has not been beaten by more than tol by either of the last 2 points.
  The converged point is that earlier minimum.
The floor, the 6-point minimum and the noise guard were added after the lengths had been chosen; the two choices were made with
an earlier version of the rule (>= 4 points, tol = max(2% of the minimum, sigma)).
Returns (stop, converged_index, tol); check(..., return_flag=True) also returns 'ok' / 'too_few_points' / 'too_noisy'.

Inputs:  none
Outputs: none
"""
import numpy as np
MIN_POINTS = 6; FLOOR = {'state': 0.094, 'cellflow': 0.108}; NOISE_X = 3.0
def check(y, family='cellflow', return_flag=False):
    import os
    y = np.asarray(y, float); test = os.environ.get('STOPRULE_TOL')
    if len(y) < (4 if test else MIN_POINTS):   # code-path checks (STOPRULE_TOL set) use a 4-point minimum
        return (False, None, None, 'too_few_points') if return_flag else (False, None, None)
    d2 = np.diff(y, 2); sigma = float(np.median(np.abs(d2)) / (0.6745 * np.sqrt(6))) if len(d2) else 0.0
    fl = FLOOR[family] * float(y.min()); tol = max(0.02 * float(y.min()), sigma, fl)
    i = int(np.argmin(y[:-2]))
    if test: tol = float(test)   # tests only (forces / suppresses a stop)
    elif sigma > NOISE_X * fl: return (False, i, tol, 'too_noisy') if return_flag else (False, i, tol)
    stop = bool(y[-2:].min() > y[i] - tol)
    return (stop, i, tol, 'ok') if return_flag else (stop, i, tol)
