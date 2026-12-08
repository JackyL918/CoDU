import numpy as np
from .config import (
    WEIGHT_SPG_ARMIJO,
    WEIGHT_SPG_BACKTRACK,
    WEIGHT_SPG_FTOL,
    WEIGHT_SPG_INITIAL_STEP,
    WEIGHT_SPG_MAX_BACKTRACK,
    WEIGHT_SPG_MAX_ITER,
    WEIGHT_SPG_MAX_STEP,
    WEIGHT_SPG_MIN_STEP,
    WEIGHT_SPG_NONMONOTONE_WINDOW,
    WEIGHT_SPG_PREDICTED_DEC_TOL,
    WEIGHT_SPG_PROJECTED_GRAD_TOL,
    WEIGHT_SPG_XTOL,
)


def project_probability_simplex(v):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError('Simplex projection expects a 1-D vector')
    if v.size == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.full(v.size, 1.0 / v.size, dtype=np.float64)
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    x = np.maximum(v - theta, 0.0)
    sx = float(np.sum(x))
    if sx <= 0.0 or not np.isfinite(sx):
        return np.full(v.size, 1.0 / v.size, dtype=np.float64)
    x /= sx
    return x


def _simplex_kkt_residual(x, g, positive_tol=1e-14):
    x = np.asarray(x, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    positive = x > float(positive_tol)
    if np.any(positive):
        level = float(np.mean(g[positive]))
        active_res = float(np.max(np.abs(g[positive] - level)))
    else:
        level = float(np.min(g))
        active_res = 0.0
    if np.any(~positive):
        inactive_res = float(np.max(np.maximum(level - g[~positive], 0.0)))
    else:
        inactive_res = 0.0
    return max(active_res, inactive_res)


def _optimize_simplex_spg(x0, fun_jac, fun_only):
    x = project_probability_simplex(x0)
    (f, g) = fun_jac(x)
    f = float(f)
    g = np.asarray(g, dtype=np.float64)
    if not np.isfinite(f) or not np.all(np.isfinite(g)):
        return (x, {'nit': 0, 'nfev': 1, 'njev': 1, 'success': False, 'message': 'non-finite initial objective/gradient', 'objective': f})
    nfev = 1
    njev = 1
    accepted_steps = 0
    f_initial = f
    best_x = x.copy()
    best_f = f
    f_history = [f]
    gc = g - np.mean(g)
    gscale = float(np.max(np.abs(gc)))
    if gscale > 1e-15 and np.isfinite(gscale):
        step = min(float(WEIGHT_SPG_MAX_STEP), max(float(WEIGHT_SPG_MIN_STEP), float(WEIGHT_SPG_INITIAL_STEP) / gscale))
    else:
        step = float(WEIGHT_SPG_INITIAL_STEP)
    nm_window = max(1, int(WEIGHT_SPG_NONMONOTONE_WINDOW))
    success = False
    message = 'maximum iterations reached'
    for it in range(1, int(WEIGHT_SPG_MAX_ITER) + 1):
        eta0 = min(float(WEIGHT_SPG_MAX_STEP), max(float(WEIGHT_SPG_MIN_STEP), step))
        projected = project_probability_simplex(x - eta0 * g)
        d0 = projected - x
        d0_inf = float(np.max(np.abs(d0)))
        pg_inf = d0_inf / max(abs(eta0), 1e-300)
        kkt_inf = _simplex_kkt_residual(x, g)
        if min(pg_inf, kkt_inf) <= float(WEIGHT_SPG_PROJECTED_GRAD_TOL):
            success = True
            message = 'projected-gradient/KKT tolerance reached'
            break
        if d0_inf <= float(WEIGHT_SPG_XTOL):
            success = True
            message = 'step tolerance reached'
            break
        eta = eta0
        accepted = False
        trial = None
        f_trial = float('inf')
        d = None
        f_ref = max(f_history[-nm_window:])
        for _bt in range(int(WEIGHT_SPG_MAX_BACKTRACK)):
            trial = project_probability_simplex(x - eta * g)
            d = trial - x
            d_inf = float(np.max(np.abs(d)))
            if d_inf <= float(WEIGHT_SPG_XTOL):
                success = True
                message = 'step tolerance reached'
                break
            directional = float(np.dot(g, d))
            if directional >= 0.0:
                eta *= float(WEIGHT_SPG_BACKTRACK)
                if eta < float(WEIGHT_SPG_MIN_STEP):
                    break
                continue
            predicted = -directional
            if predicted <= float(WEIGHT_SPG_PREDICTED_DEC_TOL) * max(1.0, abs(f)):
                success = True
                message = 'predicted-decrease tolerance reached'
                break
            f_trial = float(fun_only(trial))
            nfev += 1
            if np.isfinite(f_trial) and f_trial <= f_ref + float(WEIGHT_SPG_ARMIJO) * directional:
                accepted = True
                break
            eta *= float(WEIGHT_SPG_BACKTRACK)
            if eta < float(WEIGHT_SPG_MIN_STEP):
                break
        if success and (not accepted):
            break
        if not accepted or trial is None or d is None:
            message = 'line search failed; kept best objective iterate'
            break
        (f_new, g_new) = fun_jac(trial)
        nfev += 1
        njev += 1
        f_new = float(f_new)
        g_new = np.asarray(g_new, dtype=np.float64)
        if not np.isfinite(f_new) or not np.all(np.isfinite(g_new)):
            message = 'non-finite accepted gradient; kept best objective iterate'
            break
        if f_new < best_f:
            best_f = f_new
            best_x = trial.copy()
        s_vec = trial - x
        y_vec = g_new - g
        ss = float(np.dot(s_vec, s_vec))
        sy = float(np.dot(s_vec, y_vec))
        yy = float(np.dot(y_vec, y_vec))
        bb1 = ss / sy if sy > 1e-30 and np.isfinite(sy) else eta
        bb2 = sy / yy if yy > 1e-30 and sy > 0.0 and np.isfinite(yy) else eta
        step = bb1 if accepted_steps % 2 == 0 else bb2
        step = min(float(WEIGHT_SPG_MAX_STEP), max(float(WEIGHT_SPG_MIN_STEP), step))
        rel_change = abs(f - f_new) / max(1.0, abs(f))
        (x, f, g) = (trial, f_new, g_new)
        accepted_steps += 1
        f_history.append(f)
        if float(np.max(np.abs(s_vec))) <= float(WEIGHT_SPG_XTOL):
            success = True
            message = 'step tolerance reached'
            break
        if rel_change <= float(WEIGHT_SPG_FTOL) and min(pg_inf, kkt_inf) <= 10.0 * float(WEIGHT_SPG_PROJECTED_GRAD_TOL):
            success = True
            message = 'objective/projected-gradient tolerance reached'
            break
    return (best_x, {'nit': int(accepted_steps), 'nfev': int(nfev), 'njev': int(njev), 'success': bool(success), 'message': str(message), 'objective': float(best_f), 'initial_objective': float(f_initial)})
