"""Symmetric, clamped 1-D bar with a variable reference cross section. Units: mm, N, MPa."""
import numpy as np


def stretch(q):
    """Invert q = F/(A0*mu) = lambda - lambda**(-2), for tension only."""
    if np.any(q < 0):
        raise ValueError("Compression is outside the model")
    x = 1 + q
    for _ in range(7):
        x -= (x - x ** -2 - q) / (1 + 2 * x ** -3)
    return x


def segments(g, order):
    """Integrate only half the specimen, splitting at the marks and arc boundaries."""
    h, w, end = g["narrow_length"]/2, g["narrow_width"]/2, g["tab_width"]/2
    r, R = g["inside_radius"], g["outside_radius"]
    mark, jaw = g["gauge"]/2, g["overall"]/2 - g["grip_each_end"]
    if not (0 < mark <= h and 0 < w <= end and min(r, R, g["thickness"]) > 0
            and end-w < r+R):
        raise ValueError("Invalid gauge or shoulder dimensions")
    arc_end = h + np.sqrt((r+R)**2 - (r+R-end+w)**2)
    join = h + (arc_end-h)*r/(r+R)
    if jaw < arc_end or jaw >= g["overall"]/2:
        raise ValueError("Clamps must lie on flat tabs")
    xi, wi = np.polynomial.legendre.leggauss(order)
    def section(a, b, width):
        s = a + (b-a)*(xi+1)/2
        return (b-a)*wi, width(s) * g["thickness"]
    # One uniform gauge segment, followed by the narrow ends, two arcs and flat tabs.
    blocks = [(np.array([2*mark, 2*(h-mark)]), np.full(2, 2*w*g["thickness"])),
              section(h, join, lambda s: 2*(w+r-np.sqrt(r*r-(s-h)**2))),
              section(join, arc_end, lambda s: 2*(end-R+np.sqrt(R*R-(s-arc_end)**2))),
              (np.array([2*(jaw-arc_end)]), np.array([2*end*g["thickness"]]))]
    return tuple(np.concatenate(parts) for parts in zip(*blocks))


def commands(task):
    """Precompute a fixed actuator program from the nominal model, once only."""
    if task["scope"] != "simulation_only" or task["model"]["law"] != "incompressible_neo_hookean_1d":
        raise ValueError("Unsupported task")
    target, g, model = task["target"], task["specimen_mm"], task["model"]
    knots = target["time_s"]
    lengths = target["gauge_mm"]
    if not (len(knots) == len(lengths) == 4 and knots[0] == 0 and np.all(np.diff(knots)>0)
            and lengths[0] == lengths[3] == g["gauge"] and lengths[1] == lengths[2] > g["gauge"]
            and target["sample_hz"] > 0):
        raise ValueError("Invalid target")
    hz = target["sample_hz"]
    if any(not float(hz*x).is_integer() for x in knots):
        raise ValueError("All phase boundaries must be sampled")
    t = np.arange(round(knots[-1]*hz)+1)/hz
    phases = np.where(t < knots[1], "load", np.where(t <= knots[2], "hold", "unload"))
    L = np.interp(t, knots, lengths)
    dx, A = segments(g, model["quadrature_order"])
    lam = L / g["gauge"]
    q = (lam - lam**-2)[:, None] * A[0]/A
    delta = np.sum((stretch(q)-1)*dx, axis=1)
    return t, phases, L, delta


def solve(task, case, delta):
    """Forward solve from the actual grip separation. No target gauge as input."""
    g, model = task["specimen_mm"], task["model"]
    dx, area = segments(g, model["quadrature_order"])
    mu = model["nominal_stress_at_stretch_2_MPa"]/(2-2**-2)
    scale = np.full_like(dx, case["outside_mu_scale"])
    scale[0] = case["gauge_mu_scale"]
    stiffness = area*mu*scale
    if not np.all(stiffness>0) or not np.all(np.isfinite(delta)) or np.any(delta<0):
        raise ValueError("Expected tensile displacements and positive stiffness")
    # At this upper force even the stiffest element alone reaches the mean stretch.
    unique, inverse = np.unique(delta, return_inverse=True)
    avg = 1 + unique/dx.sum()
    low = np.zeros_like(unique)
    high = stiffness.max()*(avg-avg**-2)
    for _ in range(48):
        f = (low+high)/2
        predicted = np.sum(dx*(stretch(f[:,None]/stiffness)-1), axis=1)
        below = predicted < unique
        low, high = np.where(below, f, low), np.where(below, high, f)
    force = ((low+high)/2)[inverse]
    strains = stretch(force[:,None]/stiffness) - 1
    residual = np.sum(strains*dx,axis=1)-delta
    if np.max(np.abs(residual)) > 1e-8:
        raise ArithmeticError("Inconsistent grip displacement")
    return g["gauge"]*(1+strains[:,0]), force
