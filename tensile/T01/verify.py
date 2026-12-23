"""Numerical cross-check at selected times, independent of the forward solver."""
from math import sqrt
from scipy.integrate import quad
from scipy.optimize import brentq
import numpy as np


def independent_point(task, case, stroke):
    g=task['specimen_mm']
    r,R=g['inside_radius'],g['outside_radius']
    width,W=g['narrow_width'],g['tab_width']
    step=(W-width)/2
    a=g['narrow_length']/2
    b=a+sqrt(step*(2*(r+R)-step))
    meeting=a+(b-a)*r/(r+R)
    end=g['overall']/2-g['grip_each_end']
    mu=task['model']['nominal_stress_at_stretch_2_MPa']*4/7
    def outer_area(s):
        if s<=a:
            w=width
        elif s<=meeting:
            w=width+2*(r-sqrt(r*r-(s-a)**2))
        elif s<=b:
            w=W-2*(R-sqrt(R*R-(b-s)**2))
        else:
            w=W
        return w*g['thickness']
    def force(L):
        return mu*case['gauge_mu_scale']*width*g['thickness']*(L**3-1)/L**2
    def residual(L):
        f=force(L)
        def extension(s):
            ratio=f/(mu*case['outside_mu_scale']*outer_area(s))
            return brentq(lambda x: x**3-ratio*x**2-1,1,2+ratio,xtol=1e-13)-1
        outer=quad(extension,g['gauge']/2,end,points=[a,meeting,b],epsabs=1e-10)[0]
        return (L-1)*g['gauge']+2*outer-stroke
    L=brentq(residual,1,2+stroke/g['gauge'],xtol=1e-13)
    return L*g['gauge'], force(L)


def audit(task,case,t,delta,L,F):
    knots=task['target']['time_s']
    points=sorted(set(knots+[(l+r)/2 for l,r in zip(knots[:-1],knots[1:])]))
    idx=sorted(set(int(np.argmin(abs(t-x))) for x in points))
    errors=[]
    for i in idx:
        length,force=independent_point(task,case,float(delta[i]))
        errors.append([abs(length-L[i]), abs(force-F[i])])
    el,ef=map(float,np.max(errors,axis=0))
    if el>1e-7 or ef>task['criteria']['numerical_force_abs_tolerance_N']:
        raise ArithmeticError(f'Cross-check failed: {el} mm, {ef} N')
    ref=np.interp(t,knots,task['target']['gauge_mm'])
    strain_error=(L-ref)/task['specimen_mm']['gauge']
    peak=abs(strain_error[(t>=knots[1])&(t<=knots[2])]).max()
    rms=np.sqrt(np.trapezoid(strain_error**2,x=t)/(t[-1]-t[0]))
    limits=task['criteria']
    ok=rms<=limits['strain_rmse_max'] and peak<=limits['hold_abs_strain_error_max']
    return dict(times_s=[float(t[i]) for i in idx],max_gauge_difference_mm=el,
                max_force_difference_N=ef,ideal_strain_rmse=float(rms),ideal_hold_max_abs_error=float(peak),
                ideal_tracking_pass=bool(ok),physical_validation=False)
