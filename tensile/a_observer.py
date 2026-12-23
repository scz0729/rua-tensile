"""Baseline A. Receives only clock, image calibration, RGB, two wrist readings, public geometry."""
import json,sys
import numpy as np

def measure(rgb,scale):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    weights=np.maximum(r-np.maximum(g,b),0)
    weights[weights<20]=0
    rows=weights.sum(axis=1)
    y=np.flatnonzero(rows>1000)
    blobs=[p for p in np.split(y,np.where(np.diff(y)>1)[0]+1) if len(p)>=3]
    if len(blobs)!=2:return None
    centers=[np.average(p,weights=rows[p]) for p in blobs]
    return float((centers[1]-centers[0])*scale)

def fit(records,area,length):
    a=np.asarray(records)
    t,g,f=a.T
    base=(t>=-.25)&(t<=0)
    if base.sum()<5:return dict(reason='no tare')
    initial=np.median(g[base])
    strain=(g-initial)/length
    stress=(f-np.mean(f[base]))*1000/area
    mask=(t>0)&(t<=3)&(strain>=.005)&(strain<=.025)
    if mask.sum()<8 or np.ptp(strain[mask])<.012:
        return dict(reason='insufficient small strain span')
    slope,intercept=np.polyfit(strain[mask],stress[mask],1)
    return dict(estimate_kPa=float(slope),n=int(mask.sum()),initial_mm=float(initial),
                force_tare_N=float(np.mean(f[base])),intercept_kPa=float(intercept),
                residual_rms_kPa=float(np.sqrt(np.mean((stress[mask]-slope*strain[mask]-intercept)**2))))

def main():
    inp=sys.stdin.buffer
    spec=json.loads(inp.readline())
    h,w=spec['shape']
    obs=[]
    for line in iter(inp.readline,b''):
        msg=json.loads(line)
        if msg.get('end'):
            print(json.dumps(fit(obs,spec['area_mm2'],spec['length_mm']) if obs else dict(reason='no observations')),flush=True)
            return
        rgb=np.frombuffer(inp.read(h*w*3),dtype=np.uint8).reshape(h,w,3)
        g=measure(rgb,spec['mm_per_px'])
        f=(msg['upper_z_N']-msg['lower_z_N'])/2
        if g is not None:obs.append((msg['time_s'],g,f))
        print(json.dumps(dict(optical_mm=g,differential_N=f)),flush=True)

if __name__=='__main__':main()
