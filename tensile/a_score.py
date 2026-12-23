"""Reveal answers after predictions. Check signals, occlusion and the frozen estimator."""
from a_trial import OUT,WORKER,SPEC,SCALE,send
from a_observer import fit,measure
import numpy as np
import json,hashlib,csv,subprocess,tempfile,sys

def score(folder):
    pred=json.loads((folder/'prediction.json').read_text())
    assert pred['observer_sha256']==hashlib.sha256(WORKER.read_bytes()).hexdigest()
    ans=json.loads((folder/'answer.json').read_text())
    obs=np.loadtxt(folder/'observations.csv',delimiter=',',skiprows=1)
    truth=np.loadtxt(folder/'audit.csv',delimiter=',',skiprows=1)
    assert len(obs)==len(truth)==425 and np.allclose(obs[:,0],truth[:,0])
    assert np.all(truth[:,3]>0) and np.all(truth[:,4]>0)
    frames=np.load(folder/'capture.npz')
    rgb=frames['rgb']
    # Sensor-only playback in a fresh process. Includes no filename, sample ID or material data.
    with tempfile.TemporaryDirectory() as tmp,subprocess.Popen(
        [sys.executable,'-I','-B','-u',str(WORKER)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=tmp) as p:
        try:
            p.stdin.write((json.dumps(SPEC)+'\n').encode())
            for row,frame in zip(obs,rgb):
                reply=send(p,dict(time_s=row[0],lower_z_N=row[2],upper_z_N=row[3]),frame)
                assert np.allclose([reply['optical_mm'],reply['differential_N']],row[4:],rtol=0,atol=1e-9)
            ret=send(p,dict(end=True))
            assert all(pred[k]==v for k,v in ret.items())
        finally:p.stdin.close()
        assert p.wait()==0
    for img in rgb[::25]:
        for s in [slice(0,320),slice(320,None)]:
            masked=img.copy();masked[s]=0
            assert measure(masked,SCALE) is None
    e=ans['E_kPa']
    t=obs[:,0]
    mask=(t>0)&(t<=3)&((obs[:,4]-pred['initial_mm'])>=.005*25)&((obs[:,4]-pred['initial_mm'])<=.025*25)
    assert mask.sum()==pred['n']
    def rms(z):return float(np.sqrt(np.mean(z**2)))
    def replay(g,f):return fit(np.column_stack((t,g,f)),12.,25.)['estimate_kPa']
    v=pred['estimate_kPa']
    return dict(case=folder.name,E_kPa=e,mu=ans['pad_mu'],prediction_kPa=v,error_pct=100*(v/e-1),points=int(mask.sum()),
        mesh_torque_kPa=replay(truth[:,1],obs[:,5]),optical_contact_kPa=replay(obs[:,4],truth[:,2]),
        mesh_contact_kPa=replay(truth[:,1],truth[:,2]),
        optical_rms_mm=rms(obs[:,4]-truth[:,1]),optical_max_mm=float(abs(obs[:,4]-truth[:,1]).max()),
        fit_force_rms_mN=1000*rms((obs[:,5]-truth[:,2])[mask]),all_force_rms_mN=1000*rms(obs[:,5]-truth[:,2]),
        all_force_max_mN=1000*float(abs(obs[:,5]-truth[:,2]).max()),peak_optical_mm=float(obs[:,4].max()),
        min_contact_count=int(min(truth[:,3])),min_volume_ratio=float(min(truth[:,4])),
        max_overlap_mm=float(max(truth[:,5])),occlusion_rejections=2*len(rgb[::25]))

if __name__=='__main__':
    scores=[score(OUT/f'A{i:02d}') for i in range(1,7)]
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    print('MAPE',np.mean([abs(r['error_pct']) for r in scores]))
    for r in scores:print(r['case'],r['prediction_kPa'],r['error_pct'])
