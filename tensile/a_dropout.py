"""Post-hoc camera dropout test on the saved recordings. Does not move the robot."""
from a_trial import OUT,SPEC,WORKER,send,json,np,csv,subprocess,tempfile,sys

def test(folder,stop):
    obs=np.loadtxt(folder/'observations.csv',delimiter=',',skiprows=1)
    rgb=np.load(folder/'capture.npz')['rgb']
    misses=0
    with tempfile.TemporaryDirectory() as tmp,subprocess.Popen(
        [sys.executable,'-I','-B','-u',str(WORKER)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=tmp) as p:
        try:
            p.stdin.write((json.dumps(SPEC)+'\n').encode())
            for row,frame in zip(obs,rgb):
                hide=.24<=row[0]<=stop
                if hide:
                    frame=frame.copy();frame[:320]=0
                reply=send(p,dict(time_s=row[0],lower_z_N=row[2],upper_z_N=row[3]),frame)
                assert (reply['optical_mm'] is None)==hide
                misses+=int(hide)
            ret=send(p,dict(end=True))
        finally:p.stdin.close()
        assert p.wait()==0
    return [folder.name,stop,misses,ret.get('n'),ret.get('estimate_kPa'),ret.get('reason')]
if __name__=='__main__':
    with (OUT/'dropout.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','occlude_until_s','missing','fit_n','prediction_kPa','reason'])
        for i in range(1,7):
            for stop in [.28,1.]:
                w.writerow(test(OUT/f'A{i:02d}',stop))
