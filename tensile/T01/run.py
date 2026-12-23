"""Offline T01 demonstration. Run with Python 3.10+ and numpy, scipy."""
from pathlib import Path
import csv
import json
import hashlib
import argparse
from datetime import datetime, timezone
import numpy as np
from mechanics import commands, solve

HERE = Path(__file__).resolve().parent
FIELDS = ('t_s', 'phase', 'target_gauge_mm', 'cmd_gap_delta_mm',
          'left_grip_mm', 'right_grip_mm', 'left_mark_mm', 'right_mark_mm',
          'axial_force_N', 'grips_valid', 'marks_valid', 'force_valid')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n',
                    encoding='utf-8')


def decide(task, rows):
    """Only use the public measurements and target. No hidden case parameters."""
    limited = lambda reason: dict(status='无法判定', reason=reason)
    tdef, crit = task['target'], task['criteria']
    start, a, b, end = tdef['time_s']
    hz = tdef['sample_hz']
    if len(rows) != round((end-start)*hz)+1:
        return limited('缺行或多行')
    if any(str(r.get('marks_valid')) != '1' for r in rows):
        return limited('标线观测缺失，无法独立验收标距')
    if any(str(r.get(k)) != '1' for k in ('force_valid','grips_valid') for r in rows):
        return limited('夹具位置或力信号无效')
    try:
        nums = np.asarray([[float(r[k]) for k in FIELDS[:9] if k!='phase'] for r in rows])
    except (ValueError, TypeError, KeyError):
        return limited('缺失数值')
    if not np.isfinite(nums).all():
        return limited('存在非有限数')
    t, goal, cmd, gl, gr, ml, mr, force = nums.T
    if (np.diff(t)<=0).any() or (np.abs(t-np.arange(len(rows))/hz)>crit['time_tolerance_s']).any():
        return limited('时间戳重复或偏离约定网格')
    phases = np.where(t<a,'load',np.where(t<=b,'hold','unload'))
    if any(r.get('phase')!=ph for r,ph in zip(rows, phases)):
        return limited('阶段与时间不符')
    if np.max(np.abs(goal-np.interp(t,tdef['time_s'],tdef['gauge_mm']))) > 1e-8:
        return limited('记录的目标与任务单不符')
    if not ((gl<=ml)&(ml<mr)&(mr<=gr)).all():
        return limited('两夹具与标线次序异常')
    error = (mr-ml-goal)/tdef['gauge_mm'][0]
    def rmse(s):
        part = error[s]**2
        return float(np.sqrt(np.average((part[:-1]+part[1:])/2, weights=np.diff(t[s]))))
    rms = rmse(t>=start)
    hold = float(abs(error[(t>=a)&(t<=b)]).max())
    reasons = []
    if rms>crit['strain_rmse_max']:
        reasons.append('全程应变误差超限')
    if hold>crit['hold_abs_strain_error_max']:
        reasons.append('保持段应变误差超限')
    j = round(a*hz)
    return dict(status='不通过' if reasons else '通过', reason='、'.join(reasons) or '仿真跟踪达标，观测完整',
                duration_s=float(t[-1]-t[0]), strain_rmse=rms, hold_max_abs_strain_error=hold,
                phase_rmse={'load':rmse(t<=a),'hold':rmse((t>=a)&(t<=b)),'unload':rmse(t>=b)},
                hold_start_gauge_mm=float(mr[j]-ml[j]), hold_start_force_N=float(force[j]),
                hold_start_gap_delta_mm=float((gr[j]-gl[j])-(gr[0]-gl[0])),
                physical_force_validated=False)


def main(out):
    from verify import audit
    task = json.loads((HERE/'task.json').read_text(encoding='utf-8'))
    t, phase, L, cmd = commands(task)
    sp = task['specimen_mm']
    jaw = (sp['overall']-2*sp['grip_each_end']+cmd)/2
    out.mkdir(parents=True, exist_ok=False)
    summary = {'created_at':datetime.now(timezone.utc).isoformat(), 'scope':task['scope'],
               'sha256':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                         for name in ('task.json','run.py','verify.py','mechanics.py')},
               'runs':{}}
    for case in task['cases']:
        name = case['id']
        if not name.isidentifier():
            raise ValueError('Invalid case id')
        folder = out/name
        folder.mkdir()
        public = {k:task[k] for k in ('protocol','version','scope','scene','start_condition',
                                       'controller','target','criteria')}
        public.update(specimen_id=name, history='fresh', initial_grip_gap_mm=float(2*jaw[0]))
        write_json(folder/'task.json',public)
        length, force = solve(task,case,2*(jaw-jaw[0]))
        with (folder/'trace.csv').open('w', newline='',encoding='utf-8') as stream:
            w=csv.writer(stream)
            w.writerow(FIELDS)
            for row in zip(t,phase,L,cmd,-jaw,jaw,-length/2,length/2,force):
                w.writerow([*row,1,1,1])
        with (folder/'trace.csv').open(encoding='utf-8',newline='') as stream:
            rows=list(csv.DictReader(stream))
        verdict=decide(public,rows)
        write_json(folder/'verdict.json',verdict)
        # The judge runs after the measurement-only verdict. No operating-system sandbox here.
        judge=folder/'eval'
        judge.mkdir()
        write_json(judge/'case.json',case)
        check=audit(task,case,t,2*(jaw-jaw[0]),length,force)
        write_json(judge/'check.json',check)
        with (judge/'truth.csv').open('w',newline='',encoding='utf-8') as stream:
            w=csv.writer(stream)
            w.writerow(['t_s','gauge_mm','axial_force_N'])
            w.writerows(zip(t,length,force))
        summary['runs'][name] = verdict
        print(name,verdict['status'],verdict['hold_start_gauge_mm'],verdict['hold_start_force_N'])
        if name=='reference':
            masked=[dict(r,marks_valid='0',left_mark_mm='',right_mark_mm='')
                    if r['phase']=='hold' else r for r in rows]
            drop = decide(public,masked)
            if drop['status']!='无法判定':
                raise ValueError('Missing observations were accepted')
            write_json(judge/'masked_hold_verdict.json',drop)
            summary['masked_hold_check']=drop
    write_json(out/'summary.json',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S'))
    args=parser.parse_args()
    main(args.out)
    print(args.out.resolve())
