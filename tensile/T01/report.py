"""Build one offline page from a saved run. No web service or third-party JS."""
from pathlib import Path
import csv
import json
import hashlib
import sys


def build(folder):
    here=Path(__file__).resolve().parent
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    summary=read(folder/'summary.json')
    task=read(here/'task.json')
    if hashlib.sha256((here/'task.json').read_bytes()).hexdigest()!=summary['sha256']['task.json']:
        raise ValueError('This report requires the same task.json as the saved run.')
    traces=[]
    checks=[]
    for case in task['cases']:
        d=folder/case['id']
        with (d/'trace.csv').open(encoding='utf-8',newline='') as stream:
            rows=list(csv.DictReader(stream))
        checks.append(read(d/'eval/check.json'))
        verdict=summary['runs'][case['id']]
        assert verdict==read(d/'verdict.json')
        assert bool(checks[-1]['ideal_tracking_pass'])==(verdict['status']=='通过')
        series=[]
        for row in rows:
            if any(row[s]!='1' for s in ('grips_valid','marks_valid','force_valid')):
                raise ValueError('Viewer expects complete simulation traces')
            t,goal,cmd,left,right,ml,mr,F=[float(row[k]) for k in
                ('t_s','target_gauge_mm','cmd_gap_delta_mm','left_grip_mm','right_grip_mm',
                 'left_mark_mm','right_mark_mm','axial_force_N')]
            series.append([round(x,9) for x in [t,goal,cmd,right-left,mr-ml,F]])
        if traces and [x[:4] for x in traces[0]]!=[x[:4] for x in series]:
            raise ValueError('Unmatched grip programs or times')
        traces.append(series)
    data=json.dumps(dict(task=task,summary=summary,checks=checks,traces=traces),
                    ensure_ascii=False,separators=(',',':'),allow_nan=False)
    page=(here/'replay.template.html').read_text(encoding='utf-8').replace('/*RUN_DATA*/null',data)
    dst=folder/'回放.html'
    dst.write_text(page,encoding='utf-8')
    print(dst.resolve())


if __name__=='__main__':
    build(Path(sys.argv[1]))
