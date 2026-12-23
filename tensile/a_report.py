"""Post-reveal diagnostics, with the fitted frames held fixed across sensor substitutions."""
from a_trial import OUT,np,json,csv
with (OUT/'scores.csv').open() as f: scores=list(csv.DictReader(f))
rows=[]
for r in scores:
    path=OUT/r['case']
    a=np.loadtxt(path/'observations.csv',delimiter=',',skiprows=1)
    b=np.loadtxt(path/'audit.csv',delimiter=',',skiprows=1)
    p=json.loads((path/'prediction.json').read_text())
    i=(a[:,0]>0)&(a[:,0]<=3)&(a[:,4]>=p['initial_mm']+.125)&(a[:,4]<=p['initial_mm']+.625)
    def slope(g,F):return np.polyfit(g[i]/25,F[i]*1000/12,1)[0]
    v=[slope(g,F) for g in [a[:,4],b[:,1]] for F in [a[:,5],b[:,2]]]
    assert np.isclose(v[0],p['estimate_kPa']) and i.sum()==p['n']
    rows.append(dict(id=r['case'],E=float(r['E_kPa']),mu=float(r['mu']),start=a[i,0][0],end=a[i,0][-1],
                     n=p['n'],observed=v[0],optical_contact=v[1],mesh_torque=v[2],mesh_contact=v[3]))
with (OUT/'matched.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
for key in ['observed','optical_contact','mesh_torque','mesh_contact']:
    print(key,np.mean([abs(r[key]/r['E']-1)*100 for r in rows]))
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#172833);font:14px/1.5 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
select{font:inherit;color:inherit;background:var(--card,white);border-radius:6px;padding:4px;border:1px solid var(--border,#c6d0d5)}
.note{font-size:12px;opacity:.8}#list{margin:12px 0;display:grid;grid-template-columns:78px 1fr 64px 58px;gap:6px;align-items:center}
.bar{height:31px;position:relative;background:repeating-linear-gradient(90deg,var(--border,#d3d9dc) 0 1px,transparent 1px 25%)}.beam{position:absolute;height:10px;top:10px;left:0;background:#15998e;border-radius:0 3px 3px 0}
.tick{position:absolute;width:2px;height:22px;background:currentColor;top:4px}.num{text-align:right}.key{display:inline-block;vertical-align:middle;background:#15998e;width:20px;height:8px;border-radius:2px;margin-right:5px}
strong{font-size:20px}.note strong{font-size:13px}#axis{display:flex;justify-content:space-between}
@media(max-width:510px){#list{grid-template-columns:65px 1fr 47px 49px;font-size:12px;gap:5px}.note{font-size:11px}}
</style>
<div class="row"><b>双 UR5　·　杨氏模量估计</b><select id="choice" aria-label="数据通道"><option value="observed">盲测　视觉 + 关节力矩</option><option value="optical_contact">诊断　视觉 + 接触力</option><option value="mesh_torque">诊断　网格 + 关节力矩</option><option value="mesh_contact">诊断　网格 + 接触力</option></select></div>
<div class="row" style="margin-top:10px"><span><i class="key"></i>估计值　┃ 设定值</span><span>平均绝对百分比误差　<strong id="err"></strong></span></div>
<div id="list"></div>
<div class="note" id="help"></div>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
function show(){
 const key=$('choice').value, obs=key==='observed';let total=0;
 let html='<span class="note">编号 / μ</span><span class="note">设定值 · kPa</span><span class="note num">估计值</span><span class="note num">偏差</span>';
 for(let r of data.slice().sort((a,b)=>a.E-b.E||a.mu-b.mu)){
 let val=r[key],e=(val/r.E-1)*100;total+=Math.abs(e);
 html+='<span>'+r.id+' <span class="note">'+r.mu.toFixed(2)+'</span></span><div class="bar"><i class="beam" style="width:'+val/2+'%"></i><i class="tick" style="left:'+r.E/2+'%"></i><span style="position:absolute;left:calc('+val/2+'% + 5px);top:5px;font-size:12px">'+r.E+'</span></div><b class="num">'+val.toFixed(1)+'</b><span class="num">'+(e>=0?'+':'')+e.toFixed(1)+'%</span>';
 }
 $('list').innerHTML=html+'<span></span><span id="axis" class="note"><span>0</span><span>50</span><span>100</span><span>150</span><span>200</span></span>';
 $('err').textContent=(total/data.length).toFixed(2)+'%';
 $('help').textContent=(obs?'估计进程未收到 E 或指垫摩擦系数 μ。':'诊断使用仿真内部量，不计入盲测成绩。')+' 切换通道时固定原拟合帧。每组只运行一次，均为理想仿真。'
}
$('choice').onchange=show;show()
</script></html>"""
(OUT/'review.html').write_text(html.replace('__DATA__',json.dumps(rows)),encoding='utf8')
