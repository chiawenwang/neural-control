import sys,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
sys.path.insert(0,'scripts')
import train_shape as S, train_path as P
from prepare_exp1_inits import topology
from plot_shape_initialization import first_gap
from contact import gripper_keepout
import path_tracking as PT
out=Path('runs/exp2_P_design/smooth_candidates')
formal=Path('runs/exp1_S_20261130-1119_paper_v1')
target=np.load(formal/'S1/targets/S1.npz')['shape']
end=np.load(formal/'S1/targets/S1.npz')['U_ref'][-1]
settings={}
for p,s,stem in [('P1','S1','pegs'),('P2','S2','weave')]:
 c=S.experiment_config(Path('runs/exp1_S_exact_prepared/config')/f'task_shape_{stem}_3d.yaml')
 c['rod']['dt']=.005
 e,cp=S.make_env(c)
 start=S.initial_control(c)
 settings[p]=(c,e,cp,start)
 assert e.Nsteps==200,(e.Nsteps,c['rod'])
 assert np.array_equal(start[:6],end[:6])
M=200; t=np.arange(1,M+1)/M
def make_candidates(p):
 cfg,e,cp,start=settings[p]
 ans=[]
 if p=='P1':
  ans.append((dict(type='straight'),np.linspace(start,end,201)[1:]))
  rng=np.random.default_rng(6501)
  for i in range(10):
   direction=rng.normal(size=(2,6))
   direction/=np.linalg.norm(direction,axis=1)[:,None]
   b=direction*np.array([.015]*3+[.2]*3)*(.27+.07*i)
   U=np.linspace(start,end,201)[1:]
   U[:,6:]+=np.sin(np.pi*t[:,None]*np.arange(1,3))@b
   U[-1]=end
   ans.append((dict(type='sine',b=b.tolist()),U))
  for axis,amp in [(1,.01),(1,-.01),(2,.008),(2,-.008)]:
   d=np.eye(6)[axis]*amp
   U=np.tile(start,(M,1));U[:,6:]=CubicSpline([0,.5,1],[start[6:],(start[6:]+end[6:])/2+d,end[6:]])(t)
   U[-1]=end
   ans.append((dict(type='waypoint',offset=d.tolist()),U))
 else:
  vals=np.asarray(cfg['task']['shape_targets']['S2']['via'])
  ts=np.r_[0,vals[:,0]]
  v=np.vstack((start[6:],start[6:]+vals[:,1:]));v[-1]=end[6:]
  candidates=[('pchip',0.,0.,0.,0.,0.),('cubic',0.,0.,0.,0.,0.)]
  # z offset at lift apex, elevation at gap and lift, y offset in gap,
  # and shift of the lift waypoint in normalized time.
  rng=np.random.default_rng(4312)
  candidates += [('pchip',*a) for a in [
   (-.012,.05,.10,0,-.025),(-.020,.10,.14,.015,-.04),(-.025,.12,.10,0,-.03),
   (-.018,.08,.08,-.015,.025),(-.007,.13,.18,.025,-.025),
   (-.015,-.04,.12,.020,.015),(-.028,.10,.03,-.010,-.03),
   (-.012,.10,-.06,.010,.035)]]
  candidates += [('pchip' if i%3 else 'cubic',*rng.uniform([-.035,-.06,-.075,-.024,-.045],
                       [.012,.16,.19,.035,.045])) for i in range(20)]
  for kind,dz,ph_gap,ph_lift,dy,shift in candidates:
   w=v.copy(); time=ts.copy()
   w[4:6,2]+=dz; w[3,4]+=ph_gap;w[4,4]+=ph_lift;w[3:5,1]+=dy
   time[4]+=shift
   U=np.tile(start,(M,1));U[:,6:]=(PchipInterpolator if kind=='pchip' else CubicSpline)(time,w)(t)
   U[-1]=end
   ans.append((dict(type=kind,knots=time.tolist(),poses=w.tolist(),dz=dz,ph_gap=ph_gap,ph_lift=ph_lift,dy=dy,time_shift=shift),U))
 return ans
def intervals(a):
 d=np.diff(np.r_[False,a,False].astype(int));return [[int(x)+1,int(y)] for x,y in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1))]
def classify(X,pegs):
 sides=[]
 for v in X:
  signs=[]
  a,b=v[:-1],v[1:]
  for peg in pegs:
   x,z=peg.cx,peg.cz
   mask=((a[:,0]-x)*(b[:,0]-x)<=0)&(np.abs(b[:,0]-a[:,0])>1e-12)
   a1,b1=a[mask],b[mask]
   h=a1[:,2]+(x-a1[:,0])*(b1[:,2]-a1[:,2])/(b1[:,0]-a1[:,0])-z
   signs.append(None if not len(h) or ((h<0).any() and (h>0).any()) else int(np.sign(h[0])))
  sides.append(signs)
 return sides
def metrics(X):
 x=X[:,15]; d=np.diff(x,axis=0); vel=np.linalg.norm(d,axis=1); D=np.linalg.norm(x[-1]-x[0])
 a=np.degrees(np.arccos(np.clip((d[1:]*d[:-1]).sum(1)/np.maximum(1e-30,vel[:-1]*vel[1:]),-1,1)))
 spline=CubicSpline(np.linspace(0,1,5),x[::50])(np.linspace(0,1,201))
 return dict(min_ratio=vel.min()/vel.mean(),max_ratio=vel.max()/vel.mean(),cv=vel.std()/vel.mean(),
             max_angle=a.max(),mean_angle=a.mean(),length=vel.sum(),length_over_chord=vel.sum()/D,
             normalized_fit_rms=np.sqrt(np.mean(np.sum((x-spline)**2,axis=1)))/vel.sum())
def analyze(job):
 p,i,params,U=job
 c,e,cp,start=settings[p];pegs=S.T.pegs_of(e)
 r=S.T.rollout(e,cp,U,record=True,keep_J='all',reject_snap=False)
 X=np.array([e.positions(q) for q in [cp['q'],*r['q_list']]])
 jumps=np.linalg.norm(np.diff(X[:,15],axis=0),axis=1)
 fs=[int(k+1) for k in r['snap_steps']]
 j=dict(scene=p,id=i,params=params,completed=bool(r['ok']),accepted=len(X)-1,reason=r['reason'],step_reason=r['step_reason'],snap_steps=fs,
        snap_jump_mm=[1000*jumps[k-1] for k in fs if k<=len(jumps)])
 if len(X)>1:j['max_mid_step_mm']=1000*jumps.max()
 fail=[]
 if not r['ok']:fail.append(r['reason'])
 if fs:fail.append('snap')
 if r['ok']:
  sides=classify(X,pegs)
  seq=[(k,h[1]) for k,h in enumerate(sides) if h[1] is not None]
  changes=[k for (_,a),(k,b) in zip(seq,seq[1:]) if a!=b]
  none=[k for k,s in enumerate(sides) if None in s]
  topo=(all(a==-1 for a,b in sides) and sides[-1]==[-1,1] and
        (all(b==1 for a,b in sides) if p=='P1' else (sides[0]==[-1,-1] and len(changes)==1)))
  fi=e.free_index
  eig=np.array([np.linalg.eigvalsh(a[np.ix_(fi,fi)])[0] for a in r['J_list']])
  forces=r['rec']['force'];touch=r['rec']['touching'].any(axis=2)
  startgap=[g.report(cp['q'])['min_clearance'] for g in pegs]
  midgap=[P._point_clearance(g,X[:,15]) for g in pegs]
  endrms=np.sqrt(np.mean(np.sum((X[-1,2:-2]-target[2:-2])**2,axis=1)))
  bend=S.RT.strain_history(X,e.R_outer)
  j.update(metrics=metrics(X),side_initial=sides[0],side_final=sides[-1],side_changes=changes,undefined_side_steps=none,
    gap_step=first_gap(X[1:],pegs),max_penetration=r['max_penetration'],min_self=r['min_self_clearance'],cap_contact=r['end_contact'],
    bend_max=bend['max'],bend_step=bend['step'],bend_node=bend['at_node'],min_eig=eig.min(),eig_step=int(eig.argmin()+1),
    min_mid_peg=midgap,start_gap=startgap,contacts=[intervals(x) for x in touch.T],contact_counts=touch.sum(0).tolist(),
    max_force=forces.max(0).tolist(),final_force=forces[-1].tolist(),end_rms=endrms,max_abs_angle=np.abs(U[:,9:]).max(),
    final_edges=[np.flatnonzero(v).tolist() for v in r['rec']['touching'][-1]])
  checks=dict(topology=topo,bend=bend['max']<=.15,penetration=r['max_penetration']<=.001,self_contact=r['min_self_clearance']>=0,
      cap=not r['end_contact'],mid_clearance=min(midgap)>=.0075,final_contact=bool(touch[-1].all()),contact_duration=touch.sum(0).max()>=60,
      start_clear=(p=='P1' or min(startgap)>=.0025),early_contact=(p=='P1' or not touch[:50].any()),terminal_shape=endrms<=.0001,
      eigenvalue=eig.min()>1e-6,angles=np.abs(U[:,9:]).max()<=1.3)
  fail.extend(k for k,v in checks.items() if not v)
  if not fail:
   free,cf=S.make_env(c,pegs=False)
   f=S.T.rollout(free,cf,U)
   if f['ok']:
    xf=np.array([free.positions(q)[15] for q in f['q_list']])
    j['nopeg_rms']=np.sqrt(np.mean(np.sum((xf-X[1:,15])**2,axis=1)))
    if j['nopeg_rms']<.002:fail.append('contact_not_required')
   else:
    j['nopeg_reason']=f['reason'];fail.append('contact_necessity_not_measured')
   if not fail:
    np.savez_compressed(out/f'{p}_{i:02d}.npz',U=U,X=X,nopeg=xf,force=forces,touch=touch,eig=eig)
 j['failures']=fail;j['passes']=not fail
 f=out/f'{p}_{i:02d}.json'
 f.write_text(json.dumps(j,indent=2,default=S._json_default))
 print(p,i,j['passes'],fail,fs,flush=True)
 return j
if __name__=='__main__':
 jobs=[(p,i,d,u) for p in settings for i,(d,u) in enumerate(make_candidates(p))]
 with ProcessPoolExecutor(max_workers=7) as pool: rows=list(pool.map(analyze,jobs))
 (out/'all_attempts.json').write_text(json.dumps(rows,indent=2,default=S._json_default))
