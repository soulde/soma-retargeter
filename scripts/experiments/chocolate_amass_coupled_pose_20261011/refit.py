from pathlib import Path
import json,numpy as np,mujoco,warp as wp
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
from soma_retargeter.assets.smplx import load_smplx_npz
from soma_retargeter.assets.beyondmimic_npz import resample_motion
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
wp.set_device('cpu');root=Path(__file__).parent
s,a=load_smplx_npz('/home/jvwei/datasets/KIT/3/crawl09_stageii.npz');cfg=json.loads((root/'candidate_retargeter.json').read_text());p=SomaRetargetingPipeline(s,'smplx','chocolate',cfg)
original=np.load(root/'candidate_q.npy');duration=(len(original)-1)/a.sample_rate;n=int(round(duration*30.))+1;rate=(n-1)/duration;q0=resample_motion(np.load(root/'reference_q.npy'),a.sample_rate,rate);assert len(q0)==n
clip=AnimationBuffer(s,n,rate,np.asarray([a.sample(f/rate) for f in range(n)]));targets=p.human_robot_scaler.compute_effectors_from_buffer(clip,True);ei=p.human_robot_scaler.effector_names()
m=mujoco.MjModel.from_xml_path('/home/jvwei/chocolate_training/source/chocolate_asset/description/mjcf/Chocolate.xml');d=mujoco.MjData(m);labels=[v.rsplit('/',1)[-1] for v in p.ik_model.joint_label];starts=p.ik_model.joint_q_start.numpy();dims=p.ik_model.joint_dof_dim.numpy();mapping=[(int(starts[j]),m.joint(labels[j]).id) for j,(lin,ang) in enumerate(dims) if lin+ang==1];nis=np.array([v[0] for v in mapping]);jids=np.array([v[1] for v in mapping]);inds=m.jnt_qposadr[jids];bounds=m.jnt_range[jids].copy();refrot=Rotation.from_quat(q0[:,3:7]);nvar=29
spec=[('pelvis','pelvis',15.),('spine3','torso_link',4.)]
for side in ['left','right']:
 for key,body,w in [('shoulder','shoulder_pitch_link',6.),('elbow','elbow_link',8.),('wrist','wrist_link',6.),('knee','knee_link',8.),('ankle','ankle_roll_link',30.)]:
  spec.append((side+'_'+key,side+'_'+body,w))
print('EFFECTORS',ei,flush=True)
# Use actual pipeline mapped robot body for leg targets where names differ.
for i,(key,body,w) in enumerate(spec):
 if key not in ei:raise ValueError(key)
 if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,body)<0:
  match=cfg['ik_match_table'][key];print('MISSING_BODY',key,match,flush=True);raise ValueError(body)
bids=[m.body(body).id for key,body,w in spec];tpos=np.array([targets[:,ei.index(key),:3] for key,body,w in spec]).transpose(1,0,2);weights=np.array([w for key,body,w in spec]);planes=[]
for side in ['left','right']:
 ids=[m.joint(side+k+'_joint').id for k in ['_shoulder_pitch','_shoulder_roll','_shoulder_yaw','_elbow']];idx=[list(jids).index(j) for j in ids];d.qpos[:]=m.qpos0;mujoco.mj_forward(m,d)
 sh,el,wr=[d.xpos[m.body(side+k).id].copy() for k in ['_shoulder_pitch_link','_elbow_link','_wrist_link']];straight=np.arctan2(np.linalg.norm(np.cross(el-sh,wr-el)),np.dot(el-sh,wr-el));bounds[idx[3],1]=min(bounds[idx[3],1],straight)
 u=targets[:,ei.index(side+'_elbow'),:3]-targets[:,ei.index(side+'_shoulder'),:3];v=targets[:,ei.index(side+'_wrist'),:3]-targets[:,ei.index(side+'_elbow'),:3];normal=np.cross(u,v);ln=np.linalg.norm(normal,axis=1);conf=ln/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1));normal/=np.maximum(ln[:,None],1e-10);desired=np.clip(straight-np.arctan2(ln,np.sum(u*v,axis=1)),*bounds[idx[3]]);planes.append((ids[3],idx[3],normal,2*np.sqrt(conf),desired))
# 36 endpoint residuals, 8 bend residuals, 29 pose priors.
nres=36+8+36+29;calls=0
orientation_keys=['spine3','pelvis','left_ankle','right_ankle'];orientation_bids=[m.body(cfg['ik_match_table'][k]['r_body']).id for k in orientation_keys];orientation_targets=[Rotation.from_quat(targets[:,ei.index(k),3:7]).as_matrix() for k in orientation_keys]
prior=np.r_[np.full(3,12.),np.full(3,2.),np.full(15,.25),np.full(8,.03)]
temporal=np.r_[np.full(3,20.),np.full(3,4.),np.full(23,4.)]
accel=2*temporal
cache_x=None;cache_r=None

def residual(flat):
 global calls,cache_x,cache_r
 if cache_x is not None and np.array_equal(flat,cache_x):return cache_r
 x=flat.reshape(n,nvar);rots=(Rotation.from_rotvec(x[:,3:6])*refrot).as_quat();r=np.empty((n,nres))
 for f in range(n):
  d.qpos[:]=m.qpos0;d.qpos[:3]=q0[f,:3]+x[f,:3];d.qpos[3:7]=rots[f,[3,0,1,2]];d.qpos[inds]=x[f,6:];mujoco.mj_forward(m,d)
  error=(d.xpos[bids]-tpos[f])*weights[:,None]
  for wi in [4,9]:
   raw=d.xpos[bids[wi]]-tpos[f,wi];error[wi]*=np.sqrt(1+np.dot(raw,raw)/.07**2)
  r[f,:36]=error.ravel();k=36
  for jid,idx,normal,pw,desired in planes:
   r[f,k:k+3]=pw[f]*(-d.xaxis[jid]-normal[f]);r[f,k+3]=2*(x[f,6+idx]-desired[f]);k+=4
  for bid,want in zip(orientation_bids,orientation_targets):
   r[f,k:k+9]=(2/np.sqrt(2)*(d.xmat[bid].reshape(3,3)-want[f])).ravel();k+=9
  change=x[f].copy();change[6:]-=q0[f,nis];r[f,k:]=prior*change
 answer=np.r_[r.ravel(),(np.diff(x,axis=0)*temporal).ravel(),(np.diff(x,n=2,axis=0)*accel).ravel()]
 calls+=1
 if calls%300==0:print('EVALUATIONS',calls,'cost',float(.5*np.sum(answer**2)),flush=True)
 cache_x=flat.copy();cache_r=answer;return answer
pattern=lil_matrix((n*nres+(n-1)*nvar+(n-2)*nvar,n*nvar),dtype=np.int8)
for f in range(n):pattern[f*nres:(f+1)*nres,f*nvar:(f+1)*nvar]=1
k=n*nres
for order in [1,2]:
 for f in range(n-order):
  for j in range(nvar):
   for o in range(order+1):pattern[k+f*nvar+j,(f+o)*nvar+j]=1
 k+=(n-order)*nvar
lo=np.r_[np.full(3,-.10),np.full(3,-.6),bounds[:,0]];hi=np.r_[np.full(3,.10),np.full(3,.6),bounds[:,1]]
x0=np.c_[np.zeros((n,6)),q0[:,nis]];x0=np.clip(x0,lo+1e-6,hi-1e-6)
print('START',n,nvar,nres,flush=True)
sol=least_squares(residual,x0.ravel(),bounds=(np.tile(lo,n),np.tile(hi,n)),jac_sparsity=pattern.tocsr(),max_nfev=100,ftol=1e-5,xtol=1e-5,gtol=1e-5)
x=sol.x.reshape(n,nvar);q=q0.copy();q[:,:3]+=x[:,:3];q[:,3:7]=(Rotation.from_rotvec(x[:,3:6])*refrot).as_quat();q[:,nis]=x[:,6:];full=resample_motion(q,rate,a.sample_rate);assert len(full)==len(original);np.save(root/'crawl09_stageii_0_temporal16.0_q.npy',full)
report={'status':int(sol.status),'cost':float(sol.cost),'nfev':sol.nfev,'optimality':float(sol.optimality),'max_root_translation_cm':float(np.linalg.norm(x[:,:3],axis=1).max()*100),'max_root_rotation_deg':float(np.degrees(np.linalg.norm(x[:,3:6],axis=1)).max())};(root/'refit_metrics.json').write_text(json.dumps(report,indent=2));print('DONE',report,flush=True)
