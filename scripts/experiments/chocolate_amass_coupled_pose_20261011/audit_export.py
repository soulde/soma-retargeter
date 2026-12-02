from pathlib import Path
import json,hashlib,numpy as np,warp as wp,mujoco
from soma_retargeter.assets.smplx import load_smplx_npz
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.assets.beyondmimic_npz import resample_motion
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.robotics.csv_animation_buffer import CSVAnimationBuffer
from soma_retargeter.io.csv import save_csv,get_csv_profile_for_target
from app.csv_to_npz import convert_csv_to_npz
wp.set_device('cpu');root=Path(__file__).parent;report={}
(root/'model_sha256.txt').write_text(Path('/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_223711_wipe_bigcircles/model_sha256.txt').read_text())
source=Path('/home/jvwei/datasets/KIT/3/crawl09_stageii.npz')
modelpath=Path('/home/jvwei/chocolate_training/source/chocolate_asset/description/mjcf/Chocolate.xml')
assert hashlib.sha256(modelpath.read_bytes()).hexdigest()==(root/'model_sha256.txt').read_text()
cfg=json.loads((root/'candidate_retargeter.json').read_text())
s,a=load_smplx_npz(str(source));rate=a.sample_rate
q=np.load(root/'crawl09_stageii_0_temporal16.0_q.npy');baseline=np.load(root/'candidate_q.npy')
assert np.isfinite(q).all()
for fps in [rate,50.]:
 n=int(round((a.num_frames-1)*fps/rate))+1
 clip=AnimationBuffer(s,n,fps,np.asarray([a.sample(f/fps) for f in range(n)]))
 p=SomaRetargetingPipeline(s,'smplx','chocolate',cfg);targets=p.human_robot_scaler.compute_effectors_from_buffer(clip,True);ei=p.human_robot_scaler.effector_names();qc=resample_motion(q,rate,fps)
 m=mujoco.MjModel.from_xml_path(str(modelpath));d=mujoco.MjData(m);labels=[v.rsplit('/',1)[-1] for v in p.ik_model.joint_label];qs=p.ik_model.joint_q_start.numpy();dims=p.ik_model.joint_dof_dim.numpy();mapping=[(qs[j],m.joint(labels[j]).id) for j,(lin,ang) in enumerate(dims) if lin+ang==1]
 reversals=[];backwards=[];violations=0;errors={k:[] for k in ['shoulder','elbow','wrist','ankle']}
 for f in range(n):
  d.qpos[:3]=qc[f,:3];d.qpos[3:7]=qc[f,[6,3,4,5]]
  for nq,jid in mapping:
   d.qpos[m.jnt_qposadr[jid]]=qc[f,nq];violations+=int(qc[f,nq]<m.jnt_range[jid,0]-1e-5 or qc[f,nq]>m.jnt_range[jid,1]+1e-5)
  mujoco.mj_forward(m,d)
  for side in ['left','right']:
   ts,te,tw=[targets[f,ei.index(side+'_'+k),:3] for k in ['shoulder','elbow','wrist']];rs,re,rw=[d.xpos[m.body(side+k).id] for k in ['_shoulder_pitch_link','_elbow_link','_wrist_link']];u,v=te-ts,tw-te;ur,vr=re-rs,rw-re
   tn=np.cross(u,v);rn=np.cross(ur,vr);sine=np.linalg.norm(tn)/(np.linalg.norm(u)*np.linalg.norm(v));rsine=np.linalg.norm(rn)/(np.linalg.norm(ur)*np.linalg.norm(vr))
   if sine>.25 and rsine>.25 and np.dot(tn,rn)<0:reversals.append({'time':f/fps,'side':side})
   if np.dot(u,ur)<0:backwards.append({'time':f/fps,'side':side})
   for k in errors:
    errors[k].append(float(np.linalg.norm(d.xpos[m.body(cfg['ik_match_table'][side+'_'+k]['t_body']).id]-targets[f,ei.index(side+'_'+k),:3])*100))
 report[str(fps)+'_failure_details']={'violations':violations,'reversals':reversals,'backwards':backwards}
 report[str(fps)]={'frames':n,'fps':fps,'finite':True,'limit_violations':violations,'plane_reversals':len(reversals),'upper_backwards':len(backwards),'arm_step_max_deg':float(np.degrees(abs(np.diff(qc[:,22:],axis=0))).max()),'position_cm':{k:{'mean':float(np.mean(v)),'max':float(np.max(v))} for k,v in errors.items()}}
 print('AUDIT',fps,json.dumps(report[str(fps)]),flush=True)
(root/'audit_all_frames.json').write_text(json.dumps(report,indent=2))
if any(report[k]['limit_violations'] or report[k]['plane_reversals'] or report[k]['upper_backwards'] for k in [str(rate),'50.0']):
 raise SystemExit('AUDIT_REJECTED: invalid result retained; export skipped')
csv=root/'crawl09_stageii.csv';assert not csv.exists();save_csv(csv,[],CSVAnimationBuffer.create_from_raw_data(q,rate),csv_profile=get_csv_profile_for_target('chocolate'))
out=root/'amp_npz50/crawl09_stageii.npz';assert not out.exists();convert_csv_to_npz(csv,out,'chocolate',rate,50.)
with np.load(out) as z:
 assert float(z['fps'])==50 and z['joint_pos'].shape==(n,23)
 assert all(np.isfinite(z[k]).all() for k in z.files if np.issubdtype(z[k].dtype,np.number))
report['export']={'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'frames':n,'fps':50}
(root/'final_audit_export.json').write_text(json.dumps(report,indent=2));print('COMPLETE',flush=True)
