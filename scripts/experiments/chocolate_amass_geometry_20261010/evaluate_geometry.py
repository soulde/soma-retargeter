from pathlib import Path
import json,hashlib,numpy as np,warp as wp,newton
from soma_retargeter.assets.smplx import load_smplx_npz
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.io.csv import save_csv,get_csv_profile_for_target
wp.set_device('cpu')
root=Path(__file__).parent
source=Path('/home/jvwei/datasets/RGMT/KIT/952/wipe_arm_bigcircles01_stageii.npz')
results={}
def angle(u,v):return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/max(1e-12,np.linalg.norm(u)*np.linalg.norm(v)),-1,1))))
for variant in ['arm_geometry','arm_geometry_axes','arm_geometry_axes_priority']:
 s,a=load_smplx_npz(str(source));cfg=json.loads((root/(variant+'_retargeter.json')).read_text());p=SomaRetargetingPipeline(s,'smplx','chocolate',cfg)
 p.add_input_motions([a],[wp.transform_identity()],True)
 print('BEGIN',variant,a.num_frames,a.sample_rate,flush=True)
 buf=p.execute()[0];q=np.asarray(buf.data);np.save(root/(variant+'_q.npy'),q)
 save_csv(root/(variant+'.csv'),[],buf,csv_profile=get_csv_profile_for_target('chocolate'))
 m=p.ik_model;state=m.state();qd=wp.zeros(m.joint_dof_count);bn={n.rsplit('/',1)[-1]:i for i,n in enumerate(m.body_label)}
 targets=p.input_targets[0][p.num_initialization_frames+p.num_stabilization_frames:]
 errors={k:[] for k in cfg['ik_match_table']};planes=[];backwards=0;reversals=[];lengths={};source_angles=[]
 for f in range(a.num_frames):
  newton.eval_fk(m,wp.array(q[f],dtype=wp.float32),qd,state);b=state.body_q.numpy()
  for i,name in enumerate(p.mapped_joints):errors[name].append(float(np.linalg.norm(b[p.mapped_body_link_pos_data[i][0],:3]-targets[f,i,:3])*100))
  for side in ['left','right']:
   ts,te,tw=[targets[f,p.mapped_joints.index(side+'_'+k),:3] for k in ['shoulder','elbow','wrist']]
   rs,re,rw=[b[bn[side+k],:3] for k in ['_shoulder_pitch_link','_elbow_link','_wrist_link']]
   u,v=te-ts,tw-te;ur,vr=re-rs,rw-re;tn=np.cross(u,v);rn=np.cross(ur,vr)
   sine=np.linalg.norm(tn)/max(1e-12,np.linalg.norm(u)*np.linalg.norm(v));rsine=np.linalg.norm(rn)/max(1e-12,np.linalg.norm(ur)*np.linalg.norm(vr));pa=angle(tn,rn)
   if sine>.25 and rsine>.25:
    planes.append(pa)
    if pa>90:reversals.append({'time':f/a.sample_rate,'side':side,'angle':pa})
   backwards+=int(np.dot(u,ur)<0)
   if f==0:lengths[side]={'target_upper':float(np.linalg.norm(u)),'target_fore':float(np.linalg.norm(v)),'robot_upper':float(np.linalg.norm(ur)),'robot_fore':float(np.linalg.norm(vr))}
 step=np.degrees(abs(np.diff(q[:,7:],axis=0)));armstep=np.degrees(abs(np.diff(q[:,22:],axis=0)))
 dims=m.joint_dof_dim.numpy();starts=m.joint_q_start.numpy();ds=m.joint_qd_start.numpy();lo=m.joint_limit_lower.numpy();hi=m.joint_limit_upper.numpy();violations=0
 for j,(lin,ang) in enumerate(dims):
  if lin+ang==1:violations+=int(((q[:,starts[j]]<lo[ds[j]]-1e-5)|(q[:,starts[j]]>hi[ds[j]]+1e-5)).sum())
 result={'frames':a.num_frames,'fps':a.sample_rate,'finite':bool(np.isfinite(q).all()),'limit_violations':violations,'step_max_deg':float(step.max()),'arm_step_max_deg':float(armstep.max()),'step_rms_deg':float(np.sqrt(np.mean(step**2))),'position_cm':{k:{'mean':float(np.mean(v)),'max':float(np.max(v)),'p95':float(np.percentile(v,95))} for k,v in errors.items()},'plane_reversals':len(reversals),'reversed_frames':reversals,'upper_backwards':backwards,'mean_plane_angle_deg':float(np.mean(planes)) if planes else None,'first_frame_lengths':lengths}
 results[variant]=result;(root/'geometry_metrics.json').write_text(json.dumps(results,indent=2));print('RESULT',variant,json.dumps(result),flush=True)
 (root/(variant+'_targets.npy')).write_bytes(b'') if False else None
 np.save(root/(variant+'_targets.npy'),targets)
 newton.eval_fk(m,m.joint_q,qd,state)
 neutral=state.body_q.numpy();human=np.asarray(s.compute_global_transforms(s.reference_local_transforms))
 (root/'neutral_geometry.json').write_text(json.dumps({'human':{n:human[i].tolist() for i,n in enumerate(s.joint_names)},'robot':{n:neutral[i].tolist() for n,i in bn.items()}},indent=2))
print('COMPLETE',flush=True)
