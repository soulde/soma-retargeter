from pathlib import Path
import json,numpy as np,mujoco,warp as wp
from scipy.spatial.transform import Rotation
from soma_retargeter.assets.smplx import load_smplx_npz
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.assets.beyondmimic_npz import resample_motion
from soma_retargeter.animation.animation_buffer import AnimationBuffer
wp.set_device('cpu');root=Path(__file__).parent;report={}
manifest=json.loads((root/'audit_manifest.json').read_text())
for name,source in manifest.items():
 r=root/name;s,a=load_smplx_npz(source);p=SomaRetargetingPipeline(s,'smplx','chocolate',json.loads((r/'candidate_retargeter.json').read_text()));ei=p.human_robot_scaler.effector_names();q=np.load(r/(Path(source).stem+'_0_temporal16.0_q.npy'));labels=[v.rsplit('/',1)[-1] for v in p.ik_model.joint_label];qs=p.ik_model.joint_q_start.numpy();dims=p.ik_model.joint_dof_dim.numpy();m=mujoco.MjModel.from_xml_path('/home/jvwei/chocolate_training/source/chocolate_asset/description/mjcf/Chocolate.xml');d=mujoco.MjData(m);mapping=[(qs[j],m.joint(labels[j]).id) for j,(lin,ang) in enumerate(dims) if lin+ang==1];record={}
 for fps in [a.sample_rate,50.]:
  qc=resample_motion(q,a.sample_rate,fps);clip=AnimationBuffer(s,len(qc),fps,np.asarray([a.sample(f/fps) for f in range(len(qc))]));t=p.human_robot_scaler.compute_effectors_from_buffer(clip,True);reverse=[];back=[];orient={k:[] for k in ["spine3","pelvis","left_ankle","right_ankle"]};reference=resample_motion(np.load(r/"reference_q.npy"),a.sample_rate,fps);orient_before={k:[] for k in orient}
  for f in range(len(qc)):
   d.qpos[:3]=qc[f,:3];d.qpos[3:7]=qc[f,[6,3,4,5]]
   for nq,jid in mapping:d.qpos[m.jnt_qposadr[jid]]=qc[f,nq]
   mujoco.mj_forward(m,d)
   for side in ['left','right']:
    th,tk,ta=[t[f,ei.index(side+'_'+k),:3] for k in ['hip','knee','ankle']];rh,rk,ra=[d.xpos[m.body(side+k).id] for k in ['_hip_pitch_link','_knee_link','_ankle_roll_link']];u,v=tk-th,ta-tk;ur,vr=rk-rh,ra-rk;tn=np.cross(u,v);rn=np.cross(ur,vr);ts=np.linalg.norm(tn)/(np.linalg.norm(u)*np.linalg.norm(v));rs=np.linalg.norm(rn)/(np.linalg.norm(ur)*np.linalg.norm(vr))
    if ts>.25 and rs>.25 and np.dot(tn,rn)<0:reverse.append({'time_s':f/fps,'side':side})
    if np.dot(u,ur)<0:back.append({'time_s':f/fps,'side':side})
   bodies={k:p.retargeter_config['ik_match_table'][k]['r_body'] for k in orient} if False else {k:json.loads((r/'candidate_retargeter.json').read_text())['ik_match_table'][k]['r_body'] for k in orient}
   for key in orient:
    rq=d.xquat[m.body(bodies[key]).id];want=Rotation.from_quat(t[f,ei.index(key),3:7]);orient[key].append(float(np.degrees((Rotation.from_quat(rq[[1,2,3,0]])*want.inv()).magnitude())))
   d.qpos[:3]=reference[f,:3];d.qpos[3:7]=reference[f,[6,3,4,5]]
   for nq,jid in mapping:d.qpos[m.jnt_qposadr[jid]]=reference[f,nq]
   mujoco.mj_forward(m,d)
   for key in orient:
    rq=d.xquat[m.body(bodies[key]).id];want=Rotation.from_quat(t[f,ei.index(key),3:7]);orient_before[key].append(float(np.degrees((Rotation.from_quat(rq[[1,2,3,0]])*want.inv()).magnitude())))
  delta=np.degrees(abs(np.diff(qc[:,7:],axis=0)));rot=Rotation.from_quat(qc[:,3:7]);dr=np.degrees((rot[1:]*rot[:-1].inv()).magnitude());peak=np.unravel_index(delta.argmax(),delta.shape)
  record[str(fps)]={'max_joint_step_deg':float(delta.max()),'max_waist_leg_step_deg':float(delta[:,:15].max()),'peak_column':int(peak[1]+7),'peak_time_s':float((peak[0]+1)/fps),'max_root_rotation_step_deg':float(dr.max()),'max_root_position_step_cm':float(100*np.linalg.norm(np.diff(qc[:,:3],axis=0),axis=1).max()),'knee_plane_reversals':reverse,'thigh_backwards':back,'orientation_deg':{key:{'before_mean':float(np.mean(orient_before[key])),'before_max':float(np.max(orient_before[key])),'after_mean':float(np.mean(orient[key])),'after_max':float(np.max(orient[key]))} for key in orient}}
 report[name]=record;print(name,json.dumps(record),flush=True);(root/'orientation_full_body_audit.json').write_text(json.dumps(report,indent=2))
