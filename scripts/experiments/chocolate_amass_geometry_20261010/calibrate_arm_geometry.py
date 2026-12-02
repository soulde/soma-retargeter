from pathlib import Path
import copy,json,numpy as np,warp as wp
from scipy.spatial.transform import Rotation as R
from soma_retargeter.assets.smplx import load_smplx_npz
wp.set_device('cpu');root=Path(open('/tmp/chocolate_amass_current').read());g=json.loads((root/'neutral_geometry.json').read_text());s,a=load_smplx_npz('/home/jvwei/datasets/RGMT/KIT/952/wipe_arm_bigcircles01_stageii.npz');h=g['human'];b=g['robot'];sc=json.loads((root/'root_aligned_scaler.json').read_text());cfg=json.loads((root/'root_aligned_retargeter.json').read_text());anchors={};segments={};rotations={};report={};scale=sc['human_scale_ratio']
for side in ['left','right']:
 sh,el,wr=[np.array(h[side+'_'+k][:3]) for k in ['shoulder','elbow','wrist']];rs,re,rw=[np.array(b[side+k][:3]) for k in ['_shoulder_pitch_link','_elbow_link','_wrist_link']]
 anchors[side+'_shoulder']=R.from_quat(b['torso_link'][3:]).inv().apply(rs-np.array(b['torso_link'][:3])).tolist()
 segments[side+'_elbow']=float(np.linalg.norm(re-rs)/(scale*np.linalg.norm(el-sh)));segments[side+'_wrist']=float(np.linalg.norm(rw-re)/(scale*np.linalg.norm(wr-el)))
 local_normals=[]
 for f in range(0,a.num_frames,4):
  pose=np.asarray(s.compute_global_transforms(a.get_local_transforms(f)));hs,he,hw=[pose[s.joint_index(side+'_'+k),:3] for k in ['shoulder','elbow','wrist']];u,v=he-hs,hw-he;n=np.cross(u,v);conf=np.linalg.norm(n)/max(1e-12,np.linalg.norm(u)*np.linalg.norm(v))
  if conf>.25:local_normals.append(R.from_quat(pose[s.joint_index(side+'_shoulder'),3:]).inv().apply(n/np.linalg.norm(n))*conf)
 source_upper=R.from_quat(h[side+'_shoulder'][3:]).inv().apply(el-sh);source_normal=np.mean(local_normals,axis=0);source_normal-=np.dot(source_normal,source_upper)/np.dot(source_upper,source_upper)*source_upper;source_normal/=np.linalg.norm(source_normal)
 robot_r=R.from_quat(b[side+'_shoulder_yaw_link'][3:]);robot_upper=robot_r.inv().apply(re-rs);robot_normal=robot_r.inv().apply(np.cross(re-rs,rw-re));robot_normal/=np.linalg.norm(robot_normal)
 offset,_=R.align_vectors([source_upper/np.linalg.norm(source_upper),source_normal],[robot_upper/np.linalg.norm(robot_upper),robot_normal]);rotations[side+'_shoulder']=offset.as_quat().tolist()
 report[side]={'anchor':anchors[side+'_shoulder'],'segments':[segments[side+'_elbow'],segments[side+'_wrist']],'source_local_plane':source_normal.tolist(),'normal_samples':len(local_normals),'rotation_xyzw':rotations[side+'_shoulder']}
sc['human_joint_parent_anchors']=anchors;sc['human_joint_segment_scales']=segments
for side in ['left','right']:
 for k in ['shoulder','elbow','wrist']:sc['human_joint_offsets'][side+'_'+k][0]=[0.,0.,0.]
for name in ['arm_geometry','arm_geometry_axes','arm_geometry_axes_priority']:
 c=copy.deepcopy(cfg);v=copy.deepcopy(sc)
 if name!='arm_geometry':
  for side in ['left','right']:
   c['ik_match_table'][side+'_shoulder']['r_body']=side+'_shoulder_yaw_link';v['human_joint_offsets'][side+'_shoulder'][1]=rotations[side+'_shoulder']
 if name=='arm_geometry_axes_priority':
  for side in ['left','right']:
   c['ik_match_table'][side+'_elbow']['t_weight']=8.;c['ik_match_table'][side+'_wrist']['t_weight']=6.;c['smooth_joint_filter_objective_body_masks'][side+'_shoulder_pitch_link'][0]=.05;c['smooth_joint_filter_objective_body_masks'][side+'_shoulder_roll_link'][0]=.5
 c['human_robot_scaler_config']=str(root/(name+'_scaler.json'));(root/(name+'_scaler.json')).write_text(json.dumps(v,indent=2));(root/(name+'_retargeter.json')).write_text(json.dumps(c,indent=2))
(root/'arm_geometry_calibration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
src=(root/'evaluate.py').read_text().replace("['baseline','root_aligned']","['arm_geometry','arm_geometry_axes','arm_geometry_axes_priority']").replace("root/'metrics.json'","root/'geometry_metrics.json'");(root/'evaluate_geometry.py').write_text(src)
