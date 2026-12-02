# Chocolate AMASS 多动作复查 — 2026-10-10

用户已认可侧手翻的动作表达。本轮冻结侧手翻首帧初始化连续性方案与 AMASS 几何配置，未针对单条测试动作调整权重、offset 或骨长。

完整测试六段，跨人物572、3、674、314，原始120Hz及导出50Hz均检查。CPU串行，Pueue399负责重定向、整段肩肘优化和导出，400负责全身附加检查。执行状态和耗时见 status.json。原始数据、已有GUI/训练进程保留。

| 动作 | 全长秒 | 肘平均误差cm | 腕平均误差cm | 上肢最大单帧变化50Hz° | 全身关节最大单帧变化50Hz° |
|---|---:|---:|---:|---:|---:|
| 恰恰舞 | 13.90 | 1.09 | 1.45 | 4.05 | 6.37 |
| 高踢腿 | 5.21 | 1.46 | 1.96 | 5.84 | 20.69 |
| 爬行 | 5.66 | 3.67 | 4.77 | 4.44 | 7.60 |
| 原地跳 | 2.66 | 1.45 | 1.85 | 5.17 | 9.23 |
| 背后擦拭 | 9.27 | 2.72 | 2.03 | 3.39 | 4.95 |
| 走跑切换 | 2.20 | 1.97 | 2.62 | 5.42 | 12.37 |

所有结果数值有限，全部23个关节限位检查通过。肩肘弯曲平面、大腿方向与膝弯曲平面未检测到反向。平面检测仅在人体和机器人相应弯曲正弦均大于.25时适用，不涵盖近伸直姿态的全部分支歧义。连续性优化仅改8个肩肘关节，根、腰、腿与原始IK逐位一致。

高踢腿的50Hz膝关节变化20.69°较大，复查对应原始120Hz序列：目标膝弯曲单帧峰值9.14°，机器人8.72°，邻近连续序列相符，未发现孤立跳变。源动作本身快速伸膝。爬行的肩平均误差10.14cm、腕平均4.77cm、峰值腕误差13.57cm，仍是本组几何匹配最弱的动作。所有误差相对于缩放目标，而非原始人体坐标。

仅侧手翻得到用户视觉认可；这六条当前是数值复查结果，动作表达待播放查看。这些结果不代表全KIT或全AMASS已经验证。默认逐帧IK仍未集成整段连续性处理，当前CSV/NPZ均额外经过该实验处理。

实验目录：/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_233104_kit_generalization
详细结果：summary.json、full_body_audit.json、各动作audit_all_frames.json及final_audit_export.json。
配置及源数据哈希：manifest.json。各动作完整50Hz数据位于对应子目录amp_npz50，输出原始120HzCSV也保留。

## 完整源文件

- 恰恰舞：`/home/jvwei/datasets/KIT/572/dance_chacha15_stageii.npz`
- 高踢腿：`/home/jvwei/datasets/KIT/3/kick_high_left05_stageii.npz`
- 爬行：`/home/jvwei/datasets/KIT/3/crawl09_stageii.npz`
- 原地跳：`/home/jvwei/datasets/KIT/3/jump_up01_stageii.npz`
- 背后擦拭：`/home/jvwei/datasets/KIT/674/wipe_back01_stageii.npz`
- 走跑切换：`/home/jvwei/datasets/KIT/314/walking_run01_stageii.npz`
