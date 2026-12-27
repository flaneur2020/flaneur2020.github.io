
用 $lida-avatar-workflow 技能，把参考图做成 3D 角色。
只做拆分生成 + 拼装，不做绑定和表情。
拆成四个部分分别生成：头部（光头张嘴）、头发（空心）、身体（T-pose 穿衣）、衣服。
全部用 Tripo Smart Mesh P2.0 + T-pose；头发用 Smart Mesh，其余用 H3.5；关纹理、头部关 Ultra、衣服开 Ultra。
生成后四边面重拓扑 + Smart UV，再贴图（去光照开/关 + PBR）。
最后在 Blender 里以 Body 为基准拼装、对齐、修孔洞，输出前后侧三视图和未完成项。
每步扣积分前先告诉我，一次只跑一步。