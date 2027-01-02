
## Worklogs

- 对头发和衣物使用 NeDO、XPBD 布料模拟算法；
- neon 做衣物的组件拼装还不大行；可能还需要探索一下怎么做 harness；
- 贴身衣物的拼接组装，精修的时候还是容易跑偏，拆分时，贴身部件还是不要拆分；

---
## References

请参考 ~/.agent/skills 下的 3d character skill，基于 inputs/ 中的拆解图，使用官方 tripo mcp 生成模型部件，最后使 blender 进行组装。

```
① 黑白轮廓检测 去掉背景、材质、颜色和光影的干扰，只保留角色的黑白剪影。 将参考图与当前模型的轮廓进行对比，头发的弧度、脸型、身体比例哪里存在偏差，一眼就能看出来。 ② 差异热力图 将两张对齐后的图片进行像素差异分析，用不同颜色标记偏差区域。 刘海、后颈、衣服接缝、模型部件之间的缝隙，这些肉眼容易忽略的细节，都可以重点排查。 如果能从渲染器导出深度图，还可以进一步分析几何结构上的差异。 ③ 局部缺陷放大 发现下巴有凹陷、面部曲线不自然，直接让 AI 自动裁剪问题区域，放大并生成修改前后的对比图。 不用每次都把整张高清渲染图重新分析一遍。 ④ 多角度交叉验证 将正面、45度侧面、侧面、背面的渲染结果拼接成一张对比图。 防止 AI 修好了正脸，转个身才发现后脑勺又塌了。
```

・A 360-degree video is a must ・Patiently point out one thing you don’t like at a time ・Match the lines rather than overlaying them ・Use Bézier curves


```
"i need an anime shader for this character. - add parallax to the eyes - the kajiya hair highlight looks weird, and a single layer isn't enough - can't tell if the skin is using a ramp at all - the toon shading still needs a lot more work - expose a parameter for the hair highlight offset, move it down a bit, and make the highlight itself a little wider"
```

https://x.com/EsotericCofe/status/2139148565868126613

```use that picture as the start frame. what helped the most in the prompt:

- one take, and the camera doesn't move at all
- everything at exactly half speed. you get more frames and less blur
- every hit causes the next one. describe what it does to the enemy and where it leaves her. "she does a cool combo" doesn't work
- say which weapon is in which hand and that they never swap

do a few drafts in 480p, pick the best one and render it again in 1080p. it keeps the same motion.
```

```
High-end cel-shaded 3D anime action game, gameplay footage of ONE short attack combo against ONE enemy. One continuous take, no cuts. The camera is locked off and completely still: no pan, no zoom, no shake. The woman on the left is the player. The pale-grey training robot on the right is her enemy: it never attacks and never blocks, it only reacts to each hit. Exactly this woman, outfit and weapons: the sabre never leaves her RIGHT hand and the revolver never leaves her LEFT hand, both stay solid. She always looks at the robot and attacks toward the RIGHT. This is footage of a very fast combo filmed with a high-speed camera and played back at exactly half speed: the woman, the robot, blade, coat, hair and sparks all move at the same smooth, even half speed from the first frame to the last, crisp and without motion blur. The combo is one single flowing movement of four hits, and each hit is caused by the one before it. 1) She drives off her back foot into one very long, very low lunge to the robot and cuts flat across its thighs with the sabre, from her right side to her left. The robot's legs buckle and it bends forward. 2) The blade has swung past her left hip; without stopping she rises out of the lunge and rips it back up the other way, a rising cut from her lower left to her upper right across the robot's chest. It throws the robot's upper body back and its arms fly open. 3) The turn of that second cut keeps going through her hips and pulls her left leg up from behind: she stamps the sole of her left boot straight into the robot's stomach, a heavy push kick with the leg fully stretched at waist height. The robot folds and is thrown back three metres to the right, stumbling on its heels. 4) Her left foot comes down in front of her into a wide stance and her left arm is already stretched out at the robot: she fires the revolver once while the robot is still stumbling. The bullet hits its chest and it falls flat on its back and stays down. The recoil lifts her arm and rocks her weight onto her back leg; she lets the arm sink and straightens up, relaxed, still looking at the robot. There is no pause, no held pose and no return to a stance between the hits: her body never stops moving until the robot is down. Every hit visibly touches the robot. Hips lead, then shoulders, then the arm, and the blade comes last; real weight, a strong push-off, deep knees, planted feet do not slide; coat tails and long hair swing after every turn. No spinning on the spot, no jumps, no flourishes, nothing extra. Her whole body and both weapons stay in the frame and are never hidden by effects. Small effects only: a thin crimson arc behind the blade, a few sparks where it cuts, one short orange muzzle flash. No text, no interface.
```

Skills:

- https://github.com/toyxyz/Anime-Character-AI-Guide
- 3d character skill

## Prompt

```
参考 ~/Downloads/gemini_generated_video_32ca6831.mp4 视频，

针对该角色，请使用图像生成拆解用于 3d 生成：

- 参考图拆成独立的三部分： 身体（含上衣+靴子+头发）、领巾 、裙子
- 身体是 A 姿势，下半身只有内衣
- 四视图高度一致（<2% 偏差）

请在生成拆解图时，与我确认拆分图的展示效果。

使用 tripo mcp 生成 3d 模型，参考 3d character skill，先 remesh 后拆部件、后 uv。

然后通过 blender 进行组装与精修。

编写两个不同脚本：

1. 比较拆解部件和原参考图的统计差异；
2. 通过算法比较渲染图和参考图剪的差异，比较 16 个角度的差异，逐角度像素统计差异；标记热力图，在头部发型、表情、接缝处，给予差异更大的权重差异，忽略马尾等位置的差异；
3. 比较面部五官的差异；

最终拼装与静修成品需要验证和参考视频完全一致。
```
