
请参考 ~/.agent/skills 下的 3d character skill，基于 inputs/ 中的拆解图，使用官方 tripo mcp 生成模型部件，最后使 blender 进行组装。

```
① 黑白轮廓检测 去掉背景、材质、颜色和光影的干扰，只保留角色的黑白剪影。 将参考图与当前模型的轮廓进行对比，头发的弧度、脸型、身体比例哪里存在偏差，一眼就能看出来。 ② 差异热力图 将两张对齐后的图片进行像素差异分析，用不同颜色标记偏差区域。 刘海、后颈、衣服接缝、模型部件之间的缝隙，这些肉眼容易忽略的细节，都可以重点排查。 如果能从渲染器导出深度图，还可以进一步分析几何结构上的差异。 ③ 局部缺陷放大 发现下巴有凹陷、面部曲线不自然，直接让 AI 自动裁剪问题区域，放大并生成修改前后的对比图。 不用每次都把整张高清渲染图重新分析一遍。 ④ 多角度交叉验证 将正面、45度侧面、侧面、背面的渲染结果拼接成一张对比图。 防止 AI 修好了正脸，转个身才发现后脑勺又塌了。
```

・A 360-degree video is a must ・Patiently point out one thing you don’t like at a time ・Match the lines rather than overlaying them ・Use Bézier curves


```
"i need an anime shader for this character. - add parallax to the eyes - the kajiya hair highlight looks weird, and a single layer isn't enough - can't tell if the skin is using a ramp at all - the toon shading still needs a lot more work - expose a parameter for the hair highlight offset, move it down a bit, and make the highlight itself a little wider"
```
## Worklogs

- 对头发和衣物使用 NeDO、XPBD 布料模拟算法