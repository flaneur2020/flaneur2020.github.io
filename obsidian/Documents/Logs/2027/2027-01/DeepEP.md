- EP 有一个 chaotic 的通信 pattern，与一般的集合通信中，每个 GPU 发送、接受同样数量的数据不同；
- 通信的对端，取决于 GPU 计算的结果，这是无法提前预知的；而每个 token 只有几 kb 的通信量，而 Expert load imbalance 很容易摧毁训练和 serving 的效率；
- 在 25 年 2 月之前，社区里对怎样做到高效的 Expert 通信还缺少一些认识；
- 随着 DeepSeek 发布 DeepEP（V1） ，优雅地通过 GPU 发起的 IBGDA 通信解决了这个问题；
- DeepEP 现在几乎是 expert 通信的默认的开源解决方案，可能也是最高效的做法；

## DeepEP V1

- 在 EP 中，每层 MoE 会产生两轮 AllToAll 通信，称作 dispatch 和 combine；这个 AllToAll 与常规的集合通信不同在于，router 决定每个 GPU 给谁发，不同的目标可能得到不同的 token 数量；
	- Dispatch: A0 sends `x` to the GPUs holding the three experts.
	- Combine: A0 needs the weighted sum `s₁ + s₂ + s₃`, where `sᵢ = wᵢ × Eᵢ(x)` and `wᵢ` is the weight the router assigns to expert `Eᵢ`.
- A0 需要通过 RDMA 发送 `x` 几次？DeepEP v1 会基于 batch size，给两种不同的解答；
- High Throughput Mode
	- 对于训练和推理的 prefiling，我们通常每个 GPU 有数千 tokens，很容易跑满 NIC；
	- NVLink 比 RDMA 有更高的带宽，因此我们可以节省 RDMA 带宽，通过发送 `x` 到服务器 B 一次，然后通过 NVLink 复制一把；
	- DeepEP 的 HT 模式，会在服务器和 GPU 级别，利用局部性；
		- Dispatch：A0 将 `x` 发送给 B0，对面服务器上同 index 的 GPU；B0 将拷贝转发给 B1 和 B2；B1 里面的两个专家，可以共享同一个数据 buffer；
		- Expert Computation：B1 计算出两个 expert output，应用 routing weights，本地将它们加在一起（s1 + s2）；
		- Combine：B1 和 B2 通过 nvlink 发送 s1 + s2 和 s3，到本机的 B0；B0 将它们加一起，通过 RDMA 发给 A0 一次；
	- RDMA 和 nvlink 都需要某种 traffic control，A0 可能会填充 B0 的 rdma buffer，而 B0 仍转发 token 给 B1 和 B2；写入方绝不能覆盖尚未读完的数据；为此，需要两侧各维护一个单调指针，并把两侧约束住；
- Low Latency Mode
	- 在比较小的 batch 上，这么 B0 再 forward 给 B1，还不如直接用 RDMA 发一波 x 的拷贝到所有的目标卡上；
	- ![[Pasted image 20270101175705.png]]
	- B1 怎么知道来自 A0 的 token 都到了？用了一个 small trick 来区分 no token 和 still waiting：
		- Sender：在发送 n 个 token 给专家后，A0 发送一个 RDMA atomic add `-(n+1)` 到每个专家给 A0 的 counter 上；所有 counter 都从零开始；write 和 atomic add 操作在一个 QP 下是有序的；
		- Receiver：B1 poll 这个 counter，0 表示在等待，-1 表示 A0 对这个 expert 没有 token，-2 表示一个 token 已经到了；B1 随后 pack 这个 received tokens 从不同的 GPU 汇总起来；
	- 在 combine 阶段，三个专家的 output 都直接传回 A0；在 A0 上执行 sum；
