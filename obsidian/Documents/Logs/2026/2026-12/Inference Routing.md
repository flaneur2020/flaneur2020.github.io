
decode 的流量是弹性的，continuous batching 会让 batch 随着流量自动适应，遇到突发流量只是沿曲线移动；

![[Pasted image 20261206191022.png]]

prefill 的流量是非弹性的，跑满吞吐，突发流量就会排队、ttft 爆炸；

![[Pasted image 20261206191040.png]]

DeepInfer 用的 DPA+EP("DEP") 但有路由不均问题。

Wide EP 是 >500B MoE 在大域(如 NVL72)上的主流用法

## Local routing and KV cache systems

> - **Least-load.** Route requests according to the engine with the current least-load measurement, by concurrency, KV cache, or some weighted mix. This is good except can cause “herd behavior” with many engines – a cold engine can suddenly get all the requests and become very hot. Use [power of two choices](https://www.eecs.harvard.edu/~michaelm/postscripts/handbook2001.pdf) to avoid this. If you have 1000 requests to 20 engines, power-of-two gives a range of [48, 51] concurrency.

## KV cache systems

> [Cache-aware](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide#load-balancing-policies) is a routing policy where the router keeps state of previous prompts and uses that to consistently route prompts with a shared prefix to the same engine. Typically this is done in-memory for ZDR compliance, and some routers will also use vLLM-style hash chains rather than storing the entire request’s content. 

调参的点：

1. sticky until saturated: 过载的阈值
2. 路由树大小：
3. 分配策略：如果请求不匹配任何 prefix，assign 给哪个 worker？
4. Workers join/leave：当 worker 加入、离开时，保证合适的 share of load 给这个 worker；

> _KV cache tiering_ ([HiCache](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/), [vLLM](https://vllm.ai/blog/2026-09-10-tiered-kv-offloading), [Mooncake](https://kvcache-ai.github.io/Mooncake/), [LMCache](https://github.com/lmcache/lmcache)). Cache-aware routing helps, but we’re still limited by GPU HBM to store all of the live sessions. What if the total amount of live sessions exceeds GPU HBM size? All inference engines have systems to offload storage of KV to different layers on the cache hierarchy. Generally “L1” refers to GPU HBM, “L2” refers to host DRAM, and “L3” refers to NVMe SSD / distributed filesystem.


![[Pasted image 20261206191727.png]]

DeepSeek 是这里最极端的，它将所有的 kvcache 放到 3FS，彻底不要 L1 和 L2，彻底不做 cache aware routing。

最近 vLLM 一个 blog 也在推跳过 L2 Cache 的一个方案。；按 SSD 的 P/E 寿命而非容量选型，命中率 93%→96%，prefill FLOPs 约减半。

LMCache 为 L3 加密(密钥 = HKDF(master key, salt))，但没默认做跨租户隔离，除非每个租户单独一个 key。

## Global Routing

规模扩大后，多个区域、多个加速器、地理延迟；

比如两个池都 100 req/s @ 30ms/token、都看起来健康。但有一个有 2x 余量，一个 3 分钟才能扩容。这时新增 20req/s 该给谁？

容量不是 QPS，而是在目标 TTFT/TPOT 下能承接多少这种流量：某池可能 decode 还有余量、prefill 队列却已接近 TTFT 起飞的拐点。

OpenRouter：把跨 provider 路由当作对抗性黑盒问题，用服务层级(fast/correct)、合规约束(ZDR、欧洲治理)与历史指标合成加权 "routing cost"(错误率也折入其中)，达标者拿大头、其余按指数衰减分配自然得到类 GMSR 效果。

