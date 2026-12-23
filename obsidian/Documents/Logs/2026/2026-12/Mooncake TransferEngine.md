## 概念

- 每个本地 NIC 对应一个 RDMA Context 和 WorkerPool，同一个 buffer 在每个 NIC 上注册一个 MR（Memory Region），每次传输，需要本地的 lkey 和远端的 rkey；
- 每个 `(local_nic, remote_nic)` 路径称作一个 Rail，是熔断和调度的基本单位；每个 Rail 的 QP 是 lazy 创建的；
- Slice：较大的请求，会拆分为多个 Slice，每个 slice 会独立选择 shard 队列、per-rail 的队列、Endpoint；如果发送失败，会重选 rail 重新入对；
- 