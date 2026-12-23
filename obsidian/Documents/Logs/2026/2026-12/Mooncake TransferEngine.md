## 概念

- 每个本地 NIC 对应一个 RDMA Context 和 WorkerPool，同一个 buffer 在每个 NIC 上注册一个 MR（Memory Region），每次传输，需要本地的 lkey 和远端的 rkey；
- 每个 `(local_nic, remote_nic)` 路径称作一个 Rail，是熔断和调度的基本单位；每个 Rail 的 QP 是 lazy 创建的；
- Slice：较大的请求，会拆分为多个 Slice，每个 slice 会独立选择 shard 队列、per-rail 的队列、Endpoint；如果发送失败，会重选 rail 重新入对；

![[Screenshot 2026-12-23 at 14.56.43.png]]

## 重试

|               |                                                                |                                             |
| ------------- | -------------------------------------------------------------- | ------------------------------------------- |
| L0 硬件重试       | RC QP 重传（`send_retry_count` 等）                                 | 网卡自动重传                                      |
| L1 Slice 重路由  | WC 失败（非 `WR_FLUSH_ERR`）或建连失败                                   | 重选 rail 重入队                                 |
| L2 Rail 暂停    | 同一 rail 错误数 ≥ 5                                                | 暂停 30s（可配），选路/提交都跳过，到期恢复                    |
| L3 Context 隔离 | 异步事件（PORT_ERR/DEVICE_FATAL/CQ_ERR/QP_FATAL 等）或连续 32 次全 rail 失败 | Context inactive、断所有 Endpoint、队列 slice 快速失败 |
