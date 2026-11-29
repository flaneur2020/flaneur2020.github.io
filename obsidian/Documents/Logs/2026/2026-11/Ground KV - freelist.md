boltdb、lmdb 中，在 commit 之后，随着新树的更新释放掉的页，不能即时地释放，因为还有 MVCC 的 reader 事务存在，还可能引用着这些页。

freelist 的设计就要考虑到，这些还被引用的页，不能被重新分配除去。

这些活跃的 reader 事务都有自己的 txid，所以比较直观的做法就是，跟踪这些事务里最小的 txid，只有小于这个 txid 的页面才可以释放掉。

```
releaseBound = min(max(0, txid - 1),  minActiveReaderTxID)
```

这个跟踪的机制大约是：

- 在新版本移除页面时，先加入到 pending 列表中，在 pending 列表中的页面，仍有可能被其他事务引用着；
- 当确定一个页面不会被 on disk meta 和所有的 reader 访问之后，就可以回收到 free pool 中；

磁盘上 meta.FreeList 对应一个摊平的数组，装在 PageFlagFreeList 页面中。这组页面组成一个列表。

磁盘上 FreeList 的内容不代表这个页面立即可用，而是指的加入回收列表中的页面。每次 CoW，被复制到的页面就会加入到这个 FreeList 中。

每次写入，除了数据页，FreeList 页也要跟随着写入。FreeList 页的生命周期和数据页一致，在写入中被复制更新的 FreeList 页面，也会假如到新的 FreeList 页面中。

最终的效果上，FreeList 机制会使存储的数据接近成为一个环形复用的形状。