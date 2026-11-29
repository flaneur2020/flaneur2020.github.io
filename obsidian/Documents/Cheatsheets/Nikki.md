
好像 openwrt 下 /etc/config/fstab 不好使。

```
cat > /etc/init.d/nikki-run <<'EOF'
#!/bin/sh /etc/rc.common
# 把 nikki 的运行目录挂到 tmpfs，避免 overlay 被 UI/GeoX 数据撑爆

START=98
STOP=90

RUN_DIR=/etc/nikki/run
SIZE=64m               # 按内存调整：64M/32M，注意 /tmp 已占最多 50% RAM

is_mounted() {
	grep -qs " $1 tmpfs " /proc/mounts
}

start() {
	is_mounted "$RUN_DIR" && return 0
	mkdir -p "$RUN_DIR"
	mount -t tmpfs -o rw,nosuid,nodev,noatime,mode=0755,size=$SIZE tmpfs "$RUN_DIR" || {
		logger -t nikki-run "mount tmpfs on $RUN_DIR failed"
		return 1
	}
	return 0
}

stop() {
	: # 卸载交给重启；手动 umount 时先停 nikki
}
EOF

chmod +x /etc/init.d/nikki-run
/etc/init.d/nikki-run enable

```