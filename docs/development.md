# 开发与维护

[English](development.en.md)

本仓提供版本身份、受源码约束的最小适配层、官方验证工具和示例。通用计算修回 Jittor；Torch 公共语义修回 compat；只有最小复现确认库私有需求后才增加 adapter。

升级时先固定官方 tag/完整 SHA，保留许可证与原始文件，重算 lock/catalog，审查测试/示例目标变化后刷新支持表。已有通过条目的来源变化会阻断更新，需显式复查证据；新能力默认未验证。

```bash
python -m pip install -r requirements/host.txt
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
python -m build --outdir "$STATE/dist"
python tools/check_package.py "$STATE/dist"
```

wheel 仅含版本身份与受源码约束的最小适配层，sdist 保留文档/原件/工具；使用工具请克隆本仓。CI 不跑 JIT 或下载模型。

发现范围包括可执行 Python 入口、shell 启动脚本与含代码单元的 notebook，统一归入官方任务目录。纯注释的迁移占位文件不列为任务。
