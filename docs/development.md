# 开发与维护

[English](development.en.md)

默认不需要 adapter。本仓目前只提供版本身份、官方验证工具和示例，没有 module_patches 注册。通用计算修回 Jittor；Torch 公共语义修回 compat；只有最小复现确认库私有需求后才增加 adapter。主仓旧 nightly 的 TRL 0.21.0 仅为依赖，不能继承为当前验收。

升级时先固定官方 tag/完整 SHA，保留许可证与原始文件，重算 lock/catalog，审查测试/示例目标变化后刷新支持表。已有通过条目的来源变化会阻断更新，需显式复查证据；新能力默认未验证。

```bash
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
python -m build --outdir "$STATE/dist"
python tools/check_package.py "$STATE/dist"
```

wheel 只含版本身份，sdist 保留文档/原件/工具；使用工具请克隆本仓。CI 不跑 JIT 或下载模型。
