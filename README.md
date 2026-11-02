# Jittor TRL

[English](README.en.md) · [使用文档](docs/index.md)

围绕固定版本的 **TRL**，提供 **Jittor + jittor-compat** 的官方测试、能力验收与常用任务工具，保持官方 trainer API。目前尚未确认需要库私有运行补丁。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| TRL | 0.29.1 |
| Transformers | 4.56.2 |
| Accelerate / Datasets / NumPy | 1.10.1 / 5.0.1 / 2.2.6 |
| Jittor / jittor-compat | 2.0.2 |
| jittor-trl | 2.0.0.dev1 |

候选端数值与硬件验收仍待完成。工具检查与原生参考执行不授予 Jittor 支持；见[功能与芯片支持](docs/support.md)。

## 开始使用

1. [安装固定依赖并启用前端](docs/quickstart.md)。
2. [参考固定版本官方 API 与教程](docs/upstream-guide.md)。
3. [测量常用官方工具算子](docs/benchmarks.md)。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装与使用 | [安装与使用](docs/quickstart.md) |
| 功能与芯片支持 | [功能与芯片支持](docs/support.md) |
| 运行测试与查看验收 | [测试与验证](docs/testing.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 开发与维护 | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_trl/     版本身份，无空 adapter 注册
upstream/       固定官方原件与来源校验
tests/          本仓工具负向测试
examples/       最小官方 API 示例
support/        能力范围、证据及模板
tools/          验证、测速和维护工具
docs/           使用者与维护者文档
```

每个下游项目独立维护一个仓库；通用计算修回 Jittor，Torch 公共语义修回 compat。其他集成可以参考目录与维护方式，支持结论必须由各自测试产生。

[许可证](LICENSE.txt) · [官方 TRL](https://github.com/huggingface/trl)
