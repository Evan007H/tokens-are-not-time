---
name: A100 运行请求
about: 请组长在 A100 上运行实验（流程见 docs/final_plan_zh.md §6.3）
title: "[Run] 模块 X：简述"
labels: run-request
---

**模块和子问题**：例如 B1

**分支和 commit**：

**配置文件**：`configs/final_<主题>.yaml`

**完整命令**（GPU 编号由组长填写）：

```bash
python scripts/run_suite.py configs/final_<主题>.yaml --gpu <N> --repeat 3 --skip-existing
```

**运行次数和预计 A100 时间**：例如 12 次 × 约 8 分钟 ≈ 1.6 小时（参考 `docs/final_plan_zh.md` §6.4）

**smoke 测试**：

- [ ] 我已在自己的 GPU 上跑过 `--n-questions 3`（下面贴输出的最后几行）
- [ ] 我没有 GPU，请组长先跑 smoke

**跑完要检查什么**：例如 GSM8K 准确率应在 0.88–0.95 之间；dense MAD T1 的每题 GPU 秒应接近期中数值

**优先级**：P0（报告的核心结论）/ P1（模块必做项）/ P2（加分项）
