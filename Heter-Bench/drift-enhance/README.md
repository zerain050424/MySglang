# drift-enhance：三轴正交加强版构成漂移实验

本目录对 `drift3` 做针对性加强，在一场动态漂移仿真中同时检验 **频率（P1）× 尾延迟（P2）× 近期性与漂移恢复（P3）**，全程复用现有 `Heter-Bench/mixexp/scripts/sim/drift3_run.py` 仿真引擎（零重写）。

## 一、 三相位加强设计

时间轴沿用 `warmup 300s → P1 1200s → P2 1200s → P3 1200s → cooldown 300s`（支持 `bg_05` / `bg_10` / `bg_20` 三档背景冲刷）：

| 相位 | 主导负载（55%） | 加强设计 | 卡死的基线 |
|---|---|---|---|
| **P1** | `struct` | `K=150` 条互斥 2k 前缀模板 + Zipf($\alpha=1.0$) 访问（工作集 `300k = 1.5× cap`） | `LRU` / `FIFO` / `Chain-LRU` |
| **P2** | `chat + warm_chat` | 50% 真实 `ShareGPT` + 50% `warm_chat`（8 轮私有长链 `1.5k→12k`、45s 空窗） | `LRU` / `S3-FIFO`（整链剥穿）；`LFU` / `SLRU`（P1 僵尸饿死 P2） |
| **P3** | `agentic` | 高频短间隔多步工具调用 + `trans` 背景冲刷 | 检验跨相位释放与近期性恢复 |

## 二、 服务器一键运行

```bash
# 全量三档（bg_05, bg_10, bg_20）+ 逆序对照 + 8 臂
PYTHON_BIN=python3 bash Heter-Bench/drift-enhance/run_all.sh

# 仅跑中等背景 bg_10 快速验证
BGS=bg_10 PYTHON_BIN=python3 bash Heter-Bench/drift-enhance/run_all.sh
```

输出报告位于 `Heter-Bench/drift-enhance/result/report.md`（含 4 条 Gate 自动自检）。
