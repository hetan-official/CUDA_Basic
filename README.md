# CUDA.Wiki —— CUDA 百科全书 · 性能优化宝典 · 十万个为什么

> 一句话定位：**一本写给 CUDA 工程师的"十万个为什么"**——把项目里踩过的坑、刨过的根、测出的数，沉淀成可检索、可复现、可续写的工具书。
>
> 我们的信条：**没有玄学，只有没刨到根的延迟。**

---

## 1. 这个仓库是什么

CUDA.Wiki 是一份面向 CUDA / GPU 开发者的**工具书式知识库**——不是教程合集，也不是源码库。它回答的是工程实践中真正会问出口的问题：

- 为什么 kernel launch 有时 3 µs，有时却要 3 ms？
- 为什么 local memory 一大，launch 就慢得离谱？
- nsys 里那根 `ioctl` 到底在干什么？
- 这一版 kernel 究竟慢在访存、调度，还是指令？

每个问题都来自**真实项目 / 真实实践**，配原理剖析、profiling 证据与可落地的解决方案。

### 三条主线

| 主线 | 关注什么 | 典型问题 |
| --- | --- | --- |
| **基础辨析与原理** | CUDA 概念厘清、机制与原理 | `cudaLimitStackSize` 与 local memory 到底是什么关系？ |
| **Profiling 技术与技巧** | 怎么测、怎么读、怎么看 | nsys 的 Local Memory 统计为什么"不准"？ |
| **Performance 方方面面** | 怎么定位慢、怎么优化快 | launch 开销、访存带宽、占用率、并发调度…… |

### 内容来源与形态

- **问题驱动**：以真实遇到的问题为起点，而非按书本目录罗列。
- **结论先行**：先给判据与结论，再展开原理，最后落到操作。
- **可复现**：尽量给出测量代码、命令与判读方法。
- **持续进化**：欢迎把实践中的见闻与思考沉淀进来，一起写这本"十万个为什么"。

---

## 2. 目录导航

```
CUDA.Wiki/
├── README.md                        ← 本文件
├── Performance/                     # 性能优化：定位慢、解决慢
│   └── KernelLaunch/                # kernel launch 专题
│       └── Q1-kernel launch cost too much time.md
│                                    # Q1：Kernel Launch 耗时异常高
└── Profiling/                       # Profiling 技术与技巧（规划中）
```

### 现有文章

| 编号 | 主题 | 一句话摘要 | 位置 |
| --- | --- | --- | --- |
| Q1 | Kernel Launch 耗时异常高 | launch 开销的判据、原理、因素与解决；重点剖析 local memory 超过 `cudaLimitStackSize` 导致 launch 异常慢 | `Performance/KernelLaunch/Q1-kernel launch cost too much time.md` |

> 编号约定：按主题子目录内 `Q1/Q2/Q3…` 递增，与问题数量无关，只保证**检索友好**。

---

## 3. 规划中的主题（Roadmap）

按主线分类，欢迎认领与补充：

- **Kernel Launch**
  - 模块加载：`CUDA_MODULE_LOADING` EAGER/LAZY 深入
  - CUDA Graphs 的适用边界与实测
  - WDDM vs TCC 的 launch 延迟差异
- **内存与带宽**
  - global / shared / local / constant 的取舍
  - 合并访存（coalescing）与 bank conflict
  - Unified Memory 的页迁移
- **Profiling**
  - nsys timeline 读图指南（`os runtime libraries` / `ioctl` 排查）
  - ncu 关键 metric 速查
  - 常用计时方法的坑（事件计时 vs CPU 计时）
- **调度与并发**
  - stream / event / 多流重叠
  - occupancy 与 `__launch_bounds__`
  - 动态并行（Dynamic Parallelism）

---

## 4. 文章规范（写给贡献者）

1. **问题驱动，结论先行**：开头一句话说清"现象 + 正常 vs 异常的判据"。
2. **原理讲透，但不堆砌**：机制说清楚"为什么"；引用官方文档时给出**真实、已验证**的链接。
3. **数据说话**：能测就测，附测量方法（命令/代码）与判读方法。
4. **客观专业，可风趣不情绪化**：以技术专家的口吻表达，避免"崩溃 / 爆炸 / 玄学"式的夸张措辞。
5. **保持可检索**：标题与摘要包含关键词，文件名用 `Q<N>-主题.md`。

### 推荐的单篇结构

```
标题（含关键词） → 摘要 / 关键词 → 结论先行（TL;DR）
→ 正常 vs 异常判据 → 原理剖析 → 常见因素 → 解决方案
→ 诊断清单 → FAQ → 参考资料（已验证链接）
```

---

## 5. 如何参与

- **发现问题**：项目或实践中遇到值得沉淀的坑，开 Issue 或直接按规范提 PR。
- **纠正错误**：目标始终是"客观、经得起验证"，欢迎指出错误并给出证据。
- **分享见闻**：同一问题在不同硬件 / 驱动 / 场景下的表现差异，都是宝贵的一手资料。

> 一起把这本"十万个为什么"越写越厚、越写越准。

---

## 6. 许可与声明

- 本仓库以 **Apache License 2.0** 授权，完整条款见 [LICENSE](./LICENSE)。
- 内容以实践经验与官方文档为准，尽量附可验证来源；引用外部内容请注明出处。
- 文中的数字（延迟、带宽、开销等）多为特定硬件 / 驱动 / 场景下的实测值，**不代表通用结论**，请以自己环境复测为准。
