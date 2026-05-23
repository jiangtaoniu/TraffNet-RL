# TraffNet-RL: 基于异构图模型强化学习的多路口交通信号控制

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-ee4c2c)](https://pytorch.org/)
[![DGL](https://img.shields.io/badge/DGL-2.2.1-green)](https://www.dgl.ai/)
[![SUMO](https://img.shields.io/badge/Simulator-SUMO-blueviolet)](https://eclipse.dev/sumo/)

[Read this in English](README.md)

> **基于异构图模型强化学习的多路口交通信号控制** (Heterogeneous Graph-based Model-Based Reinforcement Learning for Multi-Intersection Traffic Signal Control)

这是论文 **"Heterogeneous Graph-based Model-Based Reinforcement Learning for Multi-Intersection Traffic Signal Control"** 的官方实现代码库。

## 📖 简介

在大规模城市路网中，交通信号控制 (TSC) 面临许多挑战，如样本效率低、泛化困难以及显式通信导致的可扩展性问题。为了应对这些挑战，我们提出了一种名为 **TraffNet-RL** 的新型**基于模型的强化学习 (MBRL)** 范式。

本框架的核心贡献包括：

- **🌍 TraffNet-TSC 世界模型**：这是一个专门的异构图神经网络，显式地对多尺度物理拓扑 (**OD $\to$ 路径 $\to$ 路段 $\to$ 信号灯**) 进行建模，并作为一个高保真度的可微分模拟器。
- **🔮 前瞻性 H-步 推演 (Prospective H-Step Rollout)**：我们引入了一种利用世界模型进行 $H$ 步前向推演的规划机制。该机制通过预测的等待时间减少量生成长期累积奖励信号，从而克服了短视决策的缺陷。
- **🔗 隐式协调**：通过将全局图特征提炼为上下文感知的潜在状态，该框架实现了**集中式训练与分布式执行 (CTDE)**，从而在无需运行时显式通信的情况下实现高效的多智能体协调。
- **⚖️ 动态损失平衡**：引入指数移动平均 (EMA) 技术动态平衡多任务学习目标（交通流量与等待时间预测），确保模型收敛的稳定性。

---

## 🧠 方法论

TraffNet-RL 的架构将图表示学习与时序预测深度融合。本框架包含四个紧密耦合的模块，它们处理从微观特征提取到宏观决策制定的各类信息。

![TraffNet-RL Architecture](figures/model_architecture.png)

### 🔍 模块详情

1.  **路径内编码 (Inner Path)**：
    * **机制**：利用 **Bi-GRU** 对路径内的路段和信号灯序列进行编码。
    * **作用**：捕获交通波的下游传播和上游背压效应，生成综合的路径嵌入。

2.  **图注意力网络 (GAT)**：
    * **机制**：在 OD-路径子图上部署**图注意力网络**。
    * **作用**：对路径之间的竞争与合作关系进行建模。注意力机制结合全局需求 (OD) 上下文动态地优化路径特征。

3.  **异构聚合与状态生成 (OTL & DTL)**：
    * **分层聚合**：实现一个具有物理意义的聚合流向：**路径 $\to$ 路段** (以预测流量为权重) $\to$ **信号灯** (按入口方向聚合)。
    * **DTL (动态交通灯)**：将聚合后的空间特征与历史时序信息结合，生成高度凝练的潜在状态 $z_t$。
    * **核心价值**：$z_t$ 隐式编码了全局上下文，成为了隐式协调的基础。

4.  **Actor-Critic (基于模型的策略优化)**：
    * **Actor $\pi_\theta$**: 基于带有**无效动作掩码 (Invalid Action Mask)** 的 $z_t$ 做出决策以确保安全。
    * **MBRL 更新**: 不直接使用含有噪音的环境奖励，而是使用由世界模型生成的“想象”轨迹 ($z_t \to \hat{z}_{t+1} \dots \to \hat{z}_{t+H}$) 得出的长期价值估计来优化策略。

---

## 🛠️ 环境安装

本项目基于 **Python 3.11** 构建，核心依赖项为 **PyTorch 2.1.0** 和 **DGL 2.2.1**。

**请严格遵循以下详细安装指南来配置您的环境：**

👉 **[点击此处查看详细安装指南](install_zh.md)**

您也可以在本地以可编辑模式安装该 Python 包：
```bash
pip install -e .
```

> **⚠️ 注意**: 请根据您的硬件情况 (NVIDIA GPU 或纯 CPU) 选择对应的安装命令，以避免 CUDA 版本不匹配的问题。

---

## 📂 数据准备

在训练之前，您需要基于 SUMO 仿真生成拓扑和交通流需求数据。

### 步骤 1: 构建网络与 OD 需求

相关脚本位于 `tools/` 目录中。您可以使用提供的脚本重构拓扑（包括扩展车道、修复转向逻辑、修正信号灯相位）并生成交通流量数据。

### 步骤 2: 生成图数据

运行初始仿真工作流，以将基于 SUMO 的流转换为适用于图神经网络的输入格式。

-----

## ⚡ 快速开始

对于并行运行与自动化，我们提供了一个主入口点。您可以执行整个管道以提取特征、运行预训练任务，并进而训练强化学习 Actor。

```bash
python scripts/run_sumo_simulation.py
# 或使用提供的其它脚本开始您的流程，例如：
# python scripts/train_model.py
# python scripts/train_actor.py
```

-----

## 📝 引用

如果本研究对您的工作有帮助，请考虑引用我们的论文：

```bibtex
@inproceedings{TraffNetRL2025,
  title={Heterogeneous Graph-based Model-Based Reinforcement Learning for Multi-Intersection Traffic Signal Control},
  author={JiangTao Niu and Xianglan Gao and Xu Zong},
  booktitle={Proceedings of the [Conference Name]},
  year={2025}
}
```

## 📧 联系方式

如有任何问题，请随时提出 Issue 或联系作者。
