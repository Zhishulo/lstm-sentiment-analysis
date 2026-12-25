# LSTM Sentiment Analysis

**LSTM 情感分析实验 | Sentiment140 with LSTM vs Improved BiLSTM**

基于 Sentiment140（160 万条 Twitter 推文）的 LSTM 情感二分类实验，系统诊断原始 LSTM 无法学习的问题（准确率 50%），并从代码 Bug 修复、架构升级（BiLSTM + 最大池化 + 深层分类器）、正则化与训练策略三个层面完成改良，最终将测试准确率从 50.00% 提升至 **79.61%**。

A systematic LSTM sentiment-classification study on Sentiment140 (1.6M tweets): diagnose why the original LSTM fails (50% accuracy), then fix code bugs, upgrade the architecture (BiLSTM + max pooling + deep classifier), and add regularization/training strategies — raising test accuracy from 50.00% to **79.61%**.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

---

## 核心内容 | Highlights

- **问题诊断**：原始 LSTM 损失恒定在 0.6931（随机猜测），定位到损失累计 Bug（`/=` 误用）与架构/训练缺陷
- **改良方案**：GloVe 预训练词向量 + 2 层双向 LSTM + 最大池化 + 深层分类器 + Dropout + 梯度裁剪 + 学习率调度 + 早停
- **对比实验**：原始 LSTM vs 改良 BiLSTM 的准确率、损失、参数量、训练效率全维度对比
- **完整报告**：[experiment_report.md](experiment_report.md) 包含逐 epoch 训练数据与可视化分析

## 快速开始 | Quick Start

```bash
pip install -r requirements.txt
```

### 数据准备

脚本从 `data/` 目录读取以下文件（需自行下载）：

- `data/training.1600000.processed.noemoticon.csv`：[Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) 原始数据集
- `data/train-processed.csv`：预处理后的训练数据（首次运行自动生成）
- `data/glove.6B.300d.txt`：[GloVe 6B 300d](https://nlp.stanford.edu/projects/glove/) 预训练词向量（约 800MB）

### 运行

```bash
python improved_lstm_sentiment.py
```

训练与图表产物输出到 `results/` 目录。

## 项目结构 | Project Structure

```
├── improved_lstm_sentiment.py   # 主实验脚本（原始 vs 改良对比）
├── experiment_report.md         # 完整实验报告（含逐 epoch 数据）
├── results/
│   ├── training_curves_comparison.png    # 训练曲线对比
│   ├── learning_rate_comparison.png      # 学习率变化对比
│   ├── model_structure_comparison.png    # 模型结构对比
│   ├── performance_comparison_bar.png    # 综合性能柱状图
│   ├── original_lstm_history.json        # 原始 LSTM 训练历史
│   └── improved_lstm_history.json        # 改良 LSTM 训练历史
└── requirements.txt
```

## 实验结果 | Results

| 指标 | 原始 LSTM | 改良 BiLSTM | 提升 |
|------|:---------:|:-----------:|:----:|
| 测试准确率 | 50.00% | **79.61%** | +29.61% |
| 测试损失 | 0.6932 | 0.4844 | -0.2088 |
| 最高验证准确率 | 50.00% | 80.05% | +30.05% |

> 注：模型权重（`.pt`）体积较大未入库，训练脚本可自行复现。

## 开源协议 | License

本项目基于 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE) 发布。
