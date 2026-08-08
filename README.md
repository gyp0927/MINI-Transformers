# MINI-Transformers

从零手写 Transformer —— 逐模块实现《Attention Is All You Need》架构。

## 📦 模块拆解（dm01 → dm09 渐进式实现）

| 文件 | 模块 | 说明 |
|------|------|------|
| `dm01_input.py` | Embedding + PositionalEncoding | 词嵌入 + 位置编码 |
| `dm02_encoder_element.py` | MultiHeadAttention / FeedForward | 多头注意力 + 前馈网络 |
| `dm03_encoder_sublayer.py` | SublayerConnection | 残差连接 + LayerNorm |
| `dm04_encoder_layer.py` | EncoderLayer | 单层 Encoder |
| `dm05_encoder.py` | Encoder | 6 层 Encoder 堆叠 |
| `dm06_decoder_layer.py` | DecoderLayer | 带掩码自注意力 + 交叉注意力 |
| `dm07_decoder.py` | Decoder | 6 层 Decoder 堆叠 |
| `dm08_output.py` | Generator | 输出投影 + Softmax |
| `dm09_transformer.py` | Transformer | 完整组装 + 推理演示 |

## 🧠 架构对应关系

```
Transformer
 ├── Encoder × 6 (dm05)
 │    └── EncoderLayer (dm04)
 │         ├── SublayerConnection (dm03)
 │         │    ├── MultiHeadAttention (dm02)
 │         │    └── FeedForward (dm02)
 │         └── 残差 + LayerNorm
 └── Decoder × 6 (dm07)
      └── DecoderLayer (dm06)
           ├── 掩码多头自注意力
           ├── 交叉注意力（Encoder 输出）
           └── FeedForward
```

## ⚙️ 关键配置

| 参数 | 值 |
|------|-----|
| d_model | 512 |
| 头数 | 8 |
| FeedForward | 2048 |
| Encoder/Decoder 层数 | 6 |
| Dropout | 0.2 |
| 位置编码 | 正弦周期函数 |

## 🚀 运行

```bash
# 按顺序学习各模块
python dm01_input.py
python dm02_encoder_element.py
# ... 依次类推

# 完整模型
python dm09_transformer.py
```

## 💡 学习路线

1. **dm01** — 输入处理：Embedding 把词转向量，位置编码注入顺序信息
2. **dm02** — 核心计算：Q/K/V 注意力 + FFN
3. **dm03** — 工程细节：残差连接解决梯度消失，LayerNorm 稳定训练
4. **dm04-dm05** — Encoder 从单层到堆叠
5. **dm06-dm07** — Decoder 的掩码技巧（防未来信息泄漏）
6. **dm08-dm09** — 组装完整模型并跑通推理
