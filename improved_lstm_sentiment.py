# ==============================================================================
# LSTM情感分析 - 原始模型与改良模型对比实验
# ==============================================================================
# 【项目简介】
# 这个程序用LSTM（长短期记忆网络）来做"情感分析"任务：
#   输入一条Twitter推文 → 模型判断它是"正面"还是"负面"的
#
# 【数据集】Sentiment140 —— 160万条Twitter推文，标签为0(负面)或4(正面)
#
# 【实验目标】
# 对比"原始LSTM模型"和"改良LSTM模型"的性能差异
# 改良要点: 双向LSTM + 多层结构 + Dropout正则化 + 预训练GloVe词向量
#           + 梯度裁剪 + 学习率调度 + 早停机制 + 修复原始代码Bug
# ==============================================================================


# ======================== 第0步：导入工具包 ========================
# 这些import语句就是在"引入工具"，类似于做菜前先把锅碗瓢盆摆出来

import warnings
warnings.filterwarnings("ignore")  # 忽略警告信息，让输出更干净

import os          # 操作系统接口：用来创建文件夹、拼接文件路径等
import time        # 计时器：记录每个epoch训练花了多少秒
import json        # JSON读写：把训练结果保存成JSON文件，方便后续分析
import pandas as pd  # 数据处理库：用来读取CSV文件、处理表格数据
import numpy as np   # 数值计算库：用来做矩阵运算、生成随机数等
import matplotlib.pyplot as plt  # 绑图库：画训练曲线、柱状图等
from collections import Counter  # 计数器：统计每个单词出现了多少次

import torch           # PyTorch核心库：深度学习框架
import torch.nn as nn  # 神经网络模块：包含了各种层（Embedding、LSTM、Linear等）
from torch import optim  # 优化器模块：包含了Adam、SGD等优化算法
from torch.utils.data import Dataset, DataLoader  # 数据加载工具

# 设置matplotlib的中文字体（否则图表中的中文会显示为方块）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 让负号正常显示


# ======================== 全局配置 ========================
# 这里定义了整个程序用到的所有"超参数"（就是需要人工设定的参数）
# 如果想调整实验，改这里就行，不用到处找

# 【设备选择】如果有NVIDIA显卡(GPU)就用GPU加速，否则用CPU
# GPU训练速度快10-50倍，但需要安装CUDA版本的PyTorch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {DEVICE}")

# 超参数配置字典
CONFIG = {
    'vocab_size': 20000,       # 词汇表大小：只保留出现频率最高的2万个单词
    'embedding_dim': 300,      # 词嵌入维度：每个单词用多长的向量表示（300维，与GloVe一致）
    'max_seq_len': 50,         # 最大序列长度：每条推文最多保留50个单词，多的截断，少的补0
    'batch_size': 128,         # 批大小：每次同时处理128条推文（CPU运行适当减小）
    'epochs': 10,              # 训练轮数：把全部训练数据过10遍
    'learning_rate': 0.001,    # 初始学习率：模型参数每次更新的步长
    'max_samples': 200000,     # 最大使用样本数：CPU模式下只取20万条数据加速，设为None则用全部160万条
    'glove_path': './data/glove.6B.300d.txt',  # GloVe词向量文件路径
    'train_data_path': './data/train-processed.csv',  # 处理后的训练数据路径
    'raw_data_path': './data/training.1600000.processed.noemoticon.csv',  # 原始数据路径
    'output_dir': './results',  # 输出目录：所有结果（模型、图片、数据）都存这里
}

# 创建输出目录（如果已存在不会报错，exist_ok=True的意思就是"存在也OK"）
os.makedirs(CONFIG['output_dir'], exist_ok=True)


# ==============================================================================
# 第一部分：数据预处理
# ==============================================================================
# 【这一部分在做什么？】
# 原始数据是一条条推文文本，但神经网络只认识数字。
# 所以我们需要：
#   1. 把标签从 0/4 转成 0/1（负面0，正面1）
#   2. 把每条推文拆成单词，再根据词汇表转成数字索引
#   3. 让每条推文的长度一致（截断长的，补0给短的）
#   4. 划分训练集/验证集/测试集
# ==============================================================================


def prepare_train_data(raw_path, save_path):
    """
    读取原始数据，处理标签并保存为训练格式

    做了什么：原始CSV文件中，标签是0（负面）和4（正面），不方便直接用。
    这一步把4转成1，让标签变成标准的0/1二分类格式。

    Args:
        raw_path: 原始CSV文件的路径（160万条未处理的数据）
        save_path: 处理后的CSV保存路径
    """
    # 如果处理后的文件已经存在，就跳过，不用重复处理
    if os.path.exists(save_path):
        print(f"训练数据已存在: {save_path}")
        return

    print("正在处理原始数据...")
    # 读取原始CSV文件
    # encoding="ISO-8859-1"：因为推文里有特殊字符，用UTF-8会报错
    # engine='python'：用Python引擎解析（处理大文件更稳定）
    # header=None：告诉pandas这个CSV没有表头（第一行就是数据）
    dataset = pd.read_csv(raw_path, encoding="ISO-8859-1", engine='python', header=None)

    # 把第0列的标签（0或4）转换为"分类变量"
    # astype('category')：让pandas把这列当成"类别"而不是普通数字
    dataset['sentiment_category'] = dataset[0].astype('category')

    # cat.codes：把分类变量转成数字编码
    # pandas会自动把两个类别按字母序编码，0->0, 4->1
    # 这样标签就变成了0(负面)和1(正面)
    dataset['sentiment'] = dataset['sentiment_category'].cat.codes

    # 保存处理后的数据（不含表头和行号）
    dataset.to_csv(save_path, header=None, index=None)
    print(f"训练数据已保存: {save_path}")


def build_vocab(texts, max_size=20000):
    """
    根据文本构建词汇表

    做了什么：把所有推文中出现过的单词统计一遍，按出现频率从高到低排列，
    保留前max_size-2个（留2个位置给<pad>和<unk>）。
    然后给每个单词分配一个数字编号（索引）。

    为什么要做：神经网络不能直接处理文字，必须把单词变成数字。
    词汇表就是"单词→数字"的对照表。

    Args:
        texts: 文本列表，每个元素是一条推文的字符串
        max_size: 词汇表最大大小（默认2万）

    Returns:
        word2idx: 字典，{"单词": 索引号}，例如 {"happy": 37, "sad": 108}
        idx2word: 字典，{索引号: "单词"}，是word2idx的反转
    """
    # Counter：一个计数器，可以统计每个单词出现了多少次
    counter = Counter()
    for text in texts:
        # text.split()：把字符串按空格切分成单词列表
        # counter.update()：把这些单词的计数都+1
        counter.update(text.split())

    # 创建词汇表字典
    # 前2个位置是特殊标记：
    #   <pad>（索引0）：填充标记，用于把短句子补齐到相同长度
    #   <unk>（索引1）：未知词标记，词汇表里没有的词统一用这个代替
    word2idx = {'<pad>': 0, '<unk>': 1}

    # most_common(max_size - 2)：取出现频率最高的前(20000-2)=19998个词
    for word, _ in counter.most_common(max_size - 2):
        # len(word2idx)就是当前要分配的索引号（从2开始递增）
        word2idx[word] = len(word2idx)

    # 创建反转字典：索引→单词，方便以后把数字还原成文字
    idx2word = {idx: word for word, idx in word2idx.items()}
    return word2idx, idx2word


def load_glove_embeddings(glove_path, word2idx, embedding_dim=300):
    """
    加载GloVe预训练词向量并构建词嵌入矩阵

    【什么是GloVe？】
    GloVe（Global Vectors for Word Representation）是一种"预训练词向量"。
    简单说，有人已经在超大规模语料上训练好了"每个单词→300维向量"的映射，
    这些向量包含了丰富的语义信息（比如"国王-男人+女人≈女王"）。
    使用预训练词向量相当于"站在巨人肩膀上"——模型从一开始就理解词义，
    不需要从零开始学习。

    做了什么：
    1. 读取GloVe文件（每行格式："单词 0.123 0.456 ... 0.789"，共300个浮点数）
    2. 构建一个矩阵 embedding_matrix，行=词汇表大小，列=300
    3. 对于词汇表中的每个词，如果GloVe里有就用它的向量，没有就随机初始化

    Args:
        glove_path: GloVe文件路径
        word2idx: 词汇表映射（{"单词": 索引}）
        embedding_dim: 词向量维度（300维，与GloVe一致）

    Returns:
        embedding_matrix: 词嵌入矩阵，形状为(词汇表大小, 300)
                          每一行就是对应单词的300维向量
    """
    print("正在加载GloVe词向量...")
    glove_embeddings = {}  # 先用一个字典临时存储所有GloVe词向量

    # 检查GloVe文件是否存在
    if not os.path.exists(glove_path):
        print(f"警告: GloVe文件不存在({glove_path})，将使用随机初始化词向量")
        return None  # 返回None，后面会改为随机初始化

    # 逐行读取GloVe文件
    # 文件格式：每行是 "单词 数值1 数值2 ... 数值300"
    # 总共约40万行，对应40万个单词
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()       # 按空格切分
            word = values[0]            # 第一个元素是单词
            vector = np.asarray(values[1:], dtype='float32')  # 剩下的是300个浮点数
            if len(vector) == embedding_dim:  # 确保向量维度正确
                glove_embeddings[word] = vector

    # 构建嵌入矩阵：行为词汇表中的每个词，列为300维向量
    vocab_size = len(word2idx)
    embedding_matrix = np.zeros((vocab_size, embedding_dim))  # 初始化为全0

    # 遍历词汇表中的每个词
    found_count = 0  # 记录有多少个词在GloVe中找到了
    for word, idx in word2idx.items():
        if word in glove_embeddings:
            # 在GloVe中找到了这个词，直接用它的预训练向量
            embedding_matrix[idx] = glove_embeddings[word]
            found_count += 1
        elif word == '<pad>':
            # <pad>是填充标记，用全0向量（表示"没有信息"）
            embedding_matrix[idx] = np.zeros(embedding_dim)
        else:
            # GloVe中没有这个词（比如拼写错误的词、网络用语等）
            # 用随机向量初始化，scale=0.6表示标准差为0.6的正态分布
            embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))

    # 打印覆盖率信息
    print(f"GloVe词向量加载完成: {found_count}/{vocab_size} 个词找到了预训练向量 "
          f"({100*found_count/vocab_size:.1f}%)")
    return embedding_matrix


# ======================== 自定义数据集类 ========================

class SentimentDataset(Dataset):
    """
    情感分析数据集（继承自PyTorch的Dataset类）

    【为什么需要这个类？】
    PyTorch要求数据必须包装成Dataset类，才能用DataLoader高效地批量加载。
    这个类负责：
    - 在__getitem__中把"文本字符串"转成"数字索引序列"
    - 对过长的句子截断，对过短的句子补0
    - 把标签也转成PyTorch张量

    可以把这个类想象成一个"数据转换器"：
    输入："I love this movie" + 标签1
    输出：[24, 587, 12, 890, 0, 0, ..., 0] + tensor(1)
    """

    def __init__(self, texts, labels, word2idx, max_seq_len=50):
        """
        初始化数据集

        Args:
            texts: 文本列表，如 ["I love this", "I hate that", ...]
            labels: 标签列表，如 [1, 0, ...]（1=正面, 0=负面）
            word2idx: 词汇表映射，如 {"I": 24, "love": 587, ...}
            max_seq_len: 最大序列长度（默认50个单词）
        """
        self.texts = texts           # 保存文本列表
        self.labels = labels         # 保存标签列表
        self.word2idx = word2idx     # 保存词汇表
        self.max_seq_len = max_seq_len  # 保存最大长度

    def __len__(self):
        """返回数据集大小（有多少条推文）"""
        return len(self.texts)

    def __getitem__(self, idx):
        """
        获取第idx条数据（DataLoader会自动调用这个方法）

        做了什么：
        1. 取出第idx条推文和标签
        2. 把推文拆成单词，每个单词查词汇表变成数字
        3. 如果推文超过50个词，截断；不到50个词，用0补齐
        4. 返回(数字序列, 标签)的元组
        """
        text = self.texts[idx]   # 取出第idx条推文
        label = self.labels[idx] # 取出对应标签

        # 第1步：把文本转成数字索引序列
        indices = []
        for word in text.split():          # 把推文按空格拆成单词
            if word in self.word2idx:      # 如果这个词在词汇表里
                indices.append(self.word2idx[word])  # 用它的索引号
            else:                          # 如果词不在词汇表里（低频词、拼写错误等）
                indices.append(self.word2idx['<unk>'])  # 用<unk>的索引1代替

        # 第2步：截断或填充，让所有序列长度一致
        if len(indices) > self.max_seq_len:
            # 超过50个词：只取前50个，后面的丢掉
            indices = indices[:self.max_seq_len]
        else:
            # 不到50个词：用<pad>(索引0)补齐到50
            # 例如：[3, 15, 8] → [3, 15, 8, 0, 0, 0, ..., 0]（共50个数字）
            indices = indices + [self.word2idx['<pad>']] * (self.max_seq_len - len(indices))

        # 返回PyTorch张量格式的数据
        # LongTensor：整数张量（索引号和标签都是整数）
        return torch.LongTensor(indices), torch.LongTensor([label])[0]


def collate_fn(batch):
    """
    自定义批处理函数（DataLoader会把多个__getitem__的结果拼成batch）

    做了什么：把一个batch中的数据按序列长度排序（从长到短）。
    为什么要排序：RNN/LSTM按序列处理数据，同一batch内长度相近时计算效率更高。
    虽然本代码中所有序列已统一为max_seq_len，排序对效率影响不大，
    但保留这个函数是为了兼容未来可能使用变长序列的场景。

    Args:
        batch: 一个列表，每个元素是(__getitem__返回的元组)

    Returns:
        texts: 形状为(batch_size, seq_len)的张量
        labels: 形状为(batch_size,)的张量
    """
    # 按序列长度降序排列
    batch.sort(key=lambda x: len(x[0]), reverse=True)
    # 解压：把所有texts放一起，所有labels放一起
    texts, labels = zip(*batch)
    # stack：把列表中的多个张量堆叠成一个张量
    texts = torch.stack(texts)    # (batch_size, seq_len)
    labels = torch.stack(labels)  # (batch_size,)
    return texts, labels


# ======================== 数据加载主函数 ========================

def load_data(config):
    """
    加载并划分数据集，构建词汇表和DataLoader

    这是数据预处理的"总指挥"函数，按顺序完成以下步骤：
    1. 处理原始数据（标签0/4 → 0/1）
    2. 读取处理后的数据
    3. 如果数据太多，采样一个子集
    4. 划分训练集/验证集/测试集
    5. 构建词汇表
    6. 加载GloVe词向量
    7. 创建DataLoader

    Args:
        config: 配置字典（包含文件路径、超参数等）

    Returns:
        train_loader: 训练集数据加载器
        val_loader: 验证集数据加载器
        test_loader: 测试集数据加载器
        word2idx: 单词→索引映射
        idx2word: 索引→单词映射
        embedding_matrix: GloVe词嵌入矩阵
    """
    # 步骤1：准备训练数据（如果已处理过则跳过）
    prepare_train_data(config['raw_data_path'], config['train_data_path'])

    # 步骤2：读取处理后的CSV文件
    print("正在读取训练数据...")
    df = pd.read_csv(config['train_data_path'], header=None)
    # header=None：没有表头，第一行就是数据

    # 第5列是推文文本内容，第7列是标签（0或1）
    # astype(str)：确保文本列被当作字符串处理
    # .tolist()：把pandas的Series转成Python列表
    texts = df[5].astype(str).tolist()
    labels = df[7].astype(int).tolist()

    # 步骤3：CPU模式下取子集加速训练
    # 160万条数据在CPU上训练太慢，采样20万条来演示
    if config.get('max_samples') and len(texts) > config['max_samples']:
        print(f"数据量过大({len(texts)}条)，采样{config['max_samples']}条用于训练")
        from sklearn.model_selection import train_test_split
        # train_test_split：随机划分数据
        # train_size=200000：只取20万条
        # stratify=labels：保证正负样本比例和原始数据一致
        # random_state=42：固定随机种子，保证每次运行结果一样
        texts, _, labels, _ = train_test_split(
            texts, labels, train_size=config['max_samples'],
            random_state=42, stratify=labels
        )

    # 步骤4：划分训练/验证/测试集 (80%/10%/10%)
    from sklearn.model_selection import train_test_split

    # 第一次划分：80%训练，20%临时
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    # 第二次划分：临时集中的50%给验证，50%给测试
    # 相当于原始数据的10%验证、10%测试
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    print(f"数据划分完成: 训练集{len(train_texts)}, 验证集{len(val_texts)}, 测试集{len(test_texts)}")

    # 步骤5：构建词汇表（只用训练集，避免信息泄漏）
    # 注意：词汇表只能用训练集来建，不能用验证集和测试集
    # 否则模型就"偷看"了测试数据，评估结果就不准确了
    word2idx, idx2word = build_vocab(train_texts, max_size=config['vocab_size'])
    print(f"词汇表大小: {len(word2idx)}")

    # 步骤6：加载GloVe词向量
    embedding_matrix = load_glove_embeddings(
        config['glove_path'], word2idx, config['embedding_dim']
    )

    # 步骤7：创建数据集对象和数据加载器
    # 数据集对象：负责把原始文本→数字序列
    train_dataset = SentimentDataset(train_texts, train_labels, word2idx, config['max_seq_len'])
    val_dataset = SentimentDataset(val_texts, val_labels, word2idx, config['max_seq_len'])
    test_dataset = SentimentDataset(test_texts, test_labels, word2idx, config['max_seq_len'])

    # DataLoader：负责一个batch一个batch地取数据
    # shuffle=True：训练集打乱顺序（防止模型记住数据的排列顺序）
    # shuffle=False：验证集和测试集不打乱（评估结果需要可重复）
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, word2idx, idx2word, embedding_matrix


# ==============================================================================
# 第二部分：模型定义
# ==============================================================================
# 【这一部分在做什么？】
# 定义两个模型：
#   1. OriginalLSTM —— 原始模型（和项目原有代码结构一样，作为对比基准）
#   2. ImprovedLSTM —— 改良模型（加入双向LSTM、Dropout、GloVe等优化）
# ==============================================================================


class OriginalLSTM(nn.Module):
    """
    原始LSTM模型 —— 与项目原有代码结构完全一致
    【网络结构图】
    输入序列 → Embedding(随机初始化) → LSTM(1层, 单向, hidden=100) → Linear(100→2) → 输出
    【这个模型有什么问题？】
    1. 词向量随机初始化 → 模型要花大量时间从头学"词义"
    2. 单层单向LSTM → 只能看到前面的词，看不到后面的词
    3. 没有Dropout → 容易过拟合（训练集表现好，测试集表现差）
    4. 只用最后一步的隐藏状态 → 丢失了序列中间位置的重要信息
    5. 分类器只有一个Linear层 → 表达能力有限
    """

    def __init__(self, hidden_size, embedding_dim, vocab_size):
        """
        构造函数：定义模型的各层

        Args:
            hidden_size: LSTM隐藏层维度（100）
            embedding_dim: 词嵌入维度（300）
            vocab_size: 词汇表大小（20000+2）
        """
        # 调用父类nn.Module的构造方法（必须的，否则PyTorch的机制无法正常工作）
        super(OriginalLSTM, self).__init__()

        # 【第1层：词嵌入层】
        # 把每个单词的索引号转成一个300维的向量
        # 输入：(seq_len, batch_size)的整数索引
        # 输出：(seq_len, batch_size, 300)的浮点向量
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # 【第2层：LSTM层】
        # 输入：300维的词向量序列
        # 输出：100维的隐藏状态序列
        # num_layers=1：只堆叠1层LSTM
        # 没有bidirectional=True：只从左到右读，不从右到左读
        self.encoder = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size, num_layers=1)

        # 【第3层：全连接分类层】
        # 把100维的隐藏状态映射到2维输出（正面/负面）
        self.predictor = nn.Linear(hidden_size, 2)

    def forward(self, seq):
        """
        前向传播：数据从输入到输出的完整计算流程

        数据流向：
        seq(索引序列) → embedding(词向量) → lstm(隐藏状态) → linear(分类结果)

        Args:
            seq: 输入序列索引，形状为(seq_len, batch_size)
                 seq_len=这条推文有多少个单词
                 batch_size=这个batch有多少条推文

        Returns:
            preds: 分类预测值，形状为(batch_size, 2)
                   每行2个数分别代表"负面"和"正面"的得分
        """
        # 第1步：词嵌入 —— 把整数索引变成300维向量
        embedded = self.embedding(seq)  # (seq_len, batch, 300)

        # 第2步：LSTM编码 —— 把词向量序列变成隐藏状态
        # output: (seq_len, batch, 100) —— 每个时间步的输出
        # hidden: (1, batch, 100) —— 最后一个时间步的隐藏状态
        # cell: (1, batch, 100) —— 最后一个时间步的细胞状态
        output, (hidden, cell) = self.encoder(embedded)

        # 第3步：分类预测
        # hidden.squeeze(0)：去掉第0维(大小为1的维度)
        # 从(1, batch, 100)变成(batch, 100)
        # 然后通过Linear层，从100维映射到2维
        preds = self.predictor(hidden.squeeze(0))  # (batch, 2)

        return preds


class ImprovedLSTM(nn.Module):
    """
    改良版LSTM模型（BiLSTM）

    【网络结构图】
    输入序列
      → Embedding(GloVe预训练, 300d)
      → Dropout(0.5)            ← 新增：防过拟合
      → BiLSTM(2层, 双向, hidden=128) ← 改良：2层+双向
      → Max Pooling              ← 新增：聚合全局信息
      → Dropout(0.5)            ← 新增：防过拟合
      → FC(256→128) → ReLU → Dropout(0.5) → FC(128→2) ← 新增：深层分类器
      → 输出

    【改良要点】
    1. 双向LSTM (BiLSTM)：同时从前到后和从后到前读文本，捕获双向语义
       例如"I don't like it"——单向LSTM读到"don't"时还不知道后面是"like"
    2. 多层LSTM (2层)：第1层学基础特征，第2层学更抽象的特征
    3. Dropout正则化：训练时随机丢弃50%的神经元，防止过拟合
    4. GloVe预训练词向量：从已有的语义知识开始，不用从零学
    5. 最大池化聚合：取整个序列中每个维度的最大值，捕获最重要的信息
    6. 深层分类器：2个全连接层+ReLU，比单个Linear层表达力更强
    """

    def __init__(self, hidden_size, embedding_dim, vocab_size,
                 num_layers=2, dropout=0.5, bidirectional=True,
                 embedding_matrix=None, freeze_embeddings=False):
        """
        构造函数：定义改良模型的各层

        Args:
            hidden_size: LSTM隐藏层维度（128，比原始的100更大）
            embedding_dim: 词嵌入维度（300）
            vocab_size: 词汇表大小
            num_layers: LSTM层数（2层，原始是1层）
            dropout: Dropout概率（0.5 = 50%概率丢弃）
            bidirectional: 是否双向（True = 前向+后向）
            embedding_matrix: GloVe预训练词嵌入矩阵（原始模型没有这个）
            freeze_embeddings: 是否冻结词嵌入层（True=不更新词向量，False=微调）
        """
        super(ImprovedLSTM, self).__init__()

        # 保存关键参数，后面的forward方法会用到
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        # 方向数：双向=2（前向+后向），单向
        self.num_directions = 2 if bidirectional else 1

        # 【第1层：词嵌入层】—— 和原始模型的关键区别：加载GloVe预训练向量
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        if embedding_matrix is not None:
            # 把GloVe矩阵赋值给Embedding层的权重
            # nn.Parameter：告诉PyTorch这是一个"可学习的参数"
            self.embedding.weight = nn.Parameter(
                torch.FloatTensor(embedding_matrix)
            )
            if freeze_embeddings:
                # 冻结词向量：不让梯度更新它（保留GloVe的语义知识）
                # 本实验设为False，允许微调
                self.embedding.weight.requires_grad = False

        # 【第2层：嵌入后Dropout】—— 原始模型没有
        # 训练时以50%的概率把嵌入向量的某些维度设为0
        # 这样模型就不能过度依赖某一个维度，增强泛化能力
        self.embed_dropout = nn.Dropout(dropout)

        # 【第3层：多层双向LSTM】—— 核心改良
        # input_size=300：输入是300维词向量
        # hidden_size=128：隐藏状态是128维
        # num_layers=2：堆叠2层LSTM
        # dropout=0.5：层间Dropout（只在num_layers>1时生效）
        # bidirectional=True：同时从前到后和从后到前处理序列
        # batch_first=False：输入格式是(seq_len, batch, features)
        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=False
        )

        # 【第4层：LSTM输出后Dropout】—— 原始模型没有
        self.lstm_dropout = nn.Dropout(dropout)

        # 【第5层：深层分类器】—— 原始模型只有一个Linear层
        # 输入维度 = hidden_size × 方向数
        # 双向LSTM：128 × 2 = 256维（前向128 + 后向128）
        # 单向LSTM：128 × 1 = 128维
        classifier_input_size = hidden_size * self.num_directions

        # nn.Sequential：把多个层串在一起，数据会依次流过每一层
        # Linear(256→128)：降维
        # ReLU：激活函数，引入非线性（让模型能学到复杂模式）
        # Dropout(0.5)：再防一次过拟合
        # Linear(128→2)：最终输出2维（正面/负面的得分）
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2)
        )

    def forward(self, seq):
        """
        前向传播：改良版的数据计算流程

        数据流向：
        seq → Embedding → Dropout → BiLSTM → MaxPool → Dropout → FC层 → 输出

        Args:
            seq: 输入序列索引，形状为(seq_len, batch_size)

        Returns:
            logits: 分类预测值，形状为(batch_size, 2)
        """
        # 第1步：词嵌入 + Dropout
        # 先把索引变成向量，再随机丢弃一些维度
        embedded = self.embed_dropout(self.embedding(seq))
        # embedded: (seq_len, batch, 300)

        # 第2步：BiLSTM编码
        # 双向LSTM同时从左到右和从右到左处理序列
        # output: (seq_len, batch, num_directions × hidden_size)
        #         = (seq_len, batch, 256)  双向时128×2=256
        # hidden: (num_layers × num_directions, batch, hidden_size)
        # cell:   同hidden的形状
        output, (hidden, cell) = self.encoder(embedded)

        # 第3步：最大池化聚合 —— 原始模型只用最后一个隐藏状态
        # output.max(dim=0)：沿着序列长度维度(seq_len)取最大值
        # [0]：max()返回(最大值, 最大值索引)，我们只要最大值
        # 效果：从整个序列中挑选出每个维度上最重要的特征
        # 为什么要这样做：一条推文的关键信息不一定在最后一个词
        #   例如"I love this movie but the ending was terrible"
        #   最重要的词"terrible"在句末，但其他句子可能关键信息在中间
        if self.bidirectional:
            # 双向LSTM的output已经包含了前向和后向的信息
            pooled = output.max(dim=0)[0]  # (batch, num_directions × hidden_size) = (batch, 256)
        else:
            pooled = output.max(dim=0)[0]  # (batch, hidden_size) = (batch, 128)

        # 第4步：Dropout + 深层分类
        pooled = self.lstm_dropout(pooled)  # 随机丢弃50%的特征
        logits = self.classifier(pooled)     # 通过FC→ReLU→Dropout→FC得到2维输出

        return logits


# ==============================================================================
# 第三部分：训练与评估
# ==============================================================================
# 【这一部分在做什么？】
# 实现训练循环的核心逻辑：
#   1. train_one_epoch：训练一个epoch（遍历一次全部训练数据）
#   2. evaluate：在验证集/测试集上评估模型性能
#   3. train_model：完整的训练流程（多个epoch + 学习率调度 + 早停）
# ==============================================================================


def count_parameters(model):
    """
    统计模型的可训练参数总量

    做了什么：遍历模型中的所有参数（权重矩阵、偏置向量等），
    数一数总共有多少个需要学习的数字。

    为什么重要：参数量反映模型的复杂度。
    参数太多 → 容易过拟合，训练慢
    参数太少 → 表达能力不够，学不好

    Args:
        model: PyTorch模型

    Returns:
        可训练参数的总数量（整数）
    """
    # p.numel()：计算这个参数张量有多少个元素
    # p.requires_grad：只有需要求梯度的参数才算"可训练参数"
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, train_loader, optimizer, criterion, device, clip_grad=1.0):
    """
    训练一个epoch

    【什么是epoch？】
    把整个训练集完整过一遍就叫一个epoch。
    一个epoch包含很多个batch（每128条数据为一个batch）。

    每个batch的训练步骤：
    1. 前向传播：把数据喂给模型，得到预测结果
    2. 计算损失：比较预测结果和真实标签的差距
    3. 反向传播：计算每个参数应该怎么调整才能减小损失
    4. 梯度裁剪：限制梯度大小，防止梯度爆炸
    5. 更新参数：用梯度调整模型参数

    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        optimizer: 优化器（如Adam，决定参数怎么更新）
        criterion: 损失函数（如CrossEntropyLoss，衡量预测和真实的差距）
        device: 计算设备（CPU或GPU）
        clip_grad: 梯度裁剪阈值（默认1.0）

    Returns:
        本epoch的平均训练损失
    """
    # 切换到训练模式
    # model.train()会启用Dropout和BatchNorm的训练行为
    # （Dropout在训练时随机丢弃，在评估时不丢弃）
    model.train()

    total_loss = 0.0    # 累计总损失
    total_samples = 0   # 累计总样本数

    # 遍历训练集中的每个batch
    for batch_text, batch_label in train_loader:
        # 把数据搬到计算设备上（GPU或CPU）
        batch_text = batch_text.to(device)
        batch_label = batch_label.to(device)

        # 转置：从(batch, seq_len)变成(seq_len, batch)
        # 因为PyTorch的LSTM默认输入格式是(序列长度, 批大小, 特征维度)
        batch_text = batch_text.t()

        # 步骤1：清零梯度
        # PyTorch默认会累加梯度，所以每个batch开始前要清零
        optimizer.zero_grad()

        # 步骤2：前向传播 —— 把数据喂给模型，得到预测结果
        outputs = model(batch_text)  # (batch, 2) 每条推文的2维预测值

        # 步骤3：计算损失 —— 比较预测和真实标签的差距
        # CrossEntropyLoss内部做了softmax，所以outputs直接用就行
        loss = criterion(outputs, batch_label)

        # 步骤4：反向传播 —— 计算每个参数的梯度（该往哪个方向调整）
        loss.backward()

        # 步骤5：梯度裁剪 —— 防止LSTM梯度爆炸
        # 把所有参数的梯度范数限制在clip_grad以内
        # 如果梯度的L2范数超过1.0，就等比例缩小
        # 这是LSTM训练中非常重要的技巧
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        # 步骤6：更新参数 —— 根据梯度调整模型的权重
        optimizer.step()

        # 累计损失（loss.item()是平均损失，乘以样本数得到总损失）
        total_loss += loss.item() * batch_label.size(0)
        total_samples += batch_label.size(0)

    # 返回平均损失 = 总损失 / 总样本数
    return total_loss / total_samples


def evaluate(model, data_loader, criterion, device):
    """
    在给定数据集上评估模型

    和train_one_epoch的区别：
    - 不需要反向传播和更新参数（只评估不学习）
    - 不需要Dropout（用全部神经元做预测）
    - 不需要梯度计算（节省内存和时间）

    Args:
        model: 要评估的模型
        data_loader: 数据加载器（验证集或测试集）
        criterion: 损失函数
        device: 计算设备

    Returns:
        avg_loss: 平均损失
        accuracy: 准确率（0~1之间）
    """
    # 切换到评估模式
    # model.eval()会关闭Dropout和BatchNorm的训练行为
    model.eval()

    total_loss = 0.0     # 累计总损失
    total_correct = 0    # 累计正确预测数
    total_samples = 0    # 累计总样本数

    # torch.no_grad()：告诉PyTorch不要计算梯度
    # 评估时不需要梯度，关闭后可以节省大量内存和计算
    with torch.no_grad():
        for batch_text, batch_label in data_loader:
            # 数据搬到设备上
            batch_text = batch_text.to(device)
            batch_label = batch_label.to(device)

            # 转置为(seq_len, batch)格式
            batch_text = batch_text.t()

            # 前向传播（只做预测，不计算梯度）
            outputs = model(batch_text)

            # 计算损失
            loss = criterion(outputs, batch_label)

            # 累计损失
            total_loss += loss.item() * batch_label.size(0)

            # 计算准确率
            # outputs.argmax(dim=1)：取每行最大值的索引（0或1），就是预测的类别
            preds = outputs.argmax(dim=1)
            # (preds == batch_label)：比较预测和真实标签，相等为True
            # .sum().item()：统计True的个数
            total_correct += (preds == batch_label).sum().item()
            total_samples += batch_label.size(0)

    # 平均损失 = 总损失 / 总样本数
    avg_loss = total_loss / total_samples
    # 准确率 = 正确数 / 总数
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, test_loader, config, model_name="model"):
    """
    完整的训练流程（包含学习率调度和早停机制）

    训练流程：
    for 每个epoch:
        1. 在训练集上训练一个epoch
        2. 在验证集上评估
        3. 在测试集上评估
        4. 根据验证损失调整学习率
        5. 检查是否需要早停
    训练结束后加载最佳模型

    【什么是学习率调度？】
    训练初期用较大的学习率快速逼近最优解，
    训练后期用较小的学习率精细调整，避免在最优点附近来回震荡。
    本程序使用ReduceLROnPlateau：验证损失连续2个epoch不下降时，学习率减半。

    【什么是早停？】
    如果验证损失连续5个epoch都没有改善，说明模型开始过拟合了，
    就提前停止训练，用验证损失最小时的模型作为最终模型。

    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
        config: 配置字典
        model_name: 模型名称（用于保存文件和日志）

    Returns:
        history: 训练历史记录字典，包含每epoch的损失、准确率等
    """
    # 把模型搬到计算设备上
    model = model.to(DEVICE)

    # 打印模型参数量
    param_count = count_parameters(model)
    print(f"\n{'='*60}")
    print(f"模型: {model_name}")
    print(f"可训练参数量: {param_count:,}")
    print(f"{'='*60}")

    # 【优化器】Adam —— 最常用的优化算法
    # lr=0.001：学习率，控制参数更新的步长
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

    # 【损失函数】交叉熵损失 —— 多分类任务的标准损失函数
    # 内部会自动做softmax + 取对数 + 计算交叉熵
    criterion = nn.CrossEntropyLoss()

    # 【学习率调度器】ReduceLROnPlateau
    # mode='min'：监控的指标越小越好（我们监控验证损失）
    # factor=0.5：触发时学习率乘以0.5（减半）
    # patience=2：容忍2个epoch不改善
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    # 【早停机制】
    best_val_loss = float('inf')  # 历史最佳验证损失（初始为无穷大）
    patience_counter = 0          # 连续未改善的epoch计数器
    early_stop_patience = 5       # 容忍5个epoch不改善

    # 训练历史记录字典：保存每epoch的各项指标，方便后面画图
    history = {
        'train_loss': [],      # 训练损失列表
        'val_loss': [],        # 验证损失列表
        'val_accuracy': [],    # 验证准确率列表
        'test_loss': [],       # 测试损失列表
        'test_accuracy': [],   # 测试准确率列表
        'epoch_time': [],      # 每epoch耗时列表
        'learning_rates': [],  # 学习率变化列表
    }

    # 保存最佳模型的参数（权重）
    best_model_state = None

    # ==================== 主训练循环 ====================
    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.time()  # 记录epoch开始时间

        # 1. 训练一个epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)

        # 2. 在验证集上评估
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)

        # 3. 在测试集上评估
        test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)

        # 4. 学习率调度：根据验证损失调整学习率
        scheduler.step(val_loss)
        # 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']

        # 计算本epoch耗时
        epoch_time = time.time() - epoch_start

        # 5. 记录本epoch的各项指标
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['test_loss'].append(test_loss)
        history['test_accuracy'].append(test_acc)
        history['epoch_time'].append(epoch_time)
        history['learning_rates'].append(current_lr)

        # 打印本epoch的训练日志
        print(f"Epoch {epoch:2d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}% | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")

        # 6. 早停判断
        if val_loss < best_val_loss:
            # 验证损失改善了！保存当前模型为最佳模型
            best_val_loss = val_loss
            patience_counter = 0  # 重置计数器
            best_model_state = model.state_dict().copy()  # 保存模型参数
            # 把最佳模型保存到文件（.pt是PyTorch模型的常见扩展名）
            torch.save(model.state_dict(),
                       os.path.join(config['output_dir'], f'{model_name}_best.pt'))
        else:
            # 验证损失没改善，计数器+1
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                # 连续5个epoch都没改善，触发早停
                print(f"早停触发！验证损失在{early_stop_patience}个epoch内未改善")
                break  # 跳出训练循环

    # ==================== 训练结束 ====================

    # 加载最佳模型的参数（不使用最后一个epoch的模型，用验证损失最小的那个）
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 用最佳模型在测试集上做最终评估
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n{model_name} 最终测试结果: Loss={final_test_loss:.4f}, Accuracy={final_test_acc*100:.2f}%")

    # 把最终结果也保存到history里
    history['final_test_loss'] = final_test_loss
    history['final_test_acc'] = final_test_acc
    history['param_count'] = param_count
    history['best_val_loss'] = best_val_loss

    # 把训练历史保存为JSON文件（方便后续分析和画图）
    with open(os.path.join(config['output_dir'], f'{model_name}_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    return history


# ==============================================================================
# 第四部分：可视化与对比分析
# ==============================================================================
# 【这一部分在做什么？】
# 把训练过程中的数据画成图表，直观地展示新旧模型的差异。
# 包括：训练曲线对比图、学习率变化图、模型结构示意图。
# ==============================================================================


def plot_training_curves(orig_history, improved_history, output_dir):
    """
    绘制训练曲线对比图（2×2子图）

    包含4张小图：
    - 左上：训练损失对比
    - 右上：验证损失对比
    - 左下：测试准确率对比
    - 右下：验证准确率对比

    Args:
        orig_history: 原始模型的训练历史
        improved_history: 改良模型的训练历史
        output_dir: 图片保存目录
    """
    # 生成x轴的epoch编号
    epochs_orig = range(1, len(orig_history['train_loss']) + 1)
    epochs_improved = range(1, len(improved_history['train_loss']) + 1)

    # 创建2×2的子图画布，整个图的大小为14×10英寸
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- 左上子图：训练损失对比 ---
    axes[0, 0].plot(epochs_orig, orig_history['train_loss'], 'b-o', label='Original LSTM', markersize=4)
    axes[0, 0].plot(epochs_improved, improved_history['train_loss'], 'r-s', label='Improved LSTM', markersize=4)
    axes[0, 0].set_xlabel('Epoch')     # x轴标签
    axes[0, 0].set_ylabel('Loss')      # y轴标签
    axes[0, 0].set_title('Training Loss Comparison')  # 子图标题
    axes[0, 0].legend()                # 显示图例
    axes[0, 0].grid(True, alpha=0.3)   # 显示网格（透明度0.3）

    # --- 右上子图：验证损失对比 ---
    axes[0, 1].plot(epochs_orig, orig_history['val_loss'], 'b-o', label='Original LSTM', markersize=4)
    axes[0, 1].plot(epochs_improved, improved_history['val_loss'], 'r-s', label='Improved LSTM', markersize=4)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Validation Loss Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # --- 左下子图：测试准确率对比 ---
    # 注意：准确率要乘以100转为百分比
    axes[1, 0].plot(epochs_orig, [a*100 for a in orig_history['test_accuracy']], 'b-o', label='Original LSTM', markersize=4)
    axes[1, 0].plot(epochs_improved, [a*100 for a in improved_history['test_accuracy']], 'r-s', label='Improved LSTM', markersize=4)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_title('Test Accuracy Comparison')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # --- 右下子图：验证准确率对比 ---
    axes[1, 1].plot(epochs_orig, [a*100 for a in orig_history['val_accuracy']], 'b-o', label='Original LSTM', markersize=4)
    axes[1, 1].plot(epochs_improved, [a*100 for a in improved_history['val_accuracy']], 'r-s', label='Improved LSTM', markersize=4)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].set_title('Validation Accuracy Comparison')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 自动调整子图间距，防止标签重叠
    plt.tight_layout()
    # 保存图片（dpi=150：分辨率150像素/英寸，文件大小和质量适中）
    plt.savefig(os.path.join(output_dir, 'training_curves_comparison.png'), dpi=150)
    plt.close()  # 关闭图片，释放内存
    print(f"训练曲线对比图已保存: {output_dir}/training_curves_comparison.png")


def plot_learning_rate_comparison(orig_history, improved_history, output_dir):
    """
    绘制学习率变化对比图

    为什么要画这个图：展示学习率调度器的效果。
    可以看到学习率在什么时候降低了（验证损失不改善时）。

    Args:
        orig_history: 原始模型的训练历史
        improved_history: 改良模型的训练历史
        output_dir: 图片保存目录
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    epochs_orig = range(1, len(orig_history['learning_rates']) + 1)
    epochs_improved = range(1, len(improved_history['learning_rates']) + 1)

    # 绘制两个模型的学习率变化曲线
    ax.plot(epochs_orig, orig_history['learning_rates'], 'b-o', label='Original LSTM', markersize=4)
    ax.plot(epochs_improved, improved_history['learning_rates'], 'r-s', label='Improved LSTM', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')  # y轴用对数刻度（学习率变化范围大，对数更直观）

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'learning_rate_comparison.png'), dpi=150)
    plt.close()
    print(f"学习率对比图已保存: {output_dir}/learning_rate_comparison.png")


def print_comparison_table(orig_history, improved_history):
    """
    打印新旧模型量化对比表格

    在终端输出一个整齐的表格，逐项对比两个模型的各项指标，
    让人一目了然地看到改良带来了多少提升。

    Args:
        orig_history: 原始模型的训练历史
        improved_history: 改良模型的训练历史

    Returns:
        comparison: 对比结果字典，方便保存到文件
    """
    # 打印表头
    print("\n" + "=" * 70)
    print("                    模型性能量化对比表")
    print("=" * 70)
    # {:<25} 表示左对齐，占25个字符宽度
    print(f"{'指标':<25} {'原始LSTM':<20} {'改良LSTM':<20} {'提升':<15}")
    print("-" * 70)

    # 1. 最终测试准确率
    orig_acc = orig_history['final_test_acc'] * 100   # 转为百分比
    impr_acc = improved_history['final_test_acc'] * 100
    acc_diff = impr_acc - orig_acc  # 提升量
    print(f"{'测试准确率(%)':<25} {orig_acc:<20.2f} {impr_acc:<20.2f} {acc_diff:+.2f}%")

    # 2. 最终测试损失
    orig_loss = orig_history['final_test_loss']
    impr_loss = improved_history['final_test_loss']
    loss_diff = impr_loss - orig_loss
    print(f"{'测试损失':<25} {orig_loss:<20.4f} {impr_loss:<20.4f} {loss_diff:+.4f}")

    # 3. 最佳验证损失
    orig_best_val = orig_history['best_val_loss']
    impr_best_val = improved_history['best_val_loss']
    print(f"{'最佳验证损失':<25} {orig_best_val:<20.4f} {impr_best_val:<20.4f} {impr_best_val-orig_best_val:+.4f}")

    # 4. 可训练参数量
    orig_params = orig_history['param_count']
    impr_params = improved_history['param_count']
    print(f"{'可训练参数量':<25} {orig_params:<20,} {impr_params:<20,} {impr_params-orig_params:+,}")

    # 5. 训练总时间
    orig_time = sum(orig_history['epoch_time'])
    impr_time = sum(improved_history['epoch_time'])
    print(f"{'训练总时间(秒)':<25} {orig_time:<20.1f} {impr_time:<20.1f} {impr_time-orig_time:+.1f}")

    # 6. 实际训练轮数
    orig_epochs = len(orig_history['train_loss'])
    impr_epochs = len(improved_history['train_loss'])
    print(f"{'训练轮数':<25} {orig_epochs:<20} {impr_epochs:<20} {impr_epochs-orig_epochs:+d}")

    # 7. 最高验证准确率
    orig_best_val_acc = max(orig_history['val_accuracy']) * 100
    impr_best_val_acc = max(improved_history['val_accuracy']) * 100
    print(f"{'最高验证准确率(%)':<25} {orig_best_val_acc:<20.2f} {impr_best_val_acc:<20.2f} {impr_best_val_acc-orig_best_val_acc:+.2f}%")

    print("=" * 70)

    # 返回对比结果字典，方便保存到JSON文件
    return {
        'orig_acc': orig_acc, 'impr_acc': impr_acc,
        'orig_loss': orig_loss, 'impr_loss': impr_loss,
        'orig_params': orig_params, 'impr_params': impr_params,
        'orig_time': orig_time, 'impr_time': impr_time,
        'orig_epochs': orig_epochs, 'impr_epochs': impr_epochs,
    }


def plot_model_structure_comparison(output_dir):
    """
    绘制模型结构对比示意图

    用方块+箭头的方式画出两个模型的结构，直观展示差异。
    左边是原始模型（浅蓝色），右边是改良模型（浅绿色）。
    红色标注原始模型的缺陷，绿色标注改良模型的改进点。
    """
    # 创建1×2的子图画布
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))

    # ==================== 左图：原始LSTM结构 ====================
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title('Original LSTM', fontsize=14, fontweight='bold')

    # 定义各层的位置和文字
    layers_orig = [
        (5, 8.5, 'Embedding\n(随机初始化)'),     # (x坐标, y坐标, 文字)
        (5, 6.5, 'LSTM\n(1层, 单向)'),
        (5, 4.5, 'Linear\n(hidden -> 2)'),
    ]
    # 画方块
    for x, y, text in layers_orig:
        rect = plt.Rectangle((x-2.5, y-0.7), 5, 1.4, fill=True,
                              facecolor='lightblue', edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=10)

    # 画箭头（表示数据流向）
    ax.annotate('', xy=(5, 7.8), xytext=(5, 7.2),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    ax.annotate('', xy=(5, 5.8), xytext=(5, 5.2),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # 标注原始模型的缺陷（红色文字）
    defects = [
        (8.5, 8.5, 'x 无预训练词向量', 'red'),
        (8.5, 6.5, 'x 无Dropout正则化', 'red'),
        (8.5, 4.5, 'x 仅用最后隐藏状态', 'red'),
    ]
    for x, y, text, color in defects:
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color)

    ax.axis('off')  # 隐藏坐标轴

    # ==================== 右图：改良LSTM结构 ====================
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title('Improved LSTM (BiLSTM)', fontsize=14, fontweight='bold')

    # 改良模型的层更多
    layers_impr = [
        (5, 9.0, 'Embedding\n(GloVe预训练+冻结)'),
        (5, 7.5, 'Dropout(0.5)'),
        (5, 5.8, 'BiLSTM\n(2层, 双向)'),
        (5, 4.0, 'Max Pooling'),
        (5, 2.5, 'Dropout(0.5)'),
        (5, 1.0, 'FC->ReLU->Dropout->FC'),
    ]
    for x, y, text in layers_impr:
        rect = plt.Rectangle((x-2.5, y-0.6), 5, 1.2, fill=True,
                              facecolor='lightgreen', edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=9)

    # 画箭头
    for y_from, y_to in [(8.4, 8.1), (6.9, 6.4), (5.2, 4.6), (3.4, 3.1), (1.9, 1.6)]:
        ax.annotate('', xy=(5, y_from), xytext=(5, y_to),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # 标注改良点（绿色文字）
    improvements = [
        (8.8, 9.0, 'GloVe 300d', 'green'),
        (8.8, 7.5, '防过拟合', 'green'),
        (8.8, 5.8, '前后向语义', 'green'),
        (8.8, 4.0, '全局信息', 'green'),
        (8.8, 2.5, '防过拟合', 'green'),
        (8.8, 1.0, '深层分类器', 'green'),
    ]
    for x, y, text, color in improvements:
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color, fontweight='bold')

    ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_structure_comparison.png'), dpi=150)
    plt.close()
    print(f"模型结构对比图已保存: {output_dir}/model_structure_comparison.png")


# ==============================================================================
# 第五部分：主函数
# ==============================================================================
# 【主函数在做什么？】
# 按顺序执行整个实验流程：
# 1. 加载数据 → 2. 创建原始模型 → 3. 创建改良模型
# 4. 训练原始模型 → 5. 训练改良模型 → 6. 对比分析 → 7. 画图
# ==============================================================================


def main():
    """主函数：执行完整的对比实验流程"""
    # 打印实验标题
    print("=" * 70)
    print("       LSTM情感分析 - 原始模型与改良模型对比实验")
    print("=" * 70)

    # ==================== 步骤1：加载数据 ====================
    print("\n[步骤1] 加载数据...")
    # 调用load_data函数，完成所有数据预处理工作
    train_loader, val_loader, test_loader, word2idx, idx2word, embedding_matrix = load_data(CONFIG)
    vocab_size = len(word2idx)  # 实际词汇表大小
    print(f"数据加载完成! 词汇表大小: {vocab_size}")

    # ==================== 步骤2：创建原始模型 ====================
    print("\n[步骤2] 创建原始LSTM模型...")
    # 和项目原有代码参数一致：hidden_size=100, embedding_dim=300
    orig_model = OriginalLSTM(
        hidden_size=100,        # LSTM隐藏层100维
        embedding_dim=300,      # 词嵌入300维
        vocab_size=vocab_size   # 词汇表大小
    )

    # ==================== 步骤3：创建改良模型 ====================
    print("\n[步骤3] 创建改良LSTM模型...")
    improved_model = ImprovedLSTM(
        hidden_size=128,                # 隐藏层更大：100→128
        embedding_dim=300,              # 词嵌入维度不变
        vocab_size=vocab_size,          # 词汇表大小
        num_layers=2,                   # LSTM层数：1→2
        dropout=0.5,                    # Dropout概率：0→0.5
        bidirectional=True,             # 双向：单向→双向
        embedding_matrix=embedding_matrix,  # GloVe预训练向量
        freeze_embeddings=False         # 不冻结，允许微调词向量
    )

    # ==================== 步骤4：训练原始模型 ====================
    print("\n[步骤4] 训练原始LSTM模型...")
    orig_history = train_model(
        orig_model, train_loader, val_loader, test_loader,
        CONFIG, model_name="original_lstm"
    )

    # ==================== 步骤5：训练改良模型 ====================
    print("\n[步骤5] 训练改良LSTM模型...")
    improved_history = train_model(
        improved_model, train_loader, val_loader, test_loader,
        CONFIG, model_name="improved_lstm"
    )

    # ==================== 步骤6：量化对比分析 ====================
    print("\n[步骤6] 量化对比分析...")
    # 打印对比表格，返回对比结果字典
    comparison = print_comparison_table(orig_history, improved_history)

    # ==================== 步骤7：生成可视化图表 ====================
    print("\n[步骤7] 生成可视化图表...")
    # 画训练曲线对比图（损失+准确率）
    plot_training_curves(orig_history, improved_history, CONFIG['output_dir'])
    # 画学习率变化对比图
    plot_learning_rate_comparison(orig_history, improved_history, CONFIG['output_dir'])
    # 画模型结构对比示意图
    plot_model_structure_comparison(CONFIG['output_dir'])

    # 保存对比结果到JSON文件
    with open(os.path.join(CONFIG['output_dir'], 'comparison_results.json'), 'w') as f:
        json.dump(comparison, f, indent=2)

    print("\n实验完成！所有结果已保存到:", CONFIG['output_dir'])

    return orig_history, improved_history, comparison


# ==================== 程序入口 ====================
# 这行代码的意思是："如果直接运行这个脚本，就执行main函数"
# 如果是import导入的，就不会自动运行
if __name__ == "__main__":
    orig_history, improved_history, comparison = main()
