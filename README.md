# Path Patching & Activation Patching 简单复现代码

## 项目简介

本项目是一个**机械性可解释性 (Mechanistic Interpretability)** 研究工具集，实现和演示 **Path Patching** 和 **Activation Patching** 技术。这些技术用于分析和理解大型语言模型（经典论文中的GPT-2-Small）的内部工作机制，通过干预模型的特定组件来研究信息在模型中的传播路径。


## 文件结构

```
XAI/
├── README.md                    # 项目说明文档（本文件）
├── requirements.txt             # Python依赖包列表
├── path_patching_demo.ipynb     # 🎯 核心演示Notebook
├── path_patching.py             # Path Patching核心实现
├── ioi_dataset.py              # IOI数据集处理模块
├── test_env.py                 # 环境测试脚本
└── __pycache__/                # Python缓存目录
```

## 核心功能

### 🔧 核心技术

#### 1. **Activation Patching（激活干预）**
- **功能**：通过替换模型中特定层/组件的激活值来研究其对模型输出的影响
- **应用**：识别对特定任务重要的模型组件
- **实现**：`act_patch` 函数，支持对attention头、MLP层、残差连接等的精确干预

#### 2. **Path Patching（路径干预）**
- **功能**：研究模型中特定信息传播路径的因果关系
- **原理**：通过干预"发送节点"到"接收节点"之间的直接路径，同时保持其他路径不变
- **优势**：能够精确定位模型中的信息处理路径，区分直接影响和间接影响

### 📊 主要组件

#### **path_patching_demo.ipynb** - 核心演示Notebook
**主要部分：**

1. **环境设置**
   - 自动下载依赖文件
   - GPU/CPU环境检测
   - 包兼容性检查

2. **模型加载**
   - GPT-2-small 模型初始化
   - TransformerLens钩子系统配置
   - 模型优化设置（center_unembed, fold_ln等）

3. **数据集准备**
   - IOI（Indirect Object Identification）任务数据
   - 包含8个测试prompts，如："When John and Mary went to the shops, Mary gave the bag to"
   - 正确/错误答案对比分析

4. **Activation Patching 演示**
   - 展示如何使用 `act_patch` 函数
   - 多个实际案例，包括attention头干预、MLP层干预
   - 可视化干预效果

5. **Path Patching 演示**
   - 展示如何使用 `path_patch` 函数
   - 4个详细案例分析
   - 从attention头到attention头的路径分析
   - 包含MLP路径的复杂干预

6. **可视化工具**
   - 使用 Plotly 生成交互式图表
   - 热力图显示干预效果
   - 直方图对比分析结果

#### **path_patching.py** - 核心算法实现
**关键功能：**
- `Node` 和 `IterNode` 类：用于定义干预目标
- `path_patch` 函数：主要的路径干预实现
- `act_patch` 函数：激活干预实现
- 支持多种组件类型：attention头、MLP、残差连接等

#### **ioi_dataset.py** - 数据处理
**功能：**
- 包含1000+常用英文姓名列表
- IOI任务数据生成
- 答案token处理
- 全局随机种子设置


## 快速开始

### 1. 环境安装

#### 选项A：使用requirements.txt（推荐）
```bash
pip install -r requirements.txt
```

```

### 2. 运行演示

```bash
# 启动Jupyter
jupyter lab
# 或
jupyter notebook

# 打开 path_patching_demo.ipynb
# 按顺序运行所有单元格
```

### 3. 核心用法示例(详细见path_patching_demo.ipynb)

```python
# Activation Patching 示例
act_patch_results = act_patch(
    model, clean_tokens, ['blocks.0.attn.hook_result'], 
    corrupted_cache, ioi_metric_denoising
)

# Path Patching 示例
path_patch_results = path_patch(
    model, clean_tokens,
    sender=Node('z', 0, 0),           # 发送节点：第0层第0个attention头的输出
    receiver=Node('q', 2, 0),         # 接收节点：第2层第0个attention头的q输入
    new_cache=corrupted_cache,        # 新的激活缓存
    metric=ioi_metric_denoising       # 评估指标
)
```
### Insight:
- 研究过程：从输出的logit开始一步步逆向工程，每揭示一个新的重要组件，就以此为研究据点上溯
- 研究基本就是可视化类似于attention map结构的影响图
- 使用需要考虑：
   - 数据集如何构造，任务如何定义
   - 如何定义“节点”
   - 实现时hook似乎是重点，我们的模型能使用"hook"吗

