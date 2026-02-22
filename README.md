# 推荐系统实现

## 项目概述

本项目实现了一个完整的推荐系统，包含三类基础算法和多种融合策略，支持离线评估和在线模拟评估。

### 核心算法

1. **基于邻域的协同过滤**
   - User-CF: 基于用户的协同过滤
   - Item-CF: 基于物品的协同过滤

2. **基于内容的推荐**
   - TF-IDF文本特征提取
   - 用户画像构建
   - 物品相似度计算

3. **矩阵分解模型**
   - SVD++: 带隐式反馈的矩阵分解

### 融合策略

1. **加权融合**: 根据数据稀疏度动态调整算法权重
2. **级联融合**: 冷启动时使用内容推荐，活跃用户使用协同过滤
3. **自适应融合**: 自动选择最优策略

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```python
import sys
sys.path.append('/root/.openclaw/workspace/recommendation_system')

from data.preprocess import DataGenerator
from models.user_cf import UserBasedCF
from models.content_based import ContentBasedRecommender
from models.svd_plus_plus import SVDPlusPlus
from models.fusion import AdaptiveFusionRecommender
from evaluation.offline_eval import OfflineEvaluator

# 生成数据
generator = DataGenerator(n_users=500, n_items=200, avg_interactions=15, sparsity=0.9)
data = generator.generate_all_data()

# 训练各推荐器
user_cf = UserBasedCF(k_neighbors=10)
user_cf.fit(data['train'])

content = ContentBasedRecommender()
content.fit(data['train'], data['item_texts'], data['item_categories'])

svd = SVDPlusPlus(n_factors=20, n_epochs=30)
svd.fit(data['train'])

# 构建融合推荐器
fusion = AdaptiveFusionRecommender()
fusion.weighted_fusion.add_recommender('user_cf', user_cf, 0.3)
fusion.weighted_fusion.add_recommender('content', content, 0.2)
fusion.weighted_fusion.add_recommender('svd', svd, 0.3)
fusion.fit(data['train'], recommenders={'content': content, 'collaborative': user_cf})

# 推荐
recommendations = fusion.recommend(user_id=0, n_recommendations=10)
print(recommendations)

# 评估
evaluator = OfflineEvaluator(k_values=[5, 10, 20])
recommendations_dict = {0: fusion.recommend(0, 10)}
metrics = evaluator.evaluate_recommendations(recommendations_dict, data['test'])
print(metrics)
```

## 项目结构

```
recommendation_system/
├── config.yaml              # 配置文件
├── requirements.txt         # 依赖
├── main.py                  # 主程序
├── README.md               # 本文档
├── data/                   # 数据处理
│   ├── __init__.py
│   └── preprocess.py       # 数据生成和预处理
├── models/                 # 推荐算法
│   ├── __init__.py
│   ├── user_cf.py          # User-CF / Item-CF
│   ├── content_based.py     # 基于内容推荐
│   ├── svd_plus_plus.py     # SVD++
│   └── fusion.py            # 融合策略
└── evaluation/              # 评估模块
    ├── __init__.py
    ├── offline_eval.py      # 离线评估
    └── online_simulator.py  # 在线模拟
```

## 评估指标

### 离线指标
- Precision@K
- Recall@K
- NDCG@K
- MRR
- Hit Rate
- Coverage

### 在线指标
- CTR (点击通过率)
- CVR (转化率)
- Revenue
- 冷启动效果

## 配置说明

```yaml
# config.yaml

# User-CF配置
user_cf:
  k_neighbors: 20
  similarity_method: "cosine"
  min_similarity: 0.1
  weight: 0.3

# SVD++配置
svd_plus_plus:
  n_factors: 50
  learning_rate: 0.005
  n_epochs: 50
  weight: 0.3

# 融合策略
fusion:
  strategy: "adaptive"
  cascade:
    cold_start_user_threshold: 5
    stage1_top_k: 30
```

## 运行示例

```bash
cd /root/.openclaw/workspace/recommendation_system
python main.py
```

## 冷启动处理

系统采用级联融合策略处理冷启动问题：

1. **新用户** (交互 < 5次): 主要使用内容推荐
2. **新物品**: 基于内容相似度进行推荐
3. **活跃用户**: 使用协同过滤优化精度

## 扩展

### 添加新算法

```python
from models import BaseRecommender

class MyRecommender(BaseRecommender):
    def fit(self, interactions):
        # 训练逻辑
        return self
    
    def predict(self, user_id, item_id):
        # 预测逻辑
        return score
    
    def recommend(self, user_id, n):
        # 推荐逻辑
        return [(item_id, score), ...]
```

### 自定义评估指标

```python
from evaluation import OfflineEvaluator

class MyEvaluator(OfflineEvaluator):
    def calculate_custom_metric(self, recs, ground_truth):
        # 自定义指标计算
        return value
```
