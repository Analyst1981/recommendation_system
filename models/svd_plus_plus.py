"""
矩阵分解模型 - SVD++
处理隐式反馈，支持用户/物品偏差项
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SVDPlusPlus:
    """
    SVD++ 矩阵分解模型
    
    在SVD基础上增加隐式反馈支持:
    - 用户/物品偏差项
    - 隐式反馈因子
    """
    
    def __init__(
        self,
        n_factors: int = 50,
        reg_u: float = 0.02,
        reg_i: float = 0.02,
        reg_bu: float = 0.02,
        reg_bi: float = 0.02,
        reg_y: float = 0.01,  # 隐式反馈正则化
        learning_rate: float = 0.005,
        n_epochs: int = 50,
        n_implicit_items: int = 20,
        weight: float = 0.3,
        random_state: int = 42
    ):
        """
        Args:
            n_factors: 隐因子维度
            reg_u: 用户因子正则化
            reg_i: 物品因子正则化
            reg_bu: 用户偏差正则化
            reg_bi: 物品偏差正则化
            reg_y: 隐式反馈因子正则化
            learning_rate: 学习率
            n_epochs: 训练轮数
            n_implicit_items: 用于隐式反馈的物品数量
            weight: 在融合模型中的权重
            random_state: 随机种子
        """
        self.n_factors = n_factors
        self.reg_u = reg_u
        self.reg_i = reg_i
        self.reg_bu = reg_bu
        self.reg_bi = reg_bi
        self.reg_y = reg_y
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.n_implicit_items = n_implicit_items
        self.weight = weight
        self.random_state = random_state
        
        # 模型参数
        self.global_mean = 0
        self.user_bias = None
        self.item_bias = None
        self.user_factors = None
        self.item_factors = None
        self.implicit_factors = None  # 隐式反馈因子Y
        
        # 索引映射
        self.user_idx_map = None
        self.item_idx_map = None
        self.idx_user_map = None
        self.idx_item_map = None
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        
    def _init_model(self, n_users: int, n_items: int):
        """初始化模型参数"""
        np.random.seed(self.random_state)
        
        self.global_mean = 0
        
        # 偏差项
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        
        # 隐因子（较小的初始化值）
        scale = 0.1 / np.sqrt(self.n_factors)
        self.user_factors = np.random.normal(0, scale, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, scale, (n_items, self.n_factors))
        
        # 隐式反馈因子
        self.implicit_factors = np.random.normal(0, scale, (n_items, self.n_factors))
        
    def fit(
        self,
        interactions: pd.DataFrame,
        n_users: int = None,
        n_items: int = None,
        val_data: pd.DataFrame = None
    ):
        """
        训练模型
        
        Args:
            interactions: 训练数据
            n_users: 用户数量
            n_items: 物品数量
            val_data: 验证数据
        """
        # 构建索引映射
        users = sorted(interactions['user_id'].unique())
        items = sorted(interactions['item_id'].unique())
        
        self.user_idx_map = {u: i for i, u in enumerate(users)}
        self.idx_user_map = {i: u for u, i in self.user_idx_map.items()}
        self.item_idx_map = {it: i for i, it in enumerate(items)}
        self.idx_item_map = {i: it for it, i in self.item_idx_map.items()}
        
        n_users = n_users or len(users)
        n_items = n_items or len(items)
        
        # 计算全局均值
        self.global_mean = interactions['rating'].mean()
        
        # 初始化模型
        self._init_model(n_users, n_items)
        
        # 构建用户交互列表（用于隐式反馈）
        user_interactions = defaultdict(list)
        for _, row in interactions.iterrows():
            user_interactions[row['user_id']].append(row['item_id'])
        
        # 转换为索引
        user_interactions_idx = {
            self.user_idx_map[u]: [self.item_idx_map[it] for it in items]
            for u, items in user_interactions.items()
        }
        
        # 构建评分列表
        training_data = []
        for _, row in interactions.iterrows():
            training_data.append((
                self.user_idx_map[row['user_id']],
                self.item_idx_map[row['item_id']],
                row['rating']
            ))
            
        # 训练
        self._train(training_data, user_interactions_idx, val_data)
        
        logger.info(f"SVD++ trained with {n_users} users, {n_items} items, "
                   f"{len(training_data)} interactions")
        
        return self
    
    def _train(
        self,
        training_data: List[Tuple[int, int, float]],
        user_interactions_idx: Dict[int, List[int]],
        val_data: pd.DataFrame = None
    ):
        """训练过程"""
        n_users = len(self.user_idx_map)
        n_items = len(self.item_idx_map)
        
        for epoch in range(self.n_epochs):
            epoch_loss = 0.0
            n_samples = 0
            
            # 打乱训练数据
            np.random.shuffle(training_data)
            
            for u_idx, i_idx, rating in training_data:
                # 预测
                pred = self._predict_single(u_idx, i_idx, user_interactions_idx.get(u_idx, []))
                
                # 计算误差
                error = rating - pred
                epoch_loss += error ** 2
                n_samples += 1
                
                # 更新偏差项
                self.user_bias[u_idx] += self.learning_rate * (
                    error - self.reg_bu * self.user_bias[u_idx]
                )
                self.item_bias[i_idx] += self.learning_rate * (
                    error - self.reg_bi * self.item_bias[i_idx]
                )
                
                # 更新隐因子
                u_factors = self.user_factors[u_idx]
                i_factors = self.item_factors[i_idx]
                
                # SVD++: 隐式反馈贡献
                y_sum = np.zeros(self.n_factors)
                if u_idx in user_interactions_idx:
                    implicit_items = user_interactions_idx[u_idx]
                    # 使用部分隐式物品以提高效率
                    if len(implicit_items) > self.n_implicit_items:
                        implicit_items = np.random.choice(
                            implicit_items, self.n_implicit_items, replace=False
                        )
                    for imp_item in implicit_items:
                        y_sum += self.implicit_factors[imp_item]
                    
                    if len(implicit_items) > 0:
                        y_sum /= np.sqrt(len(implicit_items))
                
                # 更新用户因子
                self.user_factors[u_idx] += self.learning_rate * (
                    error * (i_factors + y_sum) - self.reg_u * u_factors
                )
                
                # 更新物品因子
                self.item_factors[i_idx] += self.learning_rate * (
                    error * u_factors - self.reg_i * i_factors
                )
                
                # 更新隐式反馈因子
                if u_idx in user_interactions_idx:
                    implicit_items = user_interactions_idx[u_idx]
                    for imp_item in implicit_items:
                        self.implicit_factors[imp_item] += self.learning_rate * (
                            error / np.sqrt(len(implicit_items)) * i_factors -
                            self.reg_y * self.implicit_factors[imp_item]
                        )
            
            avg_loss = epoch_loss / n_samples if n_samples > 0 else 0
            self.train_losses.append(avg_loss)
            
            # 验证
            if val_data is not None:
                val_loss = self._evaluate(val_data, user_interactions_idx)
                self.val_losses.append(val_loss)
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch + 1}/{self.n_epochs}, "
                              f"Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch + 1}/{self.n_epochs}, Loss: {avg_loss:.4f}")
    
    def _predict_single(
        self,
        u_idx: int,
        i_idx: int,
        user_implicit_items: List[int]
    ) -> float:
        """预测单个评分"""
        # 基础预测
        pred = self.global_mean
        pred += self.user_bias[u_idx]
        pred += self.item_bias[i_idx]
        
        # 隐因子点积
        pred += np.dot(self.user_factors[u_idx], self.item_factors[i_idx])
        
        # SVD++: 隐式反馈贡献
        if user_implicit_items and len(user_implicit_items) > 0:
            y_sum = np.zeros(self.n_factors)
            for imp_item in user_implicit_items:
                y_sum += self.implicit_factors[imp_item]
            y_sum /= np.sqrt(len(user_implicit_items))
            
            pred += np.dot(y_sum, self.item_factors[i_idx])
            
        return pred
    
    def _evaluate(
        self,
        val_data: pd.DataFrame,
        user_interactions_idx: Dict[int, List[int]]
    ) -> float:
        """评估验证集损失"""
        total_loss = 0.0
        n_samples = 0
        
        for _, row in val_data.iterrows():
            if row['user_id'] in self.user_idx_map and row['item_id'] in self.item_idx_map:
                u_idx = self.user_idx_map[row['user_id']]
                i_idx = self.item_idx_map[row['item_id']]
                user_implicit = user_interactions_idx.get(u_idx, [])
                
                pred = self._predict_single(u_idx, i_idx, user_implicit)
                error = row['rating'] - pred
                total_loss += error ** 2
                n_samples += 1
                
        return total_loss / n_samples if n_samples > 0 else 0
    
    def predict(self, user_id: int, item_id: int) -> float:
        """预测用户对物品的评分"""
        if user_id not in self.user_idx_map or item_id not in self.item_idx_map:
            # 冷启动：返回全局均值
            return self.global_mean
            
        u_idx = self.user_idx_map[user_id]
        i_idx = self.item_idx_map[item_id]
        
        # 获取用户隐式交互物品
        user_implicit_items = []
        for orig_item_id, idx in self.item_idx_map.items():
            # 这里简化处理，实际应查询历史
            pass
        
        pred = self._predict_single(u_idx, i_idx, user_implicit_items)
        pred = np.clip(pred, 1, 5)  # 限制在1-5之间
        
        return float(pred)
    
    def predict_batch(
        self,
        user_id: int,
        item_ids: List[int]
    ) -> List[float]:
        """批量预测用户对多个物品的评分"""
        if user_id not in self.user_idx_map:
            return [self.global_mean] * len(item_ids)
            
        u_idx = self.user_idx_map[user_id]
        
        predictions = []
        for item_id in item_ids:
            if item_id in self.item_idx_map:
                i_idx = self.item_idx_map[item_id]
                pred = self._predict_single(u_idx, i_idx, [])
                pred = np.clip(pred, 1, 5)
                predictions.append(pred)
            else:
                predictions.append(self.global_mean)
                
        return predictions
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        exclude_known: bool = True,
        candidate_items: List[int] = None
    ) -> List[Tuple[int, float]]:
        """为用户生成推荐列表"""
        if user_id not in self.user_idx_map:
            # 冷启动用户：返回热门物品
            return self._get_popular_items(n_recommendations)
            
        u_idx = self.user_idx_map[user_id]
        
        if candidate_items is None:
            candidate_items = list(self.item_idx_map.keys())
            
        recommendations = []
        for item_id in candidate_items:
            if exclude_known:
                # 检查是否已交互
                if item_id in self.item_idx_map:
                    # 简化处理
                    pass
                    
            score = self.predict(user_id, item_id)
            recommendations.append((item_id, score))
            
        recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return recommendations[:n_recommendations]
    
    def _get_popular_items(self, n: int = 10) -> List[Tuple[int, float]]:
        """获取热门物品"""
        item_bias_sorted = sorted(
            enumerate(self.item_bias),
            key=lambda x: x[1],
            reverse=True
        )
        
        recommendations = []
        for idx, bias in item_bias_sorted[:n]:
            item_id = self.idx_item_map[idx]
            score = self.global_mean + bias
            recommendations.append((item_id, score))
            
        return recommendations
    
    def get_user_factors(self, user_id: int) -> np.ndarray:
        """获取用户隐因子"""
        if user_id not in self.user_idx_map:
            return None
        return self.user_factors[self.user_idx_map[user_id]]
    
    def get_item_factors(self, item_id: int) -> np.ndarray:
        """获取物品隐因子"""
        if item_id not in self.item_idx_map:
            return None
        return self.item_factors[self.item_idx_map[item_id]]
    
    def get_similar_items(
        self,
        item_id: int,
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """获取相似物品"""
        if item_id not in self.item_idx_map:
            return []
            
        i_idx = self.item_idx_map[item_id]
        item_factor = self.item_factors[i_idx]
        
        # 计算余弦相似度
        similarities = np.dot(self.item_factors, item_factor)
        
        # 归一化
        norms = np.linalg.norm(self.item_factors, axis=1)
        norms[norms == 0] = 1
        similarities = similarities / norms
        
        # 排除自身
        similarities[i_idx] = -1
        
        # 获取top-k
        top_indices = np.argsort(similarities)[-n:][::-1]
        
        similar_items = []
        for idx in top_indices:
            if similarities[idx] > 0:
                similar_items.append((self.idx_item_map[idx], float(similarities[idx])))
                
        return similar_items
    
    def get_top_users(self, n: int = 10) -> List[Tuple[int, float]]:
        """获取最活跃用户"""
        user_activity = np.abs(self.user_bias)
        top_indices = np.argsort(user_activity)[-n:][::-1]
        
        return [(self.idx_user_map[idx], float(user_activity[idx])) 
                for idx in top_indices]


class BiasedSVD:
    """带偏差项的SVD（简化版SVD++）"""
    
    def __init__(
        self,
        n_factors: int = 50,
        reg: float = 0.02,
        learning_rate: float = 0.005,
        n_epochs: int = 50,
        weight: float = 0.3,
        random_state: int = 42
    ):
        self.n_factors = n_factors
        self.reg = reg
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.weight = weight
        self.random_state = random_state
        
        self.global_mean = 0
        self.user_bias = None
        self.item_bias = None
        self.user_factors = None
        self.item_factors = None
        
        self.user_idx_map = None
        self.item_idx_map = None
        
    def fit(self, interactions: pd.DataFrame, val_data: pd.DataFrame = None):
        """训练模型"""
        users = sorted(interactions['user_id'].unique())
        items = sorted(interactions['item_id'].unique())
        
        self.user_idx_map = {u: i for i, u in enumerate(users)}
        self.item_idx_map = {it: i for i, it in enumerate(items)}
        
        n_users = len(users)
        n_items = len(items)
        
        self.global_mean = interactions['rating'].mean()
        
        np.random.seed(self.random_state)
        
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        
        scale = 0.1 / np.sqrt(self.n_factors)
        self.user_factors = np.random.normal(0, scale, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, scale, (n_items, self.n_factors))
        
        training_data = [
            (self.user_idx_map[r['user_id']], self.item_idx_map[r['item_id']], r['rating'])
            for _, r in interactions.iterrows()
        ]
        
        for epoch in range(self.n_epochs):
            np.random.shuffle(training_data)
            total_error = 0
            
            for u_idx, i_idx, rating in training_data:
                pred = (self.global_mean + self.user_bias[u_idx] + 
                       self.item_bias[i_idx] + 
                       np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
                
                error = rating - pred
                total_error += error ** 2
                
                self.user_bias[u_idx] += self.learning_rate * (error - self.reg * self.user_bias[u_idx])
                self.item_bias[i_idx] += self.learning_rate * (error - self.reg * self.item_bias[i_idx])
                
                u_factors = self.user_factors[u_idx]
                i_factors = self.item_factors[i_idx]
                
                self.user_factors[u_idx] += self.learning_rate * (error * i_factors - self.reg * u_factors)
                self.item_factors[i_idx] += self.learning_rate * (error * u_factors - self.reg * i_factors)
            
            if (epoch + 1) % 10 == 0:
                rmse = np.sqrt(total_error / len(training_data))
                logger.info(f"BiasedSVD Epoch {epoch + 1}/{self.n_epochs}, RMSE: {rmse:.4f}")
        
        return self
    
    def predict(self, user_id: int, item_id: int) -> float:
        if user_id not in self.user_idx_map or item_id not in self.item_idx_map:
            return self.global_mean
            
        u_idx = self.user_idx_map[user_id]
        i_idx = self.item_idx_map[item_id]
        
        pred = (self.global_mean + self.user_bias[u_idx] + 
               self.item_bias[i_idx] + 
               np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
        
        return np.clip(pred, 1, 5)
    
    def recommend(self, user_id: int, n: int = 10) -> List[Tuple[int, float]]:
        if user_id not in self.user_idx_map:
            return []
            
        u_idx = self.user_idx_map[user_id]
        scores = []
        
        for item_id, i_idx in self.item_idx_map.items():
            score = self.predict(user_id, item_id)
            scores.append((item_id, score))
            
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:n]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/root/.openclaw/workspace/recommendation_system')
    
    from data.preprocess import DataGenerator
    
    # 生成测试数据
    generator = DataGenerator(n_users=100, n_items=50, avg_interactions=15, sparsity=0.9, seed=42)
    data = generator.generate_all_data()
    
    # 训练SVD++
    svd = SVDPlusPlus(
        n_factors=20,
        n_epochs=30,
        learning_rate=0.01,
        weight=0.3
    )
    
    svd.fit(data['train'])
    
    # 预测
    prediction = svd.predict(0, 10)
    print(f"SVD++ prediction for user 0, item 10: {prediction:.3f}")
    
    # 推荐
    recs = svd.recommend(0, n_recommendations=5)
    print(f"SVD++ recommendations: {recs}")
    
    # 相似物品
    similar = svd.get_similar_items(0, n=5)
    print(f"Items similar to item 0: {similar}")
