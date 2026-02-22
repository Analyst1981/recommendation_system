"""
基于邻域的协同过滤算法
User-CF: 基于用户的协同过滤
Item-CF: 基于物品的协同过滤
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UserBasedCF:
    """基于用户的协同过滤"""
    
    def __init__(
        self,
        k_neighbors: int = 20,
        similarity_method: str = "cosine",
        min_similarity: float = 0.1,
        weight: float = 0.3
    ):
        """
        Args:
            k_neighbors: 使用的近邻数量
            similarity_method: 相似度计算方法 (cosine, pearson, jaccard)
            min_similarity: 最小相似度阈值
            weight: 在融合模型中的权重
        """
        self.k_neighbors = k_neighbors
        self.similarity_method = similarity_method
        self.min_similarity = min_similarity
        self.weight = weight
        
        self.user_similarity = None
        self.user_mean = None
        self.rating_matrix = None
        self.user_idx_map = None
        self.item_idx_map = None
        
    def fit(
        self,
        interactions: pd.DataFrame,
        n_users: int = None,
        n_items: int = None
    ):
        """训练模型"""
        # 构建评分矩阵
        self.rating_matrix, self.user_idx_map, self.item_idx_map = self._build_matrix(
            interactions, n_users, n_items
        )
        
        # 计算用户均值
        self.user_mean = np.zeros(len(self.user_idx_map))
        for user_id, idx in self.user_idx_map.items():
            user_ratings = self.rating_matrix[idx, :]
            non_zero = user_ratings[user_ratings > 0]
            self.user_mean[idx] = non_zero.mean() if len(non_zero) > 0 else 0
            
        # 计算用户相似度
        self.user_similarity = self._compute_similarity()
        
        logger.info(f"User-CF trained with {len(self.user_idx_map)} users, "
                   f"{len(self.item_idx_map)} items")
        return self
    
    def _build_matrix(
        self,
        interactions: pd.DataFrame,
        n_users: int = None,
        n_items: int = None
    ) -> Tuple[np.ndarray, Dict[int, int], Dict[int, int]]:
        """构建用户-物品评分矩阵"""
        users = sorted(interactions['user_id'].unique())
        items = sorted(interactions['item_id'].unique())
        
        user_idx = {u: i for i, u in enumerate(users)}
        item_idx = {it: i for i, it in enumerate(items)}
        
        n_users = n_users or len(users)
        n_items = n_items or len(items)
        
        matrix = np.zeros((n_users, n_items))
        
        for _, row in interactions.iterrows():
            u_idx = user_idx.get(row['user_id'])
            i_idx = item_idx.get(row['item_id'])
            if u_idx is not None and i_idx is not None:
                matrix[u_idx, i_idx] = row['rating']
                
        return matrix, user_idx, item_idx
    
    def _compute_similarity(self) -> np.ndarray:
        """计算用户相似度矩阵"""
        if self.similarity_method == "cosine":
            # 余弦相似度
            # 中心化处理（减去用户均值，只对非零评分）
            matrix_centered = self.rating_matrix.copy()
            mask = matrix_centered > 0
            for i in range(matrix_centered.shape[0]):
                user_mean = self.user_mean[i]
                row = matrix_centered[i]
                row_mask = mask[i]
                row[row_mask] = row[row_mask] - user_mean
                
            # 计算余弦相似度
            similarity = cosine_similarity(matrix_centered)
            
        elif self.similarity_method == "pearson":
            # Pearson相关系数
            similarity = np.corrcoef(self.rating_matrix)
            similarity = np.nan_to_num(similarity, nan=0)
            
        elif self.similarity_method == "jaccard":
            # Jaccard相似度
            binary_matrix = (self.rating_matrix > 0).astype(float)
            similarity = self._jaccard_similarity(binary_matrix)
            
        else:
            raise ValueError(f"Unknown similarity method: {self.similarity_method}")
            
        return similarity
    
    def _jaccard_similarity(self, binary_matrix: np.ndarray) -> np.ndarray:
        """计算Jaccard相似度"""
        n_users = binary_matrix.shape[0]
        similarity = np.zeros((n_users, n_users))
        
        for i in range(n_users):
            for j in range(i, n_users):
                intersection = np.sum((binary_matrix[i] > 0) & (binary_matrix[j] > 0))
                union = np.sum((binary_matrix[i] > 0) | (binary_matrix[j] > 0))
                
                if union > 0:
                    similarity[i, j] = intersection / union
                    similarity[j, i] = similarity[i, j]
                    
        return similarity
    
    def predict(self, user_id: int, item_id: int) -> float:
        """预测用户对物品的评分"""
        if user_id not in self.user_idx_map or item_id not in self.item_idx_map:
            return self.user_mean[self.user_idx_map.get(user_id, 0)] if user_id in self.user_idx_map else 0
            
        u_idx = self.user_idx_map[user_id]
        i_idx = self.item_idx_map[item_id]
        
        # 找出对物品item评过分的所有用户
        item_raters = np.where(self.rating_matrix[:, i_idx] > 0)[0]
        
        if len(item_raters) == 0:
            return self.user_mean[u_idx]
            
        # 找出最相似的K个用户
        similarities = self.user_similarity[u_idx, item_raters]
        
        # 过滤低相似度用户
        valid_mask = similarities >= self.min_similarity
        if np.sum(valid_mask) == 0:
            return self.user_mean[u_idx]
            
        valid_raters = item_raters[valid_mask]
        valid_sims = similarities[valid_mask]
        
        # 选择top-k
        if len(valid_sims) > self.k_neighbors:
            top_k_idx = np.argsort(valid_sims)[-self.k_neighbors:]
            valid_raters = valid_raters[top_k_idx]
            valid_sims = valid_sims[top_k_idx]
            
        # 加权平均预测
        numerator = 0
        denominator = 0
        
        for rater_idx, sim in zip(valid_raters, valid_sims):
            if rater_idx != u_idx:
                rating = self.rating_matrix[rater_idx, i_idx]
                numerator += sim * (rating - self.user_mean[rater_idx])
                denominator += abs(sim)
                
        if denominator == 0:
            return self.user_mean[u_idx]
            
        prediction = self.user_mean[u_idx] + numerator / denominator
        prediction = np.clip(prediction, 1, 5)  # 限制在1-5之间
        
        return prediction
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """为用户生成推荐列表"""
        if user_id not in self.user_idx_map:
            return []
            
        u_idx = self.user_idx_map[user_id]
        recommendations = []
        
        for item_id, i_idx in self.item_idx_map.items():
            if exclude_known:
                # 排除已交互的物品
                if self.rating_matrix[u_idx, i_idx] > 0:
                    continue
                    
            score = self.predict(user_id, item_id)
            recommendations.append((item_id, score))
            
        # 按评分排序
        recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return recommendations[:n_recommendations]
    
    def get_user_neighbors(self, user_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """获取用户的最近邻"""
        if user_id not in self.user_idx_map:
            return []
            
        u_idx = self.user_idx_map[user_id]
        similarities = self.user_similarity[u_idx]
        
        # 排除自身
        similarities[u_idx] = -1
        
        # 获取top-k
        top_indices = np.argsort(similarities)[-n:][::-1]
        
        neighbors = []
        for idx in top_indices:
            if similarities[idx] > self.min_similarity:
                for orig_user_id, mapped_idx in self.user_idx_map.items():
                    if mapped_idx == idx:
                        neighbors.append((orig_user_id, similarities[idx]))
                        break
                        
        return neighbors


class ItemBasedCF:
    """基于物品的协同过滤"""
    
    def __init__(
        self,
        k_neighbors: int = 20,
        similarity_method: str = "cosine",
        min_similarity: float = 0.1,
        weight: float = 0.2
    ):
        """
        Args:
            k_neighbors: 使用的近邻数量
            similarity_method: 相似度计算方法
            min_similarity: 最小相似度阈值
            weight: 在融合模型中的权重
        """
        self.k_neighbors = k_neighbors
        self.similarity_method = similarity_method
        self.min_similarity = min_similarity
        self.weight = weight
        
        self.item_similarity = None
        self.item_mean = None
        self.rating_matrix = None
        self.user_idx_map = None
        self.item_idx_map = None
        
    def fit(
        self,
        interactions: pd.DataFrame,
        n_users: int = None,
        n_items: int = None
    ):
        """训练模型"""
        # 构建评分矩阵（转置，便于计算物品相似度）
        self.rating_matrix, self.user_idx_map, self.item_idx_map = self._build_matrix(
            interactions, n_users, n_items
        )
        
        # 计算物品均值
        self.item_mean = np.zeros(len(self.item_idx_map))
        for item_id, idx in self.item_idx_map.items():
            item_ratings = self.rating_matrix[:, idx]
            non_zero = item_ratings[item_ratings > 0]
            self.item_mean[idx] = non_zero.mean() if len(non_zero) > 0 else 0
            
        # 计算物品相似度
        self.item_similarity = self._compute_similarity()
        
        logger.info(f"Item-CF trained with {len(self.user_idx_map)} users, "
                   f"{len(self.item_idx_map)} items")
        return self
    
    def _build_matrix(
        self,
        interactions: pd.DataFrame,
        n_users: int = None,
        n_items: int = None
    ) -> Tuple[np.ndarray, Dict[int, int], Dict[int, int]]:
        """构建用户-物品评分矩阵"""
        users = sorted(interactions['user_id'].unique())
        items = sorted(interactions['item_id'].unique())
        
        user_idx = {u: i for i, u in enumerate(users)}
        item_idx = {it: i for i, it in enumerate(items)}
        
        n_users = n_users or len(users)
        n_items = n_items or len(items)
        
        matrix = np.zeros((n_users, n_items))
        
        for _, row in interactions.iterrows():
            u_idx = user_idx.get(row['user_id'])
            i_idx = item_idx.get(row['item_id'])
            if u_idx is not None and i_idx is not None:
                matrix[u_idx, i_idx] = row['rating']
                
        return matrix, user_idx, item_idx
    
    def _compute_similarity(self) -> np.ndarray:
        """计算物品相似度矩阵"""
        # 使用转置矩阵计算物品之间的相似度
        rating_T = self.rating_matrix.T  # (n_items, n_users)
        
        # 中心化处理
        matrix_centered = rating_T.copy()
        mask = matrix_centered > 0
        
        for i in range(matrix_centered.shape[0]):
            item_mean = self.item_mean[i]
            row = matrix_centered[i]
            row_mask = mask[i]
            row[row_mask] = row[row_mask] - item_mean
            
        if self.similarity_method == "cosine":
            similarity = cosine_similarity(matrix_centered)
        elif self.similarity_method == "pearson":
            similarity = np.corrcoef(rating_T)
            similarity = np.nan_to_num(similarity, nan=0)
        else:
            similarity = cosine_similarity(matrix_centered)
            
        return similarity
    
    def predict(self, user_id: int, item_id: int) -> float:
        """预测用户对物品的评分"""
        if user_id not in self.user_idx_map or item_id not in self.item_idx_map:
            return self.item_mean[self.item_idx_map.get(item_id, 0)] if item_id in self.item_idx_map else 0
            
        u_idx = self.user_idx_map[user_id]
        i_idx = self.item_idx_map[item_id]
        
        # 找出用户评过分的物品
        user_rated_items = np.where(self.rating_matrix[u_idx, :] > 0)[0]
        
        if len(user_rated_items) == 0:
            return self.item_mean[i_idx]
            
        # 获取这些物品与目标物品的相似度
        similarities = self.item_similarity[i_idx, user_rated_items]
        
        # 过滤低相似度物品
        valid_mask = similarities >= self.min_similarity
        if np.sum(valid_mask) == 0:
            return self.item_mean[i_idx]
            
        valid_items = user_rated_items[valid_mask]
        valid_sims = similarities[valid_mask]
        
        # 选择top-k
        if len(valid_sims) > self.k_neighbors:
            top_k_idx = np.argsort(valid_sims)[-self.k_neighbors:]
            valid_items = valid_items[top_k_idx]
            valid_sims = valid_sims[top_k_idx]
            
        # 加权平均预测
        numerator = 0
        denominator = 0
        
        for item_idx, sim in zip(valid_items, valid_sims):
            if item_idx != i_idx:
                rating = self.rating_matrix[u_idx, item_idx]
                numerator += sim * rating
                denominator += abs(sim)
                
        if denominator == 0:
            return self.item_mean[i_idx]
            
        prediction = numerator / denominator
        prediction = np.clip(prediction, 1, 5)
        
        return prediction
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """为用户生成推荐列表"""
        if user_id not in self.user_idx_map:
            return []
            
        u_idx = self.user_idx_map[user_id]
        recommendations = []
        
        for item_id, i_idx in self.item_idx_map.items():
            if exclude_known:
                if self.rating_matrix[u_idx, i_idx] > 0:
                    continue
                    
            score = self.predict(user_id, item_id)
            recommendations.append((item_id, score))
            
        recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return recommendations[:n_recommendations]
    
    def get_item_neighbors(self, item_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """获取物品的最近邻"""
        if item_id not in self.item_idx_map:
            return []
            
        i_idx = self.item_idx_map[item_id]
        similarities = self.item_similarity[i_idx]
        
        # 排除自身
        similarities[i_idx] = -1
        
        # 获取top-k
        top_indices = np.argsort(similarities)[-n:][::-1]
        
        neighbors = []
        for idx in top_indices:
            if similarities[idx] > self.min_similarity:
                for orig_item_id, mapped_idx in self.item_idx_map.items():
                    if mapped_idx == idx:
                        neighbors.append((orig_item_id, similarities[idx]))
                        break
                        
        return neighbors


if __name__ == "__main__":
    # 测试
    import sys
    sys.path.insert(0, '/root/.openclaw/workspace/recommendation_system')
    
    from data.preprocess import DataGenerator
    
    # 生成测试数据
    generator = DataGenerator(n_users=100, n_items=50, avg_interactions=15, sparsity=0.9, seed=42)
    data = generator.generate_all_data()
    
    # 训练User-CF
    user_cf = UserBasedCF(k_neighbors=10)
    user_cf.fit(data['train'])
    
    # 预测
    prediction = user_cf.predict(0, 10)
    print(f"User-CF prediction for user 0, item 10: {prediction:.3f}")
    
    # 推荐
    recs = user_cf.recommend(0, n_recommendations=5)
    print(f"User-CF recommendations: {recs}")
    
    # 训练Item-CF
    item_cf = ItemBasedCF(k_neighbors=10)
    item_cf.fit(data['train'])
    
    prediction = item_cf.predict(0, 10)
    print(f"Item-CF prediction for user 0, item 10: {prediction:.3f}")
