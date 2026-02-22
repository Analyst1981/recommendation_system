"""
基于内容的推荐算法
使用TF-IDF提取文本特征，计算物品相似度进行推荐
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContentBasedRecommender:
    """基于TF-IDF的内容推荐系统"""
    
    def __init__(
        self,
        max_features: int = 5000,
        min_df: int = 2,
        max_df: float = 0.95,
        ngram_range: Tuple[int, int] = (1, 2),
        weight: float = 0.2,
        item_texts: Dict[int, str] = None
    ):
        """
        Args:
            max_features: TF-IDF最大特征数
            min_df: 最小文档频率
            max_df: 最大文档频率
            ngram_range: n-gram范围
            weight: 在融合模型中的权重
            item_texts: 物品文本字典 {item_id: text}
        """
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.weight = weight
        
        # TF-IDF向量化器
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            stop_words=None  # 可根据需要添加停用词
        )
        
        self.item_texts = item_texts or {}
        self.item_vectors = None
        self.item_idx_map = None
        self.idx_item_map = None
        
        # 用户画像
        self.user_profiles = None
        self.user_idx_map = None
        
    def fit(
        self,
        interactions: pd.DataFrame,
        item_texts: Dict[int, str] = None,
        item_categories: Dict[int, int] = None
    ):
        """
        训练模型
        
        Args:
            interactions: 交互数据
            item_texts: 物品文本字典
            item_categories: 物品类别字典（可选，用于增强推荐）
        """
        self.item_texts = item_texts or self.item_texts
        
        if not self.item_texts:
            logger.warning("No item texts provided!")
            return self
            
        # 获取所有物品ID
        all_items = list(self.item_texts.keys())
        
        # 建立物品索引映射
        self.item_idx_map = {item_id: idx for idx, item_id in enumerate(all_items)}
        self.idx_item_map = {idx: item_id for item_id, idx in self.item_idx_map.items()}
        
        # 构建文本列表（按索引顺序）
        texts = [self.item_texts.get(item_id, "") for item_id in all_items]
        
        # TF-IDF向量化
        self.item_vectors = self.tfidf_vectorizer.fit_transform(texts)
        
        logger.info(f"Content-based model trained with {len(all_items)} items, "
                   f"feature dim: {self.item_vectors.shape[1]}")
        
        # 构建用户画像
        self._build_user_profiles(interactions)
        
        return self
    
    def _build_user_profiles(self, interactions: pd.DataFrame):
        """构建用户兴趣画像"""
        # 建立用户索引
        users = sorted(interactions['user_id'].unique())
        self.user_idx_map = {user_id: idx for idx, user_id in enumerate(users)}
        
        # 计算每个用户的画像向量
        n_users = len(users)
        n_features = self.item_vectors.shape[1]
        
        self.user_profiles = np.zeros((n_users, n_features))
        
        # 聚合用户交互物品的TF-IDF向量
        for _, row in interactions.iterrows():
            user_id = row['user_id']
            item_id = row['item_id']
            rating = row.get('rating', 1.0)
            
            if user_id in self.user_idx_map and item_id in self.item_idx_map:
                u_idx = self.user_idx_map[user_id]
                i_idx = self.item_idx_map[item_id]
                
                # 加权累加（使用评分作为权重）
                vector = self.item_vectors[i_idx].toarray().flatten()
                self.user_profiles[u_idx] += rating * vector
                
        # 归一化
        norms = np.linalg.norm(self.user_profiles, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.user_profiles = self.user_profiles / norms
        
        logger.info(f"Built user profiles for {n_users} users")
    
    def _get_item_vector(self, item_id: int) -> np.ndarray:
        """获取物品向量"""
        if item_id not in self.item_idx_map:
            return None
            
        idx = self.item_idx_map[item_id]
        return self.item_vectors[idx].toarray().flatten()
    
    def _get_user_profile(self, user_id: int) -> np.ndarray:
        """获取用户画像"""
        if user_id not in self.user_idx_map:
            return None
            
        idx = self.user_idx_map[user_id]
        return self.user_profiles[idx]
    
    def compute_item_similarity(self, item_id: int) -> np.ndarray:
        """计算目标物品与所有物品的相似度"""
        if item_id not in self.item_idx_map:
            return None
            
        item_vec = self._get_item_vector(item_id)
        similarities = cosine_similarity(item_vec.reshape(1, -1), self.item_vectors)[0]
        
        return similarities
    
    def predict(self, user_id: int, item_id: int) -> float:
        """预测用户对物品的兴趣度"""
        user_profile = self._get_user_profile(user_id)
        item_vector = self._get_item_vector(item_id)
        
        if user_profile is None or item_vector is None:
            return 0.0
            
        # 计算余弦相似度
        similarity = np.dot(user_profile, item_vector)
        
        # 归一化到0-1范围
        user_norm = np.linalg.norm(user_profile)
        item_norm = np.linalg.norm(item_vector)
        
        if user_norm > 0 and item_norm > 0:
            similarity = similarity / (user_norm * item_norm)
            
        return float(similarity)
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        exclude_known: bool = True,
        category_filter: int = None
    ) -> List[Tuple[int, float]]:
        """
        为用户生成推荐列表
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐数量
            exclude_known: 是否排除已交互物品
            category_filter: 类别过滤（可选）
        """
        user_profile = self._get_user_profile(user_id)
        
        if user_profile is None:
            logger.warning(f"User {user_id} not found in user profiles")
            # 冷启动用户：返回最热门物品
            return self._get_popular_items(n_recommendations)
            
        # 计算用户画像与所有物品的相似度
        similarities = cosine_similarity(
            user_profile.reshape(1, -1),
            self.item_vectors
        )[0]
        
        recommendations = []
        for idx, sim in enumerate(similarities):
            item_id = self.idx_item_map[idx]
            
            # 排除已交互物品
            if exclude_known and self._is_item_known(user_id, item_id):
                continue
                
            recommendations.append((item_id, float(sim)))
            
        # 按相似度排序
        recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return recommendations[:n_recommendations]
    
    def _is_item_known(self, user_id: int, item_id: int) -> bool:
        """检查用户是否已知该物品"""
        # 在实际应用中，这里应该查询用户历史记录
        return False
    
    def _get_popular_items(self, n: int = 10) -> List[Tuple[int, float]]:
        """获取热门物品（用于冷启动）"""
        # 计算每个物品的TF-IDF权重和（作为流行度代理）
        item_popularity = np.array(self.item_vectors.sum(axis=1)).flatten()
        
        # 归一化
        if item_popularity.max() > 0:
            item_popularity = item_popularity / item_popularity.max()
            
        items = list(self.item_idx_map.keys())
        popularity = [(item_id, item_popularity[idx]) 
                     for item_id, idx in self.item_idx_map.items()]
        
        popularity.sort(key=lambda x: x[1], reverse=True)
        
        return popularity[:n]
    
    def get_similar_items(
        self,
        item_id: int,
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """获取与指定物品相似的物品列表"""
        similarities = self.compute_item_similarity(item_id)
        
        if similarities is None:
            return []
            
        # 排除自身
        self_idx = self.item_idx_map[item_id]
        similarities[self_idx] = -1
        
        # 获取top-k
        top_indices = np.argsort(similarities)[-n:][::-1]
        
        similar_items = []
        for idx in top_indices:
            if similarities[idx] > 0:
                similar_items.append((self.idx_item_map[idx], float(similarities[idx])))
                
        return similar_items
    
    def find_similar_by_text(
        self,
        query_text: str,
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """根据文本查询找到相似物品"""
        # 将查询文本向量化
        query_vector = self.tfidf_vectorizer.transform([query_text])
        
        # 计算与所有物品的相似度
        similarities = cosine_similarity(query_vector, self.item_vectors)[0]
        
        # 获取top-k
        top_indices = np.argsort(similarities)[-n:][::-1]
        
        similar_items = []
        for idx in top_indices:
            similar_items.append((self.idx_item_map[idx], float(similarities[idx])))
            
        return similar_items
    
    def get_feature_importance(self, item_id: int, top_n: int = 10) -> List[Tuple[str, float]]:
        """获取物品的关键词及其权重"""
        if item_id not in self.item_idx_map:
            return []
            
        idx = self.item_idx_map[item_id]
        vector = self.item_vectors[idx].toarray().flatten()
        
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        
        # 获取top-n关键词
        top_indices = np.argsort(vector)[-top_n:][::-1]
        
        keywords = []
        for idx in top_indices:
            if vector[idx] > 0:
                keywords.append((feature_names[idx], float(vector[idx])))
                
        return keywords
    
    def get_user_top_categories(self, user_id: int, n: int = 3) -> List[int]:
        """获取用户最感兴趣的类别"""
        user_profile = self._get_user_profile(user_id)
        
        if user_profile is None:
            return []
            
        # 返回用户画像中权重最高的类别（需要类别信息）
        # 这里简化处理
        return []


class HybridContentRecommender:
    """混合内容推荐器（结合文本和类别信息）"""
    
    def __init__(
        self,
        text_weight: float = 0.7,
        category_weight: float = 0.3,
        **kwargs
    ):
        self.text_weight = text_weight
        self.category_weight = category_weight
        self.kwargs = kwargs
        
        self.content_recommender = ContentBasedRecommender(**kwargs)
        self.category_profiles = None
        self.item_categories = None
        
    def fit(
        self,
        interactions: pd.DataFrame,
        item_texts: Dict[int, str],
        item_categories: Dict[int, int] = None
    ):
        """训练模型"""
        # 训练内容推荐器
        self.content_recommender.fit(
            interactions,
            item_texts,
            item_categories
        )
        
        self.item_categories = item_categories
        
        if item_categories:
            # 构建类别画像
            self._build_category_profiles(interactions)
            
        return self
    
    def _build_category_profiles(self, interactions: pd.DataFrame):
        """构建用户类别偏好画像"""
        users = sorted(interactions['user_id'].unique())
        categories = list(set(self.item_categories.values()))
        
        self.category_profiles = {}
        
        for user_id in users:
            user_inters = interactions[interactions['user_id'] == user_id]
            
            category_counts = defaultdict(float)
            total_count = 0
            
            for _, row in user_inters.iterrows():
                item_id = row['item_id']
                rating = row.get('rating', 1.0)
                
                if item_id in self.item_categories:
                    cat = self.item_categories[item_id]
                    category_counts[cat] += rating
                    total_count += rating
                    
            # 归一化
            if total_count > 0:
                for cat in category_counts:
                    category_counts[cat] /= total_count
                    
            self.category_profiles[user_id] = dict(category_counts)
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """生成推荐"""
        # 内容推荐得分
        content_scores = self.content_recommender.recommend(
            user_id,
            n_recommendations * 2,
            exclude_known
        )
        
        if not content_scores:
            return self.content_recommender.recommend(
                user_id, n_recommendations, exclude_known
            )
        
        # 合并类别得分
        final_scores = {}
        for item_id, score in content_scores:
            final_scores[item_id] = {
                'content': score,
                'category': 0.0
            }
            
            # 添加类别得分
            if self.category_profiles and user_id in self.category_profiles:
                if item_id in self.item_categories:
                    cat = self.item_categories[item_id]
                    final_scores[item_id]['category'] = \
                        self.category_profiles[user_id].get(cat, 0.0)
        
        # 加权融合
        recommendations = []
        for item_id, scores in final_scores.items():
            total_score = (
                self.text_weight * scores['content'] +
                self.category_weight * scores['category']
            )
            recommendations.append((item_id, total_score))
            
        recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return recommendations[:n_recommendations]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/root/.openclaw/workspace/recommendation_system')
    
    from data.preprocess import DataGenerator
    
    # 生成测试数据
    generator = DataGenerator(n_users=100, n_items=50, avg_interactions=15, sparsity=0.9, seed=42)
    data = generator.generate_all_data()
    
    # 训练内容推荐模型
    content_recommender = ContentBasedRecommender(
        max_features=1000,
        min_df=2,
        ngram_range=(1, 2),
        weight=0.2
    )
    
    content_recommender.fit(
        data['train'],
        item_texts=data['item_texts'],
        item_categories=data['item_categories']
    )
    
    # 预测
    prediction = content_recommender.predict(0, 10)
    print(f"Content-based prediction for user 0, item 10: {prediction:.3f}")
    
    # 推荐
    recs = content_recommender.recommend(0, n_recommendations=5)
    print(f"Content-based recommendations: {recs}")
    
    # 查找相似物品
    similar = content_recommender.get_similar_items(0, n=5)
    print(f"Items similar to item 0: {similar}")
