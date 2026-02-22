"""
融合策略模块
1. 加权融合：根据数据稀疏度动态调整算法权重
2. 级联融合：先用内容推荐解决冷启动，再用协同过滤优化精度
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlgorithmType(Enum):
    """算法类型枚举"""
    USER_CF = "user_cf"
    ITEM_CF = "item_cf"
    CONTENT = "content"
    SVD = "svd"


@dataclass
class FusionConfig:
    """融合配置"""
    strategy: str = "adaptive"  # weighted, cascade, adaptive
    initial_weights: Dict[str, float] = None
    sparsity_ranges: List[Dict] = None
    cold_start_thresholds: Dict[str, int] = None


class WeightedFusionRecommender:
    """
    加权融合推荐器
    
    根据数据稀疏度动态调整各算法权重
    - 数据密集时：协同过滤权重较高
    - 数据稀疏时：内容推荐权重较高
    """
    
    def __init__(
        self,
        config: FusionConfig = None,
        **kwargs
    ):
        """
        Args:
            config: 融合配置
            **kwargs: 各推荐器参数
        """
        self.config = config or FusionConfig()
        
        # 默认权重配置
        self.default_weights = {
            'user_cf': 0.3,
            'item_cf': 0.2,
            'content': 0.2,
            'svd': 0.3
        }
        
        # 稀疏度区间配置
        self.sparsity_ranges = self.config.sparsity_ranges or [
            {'max_sparsity': 0.8, 'weights': {
                'user_cf': 0.15, 'item_cf': 0.15, 'content': 0.4, 'svd': 0.3
            }},
            {'max_sparsity': 0.9, 'weights': {
                'user_cf': 0.25, 'item_cf': 0.2, 'content': 0.25, 'svd': 0.3
            }},
            {'max_sparsity': 0.95, 'weights': {
                'user_cf': 0.3, 'item_cf': 0.25, 'content': 0.15, 'svd': 0.3
            }},
            {'max_sparsity': 1.0, 'weights': {
                'user_cf': 0.35, 'item_cf': 0.3, 'content': 0.1, 'svd': 0.25
            }}
        ]
        
        # 各推荐器
        self.recommenders = {}
        self.weights = {}
        
    def add_recommender(
        self,
        name: str,
        recommender,
        weight: float = None
    ):
        """
        添加推荐器
        
        Args:
            name: 推荐器名称
            recommender: 推荐器对象
            weight: 初始权重
        """
        self.recommenders[name] = recommender
        self.weights[name] = weight or self.default_weights.get(name, 0.25)
        
    def compute_sparsity(
        self,
        interactions: pd.DataFrame,
        n_users: int = None,
        n_items: int = None
    ) -> float:
        """计算数据稀疏度"""
        n_users = n_users or interactions['user_id'].nunique()
        n_items = n_items or interactions['item_id'].nunique()
        
        total_interactions = len(interactions)
        total_possible = n_users * n_items
        
        sparsity = 1 - (total_interactions / total_possible)
        return min(sparsity, 1.0)
    
    def adjust_weights_by_sparsity(self, sparsity: float):
        """根据稀疏度调整权重"""
        for range_config in self.sparsity_ranges:
            if sparsity <= range_config['max_sparsity']:
                self.weights = range_config['weights'].copy()
                logger.info(f"Sparsity {sparsity:.2%} - Adjusted weights: {self.weights}")
                return
                
        # 默认使用最后一个区间
        self.weights = self.sparsity_ranges[-1]['weights'].copy()
    
    def predict(
        self,
        user_id: int,
        item_id: int,
        current_sparsity: float = None
    ) -> float:
        """
        融合预测
        
        Returns:
            加权融合后的预测评分
        """
        if current_sparsity is not None:
            self.adjust_weights_by_sparsity(current_sparsity)
            
        predictions = {}
        weights_sum = 0
        
        for name, recommender in self.recommenders.items():
            weight = self.weights.get(name, 0.25)
            
            try:
                pred = recommender.predict(user_id, item_id)
                if pred is not None and not np.isnan(pred):
                    predictions[name] = pred
                    weights_sum += weight
            except Exception as e:
                logger.warning(f"Prediction failed for {name}: {e}")
                
        if not predictions:
            return 0.0
            
        # 加权平均
        weighted_sum = sum(
            predictions.get(name, 0) * (self.weights.get(name, 0) / weights_sum)
            for name in self.recommenders
            if name in predictions
        )
        
        return weighted_sum
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        current_sparsity: float = None,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """
        融合推荐
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐数量
            current_sparsity: 当前数据稀疏度
            exclude_known: 是否排除已知物品
            
        Returns:
            融合后的推荐列表
        """
        if current_sparsity is not None:
            self.adjust_weights_by_sparsity(current_sparsity)
        
        # 收集各推荐器的结果
        all_recommendations = {}
        for name, recommender in self.recommenders.items():
            weight = self.weights.get(name, 0.25)
            
            try:
                recs = recommender.recommend(
                    user_id,
                    n_recommendations * 2,  # 获取更多以保证融合质量
                    exclude_known
                )
                
                for item_id, score in recs:
                    if item_id not in all_recommendations:
                        all_recommendations[item_id] = {}
                    all_recommendations[item_id][name] = score * weight
                    
            except Exception as e:
                logger.warning(f"Recommendation failed for {name}: {e}")
        
        # 融合得分
        final_scores = []
        for item_id, algo_scores in all_recommendations.items():
            # 计算加权平均得分
            total_weight = sum(self.weights.get(name, 0) for name in algo_scores)
            if total_weight > 0:
                fused_score = sum(score for name, score in algo_scores.items()) / total_weight
                final_scores.append((item_id, fused_score, algo_scores))
        
        # 排序
        final_scores.sort(key=lambda x: x[1], reverse=True)
        
        return [(item_id, score) for item_id, score, _ in final_scores[:n_recommendations]]
    
    def get_weight_analysis(self, user_id: int = None) -> Dict[str, Any]:
        """获取权重分析"""
        return {
            'current_weights': self.weights.copy(),
            'active_recommenders': list(self.recommenders.keys()),
            'strategy': self.config.strategy
        }


class CascadeFusionRecommender:
    """
    级联融合推荐器
    
    第一阶段：内容推荐（解决冷启动）
    第二阶段：协同过滤优化精度
    """
    
    def __init__(
        self,
        cold_start_user_threshold: int = 5,
        cold_start_item_threshold: int = 3,
        stage1_top_k: int = 30,
        stage2_top_k: int = 10,
        blend_ratio: float = 0.3
    ):
        """
        Args:
            cold_start_user_threshold: 新用户交互数阈值
            cold_start_item_threshold: 新物品交互数阈值
            stage1_top_k: 第一阶段候选物品数量
            stage2_top_k: 第二阶段返回数量
            blend_ratio: 冷启动用户时内容推荐权重
        """
        self.cold_start_user_threshold = cold_start_user_threshold
        self.cold_start_item_threshold = cold_start_item_threshold
        self.stage1_top_k = stage1_top_k
        self.stage2_top_k = stage2_top_k
        self.blend_ratio = blend_ratio
        
        self.content_recommender = None
        self.collaborative_recommender = None
        
        # 用户冷启动状态
        self.cold_users = set()
        self.user_interaction_counts = {}
        
    def fit(
        self,
        interactions: pd.DataFrame,
        content_recommender = None,
        collaborative_recommender = None,
        **kwargs
    ):
        """
        训练融合器
        
        Args:
            interactions: 交互数据
            content_recommender: 内容推荐器
            collaborative_recommender: 协同过滤推荐器
        """
        # 保存推荐器
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender
        
        # 统计用户交互数量
        self.user_interaction_counts = interactions.groupby('user_id').size().to_dict()
        
        # 识别冷启动用户
        for user_id, count in self.user_interaction_counts.items():
            if count < self.cold_start_user_threshold:
                self.cold_users.add(user_id)
        
        logger.info(f"Cascade fusion trained. Cold start users: {len(self.cold_users)}")
        
        return self
    
    def is_cold_user(self, user_id: int) -> bool:
        """判断是否为冷启动用户"""
        if user_id not in self.user_interaction_counts:
            return True
        return self.user_interaction_counts.get(user_id, 0) < self.cold_start_user_threshold
    
    def is_cold_item(self, item_id: int, interactions: pd.DataFrame) -> bool:
        """判断是否为冷启动物品"""
        item_count = interactions[interactions['item_id'] == item_id].shape[0]
        return item_count < self.cold_start_item_threshold
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        interactions: pd.DataFrame = None,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """
        级联推荐
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐数量
            interactions: 交互数据（用于判断冷启动）
            exclude_known: 是否排除已知物品
            
        Returns:
            推荐列表
        """
        # 判断冷启动状态
        is_cold = self.is_cold_user(user_id)
        
        if is_cold and self.content_recommender is not None:
            # 冷启动用户：主要使用内容推荐
            logger.debug(f"User {user_id} is cold start, using content-based")
            return self._cold_start_recommend(
                user_id, n_recommendations, exclude_known
            )
        else:
            # 活跃用户：使用协同过滤优化
            logger.debug(f"User {user_id} is active, using collaborative filtering")
            return self._active_user_recommend(
                user_id, n_recommendations, exclude_known
            )
    
    def _cold_start_recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """冷启动用户推荐"""
        # 第一阶段：内容推荐生成候选集
        content_recs = []
        if self.content_recommender is not None:
            content_recs = self.content_recommender.recommend(
                user_id,
                self.stage1_top_k,
                exclude_known
            )
        
        if not content_recs:
            # 如果内容推荐也无效，返回热门物品
            return self._get_popular_items(n)
        
        # 融合协同过滤（如果可用）
        if self.collaborative_recommender is not None:
            cf_recs = self.collaborative_recommender.recommend(
                user_id,
                self.stage1_top_k,
                exclude_known
            )
            
            # 融合
            merged_scores = {}
            for item_id, score in content_recs:
                merged_scores[item_id] = {
                    'content': score * (1 - self.blend_ratio),
                    'collaborative': 0
                }
                
            for item_id, score in cf_recs:
                if item_id in merged_scores:
                    merged_scores[item_id]['collaborative'] = score * self.blend_ratio
                else:
                    merged_scores[item_id] = {
                        'content': 0,
                        'collaborative': score * self.blend_ratio
                    }
            
            # 计算最终得分
            final_recs = []
            for item_id, scores in merged_scores.items():
                final_score = scores['content'] + scores['collaborative']
                final_recs.append((item_id, final_score))
                
            final_recs.sort(key=lambda x: x[1], reverse=True)
            return final_recs[:n]
        
        return content_recs[:n]
    
    def _active_user_recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """活跃用户推荐"""
        # 首先尝试协同过滤
        if self.collaborative_recommender is not None:
            cf_recs = self.collaborative_recommender.recommend(
                user_id, n * 2, exclude_known
            )
            
            # 如果协同过滤结果足够
            if len(cf_recs) >= n:
                return cf_recs[:n]
        
        # 协同过滤不足，使用融合
        all_recs = {}
        
        # 收集各推荐器结果
        if self.collaborative_recommender is not None:
            for item_id, score in self.collaborative_recommender.recommend(
                user_id, self.stage1_top_k, exclude_known
            ):
                all_recs[item_id] = {'cf': score}
        
        if self.content_recommender is not None:
            for item_id, score in self.content_recommender.recommend(
                user_id, self.stage1_top_k, exclude_known
            ):
                if item_id in all_recs:
                    all_recs[item_id]['content'] = score
                else:
                    all_recs[item_id] = {'content': score}
        
        # 融合
        final_recs = []
        for item_id, scores in all_recs.items():
            cf_score = scores.get('cf', 0)
            content_score = scores.get('content', 0)
            
            # 活跃用户：协同过滤权重较高
            fused_score = 0.7 * cf_score + 0.3 * content_score
            final_recs.append((item_id, fused_score))
        
        final_recs.sort(key=lambda x: x[1], reverse=True)
        return final_recs[:n]
    
    def _get_popular_items(self, n: int = 10) -> List[Tuple[int, float]]:
        """获取热门物品"""
        if self.content_recommender is not None:
            return self.content_recommender.recommend(-1, n, exclude_known=False)
        return []
    
    def set_cold_start_params(self, user_threshold: int = None, item_threshold: int = None):
        """设置冷启动参数"""
        if user_threshold is not None:
            self.cold_start_user_threshold = user_threshold
        if item_threshold is not None:
            self.cold_start_item_threshold = item_threshold


class AdaptiveFusionRecommender:
    """
    自适应融合推荐器
    
    根据用户状态自动选择最优融合策略
    - 冷启动：级联融合（内容为主）
    - 活跃用户：加权融合（协同过滤为主）
    """
    
    def __init__(
        self,
        cold_start_threshold: int = 5,
        sparsity_threshold: float = 0.95
    ):
        """
        Args:
            cold_start_threshold: 冷启动用户阈值
            sparsity_threshold: 稀疏度阈值
        """
        self.cold_start_threshold = cold_start_threshold
        self.sparsity_threshold = sparsity_threshold
        
        self.weighted_fusion = WeightedFusionRecommender()
        self.cascade_fusion = CascadeFusionRecommender()
        
        self.is_fitted = False
        
    def fit(
        self,
        interactions: pd.DataFrame,
        recommenders: Dict[str, Any],
        **kwargs
    ):
        """
        训练融合器
        
        Args:
            interactions: 交互数据
            recommenders: 推荐器字典
        """
        # 添加推荐器到各融合器
        for name, recommender in recommenders.items():
            self.weighted_fusion.add_recommender(name, recommender)
            self.cascade_fusion.content_recommender = recommender.get('content')
            self.cascade_fusion.collaborative_recommender = recommender.get('collaborative')
        
        # 训练级联融合器
        self.cascade_fusion.fit(interactions)
        
        # 计算稀疏度
        self.current_sparsity = self.weighted_fusion.compute_sparsity(interactions)
        logger.info(f"Current data sparsity: {self.current_sparsity:.2%}")
        
        self.is_fitted = True
        return self
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        interactions: pd.DataFrame = None,
        exclude_known: bool = True
    ) -> List[Tuple[int, float]]:
        """
        自适应推荐
        
        根据用户状态选择最优策略
        """
        if not self.is_fitted:
            logger.warning("Recommender not fitted!")
            return []
        
        # 判断用户状态
        user_interaction_count = 0
        if interactions is not None:
            user_interaction_count = interactions[
                interactions['user_id'] == user_id
            ].shape[0] if user_id in interactions['user_id'].values else 0
        
        is_cold_user = user_interaction_count < self.cold_start_threshold
        is_sparse_data = self.current_sparsity > self.sparsity_threshold
        
        if is_cold_user or is_sparse_data:
            # 冷启动或稀疏数据：使用级联融合
            logger.debug(f"Using cascade fusion for user {user_id}")
            return self.cascade_fusion.recommend(
                user_id, n_recommendations,
                interactions=interactions,
                exclude_known=exclude_known
            )
        else:
            # 活跃用户：使用加权融合
            logger.debug(f"Using weighted fusion for user {user_id}")
            return self.weighted_fusion.recommend(
                user_id, n_recommendations,
                current_sparsity=self.current_sparsity,
                exclude_known=exclude_known
            )
    
    def predict(
        self,
        user_id: int,
        item_id: int,
        interactions: pd.DataFrame = None
    ) -> float:
        """预测评分"""
        user_interaction_count = 0
        if interactions is not None:
            user_interaction_count = interactions[
                interactions['user_id'] == user_id
            ].shape[0] if user_id in interactions['user_id'].values else 0
        
        is_cold_user = user_interaction_count < self.cold_start_threshold
        
        if is_cold_user:
            if self.cascade_fusion.content_recommender is not None:
                return self.cascade_fusion.content_recommender.predict(user_id, item_id)
        else:
            return self.weighted_fusion.predict(
                user_id, item_id, current_sparsity=self.current_sparsity
            )
        
        return 0.0
    
    def get_fusion_strategy_info(self) -> Dict[str, Any]:
        """获取融合策略信息"""
        return {
            'sparsity': self.current_sparsity,
            'cold_start_threshold': self.cold_start_threshold,
            'sparsity_threshold': self.sparsity_threshold,
            'weighted_fusion': self.weighted_fusion.get_weight_analysis(),
            'cascade_fusion': {
                'cold_users_count': len(self.cascade_fusion.cold_users)
            }
        }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/root/.openclaw/workspace/recommendation_system')
    
    from data.preprocess import DataGenerator
    from models.user_cf import UserBasedCF, ItemBasedCF
    from models.content_based import ContentBasedRecommender
    from models.svd_plus_plus import SVDPlusPlus
    
    # 生成测试数据
    generator = DataGenerator(n_users=100, n_items=50, avg_interactions=15, sparsity=0.9, seed=42)
    data = generator.generate_all_data()
    
    # 训练各推荐器
    print("Training recommenders...")
    
    user_cf = UserBasedCF(k_neighbors=10)
    user_cf.fit(data['train'])
    
    item_cf = ItemBasedCF(k_neighbors=10)
    item_cf.fit(data['train'])
    
    content = ContentBasedRecommender()
    content.fit(data['train'], data['item_texts'], data['item_categories'])
    
    svd = SVDPlusPlus(n_factors=20, n_epochs=30)
    svd.fit(data['train'])
    
    # 测试加权融合
    print("\n=== Testing Weighted Fusion ===")
    weighted_fusion = WeightedFusionRecommender()
    weighted_fusion.add_recommender('user_cf', user_cf, 0.3)
    weighted_fusion.add_recommender('item_cf', item_cf, 0.2)
    weighted_fusion.add_recommender('content', content, 0.2)
    weighted_fusion.add_recommender('svd', svd, 0.3)
    
    sparsity = weighted_fusion.compute_sparsity(data['train'])
    print(f"Data sparsity: {sparsity:.2%}")
    
    pred = weighted_fusion.predict(0, 10, current_sparsity=sparsity)
    print(f"Fusion prediction for user 0, item 10: {pred:.3f}")
    
    recs = weighted_fusion.recommend(0, n_recommendations=5)
    print(f"Fusion recommendations: {recs}")
    
    # 测试级联融合
    print("\n=== Testing Cascade Fusion ===")
    cascade = CascadeFusionRecommender(
        cold_start_user_threshold=5,
        stage1_top_k=30
    )
    cascade.fit(
        data['train'],
        content_recommender=content,
        collaborative_recommender=user_cf
    )
    
    recs = cascade.recommend(0, n_recommendations=5)
    print(f"Cascade recommendations for active user: {recs}")
    
    # 测试自适应融合
    print("\n=== Testing Adaptive Fusion ===")
    adaptive = AdaptiveFusionRecommender(cold_start_threshold=5)
    adaptive.fit(
        data['train'],
        recommenders={
            'content': content,
            'collaborative': user_cf
        }
    )
    
    recs = adaptive.recommend(0, n_recommendations=5)
    print(f"Adaptive recommendations: {recs}")
