"""
推荐系统主程序
整合所有组件，提供完整的训练和评估流程
"""

import numpy as np
import pandas as pd
import yaml
import logging
from typing import Dict, List, Tuple, Any
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RecommendationSystem:
    """推荐系统主类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化推荐系统
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # 各推荐器
        self.user_cf = None
        self.item_cf = None
        self.content_recommender = None
        self.svd = None
        self.fusion_recommender = None
        
        # 数据
        self.train_data = None
        self.test_data = None
        self.item_texts = None
        self.item_categories = None
        
        # 评估器
        from evaluation.offline_eval import OfflineEvaluator
        self.evaluator = OfflineEvaluator(
            k_values=self.config['evaluation']['k_values']
        )
        
    def load_data(self, data_generator):
        """加载数据"""
        logger.info("Loading data...")
        
        data = data_generator.generate_all_data()
        
        self.train_data = data['train']
        self.test_data = data['test']
        self.item_texts = data['item_texts']
        self.item_categories = data['item_categories']
        
        logger.info(f"Train size: {len(self.train_data)}")
        logger.info(f"Test size: {len(self.test_data)}")
        logger.info(f"Unique users: {self.train_data['user_id'].nunique()}")
        logger.info(f"Unique items: {self.train_data['item_id'].nunique()}")
        
        return self
    
    def train(self):
        """训练所有推荐器"""
        logger.info("="*50)
        logger.info("Starting Model Training")
        logger.info("="*50)
        
        # User-CF
        logger.info("\n[1/4] Training User-CF...")
        from models.user_cf import UserBasedCF
        user_cf_config = self.config['user_cf']
        self.user_cf = UserBasedCF(
            k_neighbors=user_cf_config['k_neighbors'],
            similarity_method=user_cf_config['similarity_method'],
            min_similarity=user_cf_config['min_similarity']
        )
        self.user_cf.fit(self.train_data)
        
        # Item-CF
        logger.info("\n[2/4] Training Item-CF...")
        from models.user_cf import ItemBasedCF
        item_cf_config = self.config['item_cf']
        self.item_cf = ItemBasedCF(
            k_neighbors=item_cf_config['k_neighbors'],
            similarity_method=item_cf_config['similarity_method'],
            min_similarity=item_cf_config['min_similarity']
        )
        self.item_cf.fit(self.train_data)
        
        # Content-Based
        logger.info("\n[3/4] Training Content-Based...")
        from models.content_based import ContentBasedRecommender
        content_config = self.config['content_based']
        self.content_recommender = ContentBasedRecommender(
            max_features=content_config['tfidf']['max_features'],
            min_df=content_config['tfidf']['min_df'],
            max_df=content_config['tfidf']['max_df'],
            ngram_range=tuple(content_config['tfidf']['ngram_range'])
        )
        self.content_recommender.fit(
            self.train_data,
            item_texts=self.item_texts,
            item_categories=self.item_categories
        )
        
        # SVD++
        logger.info("\n[4/4] Training SVD++...")
        from models.svd_plus_plus import SVDPlusPlus
        svd_config = self.config['svd_plus_plus']
        self.svd = SVDPlusPlus(
            n_factors=svd_config['n_factors'],
            reg_u=svd_config['reg_u'],
            reg_i=svd_config['reg_i'],
            reg_bu=svd_config['reg_bu'],
            reg_bi=svd_config['reg_bi'],
            learning_rate=svd_config['learning_rate'],
            n_epochs=svd_config['n_epochs']
        )
        self.svd.fit(self.train_data)
        
        logger.info("\nAll models trained successfully!")
        return self
    
    def build_fusion(self):
        """构建融合推荐器"""
        logger.info("\nBuilding fusion recommender...")
        
        from models.fusion import AdaptiveFusionRecommender, WeightedFusionRecommender
        
        fusion_config = self.config['fusion']
        
        if fusion_config['strategy'] == 'adaptive':
            self.fusion_recommender = AdaptiveFusionRecommender(
                cold_start_threshold=fusion_config['cascade']['cold_start_user_threshold']
            )
        else:
            self.fusion_recommender = WeightedFusionRecommender()
            
        # 添加各推荐器
        self.fusion_recommender.weighted_fusion.add_recommender(
            'user_cf', self.user_cf, self.config['user_cf']['weight']
        )
        self.fusion_recommender.weighted_fusion.add_recommender(
            'item_cf', self.item_cf, self.config['item_cf']['weight']
        )
        self.fusion_recommender.weighted_fusion.add_recommender(
            'content', self.content_recommender, self.config['content_based']['weight']
        )
        self.fusion_recommender.weighted_fusion.add_recommender(
            'svd', self.svd, self.config['svd_plus_plus']['weight']
        )
        
        # 级联融合配置
        if hasattr(self.fusion_recommender, 'cascade_fusion'):
            self.fusion_recommender.cascade_fusion.content_recommender = self.content_recommender
            self.fusion_recommender.cascade_fusion.collaborative_recommender = self.user_cf
        
        logger.info("Fusion recommender built successfully!")
        return self
    
    def evaluate_offline(self) -> Dict[str, Any]:
        """离线评估"""
        logger.info("\n" + "="*50)
        logger.info("Running Offline Evaluation")
        logger.info("="*50)
        
        results = {}
        
        # 评估各推荐器
        recommenders = {
            'User-CF': self.user_cf,
            'Item-CF': self.item_cf,
            'Content': self.content_recommender,
            'SVD++': self.svd,
            'Fusion': self.fusion_recommender
        }
        
        for name, recommender in recommenders.items():
            if recommender is None:
                continue
                
            logger.info(f"\nEvaluating {name}...")
            
            # 生成推荐
            recommendations = {}
            for user_id in self.test_data['user_id'].unique():
                recs = recommender.recommend(user_id, n_recommendations=10)
                recommendations[user_id] = recs
            
            # 评估
            metrics = self.evaluator.evaluate_recommendations(
                recommendations,
                self.test_data
            )
            results[name] = metrics
            
            # 打印结果
            print(f"\n{name} Results:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
        
        return results
    
    def evaluate_online(self) -> Dict[str, Any]:
        """在线模拟评估"""
        logger.info("\n" + "="*50)
        logger.info("Running Online Simulation")
        logger.info("="*50)
        
        from evaluation.online_simulator import OnlineSimulator
        
        # 创建模拟器
        simulator = OnlineSimulator(
            recommender=self.fusion_recommender,
            n_users=200,
            simulation_days=self.config['evaluation']['online_simulator']['simulation_days']
        )
        
        # 初始化用户和物品
        simulator.initialize_users(
            existing_users=list(self.train_data['user_id'].unique()),
            n_new_users=50
        )
        simulator.initialize_items(
            existing_items={
                i: {
                    'quality': 0.5 + (i % 5) * 0.1,
                    'price': 20 + (i % 20) * 10
                }
                for i in self.item_texts.keys()
            },
            n_new_items=20
        )
        
        # 运行模拟
        results = simulator.run_simulation()
        simulator.print_simulation_report(results)
        
        return results
    
    def recommend(
        self,
        user_id: int,
        n_recommendations: int = 10,
        algorithm: str = 'fusion'
    ) -> List[Tuple[int, float]]:
        """
        生成推荐
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐数量
            algorithm: 使用算法 (user_cf, item_cf, content, svd, fusion)
            
        Returns:
            推荐列表
        """
        if algorithm == 'user_cf':
            return self.user_cf.recommend(user_id, n_recommendations)
        elif algorithm == 'item_cf':
            return self.item_cf.recommend(user_id, n_recommendations)
        elif algorithm == 'content':
            return self.content_recommender.recommend(user_id, n_recommendations)
        elif algorithm == 'svd':
            return self.svd.recommend(user_id, n_recommendations)
        else:
            return self.fusion_recommender.recommend(user_id, n_recommendations)
    
    def get_similar_items(self, item_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """获取相似物品"""
        return self.content_recommender.get_similar_items(item_id, n)
    
    def get_popular_items(self, n: int = 10) -> List[int]:
        """获取热门物品"""
        item_counts = self.train_data.groupby('item_id').size()
        return item_counts.nlargest(n).index.tolist()


def main():
    """主函数"""
    import sys
    sys.path.insert(0, '/root/.openclaw/workspace/recommendation_system')
    
    from data.preprocess import DataGenerator
    
    # 创建推荐系统
    rec_sys = RecommendationSystem('/root/.openclaw/workspace/recommendation_system/config.yaml')
    
    # 生成数据
    generator = DataGenerator(
        n_users=500,
        n_items=200,
        n_categories=20,
        avg_interactions=15,
        sparsity=0.9,
        seed=42
    )
    rec_sys.load_data(generator)
    
    # 训练
    rec_sys.train()
    
    # 构建融合
    rec_sys.build_fusion()
    
    # 离线评估
    offline_results = rec_sys.evaluate_offline()
    
    # 在线模拟评估
    online_results = rec_sys.evaluate_online()
    
    # 示例推荐
    print("\n" + "="*50)
    print("Example Recommendations")
    print("="*50)
    
    for user_id in list(rec_sys.test_data['user_id'].unique())[:3]:
        print(f"\nRecommendations for User {user_id}:")
        
        fusion_recs = rec_sys.recommend(user_id, n_recommendations=5, algorithm='fusion')
        for i, (item_id, score) in enumerate(fusion_recs, 1):
            print(f"  {i}. Item {item_id}: {score:.3f}")
    
    print("\n" + "="*50)
    print("Recommendation System Demo Completed!")
    print("="*50)


if __name__ == "__main__":
    main()
