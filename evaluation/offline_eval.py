"""
离线评估模块
计算准确率、召回率、NDCG等指标
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OfflineEvaluator:
    """离线评估器"""
    
    def __init__(
        self,
        k_values: List[int] = [5, 10, 20]
    ):
        """
        Args:
            k_values: 评估的K值列表
        """
        self.k_values = k_values
        
    def evaluate_recommendations(
        self,
        recommendations: Dict[int, List[Tuple[int, float]]],
        test_data: pd.DataFrame,
        ratings_matrix: np.ndarray = None
    ) -> Dict[str, float]:
        """
        评估推荐结果
        
        Args:
            recommendations: 推荐结果 {user_id: [(item_id, score), ...]}
            test_data: 测试集数据
            ratings_matrix: 评分矩阵（可选，用于真实评分）
            
        Returns:
            评估指标字典
        """
        # 构建真实标签
        ground_truth = self._build_ground_truth(test_data)
        
        # 计算各项指标
        metrics = {}
        
        # Precision@K, Recall@K
        for k in self.k_values:
            precision_k, recall_k = self._calculate_precision_recall_at_k(
                recommendations, ground_truth, k
            )
            metrics[f'precision@{k}'] = precision_k
            metrics[f'recall@{k}'] = recall_k
        
        # NDCG@K
        for k in self.k_values:
            ndcg_k = self._calculate_ndcg_at_k(recommendations, ground_truth, k)
            metrics[f'ndcg@{k}'] = ndcg_k
        
        # MRR (Mean Reciprocal Rank)
        metrics['mrr'] = self._calculate_mrr(recommendations, ground_truth)
        
        # Hit Rate
        metrics['hit_rate'] = self._calculate_hit_rate(recommendations, ground_truth)
        
        # Coverage
        metrics['coverage'] = self._calculate_coverage(recommendations, test_data)
        
        return metrics
    
    def _build_ground_truth(self, test_data: pd.DataFrame) -> Dict[int, set]:
        """构建真实标签"""
        ground_truth = defaultdict(set)
        
        for _, row in test_data.iterrows():
            ground_truth[row['user_id']].add(row['item_id'])
            
        return dict(ground_truth)
    
    def _calculate_precision_recall_at_k(
        self,
        recommendations: Dict[int, List[Tuple[int, float]]],
        ground_truth: Dict[int, set],
        k: int
    ) -> Tuple[float, float]:
        """计算Precision@K和Recall@K"""
        total_precision = 0.0
        total_recall = 0.0
        n_users = 0
        
        for user_id, true_items in ground_truth.items():
            if user_id not in recommendations:
                continue
                
            # 获取前K个推荐
            top_k_items = set([
                item_id for item_id, _ in recommendations[user_id][:k]
            ])
            
            # 计算命中
            hits = len(top_k_items & true_items)
            
            # Precision
            precision = hits / k if k > 0 else 0
            total_precision += precision
            
            # Recall
            recall = hits / len(true_items) if len(true_items) > 0 else 0
            total_recall += recall
            
            n_users += 1
        
        if n_users == 0:
            return 0.0, 0.0
            
        return total_precision / n_users, total_recall / n_users
    
    def _calculate_ndcg_at_k(
        self,
        recommendations: Dict[int, List[Tuple[int, float]]],
        ground_truth: Dict[int, set],
        k: int
    ) -> float:
        """计算NDCG@K"""
        total_ndcg = 0.0
        n_users = 0
        
        for user_id, true_items in ground_truth.items():
            if user_id not in recommendations:
                continue
                
            # 推荐列表
            rec_items = [item_id for item_id, _ in recommendations[user_id][:k]]
            
            # DCG
            dcg = 0.0
            for i, item in enumerate(rec_items):
                if item in true_items:
                    dcg += 1.0 / np.log2(i + 2)  # i+2 because i starts from 0
            
            # IDCG
            idcg = 0.0
            for i in range(min(k, len(true_items))):
                idcg += 1.0 / np.log2(i + 2)
            
            # NDCG
            ndcg = dcg / idcg if idcg > 0 else 0
            total_ndcg += ndcg
            n_users += 1
        
        if n_users == 0:
            return 0.0
            
        return total_ndcg / n_users
    
    def _calculate_mrr(
        self,
        recommendations: Dict[int, List[Tuple[int, float]]],
        ground_truth: Dict[int, set]
    ) -> float:
        """计算MRR (Mean Reciprocal Rank)"""
        total_mrr = 0.0
        n_users = 0
        
        for user_id, true_items in ground_truth.items():
            if user_id not in recommendations:
                continue
                
            # 找到第一个命中的位置
            rr = 0.0
            for i, (item_id, _) in enumerate(recommendations[user_id]):
                if item_id in true_items:
                    rr = 1.0 / (i + 1)
                    break
                    
            total_mrr += rr
            n_users += 1
        
        if n_users == 0:
            return 0.0
            
        return total_mrr / n_users
    
    def _calculate_hit_rate(
        self,
        recommendations: Dict[int, List[Tuple[int, float]]],
        ground_truth: Dict[int, set]
    ) -> float:
        """计算Hit Rate（至少命中一次的用户的比例）"""
        hits = 0
        n_users = 0
        
        for user_id, true_items in ground_truth.items():
            if user_id not in recommendations:
                continue
                
            top_k_items = set([
                item_id for item_id, _ in recommendations[user_id]
            ])
            
            if len(top_k_items & true_items) > 0:
                hits += 1
                
            n_users += 1
        
        if n_users == 0:
            return 0.0
            
        return hits / n_users
    
    def _calculate_coverage(
        self,
        recommendations: Dict[int, List[Tuple[int, float]]],
        test_data: pd.DataFrame
    ) -> float:
        """计算覆盖率（推荐物品占所有物品的比例）"""
        all_recommended_items = set()
        all_items = set(test_data['item_id'].unique())
        
        for rec_list in recommendations.values():
            for item_id, _ in rec_list:
                all_recommended_items.add(item_id)
        
        if len(all_items) == 0:
            return 0.0
            
        return len(all_recommended_items & all_items) / len(all_items)
    
    def evaluate_per_user(
        self,
        recommendations: Dict[int, List[Tuple[int, float]]],
        test_data: pd.DataFrame,
        k: int = 10
    ) -> pd.DataFrame:
        """
        逐用户评估
        
        Returns:
            包含每个用户评估指标的DataFrame
        """
        ground_truth = self._build_ground_truth(test_data)
        
        results = []
        for user_id, true_items in ground_truth.items():
            if user_id not in recommendations:
                continue
                
            top_k_items = [item_id for item_id, _ in recommendations[user_id][:k]]
            
            # 计算命中
            hits = len(set(top_k_items) & true_items)
            
            precision = hits / k
            recall = hits / len(true_items) if len(true_items) > 0 else 0
            
            # NDCG
            dcg = 0.0
            for i, item in enumerate(top_k_items):
                if item in true_items:
                    dcg += 1.0 / np.log2(i + 2)
                    
            idcg = 0.0
            for i in range(min(k, len(true_items))):
                idcg += 1.0 / np.log2(i + 2)
                
            ndcg = dcg / idcg if idcg > 0 else 0
            
            results.append({
                'user_id': user_id,
                'precision': precision,
                'recall': recall,
                'ndcg': ndcg,
                'n_true_items': len(true_items),
                'n_recommended_hits': hits
            })
            
        return pd.DataFrame(results)
    
    def compare_models(
        self,
        model_results: Dict[str, Dict[str, float]]
    ) -> pd.DataFrame:
        """
        比较多个模型的评估结果
        
        Args:
            model_results: {model_name: metrics_dict}
            
        Returns:
            比较结果表格
        """
        comparison = []
        
        for model_name, metrics in model_results.items():
            row = {'model': model_name}
            row.update(metrics)
            comparison.append(row)
            
        df = pd.DataFrame(comparison)
        return df.sort_values('ndcg@10', ascending=False)
    
    def cross_validate(
        self,
        data: pd.DataFrame,
        recommender,
        n_folds: int = 5,
        k: int = 10
    ) -> Dict[str, List[float]]:
        """
        K折交叉验证
        
        Returns:
            各指标的交叉验证结果
        """
        from sklearn.model_selection import KFold
        
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        all_metrics = {
            'precision': [], 'recall': [], 'ndcg': [], 'mrr': []
        }
        
        for fold, (train_idx, test_idx) in enumerate(kfold.split(data)):
            train_data = data.iloc[train_idx]
            test_data = data.iloc[test_idx]
            
            # 训练推荐器
            fold_recommender = recommender.copy()
            fold_recommender.fit(train_data)
            
            # 生成推荐
            recommendations = {}
            for user_id in test_data['user_id'].unique():
                recs = fold_recommender.recommend(user_id, n_recommendations=k)
                recommendations[user_id] = recs
            
            # 评估
            metrics = self.evaluate_recommendations(recommendations, test_data)
            
            for key in all_metrics:
                all_metrics[key].append(metrics.get(f'{key}@{k}', 0))
            
            logger.info(f"Fold {fold + 1}/{n_folds} completed")
        
        # 计算均值和标准差
        cv_results = {}
        for key, values in all_metrics.items():
            cv_results[f'{key}_mean'] = np.mean(values)
            cv_results[f'{key}_std'] = np.std(values)
            cv_results[f'{key}_values'] = values
            
        return cv_results


class ABTestEvaluator:
    """A/B测试评估器"""
    
    def __init__(
        self,
        control_recommender,
        treatment_recommender,
        traffic_split: float = 0.5,
        random_state: int = 42
    ):
        """
        Args:
            control_recommender: 对照组推荐器
            treatment_recommender: 实验组推荐器
            traffic_split: 流量分割比例
            random_state: 随机种子
        """
        self.control = control_recommender
        self.treatment = treatment_recommender
        self.traffic_split = traffic_split
        self.random_state = random_state
        
    def run_ab_test(
        self,
        interactions: pd.DataFrame,
        n_recommendations: int = 10
    ) -> Dict[str, float]:
        """
        运行A/B测试
        
        Returns:
            对照组和实验组的评估指标
        """
        np.random.seed(self.random_state)
        
        # 分割用户
        users = interactions['user_id'].unique()
        n_users = len(users)
        
        control_users = set(np.random.choice(users, int(n_users * self.traffic_split), replace=False))
        treatment_users = set(users) - control_users
        
        # 生成推荐
        control_recs = {}
        treatment_recs = {}
        
        for user_id in control_users:
            recs = self.control.recommend(user_id, n_recommendations)
            control_recs[user_id] = recs
            
        for user_id in treatment_users:
            recs = self.treatment.recommend(user_id, n_recommendations)
            treatment_recs[user_id] = recs
        
        # 构建测试数据（模拟用户行为）
        control_test = interactions[interactions['user_id'].isin(control_users)]
        treatment_test = interactions[interactions['user_id'].isin(treatment_users)]
        
        # 评估
        evaluator = OfflineEvaluator(k_values=[10])
        
        control_metrics = evaluator.evaluate_recommendations(control_recs, control_test)
        treatment_metrics = evaluator.evaluate_recommendations(treatment_recs, treatment_test)
        
        return {
            'control': control_metrics,
            'treatment': treatment_metrics,
            'control_users': len(control_users),
            'treatment_users': len(treatment_users),
            'lift': {
                key: (treatment_metrics.get(key, 0) - control_metrics.get(key, 0)) / 
                     (control_metrics.get(key, 1e-10) + 1e-10)
                for key in control_metrics.keys()
            }
        }
    
    def print_ab_results(self, results: Dict[str, Any]):
        """打印A/B测试结果"""
        print("\n" + "="*60)
        print("A/B Test Results")
        print("="*60)
        
        print(f"\nSample Sizes:")
        print(f"  Control: {results['control_users']} users")
        print(f"  Treatment: {results['treatment_users']} users")
        
        print(f"\nMetrics:")
        print(f"{'Metric':<15} {'Control':<12} {'Treatment':<12} {'Lift':<12}")
        print("-" * 55)
        
        for key in ['precision@10', 'recall@10', 'ndcg@10', 'mrr', 'hit_rate']:
            control_val = results['control'].get(key, 0)
            treatment_val = results['treatment'].get(key, 0)
            lift = results['lift'].get(key, 0)
            
            print(f"{key:<15} {control_val:<12.4f} {treatment_val:<12.4f} {lift:>+.2%}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/root/.openclaw/workspace/recommendation_system')
    
    from data.preprocess import DataGenerator
    from models.user_cf import UserBasedCF
    
    # 生成测试数据
    generator = DataGenerator(n_users=100, n_items=50, avg_interactions=15, sparsity=0.9, seed=42)
    data = generator.generate_all_data()
    
    # 训练推荐器
    user_cf = UserBasedCF(k_neighbors=10)
    user_cf.fit(data['train'])
    
    # 生成推荐
    recommendations = {}
    for user_id in data['test']['user_id'].unique():
        recs = user_cf.recommend(user_id, n_recommendations=10)
        recommendations[user_id] = recs
    
    # 评估
    evaluator = OfflineEvaluator(k_values=[5, 10, 20])
    metrics = evaluator.evaluate_recommendations(
        recommendations,
        data['test']
    )
    
    print("Offline Evaluation Results:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # 逐用户评估
    user_metrics = evaluator.evaluate_per_user(recommendations, data['test'], k=10)
    print(f"\nUser-level metrics summary:")
    print(user_metrics.describe())
