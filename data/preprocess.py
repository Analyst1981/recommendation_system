"""
数据预处理模块
生成推荐系统所需的训练/测试数据
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import random


class DataGenerator:
    """生成模拟推荐系统数据集"""
    
    def __init__(
        self,
        n_users: int = 1000,
        n_items: int = 500,
        n_categories: int = 20,
        avg_interactions: int = 20,
        sparsity: float = 0.8,
        seed: int = 42
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.n_categories = n_categories
        self.avg_interactions = avg_interactions
        self.sparsity = sparsity
        self.seed = seed
        
        random.seed(seed)
        np.random.seed(seed)
        
    def generate_item_categories(self) -> Dict[int, int]:
        """生成物品类别信息"""
        item_categories = {}
        for item_id in range(self.n_items):
            item_categories[item_id] = random.randint(0, self.n_categories - 1)
        return item_categories
    
    def generate_item_texts(self) -> Dict[int, str]:
        """生成物品文本描述"""
        categories = [
            "电子产品", "服装", "食品", "图书", "运动器材",
            "家居用品", "美妆", "母婴", "玩具", "汽车配件",
            "办公用品", "户外装备", "宠物用品", "健康护理", "数码配件",
            "箱包", "鞋履", "手表", "珠宝", "乐器"
        ]
        
        adjectives = ["优质", "时尚", "经典", "便携", "耐用", "智能", "专业", "经济"]
        materials = ["金属", "塑料", "布料", "皮革", "木质", "玻璃", "陶瓷"]
        
        item_texts = {}
        for item_id in range(self.n_items):
            category = categories[item_id % len(categories)]
            adj = random.choice(adjectives)
            material = random.choice(materials)
            item_text = f"{adj}{category}，{material}材质制造，品质保证"
            item_texts[item_id] = item_text
        return item_texts
    
    def generate_interactions(
        self,
        explicit_feedback: bool = False,
        implicit_weight: float = 1.0
    ) -> Tuple[pd.DataFrame, Dict[int, List[int]]]:
        """
        生成用户-物品交互数据
        
        Args:
            explicit_feedback: 是否生成显式评分
            implicit_weight: 隐式反馈权重（点击次数等）
            
        Returns:
            interactions: 交互数据DataFrame
            user_items: 用户交互物品字典
        """
        # 计算总交互数量
        total_interactions = int(self.n_users * self.n_items * (1 - self.sparsity))
        
        # 生成交互
        interactions = []
        user_items = defaultdict(list)
        
        # 物品热度（长尾分布）
        item_popularity = np.random.zipf(1.5, self.n_items) + 1
        item_popularity = item_popularity / item_popularity.sum()
        
        for _ in range(total_interactions):
            # 按热度选择物品
            item_id = np.random.choice(self.n_items, p=item_popularity)
            
            # 按均匀分布选择用户
            user_id = random.randint(0, self.n_users - 1)
            
            if user_id not in user_items[item_id]:
                user_items[user_id].append(item_id)
                
                if explicit_feedback:
                    # 生成1-5的评分
                    rating = random.randint(1, 5)
                    interactions.append({
                        'user_id': user_id,
                        'item_id': item_id,
                        'rating': rating,
                        'timestamp': random.randint(1, 1000)
                    })
                else:
                    # 隐式反馈：点击次数
                    clicks = random.randint(1, 10)
                    interactions.append({
                        'user_id': user_id,
                        'item_id': item_id,
                        'rating': clicks * implicit_weight,
                        'timestamp': random.randint(1, 1000)
                    })
        
        df = pd.DataFrame(interactions)
        return df, user_items
    
    def generate_test_interactions(
        self,
        train_interactions: pd.DataFrame,
        test_ratio: float = 0.2,
        strategy: str = "leave_one_last"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        生成测试集
        
        Args:
            train_interactions: 训练集交互
            test_ratio: 测试集比例
            strategy: 划分策略（leave_one_last, random）
        """
        if strategy == "leave_one_last":
            # 每个用户最后一个交互作为测试
            train_df = train_interactions.sort_values('timestamp')
            test_items = []
            
            for user_id, group in train_df.groupby('user_id'):
                last_item = group.iloc[-1]
                test_items.append({
                    'user_id': user_id,
                    'item_id': last_item['item_id'],
                    'rating': last_item['rating']
                })
                
            train_items = train_df.groupby('user_id').apply(
                lambda x: x.iloc[:-1]
            ).reset_index(drop=True)
            
            test_df = pd.DataFrame(test_items)
            
        else:
            # 随机划分
            n_test = int(len(train_interactions) * test_ratio)
            test_indices = random.sample(range(len(train_interactions)), n_test)
            
            test_df = train_interactions.iloc[test_indices].copy()
            train_df = train_interactions.drop(train_interactions.index[test_indices])
        
        return train_df, test_df
    
    def generate_cold_start_users(
        self,
        n_cold_users: int = 50,
        max_interactions: int = 3
    ) -> pd.DataFrame:
        """生成冷启动用户（少量交互）"""
        cold_users = []
        for _ in range(n_cold_users):
            user_id = self.n_users + _  # 使用新的用户ID
            n_interactions = random.randint(1, max_interactions)
            
            for __ in range(n_interactions):
                item_id = random.randint(0, self.n_items - 1)
                cold_users.append({
                    'user_id': user_id,
                    'item_id': item_id,
                    'rating': random.randint(1, 5),
                    'is_cold': True
                })
                
        return pd.DataFrame(cold_users)
    
    def generate_all_data(self) -> Dict:
        """生成完整数据集"""
        # 生成物品信息
        item_categories = self.generate_item_categories()
        item_texts = self.generate_item_texts()
        
        # 生成交互数据
        interactions, user_items = self.generate_interactions(
            explicit_feedback=True
        )
        
        # 划分训练测试集
        train_df, test_df = self.generate_test_interactions(
            interactions,
            test_ratio=0.2
        )
        
        # 生成冷启动数据
        cold_start_df = self.generate_cold_start_users()
        
        return {
            'train': train_df,
            'test': test_df,
            'cold_start': cold_start_df,
            'item_categories': item_categories,
            'item_texts': item_texts,
            'user_items': dict(user_items)
        }


class DataPreprocessor:
    """数据预处理工具"""
    
    @staticmethod
    def build_user_item_matrix(
        interactions: pd.DataFrame,
        n_users: int = None,
        n_items: int = None,
        rating_col: str = 'rating',
        user_col: str = 'user_id',
        item_col: str = 'item_id'
    ) -> Tuple[np.ndarray, Dict[int, int], Dict[int, int]]:
        """
        构建用户-物品交互矩阵
        
        Returns:
            matrix: 交互矩阵
            user_idx_map: 用户ID到索引的映射
            item_idx_map: 物品ID到索引的映射
        """
        users = interactions[user_col].unique()
        items = interactions[item_col].unique()
        
        user_idx = {u: i for i, u in enumerate(sorted(users))}
        item_idx = {it: i for i, it in enumerate(sorted(items))}
        
        n_users = n_users or len(users)
        n_items = n_items or len(items)
        
        matrix = np.zeros((n_users, n_items))
        
        for _, row in interactions.iterrows():
            u_idx = user_idx.get(row[user_col])
            i_idx = item_idx.get(row[item_col])
            if u_idx is not None and i_idx is not None:
                matrix[u_idx, i_idx] = row[rating_col]
                
        return matrix, user_idx, item_idx
    
    @staticmethod
    def compute_sparsity(matrix: np.ndarray) -> float:
        """计算矩阵稀疏度"""
        total_elements = matrix.shape[0] * matrix.shape[1]
        non_zero = np.count_nonzero(matrix)
        return 1 - (non_zero / total_elements)
    
    @staticmethod
    def filter_by_threshold(
        interactions: pd.DataFrame,
        min_user_interactions: int = 5,
        min_item_interactions: int = 5
    ) -> pd.DataFrame:
        """过滤交互数量过少的用户和物品"""
        # 统计每个用户和物品的交互次数
        user_counts = interactions.groupby('user_id').size()
        item_counts = interactions.groupby('item_id').size()
        
        # 过滤
        valid_users = user_counts[user_counts >= min_user_interactions].index
        valid_items = item_counts[item_counts >= min_item_interactions].index
        
        filtered = interactions[
            (interactions['user_id'].isin(valid_users)) &
            (interactions['item_id'].isin(valid_items))
        ]
        
        return filtered


if __name__ == "__main__":
    # 测试数据生成
    generator = DataGenerator(
        n_users=100,
        n_items=50,
        avg_interactions=10,
        sparsity=0.9
    )
    
    data = generator.generate_all_data()
    print(f"训练集大小: {len(data['train'])}")
    print(f"测试集大小: {len(data['test'])}")
    print(f"冷启动用户: {len(data['cold_start'])}")
