"""
在线模拟评估模块
模拟真实在线环境，评估CTR、转化率等业务指标
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum
import random
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClickModel:
    """点击率模型（模拟用户点击行为）"""
    
    def __init__(
        self,
        base_ctr: float = 0.05,
        position_decay: float = 0.1,
        relevance_boost: float = 0.15,
        novelty_penalty: float = 0.02
    ):
        """
        Args:
            base_ctr: 基础点击率
            position_decay: 位置衰减系数
            relevance_boost: 相关性提升
            novelty_penalty: 新颖度惩罚
        """
        self.base_ctr = base_ctr
        self.position_decay = position_decay
        self.relevance_boost = relevance_boost
        self.novelty_penalty = novelty_penalty
        
    def predict_click_probability(
        self,
        position: int,
        relevance_score: float,
        is_new_item: bool = False,
        user_exposure_history: List[int] = None
    ) -> float:
        """
        预测点击概率
        
        Args:
            position: 推荐列表中的位置
            relevance_score: 相关性得分 (0-1)
            is_new_item: 是否为新物品
            user_exposure_history: 用户历史曝光物品列表
            
        Returns:
            点击概率 (0-1)
        """
        # 位置衰减
        position_factor = np.exp(-self.position_decay * (position - 1))
        
        # 相关性提升
        relevance_factor = 1 + self.relevance_boost * relevance_score
        
        # 新颖度惩罚/奖励
        novelty_factor = 1 - self.novelty_penalty if is_new_item else 1
        
        # 计算概率
        prob = self.base_ctr * position_factor * relevance_factor * novelty_factor
        
        # 限制在0-1之间
        prob = min(1.0, max(0.0, prob))
        
        return prob
    
    def simulate_click(
        self,
        position: int,
        relevance_score: float,
        is_new_item: bool = False
    ) -> bool:
        """模拟单次点击"""
        prob = self.predict_click_probability(
            position, relevance_score, is_new_item
        )
        return random.random() < prob


class ConversionModel:
    """转化率模型（模拟购买/转化行为）"""
    
    def __init__(
        self,
        base_conversion_rate: float = 0.1,
        price_sensitivity: float = 0.05,
        trust_boost: float = 0.1
    ):
        """
        Args:
            base_conversion_rate: 基础转化率
            price_sensitivity: 价格敏感度
            trust_boost: 信任度提升
        """
        self.base_conversion_rate = base_conversion_rate
        self.price_sensitivity = price_sensitivity
        self.trust_boost = trust_boost
        
    def predict_conversion_probability(
        self,
        click_probability: float,
        price: float = None,
        trust_score: float = 0.5,
        item_quality: float = 0.5
    ) -> float:
        """
        预测转化概率
        
        Args:
            click_probability: 点击概率
            price: 价格（可选）
            trust_score: 信任度得分
            item_quality: 物品质量得分
        """
        # 信任度和质量提升
        quality_factor = 1 + (item_quality - 0.5) * 0.2
        trust_factor = 1 + (trust_score - 0.5) * self.trust_boost
        
        # 价格敏感度
        price_factor = 1
        if price is not None:
            price_factor = 1 - min(0.5, self.price_sensitivity * (price - 50) / 100)
        
        # 转化率 = 基础转化率 * 点击概率 * 各因素
        prob = self.base_conversion_rate * click_probability * quality_factor * trust_factor * price_factor
        
        return min(1.0, max(0.0, prob))
    
    def simulate_conversion(
        self,
        click_probability: float,
        price: float = None,
        trust_score: float = 0.5,
        item_quality: float = 0.5
    ) -> bool:
        """模拟单次转化"""
        prob = self.predict_conversion_probability(
            click_probability, price, trust_score, item_quality
        )
        return random.random() < prob


class OnlineSimulator:
    """在线推荐模拟器"""
    
    def __init__(
        self,
        recommender,
        n_users: int = 1000,
        simulation_days: int = 30,
        click_model: ClickModel = None,
        conversion_model: ConversionModel = None,
        random_seed: int = 42
    ):
        """
        Args:
            recommender: 推荐器
            n_users: 模拟用户数
            simulation_days: 模拟天数
            click_model: 点击模型
            conversion_model: 转化模型
            random_seed: 随机种子
        """
        self.recommender = recommender
        self.n_users = n_users
        self.simulation_days = simulation_days
        self.click_model = click_model or ClickModel()
        self.conversion_model = conversion_model or ConversionModel()
        self.random_seed = random_seed
        
        # 用户状态
        self.user_states = {}
        self.item_states = {}
        self.exposure_history = []
        self.click_history = []
        self.conversion_history = []
        
    def initialize_users(
        self,
        existing_users: List[int] = None,
        n_new_users: int = None
    ):
        """初始化用户状态"""
        random.seed(self.random_seed)
        
        if existing_users:
            for user_id in existing_users:
                self.user_states[user_id] = {
                    'trust_score': random.uniform(0.3, 0.7),
                    'exposure_history': [],
                    'click_history': [],
                    'conversion_history': [],
                    'total_exposures': 0,
                    'total_clicks': 0,
                    'total_conversions': 0,
                    'is_new': False
                }
        
        # 新用户
        n_new = n_new_users or (self.n_users - len(existing_users or []))
        for i in range(n_new):
            user_id = f"new_user_{i}"
            self.user_states[user_id] = {
                'trust_score': random.uniform(0.2, 0.4),  # 新用户信任度较低
                'exposure_history': [],
                'click_history': [],
                'conversion_history': [],
                'total_exposures': 0,
                'total_clicks': 0,
                'total_conversions': 0,
                'is_new': True
            }
    
    def initialize_items(
        self,
        existing_items: Dict[int, Dict] = None,
        n_new_items: int = 50
    ):
        """初始化物品状态"""
        random.seed(self.random_seed)
        
        if existing_items:
            for item_id, info in existing_items.items():
                self.item_states[item_id] = {
                    'quality': info.get('quality', 0.5),
                    'price': info.get('price', 50),
                    'category': info.get('category', 'general'),
                    'exposure_count': 0,
                    'click_count': 0,
                    'conversion_count': 0,
                    'is_new': False
                }
        
        # 新物品
        for i in range(n_new_items):
            item_id = f"new_item_{i}"
            self.item_states[item_id] = {
                'quality': random.uniform(0.4, 0.8),
                'price': random.uniform(20, 200),
                'category': f"category_{i % 10}",
                'exposure_count': 0,
                'click_count': 0,
                'conversion_count': 0,
                'is_new': True
            }
    
    def run_simulation(
        self,
        interactions: pd.DataFrame = None,
        daily_active_users: int = None
    ) -> Dict[str, Any]:
        """
        运行模拟
        
        Args:
            interactions: 历史交互数据（可选）
            daily_active_users: 每日活跃用户数
            
        Returns:
            模拟结果
        """
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        daily_active_users = daily_active_users or int(self.n_users * 0.3)
        
        # 模拟每天
        for day in range(self.simulation_days):
            logger.info(f"Simulating day {day + 1}/{self.simulation_days}")
            
            # 选择活跃用户
            active_users = random.sample(
                list(self.user_states.keys()),
                min(daily_active_users, len(self.user_states))
            )
            
            for user_id in active_users:
                self._simulate_user_day(user_id, day)
        
        return self._aggregate_results()
    
    def _simulate_user_day(self, user_id: int, day: int):
        """模拟单个用户一天的行為"""
        user_state = self.user_states[user_id]
        
        # 生成推荐
        n_recommendations = random.randint(5, 15)
        recommendations = self.recommender.recommend(
            user_id,
            n_recommendations=n_recommendations,
            exclude_known=True
        )
        
        if not recommendations:
            return
        
        # 展示推荐列表
        for position, (item_id, score) in enumerate(recommendations):
            if item_id not in self.item_states:
                continue
                
            item_state = self.item_states[item_id]
            relevance_score = min(1.0, score / 5.0)  # 归一化
            
            # 记录曝光
            self.exposure_history.append({
                'user_id': user_id,
                'item_id': item_id,
                'position': position + 1,
                'score': score,
                'day': day,
                'timestamp': datetime.now().isoformat()
            })
            
            # 模拟点击
            is_new_item = item_state['is_new']
            clicked = self.click_model.simulate_click(
                position=position + 1,
                relevance_score=relevance_score,
                is_new_item=is_new_item
            )
            
            if clicked:
                self.click_history.append({
                    'user_id': user_id,
                    'item_id': item_id,
                    'position': position + 1,
                    'score': score,
                    'day': day,
                    'timestamp': datetime.now().isoformat()
                })
                
                # 模拟转化
                converted = self.conversion_model.simulate_conversion(
                    click_probability=1.0,
                    price=item_state['price'],
                    trust_score=user_state['trust_score'],
                    item_quality=item_state['quality']
                )
                
                if converted:
                    self.conversion_history.append({
                        'user_id': user_id,
                        'item_id': item_id,
                        'position': position + 1,
                        'price': item_state['price'],
                        'day': day,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    user_state['total_conversions'] += 1
                    item_state['conversion_count'] += 1
                    
                user_state['total_clicks'] += 1
                item_state['click_count'] += 1
                
                # 更新用户信任度
                if converted:
                    user_state['trust_score'] = min(1.0, user_state['trust_score'] + 0.01)
                else:
                    user_state['trust_score'] = max(0.0, user_state['trust_score'] - 0.005)
            
            user_state['total_exposures'] += 1
            user_state['exposure_history'].append(item_id)
            item_state['exposure_count'] += 1
    
    def _aggregate_results(self) -> Dict[str, Any]:
        """汇总模拟结果"""
        n_exposures = len(self.exposure_history)
        n_clicks = len(self.click_history)
        n_conversions = len(self.conversion_history)
        
        # 计算CTR和CVR
        ctr = n_clicks / n_exposures if n_exposures > 0 else 0
        cvr = n_conversions / n_clicks if n_clicks > 0 else 0
        cvr_overall = n_conversions / n_exposures if n_exposures > 0 else 0
        
        # 按位置分析
        position_stats = self._analyze_by_position()
        
        # 按用户类型分析
        user_type_stats = self._analyze_by_user_type()
        
        # 物品冷启动分析
        cold_start_stats = self._analyze_cold_start()
        
        # 计算收益
        total_revenue = sum(
            conv['price'] for conv in self.conversion_history
        )
        
        return {
            'summary': {
                'total_exposures': n_exposures,
                'total_clicks': n_clicks,
                'total_conversions': n_conversions,
                'ctr': ctr,
                'cvr': cvr,
                'cvr_overall': cvr_overall,
                'total_revenue': total_revenue,
                'revenue_per_exposure': total_revenue / n_exposures if n_exposures > 0 else 0
            },
            'position_analysis': position_stats,
            'user_type_analysis': user_type_stats,
            'cold_start_analysis': cold_start_stats,
            'daily_metrics': self._get_daily_metrics()
        }
    
    def _analyze_by_position(self) -> Dict[str, Any]:
        """按位置分析"""
        position_data = defaultdict(lambda: {'exposures': 0, 'clicks': 0, 'conversions': 0})
        
        for exp in self.exposure_history:
            pos = exp['position']
            position_data[pos]['exposures'] += 1
            
        for click in self.click_history:
            pos = click['position']
            position_data[pos]['clicks'] += 1
            
        for conv in self.conversion_history:
            pos = conv['position']
            position_data[pos]['conversions'] += 1
        
        results = {}
        for pos, data in sorted(position_data.items()):
            results[f'position_{pos}'] = {
                'exposures': data['exposures'],
                'clicks': data['clicks'],
                'conversions': data['conversions'],
                'ctr': data['clicks'] / data['exposures'] if data['exposures'] > 0 else 0,
                'cvr': data['conversions'] / data['clicks'] if data['clicks'] > 0 else 0
            }
            
        return results
    
    def _analyze_by_user_type(self) -> Dict[str, Any]:
        """按用户类型分析"""
        new_users = {u: s for u, s in self.user_states.items() if s['is_new']}
        existing_users = {u: s for u, s in self.user_states.items() if not s['is_new']}
        
        return {
            'new_users': {
                'count': len(new_users),
                'total_exposures': sum(s['total_exposures'] for s in new_users.values()),
                'total_clicks': sum(s['total_clicks'] for s in new_users.values()),
                'total_conversions': sum(s['total_conversions'] for s in new_users.values()),
                'avg_ctr': np.mean([s['total_clicks']/s['total_exposures'] 
                                   if s['total_exposures'] > 0 else 0 
                                   for s in new_users.values()]),
                'avg_cvr': np.mean([s['total_conversions']/s['total_clicks'] 
                                   if s['total_clicks'] > 0 else 0 
                                   for s in new_users.values()])
            },
            'existing_users': {
                'count': len(existing_users),
                'total_exposures': sum(s['total_exposures'] for s in existing_users.values()),
                'total_clicks': sum(s['total_clicks'] for s in existing_users.values()),
                'total_conversions': sum(s['total_conversions'] for s in existing_users.values()),
                'avg_ctr': np.mean([s['total_clicks']/s['total_exposures'] 
                                   if s['total_exposures'] > 0 else 0 
                                   for s in existing_users.values()]),
                'avg_cvr': np.mean([s['total_conversions']/s['total_clicks'] 
                                   if s['total_clicks'] > 0 else 0 
                                   for s in existing_users.values()])
            }
        }
    
    def _analyze_cold_start(self) -> Dict[str, Any]:
        """冷启动分析"""
        new_items = {i: s for i, s in self.item_states.items() if s['is_new']}
        existing_items = {i: s for i, s in self.item_states.items() if not s['is_new']}
        
        def calc_avg_stats(items_dict):
            if not items_dict:
                return {'avg_ctr': 0, 'avg_cvr': 0, 'total_exposures': 0}
                
            ctrs = []
            cvrs = []
            for s in items_dict.values():
                if s['exposure_count'] > 0:
                    ctrs.append(s['click_count'] / s['exposure_count'])
                if s['click_count'] > 0:
                    cvrs.append(s['conversion_count'] / s['click_count'])
                    
            return {
                'count': len(items_dict),
                'total_exposures': sum(s['exposure_count'] for s in items_dict.values()),
                'avg_ctr': np.mean(ctrs) if ctrs else 0,
                'avg_cvr': np.mean(cvrs) if cvrs else 0
            }
        
        return {
            'new_items': calc_avg_stats(new_items),
            'existing_items': calc_avg_stats(existing_items)
        }
    
    def _get_daily_metrics(self) -> List[Dict]:
        """获取每日指标"""
        daily_data = defaultdict(lambda: {'exposures': 0, 'clicks': 0, 'conversions': 0, 'revenue': 0})
        
        for exp in self.exposure_history:
            daily_data[exp['day']]['exposures'] += 1
            
        for click in self.click_history:
            daily_data[click['day']]['clicks'] += 1
            
        for conv in self.conversion_history:
            daily_data[conv['day']]['conversions'] += 1
            daily_data[conv['day']]['revenue'] += conv['price']
        
        results = []
        for day in range(self.simulation_days):
            data = daily_data.get(day, {'exposures': 0, 'clicks': 0, 'conversions': 0, 'revenue': 0})
            ctr = data['clicks'] / data['exposures'] if data['exposures'] > 0 else 0
            cvr = data['conversions'] / data['clicks'] if data['clicks'] > 0 else 0
            
            results.append({
                'day': day + 1,
                'exposures': data['exposures'],
                'clicks': data['clicks'],
                'conversions': data['conversions'],
                'revenue': data['revenue'],
                'ctr': ctr,
                'cvr': cvr
            })
            
        return results
    
    def print_simulation_report(self, results: Dict[str, Any]):
        """打印模拟报告"""
        print("\n" + "="*70)
        print("Online Simulation Report")
        print("="*70)
        
        summary = results['summary']
        print(f"\n【Summary】")
        print(f"  Total Exposures: {summary['total_exposures']:,}")
        print(f"  Total Clicks: {summary['total_clicks']:,}")
        print(f"  Total Conversions: {summary['total_conversions']:,}")
        print(f"  CTR: {summary['ctr']:.4f} ({summary['ctr']*100:.2f}%)")
        print(f"  CVR: {summary['cvr']:.4f} ({summary['cvr']*100:.2f}%)")
        print(f"  Total Revenue: ${summary['total_revenue']:,.2f}")
        print(f"  Revenue per Exposure: ${summary['revenue_per_exposure']:.4f}")
        
        user_stats = results['user_type_analysis']
        print(f"\n【User Analysis】")
        print(f"\n  New Users ({user_stats['new_users']['count']}):")
        print(f"    Avg CTR: {user_stats['new_users']['avg_ctr']*100:.2f}%")
        print(f"    Avg CVR: {user_stats['new_users']['avg_cvr']*100:.2f}%")
        
        print(f"\n  Existing Users ({user_stats['existing_users']['count']}):")
        print(f"    Avg CTR: {user_stats['existing_users']['avg_ctr']*100:.2f}%")
        print(f"    Avg CVR: {user_stats['existing_users']['avg_cvr']*100:.2f}%")
        
        cold_stats = results['cold_start_analysis']
        print(f"\n【Cold Start Analysis】")
        print(f"\n  New Items ({cold_stats['new_items']['count']}):")
        print(f"    Avg CTR: {cold_stats['new_items']['avg_ctr']*100:.2f}%")
        print(f"    Avg CVR: {cold_stats['new_items']['avg_cvr']*100:.2f}%")
        
        print(f"\n  Existing Items ({cold_stats['existing_items']['count']}):")
        print(f"    Avg CTR: {cold_stats['existing_items']['avg_ctr']*100:.2f}%")
        print(f"    Avg CVR: {cold_stats['existing_items']['avg_cvr']*100:.2f}%")
        
        print("\n" + "="*70)


class BanditSimulator:
    """多臂老虎机模拟器（用于在线策略对比）"""
    
    def __init__(
        self,
        recommenders: Dict[str, Any],
        n_users: int = 1000,
        n_days: int = 30,
        random_seed: int = 42
    ):
        """
        Args:
            recommenders: 推荐器字典 {name: recommender}
            n_users: 用户数
            n_days: 模拟天数
            random_seed: 随机种子
        """
        self.recommenders = recommenders
        self.n_users = n_users
        self.n_days = n_days
        self.random_seed = random_seed
        
        self.algorithms = {}
        self.user_assignments = {}
        
    def run_bandit_simulation(
        self,
        click_model: ClickModel = None,
        conversion_model: ConversionModel = None
    ) -> Dict[str, Any]:
        """运行多臂老虎机模拟"""
        random.seed(self.random_seed)
        
        click_model = click_model or ClickModel()
        conversion_model = conversion_model or ConversionModel()
        
        # 初始化用户分配
        algo_names = list(self.recommenders.keys())
        for user_id in range(self.n_users):
            self.user_assignments[user_id] = random.choice(algo_names)
        
        # 初始化算法状态
        for name in algo_names:
            self.algorithms[name] = {
                'exposures': 0,
                'clicks': 0,
                'conversions': 0,
                'revenue': 0
            }
        
        # 每日模拟
        for day in range(self.n_days):
            for user_id in range(self.n_users):
                algo = self.user_assignments[user_id]
                recommender = self.recommenders[algo]
                
                # 生成推荐
                recs = recommender.recommend(user_id, n_recommendations=10)
                
                if not recs:
                    continue
                
                # 模拟交互
                for position, (item_id, score) in enumerate(recs):
                    relevance = min(1.0, score / 5.0)
                    
                    # 点击
                    if click_model.simulate_click(position + 1, relevance):
                        self.algorithms[algo]['clicks'] += 1
                        
                        # 转化
                        if conversion_model.simulate_conversion(1.0):
                            self.algorithms[algo]['conversions'] += 1
                            self.algorithms[algo]['revenue'] += random.uniform(20, 100)
                    
                    self.algorithms[algo]['exposures'] += 1
        
        # 计算指标
        results = {}
        for name, stats in self.algorithms.items():
            ctr = stats['clicks'] / stats['exposures'] if stats['exposures'] > 0 else 0
            cvr = stats['conversions'] / stats['clicks'] if stats['clicks'] > 0 else 0
            
            results[name] = {
                'exposures': stats['exposures'],
                'clicks': stats['clicks'],
                'conversions': stats['conversions'],
                'revenue': stats['revenue'],
                'ctr': ctr,
                'cvr': cvr,
                'revenue_per_exposure': stats['revenue'] / stats['exposures'] if stats['exposures'] > 0 else 0
            }
            
        return results
    
    def print_comparison(self, results: Dict[str, Any]):
        """打印算法对比结果"""
        print("\n" + "="*70)
        print("Algorithm Comparison")
        print("="*70)
        
        print(f"\n{'Algorithm':<20} {'Exposures':>12} {'Clicks':>10} {'CTR':>10} {'Revenue':>12}")
        print("-" * 70)
        
        for name, metrics in sorted(results.items(), key=lambda x: -x[1]['revenue']):
            print(f"{name:<20} {metrics['exposures']:>12,} "
                  f"{metrics['clicks']:>10,} "
                  f"{metrics['ctr']*100:>9.2f}% "
                  f"${metrics['revenue']:>10,.2f}")
        
        print("="*70)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/root/.openclaw/workspace/recommendation_system')
    
    from data.preprocess import DataGenerator
    from models.user_cf import UserBasedCF
    from models.content_based import ContentBasedRecommender
    
    # 生成测试数据
    generator = DataGenerator(n_users=100, n_items=50, avg_interactions=15, sparsity=0.9, seed=42)
    data = generator.generate_all_data()
    
    # 训练推荐器
    user_cf = UserBasedCF(k_neighbors=10)
    user_cf.fit(data['train'])
    
    content = ContentBasedRecommender()
    content.fit(data['train'], data['item_texts'], data['item_categories'])
    
    # 在线模拟
    print("\n=== Running Online Simulation ===")
    simulator = OnlineSimulator(
        recommender=user_cf,
        n_users=100,
        simulation_days=10,
        random_seed=42
    )
    
    simulator.initialize_users(n_new_users=50)
    simulator.initialize_items(n_new_items=20)
    
    results = simulator.run_simulation()
    simulator.print_simulation_report(results)
