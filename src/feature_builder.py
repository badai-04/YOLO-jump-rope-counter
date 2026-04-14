"""
特征向量构建模块
"""
import numpy as np
from typing import List, Dict
from .motion_analyzer import MotionState

class FeatureBuilder:
    """特征向量构建器"""
    
    def __init__(self, config: dict):
        """
        初始化特征构建器
        """
        self.config = config
        self.weights = config.get('weights', {
            'takeoff': 0.15,
            'hover': 0.15,
            'falling': 0.15,
            'two_feet_landing': 0.25,
            'one_foot_landing': 0.20,
            'other': 0.10
        })
        
        # 运动状态到权重的映射
        self.state_to_weight = {
            MotionState.TAKEOFF: self.weights['takeoff'],
            MotionState.HOVER: self.weights['hover'],
            MotionState.FALLING: self.weights['falling'],
            MotionState.TWO_FEET_LANDING: self.weights['two_feet_landing'],
            MotionState.ONE_FOOT_LANDING: self.weights['one_foot_landing'],
            MotionState.OTHER: self.weights['other']
        }
        
        # 特征向量维度
        self.feature_dim = len(MotionState)
    
    def build_feature_vector(self, motion_states: List[MotionState]) -> np.ndarray:
        """
        根据运动状态序列构建特征向量
        motion_states: 运动状态序列
        """
        if len(motion_states) == 0:
            return np.zeros(self.feature_dim)
        
        # 统计各状态出现的次数
        state_counts = np.zeros(self.feature_dim)
        
        for state in motion_states:
            state_idx = state.value
            state_counts[state_idx] += 1
        
        # 应用权重
        weighted_features = state_counts * np.array([
            self.state_to_weight[MotionState(state_idx)] 
            for state_idx in range(self.feature_dim)
        ])
        
        # 归一化
        feature_norm = np.linalg.norm(weighted_features)
        if feature_norm > 0:
            weighted_features = weighted_features / feature_norm
        
        return weighted_features
    
    def build_simple_feature_vector(self, motion_states: List[MotionState]) -> np.ndarray:
        """
        构建简单特征向量
        """
        if len(motion_states) == 0:
            return np.zeros(self.feature_dim)
        
        # 统计各状态出现的次数
        state_counts = np.zeros(self.feature_dim)
        
        for state in motion_states:
            state_idx = state.value
            state_counts[state_idx] += 1
        
        # 归一化
        feature_norm = np.linalg.norm(state_counts)
        if feature_norm > 0:
            state_counts = state_counts / feature_norm
        
        return state_counts
    
    def get_state_sequence(self, motion_states: List[MotionState]) -> List[int]:
        """
        获取状态序列
        """
        return [state.value for state in motion_states]


class MultiPersonFeatureBuilder:
    """多人特征向量构建器"""
    
    def __init__(self, config: dict):
        """
        初始化多人特征构建器
        """
        self.builders = {}
        self.config = config
    
    def build_feature_vector(self, person_id: str, 
                            motion_states: List[MotionState]) -> np.ndarray:
        """
        为指定人员构建特征向量
        """
        if person_id not in self.builders:
            self.builders[person_id] = FeatureBuilder(self.config)
        
        builder = self.builders[person_id]
        return builder.build_feature_vector(motion_states)
    
    def build_simple_feature_vector(self, motion_states: List[MotionState]) -> np.ndarray:
        """
        构建简单特征向量（不含权重） - 兼容单人员调用
        
        Args:
            motion_states: 运动状态序列
        
        Returns:
            特征向量
        """
        if len(motion_states) == 0:
            return np.zeros(6)  # 6个状态
        
        # 临时创建一个builder来构建
        builder = FeatureBuilder(self.config)
        return builder.build_simple_feature_vector(motion_states)
    
    def reset(self, person_id: str = None):
        """重置构建器"""
        if person_id is None:
            self.builders.clear()
        elif person_id in self.builders:
            del self.builders[person_id]

