"""
运动状态分析模块
"""
import numpy as np
from typing import Optional, Tuple, List
from enum import Enum
from .utils import calculate_velocity, calculate_ankle_height_diff


class MotionState(Enum):
    """运动状态枚举"""
    TAKEOFF = 0          # 起跳
    HOVER = 1            # 跳起悬停
    FALLING = 2          # 下落
    TWO_FEET_LANDING = 3 # 双脚落地
    ONE_FOOT_LANDING = 4 # 单脚落地
    OTHER = 5            # 其他
    
    @staticmethod
    def to_chinese(state):
        """转换为中文名称"""
        names = {
            0: "起跳",
            1: "悬停",
            2: "下落",
            3: "双脚落地",
            4: "单脚落地",
            5: "其他"
        }
        return names.get(state.value, "未知")
    
    @staticmethod
    def to_number(state):
        """转换为数字"""
        return state.value


class MotionAnalyzer:
    """运动状态分析器"""
    
    def __init__(self, config: dict):
        """
        初始化运动分析器
        """
        self.config = config
        
        # 起跳判定参数
        self.theta_y0 = config['takeoff']['theta_y0']
        self.theta_v0 = config['takeoff']['theta_v0']
        
        # 悬停判定参数
        self.theta_y1 = config['hover']['theta_y1']
        self.theta_v1 = config['hover']['theta_v1']
        
        # 下落判定参数
        self.theta_y2 = config['falling']['theta_y2']
        self.theta_v2 = config['falling']['theta_v2']
        
        # 落地判定参数
        self.speed_threshold = config['landing']['speed_threshold']
        self.height_threshold = config['landing']['height_threshold']
        
        # 历史关键点数据
        self.prev_keypoints = None
        self.fps = 30.0
    
    def analyze_motion_state(self, keypoints: np.ndarray, 
                           prev_keypoints: Optional[np.ndarray] = None) -> MotionState:
        """
        分析当前帧的运动状态
        keypoints: 当前帧的关键点
        prev_keypoints: 上一帧的关键点
        """
        if prev_keypoints is None:
            if self.prev_keypoints is None:
                self.prev_keypoints = keypoints
                return MotionState.OTHER
            
            prev_keypoints = self.prev_keypoints
        
        # 检查关键点可见性
        if not self._has_valid_keypoints(keypoints) or not self._has_valid_keypoints(prev_keypoints):
            self.prev_keypoints = keypoints
            return MotionState.OTHER
        
        # 计算中心点
        center_current = self._get_center_point(keypoints)
        center_prev = self._get_center_point(prev_keypoints)
        
        if center_current is None or center_prev is None:
            self.prev_keypoints = keypoints
            return MotionState.OTHER
        
        # 计算y值变化
        delta_y = center_current[1] - center_prev[1]  # y值增大表示下降
        
        # 计算速度
        velocity = calculate_velocity(center_current, center_prev)
        velocity_magnitude = np.linalg.norm(velocity)
        
        # 优先级排序：先判定最具体的情况
        
        # 1. 起跳判定：y值减小，且向上速度足够大
        if delta_y < -self.theta_y0 and velocity[1] < -self.theta_v0:
            self.prev_keypoints = keypoints
            return MotionState.TAKEOFF
        
        # 2. 下落判定：y值增大，且向下速度足够大
        if delta_y > self.theta_y2 and velocity[1] > self.theta_v2:
            self.prev_keypoints = keypoints
            return MotionState.FALLING
        
        # 3. 落地判定：位置几乎不变，速度很小，且有脚踝信息
        if abs(delta_y) < self.theta_y1 and velocity_magnitude < self.speed_threshold:
            # 检查双脚/单脚落地
            height_diff = calculate_ankle_height_diff(keypoints)   
            
            if height_diff < self.height_threshold:
                self.prev_keypoints = keypoints
                return MotionState.TWO_FEET_LANDING
            else:
                self.prev_keypoints = keypoints
                return MotionState.ONE_FOOT_LANDING
        
        # 4. 悬停判定：y值变化很小，速度也很小，但不是落地
        if abs(delta_y) < self.theta_y1 and velocity_magnitude < self.theta_v1:
            self.prev_keypoints = keypoints
            return MotionState.HOVER
        
        # 其他状态
        self.prev_keypoints = keypoints
        return MotionState.OTHER
    
    def _has_valid_keypoints(self, keypoints: np.ndarray) -> bool:
        """检查关键点是否有效"""
        if keypoints is None or len(keypoints) == 0:
            return False
        
        # 检查是否有足够的可见关键点
        visible_count = np.sum(keypoints[:, 2] > 0)
        return visible_count >= 8  # 至少8个可见关键点
    
    def _get_center_point(self, keypoints: np.ndarray) -> Optional[np.ndarray]:
        """
        获取人体中心点（使用髋部关键点平均）
        """
        # 左髋和右髋的索引
        left_hip_idx = 11
        right_hip_idx = 12
        
        left_hip = keypoints[left_hip_idx]
        right_hip = keypoints[right_hip_idx]
        
        # 如果两个髋部关键点都可见，返回平均位置
        if left_hip[2] > 0 and right_hip[2] > 0:
            center = (left_hip[:2] + right_hip[:2]) / 2.0
            return center
        
        # 如果只有一个可见，返回该位置
        elif left_hip[2] > 0:
            return left_hip[:2]
        elif right_hip[2] > 0:
            return right_hip[:2]
        
        # 如果都不可见，使用可见关键点的平均
        visible_kpts = keypoints[keypoints[:, 2] > 0]
        if len(visible_kpts) > 0:
            return np.mean(visible_kpts[:, :2], axis=0)
        
        return None
    
    def set_fps(self, fps: float):
        """设置帧率"""
        self.fps = fps
    
    def reset(self):
        """重置历史数据"""
        self.prev_keypoints = None


class MultiPersonMotionAnalyzer:
    """多人运动状态分析器"""
    
    def __init__(self, config: dict):
        """
        初始化多人运动分析器
        """
        self.analyzers = {}
        self.config = config
    
    def analyze(self, person_id: str, keypoints: np.ndarray) -> MotionState:
        """
        分析指定人员的运动状态
        """
        # 为每个人员创建独立的分析器
        if person_id not in self.analyzers:
            self.analyzers[person_id] = MotionAnalyzer(self.config)
        
        analyzer = self.analyzers[person_id]
        return analyzer.analyze_motion_state(keypoints)
    
    def set_fps(self, fps: float):
        """设置帧率"""
        for analyzer in self.analyzers.values():
            analyzer.set_fps(fps)
    
    def reset(self, person_id: Optional[str] = None):
        """重置分析器"""
        if person_id is None:
            self.analyzers.clear()
        elif person_id in self.analyzers:
            del self.analyzers[person_id]

