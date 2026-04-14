"""
跳绳计数模块
"""
import numpy as np
from typing import List, Dict, Optional
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from .utils import cosine_similarity, FrameBuffer


class JumpRopeCounter:
    """跳绳计数器基类"""
    
    def __init__(self, config: dict):
        """
        初始化计数器
        """
        self.config = config
        self.count = 0
        self.history_size = config.get('history_size', 10)
        self.min_jump_duration = config.get('min_jump_duration', 5)
    
    def count_jump(self, feature_vector: np.ndarray) -> bool:
        """
        判断是否完成一次跳跃
        """
        raise NotImplementedError
    
    def reset(self):
        """重置计数"""
        self.count = 0
    
    def get_count(self) -> int:
        """获取当前计数"""
        return self.count


class SimilarityCounter(JumpRopeCounter):
    """基于相似度的计数器"""
    def __init__(self, config: dict):
        """
        初始化相似度计数器
        """
        super().__init__(config)
        self.similarity_threshold = config.get('similarity_threshold', 0.8) #相似度阈值
        self.history_buffer = FrameBuffer(max_size=self.history_size)  # 历史特征向量缓冲区
        self.current_sequence = []  # 当前跳跃序列
        self.sequence_buffer = FrameBuffer(max_size=self.min_jump_duration * 2)  # 跳跃序列缓冲区
    
    def count_jump(self, feature_vector: np.ndarray, 
                  motion_state: int) -> bool:
        """
        基于相似度判断是否完成一次跳跃（基于马尔可夫独立假设）
        """
        is_jump = False
        
        # 记录当前状态
        self.sequence_buffer.add(motion_state)
        self.current_sequence.append(feature_vector.copy())
        
        # 限制序列长度
        if len(self.current_sequence) > self.min_jump_duration * 3:
            self.current_sequence.pop(0)
        
        # 检查是否有足够的历史数据
        if len(self.history_buffer.buffer) == 0:
            # 没有历史数据的情况
            if len(self.current_sequence) >= self.min_jump_duration:
                self.history_buffer.add(feature_vector)
                self.current_sequence.clear()
                is_jump = True
                self.count += 1
        else:
            # 计算与历史平均的相似度
            if len(self.current_sequence) >= self.min_jump_duration:
                # 1. 构建当前跳绳动作的特征向量F_t
                current_avg = np.mean(self.current_sequence, axis=0)
                
                # 2. 计算历史n次计数成功的特征向量均值B
                history_features = np.array(self.history_buffer.get_all())
                history_avg = np.mean(history_features, axis=0)
                
                # 3. 计算F_t与B的余弦相似度
                similarity = cosine_similarity(current_avg, history_avg)
                
                # 4. 若相似度大于预设阈值，则判定为一次有效跳绳并计数
                if similarity >= self.similarity_threshold:
                    self.history_buffer.add(current_avg)
                    self.current_sequence.clear()
                    is_jump = True
                    self.count += 1
        
        return is_jump
    
    def reset(self):
        """重置计数器"""
        super().reset()
        self.history_buffer.clear()
        self.current_sequence.clear()


class ClassifierCounter(JumpRopeCounter):
    """基于分类器的计数器"""
    
    def __init__(self, config: dict):
        """
        初始化分类器计数器
        """
        super().__init__(config)
        
        # 创建分类器组合（决策树 + SVM）
        self.dt_classifier = DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2
        )
        
        self.svm_classifier = SVC(
            kernel='rbf',
            probability=True,
            C=1.0,
            gamma='scale'
        )
        
        self.is_trained = False
        self.current_sequence = []
        self.sequence_buffer = FrameBuffer(max_size=self.min_jump_duration * 2)
    
    def train(self, positive_samples: np.ndarray, negative_samples: np.ndarray):
        """
        训练分类器
        positive_samples: 正样本（完整的跳跃序列）
        negative_samples: 负样本（非跳跃序列）
        """
        # 合并样本
        X = np.vstack([positive_samples, negative_samples])
        y = np.concatenate([
            np.ones(len(positive_samples)),
            np.zeros(len(negative_samples))
        ])
        
        # 训练分类器
        self.dt_classifier.fit(X, y)
        self.svm_classifier.fit(X, y)
        
        self.is_trained = True
        print(f"分类器训练完成: 正样本 {len(positive_samples)}, 负样本 {len(negative_samples)}")
    
    def count_jump(self, feature_vector: np.ndarray, 
                  motion_state: int) -> bool:
        """
        基于分类器判断是否完成一次跳跃
        
        feature_vector: 特征向量
        motion_state: 当前运动状态
        """
        is_jump = False
        
        if not self.is_trained:
            # 未训练时使用简单启发式规则
            return self._simple_count_jump(feature_vector, motion_state)
        
        # 记录当前序列
        self.sequence_buffer.add(motion_state)
        self.current_sequence.append(feature_vector.copy())
        
        # 限制序列长度
        if len(self.current_sequence) > self.min_jump_duration * 3:
            self.current_sequence.pop(0)
        
        # 检查序列长度
        if len(self.current_sequence) >= self.min_jump_duration:
            # 计算序列的平均特征向量
            sequence_avg = np.mean(self.current_sequence, axis=0).reshape(1, -1)
            
            # 使用决策树进行分类
            dt_pred = self.dt_classifier.predict(sequence_avg)[0]
            dt_prob = self.dt_classifier.predict_proba(sequence_avg)[0][1]
            
            # 使用SVM进行分类
            svm_pred = self.svm_classifier.predict(sequence_avg)[0]
            svm_prob = self.svm_classifier.predict_proba(sequence_avg)[0][1]
            
            # 集成决策（多数投票 + 概率平均）
            ensemble_prob = (dt_prob + svm_prob) / 2.0
            ensemble_pred = (dt_pred + svm_pred) >= 1  # 至少一个分类器认为是正类
            
            # 判断是否完成跳跃
            if ensemble_pred and ensemble_prob >= 0.6:
                self.current_sequence.clear()
                is_jump = True
                self.count += 1
        
        return is_jump
    
    def _simple_count_jump(self, feature_vector: np.ndarray, 
                          motion_state: int) -> bool:
        """
        简单的启发式计数方法
        检测从起跳到落地的完整循环
        """
        is_jump = False
        
        # 记录当前状态
        self.sequence_buffer.add(motion_state)
        
        if len(self.sequence_buffer.buffer) < 3:
            return False
        
    
        recent_states = self.sequence_buffer.buffer[-3:]
        
        # 检测双脚落地或单脚落地作为完成标志
        if recent_states[-1] == 3 or recent_states[-1] == 4:  # 双脚落地或单脚落地
            # 检查前面是否有起跳状态
            has_takeoff = any(s == 0 for s in recent_states[:-1])
            # 检查前面是否有下落状态
            has_falling = any(s == 2 for s in recent_states[:-1])
            
            # 如果检测到起跳和落地，或者起跳、下落、落地都有，则计数
            if has_takeoff and has_falling:
                is_jump = True
            elif has_takeoff and len(self.sequence_buffer.buffer) >= 5:
                # 放宽条件：如果前面有起跳，也计数（防止漏计）
                is_jump = True
        
        if is_jump:
            self.sequence_buffer.clear()
            self.count += 1
            return True
        
        return False
    
    def reset(self):
        """重置计数器"""
        super().reset()
        self.current_sequence.clear()


class MultiPersonCounter:
    """多人跳绳计数器"""
    
    def __init__(self, config: dict):
        """
        初始化多人计数器
        """
        self.config = config
        self.counters = {}
        counting_method = config.get('method', 'similarity')
        
        self.counter_class = SimilarityCounter if counting_method == 'similarity' else ClassifierCounter
    
    def count_jump(self, person_id: str, feature_vector: np.ndarray, 
                  motion_state: int) -> bool:
        """
        为指定人员计数
        """
        if person_id not in self.counters:
            self.counters[person_id] = self.counter_class(self.config)
        
        counter = self.counters[person_id]
        return counter.count_jump(feature_vector, motion_state)
    
    def get_count(self, person_id: str) -> int:
        """获取指定人员的计数"""
        if person_id in self.counters:
            return self.counters[person_id].get_count()
        return 0
    
    def get_all_counts(self) -> Dict[str, int]:
        """获取所有人员的计数"""
        return {pid: counter.get_count() for pid, counter in self.counters.items()}
    
    def reset(self, person_id: Optional[str] = None):
        """重置计数器"""
        if person_id is None:
            self.counters.clear()
        elif person_id in self.counters:
            del self.counters[person_id]

