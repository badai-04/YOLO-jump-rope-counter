"""
工具函数模块
"""
import numpy as np
import torch
from typing import Tuple, List, Optional


class KeypointVisibility:
    """关键点可见性标志"""
    NOT_MARKED = 0      # 未标记
    VISIBLE = 1         # 已标记未遮挡
    OCCLUDED = 2        # 已标记遮挡


def calculate_euclidean_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """计算两点间的欧氏距离"""
    return np.sqrt(np.sum((p1 - p2) ** 2))


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """计算两个向量的余弦相似度"""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def calculate_velocity(frame_pos: np.ndarray, prev_frame_pos: np.ndarray) -> np.ndarray:
    """
    计算速度向量（每帧位移）
    frame_pos: 当前帧位置
    prev_frame_pos: 上一帧位置
    """
    if prev_frame_pos is None:
        return np.zeros(2)
    
    # 每帧位移 == 速度
    velocity = frame_pos - prev_frame_pos
    return velocity

def check_keypoint_visibility(visibility: int) -> bool:
    """检查关键点是否可见"""
    return visibility > 0


def calculate_bounding_box_area(keypoints: np.ndarray) -> float:
    """
    根据关键点计算边界框面积
    keypoints: 关键点数组
    """
    if len(keypoints) == 0:
        return 0.0
    
    # 只取x, y坐标
    kpts_2d = keypoints[:, :2] if keypoints.shape[1] > 2 else keypoints
    
    x_min = np.min(kpts_2d[:, 0])
    x_max = np.max(kpts_2d[:, 0])
    y_min = np.min(kpts_2d[:, 1])
    y_max = np.max(kpts_2d[:, 1])
    
    width = x_max - x_min
    height = y_max - y_min
    
    return width * height

def get_ankle_keypoints(keypoints: np.ndarray, 
                        left_ankle_idx: int = 15, 
                        right_ankle_idx: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """
    获取左右脚踝关键点
    keypoints: 完整关键点数组
    left_ankle_idx: 左踝索引
    right_ankle_idx: 右踝索引
    """
    left_ankle = keypoints[left_ankle_idx] if left_ankle_idx < len(keypoints) else None
    right_ankle = keypoints[right_ankle_idx] if right_ankle_idx < len(keypoints) else None
    
    return left_ankle, right_ankle


def calculate_ankle_height_diff(keypoints: np.ndarray, 
                                left_ankle_idx: int = 15, 
                                right_ankle_idx: int = 16) -> float:
    """
    计算两脚踝的高度差
    keypoints: 完整关键点数组
    left_ankle_idx: 左踝索引
    right_ankle_idx: 右踝索引
    """
    left_ankle, right_ankle = get_ankle_keypoints(keypoints, left_ankle_idx, right_ankle_idx)
    
    if left_ankle is None or right_ankle is None:
        return 0.0
    
    if len(left_ankle) < 3 or len(right_ankle) < 3:
        return abs(left_ankle[1] - right_ankle[1])
    
    # 检查可见性
    if left_ankle[2] <= 0 or right_ankle[2] <= 0:
        return 0.0
    
    return abs(left_ankle[1] - right_ankle[1])


def oks_loss(pred_keypoints: np.ndarray, 
             gt_keypoints: np.ndarray,
             k_weights: np.ndarray,
             bbox_area: float) -> float:
    """
    计算OKS损失函数
    pred_keypoints: 预测关键点
    gt_keypoints: 真实关键点
    k_weights: 每个关键点的权重
    bbox_area: 边界框面积
    """
    s = np.sqrt(bbox_area)
    
    numerator = 0.0
    denominator = 0.0
    
    for n in range(len(pred_keypoints)):
        visibility = gt_keypoints[n][2]  # v_n
        if visibility <= 0:
            continue
        
        # 计算欧氏距离
        d_n = calculate_euclidean_distance(
            pred_keypoints[n][:2], 
            gt_keypoints[n][:2]
        )
        
        # 获取权重
        k_n = k_weights[n] if n < len(k_weights) else 1.0
        
        # 计算贡献
        exp_term = np.exp(-d_n ** 2 / (2 * s ** 2 * k_n ** 2))
        numerator += exp_term
        
        denominator += 1
    
    if denominator == 0:
        return 1.0
    
    oks_value = numerator / denominator
    loss = 1 - oks_value
    
    return loss


class FrameBuffer:
    """帧缓冲器，用于保存历史帧数据"""
    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self.buffer = []
    
    def add(self, item):
        """添加新项"""
        self.buffer.append(item)
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)
    
    def get(self, index: int = -1):
        """获取指定索引的项"""
        return self.buffer[index]
    
    def get_all(self):
        """获取所有项"""
        return self.buffer.copy()
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()
    
    def size(self):
        """获取当前大小"""
        return len(self.buffer)


def get_device_info() -> dict:
    """
    获取设备信息
    """
    info = {
        'available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': None,
        'device_name': None,
        'cuda_version': None,
        'memory_total': None,
        'memory_allocated': None,
        'memory_free': None
    }
    
    if info['available']:
        info['current_device'] = torch.cuda.current_device()
        info['device_name'] = torch.cuda.get_device_name(0)
        info['cuda_version'] = torch.version.cuda
        
        # 获取显存信息
        memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
        memory_allocated = torch.cuda.memory_allocated(0) / 1024**3  # GB
        memory_reserved = torch.cuda.memory_reserved(0) / 1024**3  # GB
        
        info['memory_total'] = f"{memory_total:.2f} GB"
        info['memory_allocated'] = f"{memory_allocated:.2f} GB"
        info['memory_reserved'] = f"{memory_reserved:.2f} GB"
        info['memory_free'] = f"{memory_total - memory_reserved:.2f} GB"
    
    return info


def print_device_info():
    """打印设备信息"""
    info = get_device_info()
    
    print("\n=== GPU设备信息 ===")
    print(f"CUDA可用: {'是' if info['available'] else '否'}")
    
    if info['available']:
        print(f"设备数量: {info['device_count']}")
        print(f"当前设备: {info['current_device']}")
        print(f"设备名称: {info['device_name']}")
        print(f"CUDA版本: {info['cuda_version']}")
        print(f"总显存: {info['memory_total']}")
        print(f"已分配: {info['memory_allocated']}")
        print(f"已保留: {info['memory_reserved']}")
        print(f"可用显存: {info['memory_free']}")
    else:
        print("未检测到GPU，将使用CPU")
    
    print("=" * 20 + "\n")

