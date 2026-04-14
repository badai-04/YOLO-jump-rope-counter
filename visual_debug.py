"""
可视化调试跳绳计数
显示关键点、运动状态和计数信息
"""
import cv2
import numpy as np
import argparse
from src.model import YOLOPoseDetector
from src.motion_analyzer import MultiPersonMotionAnalyzer, MotionState
from src.utils import print_device_info


class VisualDebugger:
    """可视化调试器"""
    
    def __init__(self, config_path='config.yaml'):
        """初始化调试器"""
        import yaml
        
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 初始化检测器和分析器
        model_config = self.config['model']
        self.detector = YOLOPoseDetector(
            model_path=model_config['model_path'],
            conf_threshold=model_config['conf_threshold'],
            iou_threshold=model_config['iou_threshold'],
            device=model_config['device']
        )
        
        self.motion_analyzer = MultiPersonMotionAnalyzer(
            self.config['motion_states']
        )
        
        # 状态统计
        self.state_counts = {}
        self.frame_count = 0
        self.total_jumps = 0
        
        # 显示窗口
        self.window_name = "Jump Rope Visual Debug"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
    
    def process_frame(self, frame):
        """处理单帧"""
        self.frame_count += 1
        
        # 检测
        detections = self.detector.detect(frame)
        
        # 绘制
        vis_frame = frame.copy()
        
        # 为每个检测绘制信息
        for detection in detections:
            keypoints = np.array(detection['keypoints'])
            bbox = detection['bbox']
            
            # 分配临时ID
            person_id = "person_0"
            
            # 分析状态
            motion_state = self.motion_analyzer.analyze(person_id, keypoints)
            
            # 统计状态
            state_name = MotionState.to_chinese(motion_state)
            self.state_counts[state_name] = self.state_counts.get(state_name, 0) + 1
            
            # 绘制边界框
            x1, y1, x2, y2 = map(int, bbox)
            
            # 根据状态选择颜色
            colors = {
                '起跳': (0, 255, 0),      # 绿色
                '下落': (0, 165, 255),    # 橙色
                '双脚落地': (0, 0, 255),   # 红色
                '单脚落地': (255, 0, 0),   # 蓝色
                '悬停': (255, 255, 0),     # 青色
                '其他': (128, 128, 128)   # 灰色
            }
            color = colors.get(state_name, (255, 255, 255))
            
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 3)
            
            # 绘制状态文本
            text = f"{state_name} (帧{self.frame_count})"
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(vis_frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            cv2.putText(vis_frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            
            # 绘制关键点
            for i, kpt in enumerate(keypoints):
                if kpt[2] > 0:
                    x, y = int(kpt[0]), int(kpt[1])
                    cv2.circle(vis_frame, (x, y), 3, (0, 255, 255), -1)
        
        # 绘制统计信息
        self._draw_stats(vis_frame)
        
        return vis_frame
    
    def _draw_stats(self, frame):
        """绘制统计信息"""
        h, w = frame.shape[:2]
        
        # 绘制半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # 绘制文本
        y_offset = 30
        cv2.putText(frame, "状态统计:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 2)
        
        y_offset += 30
        for state_name, count in sorted(self.state_counts.items(), key=lambda x: x[1], reverse=True):
            text = f"{state_name}: {count}"
            cv2.putText(frame, text, (30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 1)
            y_offset += 25
        
        # 绘制帧计数
        y_offset += 20
        cv2.putText(frame, f"总帧数: {self.frame_count}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # 绘制百分比
        if self.frame_count > 0:
            y_offset += 30
            cv2.putText(frame, "百分比:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 1)
            y_offset += 25
            for state_name, count in sorted(self.state_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                pct = (count / self.frame_count) * 100
                text = f"{state_name}: {pct:.1f}%"
                cv2.putText(frame, text, (30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, (255, 255, 255), 1)
                y_offset += 25
    
    def run_camera(self, camera_id=0):
        """运行摄像头"""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"无法打开摄像头: {camera_id}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30
        self.motion_analyzer.set_fps(fps)
        
        print("可视化调试模式启动")
        print("按 'q' 退出")
        print("=" * 60)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                processed = self.process_frame(frame)
                cv2.imshow(self.window_name, processed)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n统计结果:")
            print("=" * 60)
            for state, count in sorted(self.state_counts.items(), key=lambda x: x[1], reverse=True):
                pct = (count / self.frame_count) * 100 if self.frame_count > 0 else 0
                print(f"{state}: {count} ({pct:.1f}%)")
    
    def run_video(self, video_path):
        """运行视频"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"无法打开视频: {video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        self.motion_analyzer.set_fps(fps)
        
        print(f"处理视频: {video_path}")
        print("按 'q' 退出，按 空格 暂停/继续")
        print("=" * 60)
        
        pause = False
        try:
            while True:
                if not pause:
                    ret, frame = cap.read()
                    if not ret:
                        print("\n视频播放完毕")
                        break
                    
                    processed = self.process_frame(frame)
                    cv2.imshow(self.window_name, processed)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    pause = not pause
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n统计结果:")
            print("=" * 60)
            for state, count in sorted(self.state_counts.items(), key=lambda x: x[1], reverse=True):
                pct = (count / self.frame_count) * 100 if self.frame_count > 0 else 0
                print(f"{state}: {count} ({pct:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='跳绳计数可视化调试')
    parser.add_argument('--video', type=str, help='视频文件路径')
    parser.add_argument('--camera', type=int, default=None, help='摄像头ID')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件')
    
    args = parser.parse_args()
    
    print_device_info()
    
    debugger = VisualDebugger(args.config)
    
    if args.video:
        debugger.run_video(args.video)
    elif args.camera is not None:
        debugger.run_camera(args.camera)
    else:
        debugger.run_camera(0)


if __name__ == '__main__':
    main()

