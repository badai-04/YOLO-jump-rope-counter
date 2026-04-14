"""
调试跳绳计数
显示运动状态检测情况
"""
import sys

# 添加调试开关
DEBUG_COUNTING = True

if __name__ == "__main__":
    print("=" * 60)
    print("跳绳计数调试模式")
    print("=" * 60)
    print("\n这将显示每帧检测到的运动状态")
    print("按Ctrl+C退出\n")
    
    # 导入主程序
    try:
        from main import JumpRopeCountingSystem
        from src.motion_analyzer import MotionState
        
        # 添加状态统计
        class DebugSystem(JumpRopeCountingSystem):
            def process_frame(self, frame, frame_id=0):
                # 调用父类方法
                result = super().process_frame(frame, frame_id)
                
                # 每10帧显示一次统计
                if frame_id % 10 == 0 and len(self.person_motion_states) > 0:
                    for person_id, states in self.person_motion_states.items():
                        if len(states) > 0:
                            # 统计各状态数量
                            state_names = {0: "起跳", 1: "悬停", 2: "下落", 3: "双脚落地", 4: "单脚落地", 5: "其他"}
                            state_counts = {}
                            for state in states[-20:]:  # 最近20帧
                                name = MotionState.to_chinese(state)
                                state_counts[name] = state_counts.get(name, 0) + 1
                            
                            # 显示状态分布
                            counts_str = ", ".join([f"{k}:{v}" for k, v in state_counts.items()])
                            total_count = self.counter.get_count(person_id)
                            print(f"帧{frame_id} - {person_id}: 计数={total_count}, 状态={counts_str}")
                
                return result
        
        # 运行
        import argparse
        parser = argparse.ArgumentParser(description='跳绳计数调试模式')
        parser.add_argument('--camera', type=int, default=0, help='摄像头ID')
        parser.add_argument('--config', type=str, default='config.yaml', help='配置文件')
        args = parser.parse_args()
        
        print(f"使用配置文件: {args.config}")
        print(f"使用摄像头: {args.camera}")
        print("-" * 60)
        
        system = DebugSystem(config_path=args.config)
        system.process_camera(args.camera)
        
    except KeyboardInterrupt:
        print("\n\n程序已退出")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

