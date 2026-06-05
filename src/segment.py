import os
import subprocess
from pathlib import Path

class CTSegmentor:
    """
    胸腹部CT智能分割封装类 (基于 TotalSegmentator v2)
    """
    def __init__(self, python_exe_path: str):
        """
        初始化分割器
        :param python_exe_path: 你的 Anaconda ts 环境下的 python.exe 路径
                                比如: "D:\\anaconda\\envs\\ts\\python.exe"
        """
        self.python_exe = python_exe_path
        
    def run_segmentation(self, input_path: str, output_dir: str, fast_mode: bool = True) -> bool:
        """
        执行全自动分割
        :param input_path: 输入的 CT 图像路径 (例如: patient_01.nii.gz)
        :param output_dir: 分割结果存放的文件夹
        :param fast_mode: 是否开启快速模式 (新手极度推荐开启，速度快且省显存)
        :return: 是否分割成功
        """
        # 1. 确保输入文件存在
        if not os.path.exists(input_path):
            print(f"❌ 错误：找不到输入CT文件 {input_path}")
            return False
            
        # 2. 自动创建输出文件夹
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # 3. 构建命令行指令 (通过你健康的 Python 环境去调用 TotalSegmentator)
        # 相当于在终端执行: TotalSegmentator -i input.nii.gz -o output_dir --fast
        cmd = [
            self.python_exe, "-m", "totalsegmentator.bin.TotalSegmentator",
            "-i", input_path,
            "-o", output_dir
        ]
        
        if fast_mode:
            cmd.append("--fast")
            print("🚀 已开启 --fast 快速分割模式...")
            
        try:
            print(f"⏳ 正在启动 TotalSegmentator v2 分割，请稍候...")
            # 运行命令并实时打印控制台日志
            result = subprocess.run(cmd, check=True, text=True)
            if result.returncode == 0:
                print(f"✅ 分割成功！结果已保存至: {output_dir}")
                return True
        except subprocess.CalledProcessError as e:
            print(f"❌ 分割失败，错误信息: {e}")
            return False
        except Exception as e:
            print(f"❌ 发生未知错误: {e}")
            return False

# ==================== 测试你的封装 ====================
if __name__ == "__main__":
    # 填入你上一轮搞定的绝对路径
    MY_PYTHON = r"D:\anaconda\envs\ts\python.exe" 
    
    # 实例化这个类 (这就是封装的好处，后面的人不需要管里面怎么调用 subprocess)
    segmentor = CTSegmentor(python_exe_path=MY_PYTHON)
    
    # 测试运行 (你可以放一个下载好的测试文件在这里)
    # segmentor.run_segmentation("test_input.nii.gz", "./output_mask", fast_mode=True)