import sys
import os
# 把当前脚本的上一级目录（也就是项目主目录）加入到 Python 的环境变量中
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
from src.segment import CTSegmentor  # 确保你的 segment.py 在 src 文件夹下

def main():
    # 1. 依然指定你健康的 Anaconda ts 环境下的 python.exe 路径
    ANACONDA_PYTHON = r"D:\anaconda\envs\ts\python.exe"
    
    # 2. 初始化你封装的分割器
    segmentor = CTSegmentor(python_exe_path=ANACONDA_PYTHON)
    
    # 3. 定位你刚刚改好名字的原始 CT 图像
    INPUT_CT = os.path.join("data", "ATM22", "atm_case01_img.nii.gz") 
    
    # 4. 指定输出路径：我们把生成的掩膜（Mask）统一存到 data/processed/ 文件夹下
    OUTPUT_DIR = os.path.join("data", "processed", "atm_case01_masks")
    
    print("=" * 50)
    print(f"🚀 开始跑通端到端流水线第一步：全自动器官分割")
    print(f"📦 输入图像: {INPUT_CT}")
    print(f"📂 输出目录: {OUTPUT_DIR}")
    print("=" * 50)
    
    # 5. 启动分割
    # 边学边练阶段，强烈建议开启 fast_mode=True（快速模式），不仅省时间还能防显存溢出
    success = segmentor.run_segmentation(
        input_path=INPUT_CT, 
        output_dir=OUTPUT_DIR, 
        fast_mode=True
    )
    
    if success:
        print("\n🎉【历史性时刻】你的第一例医学数据全自动分割已成功完成！")
        print(f"👉 快去查看这个新生成的文件夹吧: {OUTPUT_DIR}")
    else:
        print("\n❌ 分割过程中好像遇到了点问题，请查看上方的控制台报错。")

if __name__ == "__main__":
    main()