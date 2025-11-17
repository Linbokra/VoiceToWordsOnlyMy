import whisper
import torch
import os


def check_gpu_support():
    """检查GPU可用性并返回设备类型"""
    if torch.cuda.is_available():
        device = "cuda"
        print(f"✅ 使用GPU加速: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("⚠️  使用CPU运行（速度较慢）")
    return device


def transcribe_audio(audio_path, model_size="base", language="zh", output_dir="results"):
    """
    将音频文件转换为文字

    参数:
        audio_path: 音频文件路径
        model_size: 模型大小 (tiny, base, small, medium, large)
        language: 语言代码 (zh-中文, en-英文, ja-日文等)
        output_dir: 结果输出目录
    """

    # 检查音频文件是否存在
    if not os.path.exists(audio_path):
        print(f"❌ 音频文件不存在: {audio_path}")
        return None

    try:
        # 选择设备并加载模型
        device = check_gpu_support()
        print(f"📥 加载 {model_size} 模型中...")

        model = whisper.load_model(model_size, device=device)
        print("✅ 模型加载成功")

        # 执行语音识别
        print("🔊 开始转写音频...")
        result = model.transcribe(
            audio=audio_path,
            language=language,
            verbose=True,  # 显示进度信息
            fp16=(device == "cuda")  # GPU使用FP16加速
        )

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 保存完整结果
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        output_file = os.path.join(output_dir, f"{base_name}_transcript.txt")

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result["text"])

        print(f"✅ 转写完成！结果保存至: {output_file}")
        print(f"📝 识别文本: {result['text'][:200]}...")  # 显示前200字符

        return result

    except Exception as e:
        print(f"❌ 转写过程出错: {str(e)}")
        return None


import glob
from pathlib import Path


def batch_transcribe(audio_dir, model_size="base", language="zh", output_format="txt"):
    """批量处理多个音频文件"""

    audio_files = glob.glob(os.path.join(audio_dir, "*.mp3")) + \
                  glob.glob(os.path.join(audio_dir, "*.wav")) + \
                  glob.glob(os.path.join(audio_dir, "*.m4a"))

    if not audio_files:
        print("❌ 未找到音频文件")
        return

    print(f"🎯 找到 {len(audio_files)} 个音频文件")

    # 加载模型（一次加载，多次使用）
    device = check_gpu_support()
    model = whisper.load_model(model_size, device=device)

    for i, audio_file in enumerate(audio_files, 1):
        print(f"\n🔊 处理文件 {i}/{len(audio_files)}: {os.path.basename(audio_file)}")

        try:
            result = model.transcribe(audio_file, language=language)
            save_results(result, audio_file, output_format)

        except Exception as e:
            print(f"❌ 处理失败: {audio_file}, 错误: {str(e)}")


def save_results(result, audio_path, output_format="txt"):
    """保存结果为多种格式"""

    base_name = os.path.splitext(audio_path)[0]

    if output_format == "txt" or output_format == "all":
        # 保存为纯文本
        with open(f"{base_name}.txt", "w", encoding="utf-8") as f:
            f.write(result["text"])

    if output_format == "srt" or output_format == "all":
        # 生成SRT字幕文件
        generate_srt(result["segments"], f"{base_name}.srt")

    if output_format == "json" or output_format == "all":
        # 保存完整JSON结果
        import json
        with open(f"{base_name}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


def generate_srt(segments, output_path):
    """生成SRT字幕文件"""

    with open(output_path, "w", encoding="utf-8") as f:
        for i, segment in enumerate(segments, 1):
            start = format_time(segment["start"])
            end = format_time(segment["end"])
            text = segment["text"].strip()

            f.write(f"{i}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")


def format_time(seconds):
    """将秒数格式化为SRT时间格式"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace(".", ",")


# 批量处理示例
def demo_batch_processing():
    """演示批量处理功能"""
    audio_directory = "audio_files"  # 音频文件目录

    if os.path.exists(audio_directory):
        batch_transcribe(audio_directory, model_size="base", output_format="all")
    else:
        print("❌ 音频目录不存在")


def get_model_recommendation(use_case):
    """根据使用场景推荐模型"""

    recommendations = {
        "实时转写": {"model": "tiny", "内存": "~1GB", "特点": "速度最快，精度一般"},
        "日常使用": {"model": "base", "内存": "~2GB", "特点": "平衡选择"},
        "高质量转写": {"model": "small", "内存": "~5GB", "特点": "精度较好"},
        "专业用途": {"model": "medium", "内存": "~10GB", "特点": "高精度"},
        "研究级别": {"model": "large", "内存": "~20GB", "特点": "最高精度"}
    }

    return recommendations.get(use_case, recommendations["日常使用"])


# 测试不同模型
def compare_models(audio_path):
    """比较不同模型的性能"""

    models_to_test = ["tiny", "base", "small"]

    for model_size in models_to_test:
        print(f"\n🧪 测试 {model_size} 模型:")
        start_time = time.time()

        result = transcribe_audio(audio_path, model_size=model_size)

        if result:
            duration = time.time() - start_time
            audio_duration = result["segments"][-1]["end"] if result["segments"] else 0
            real_time_factor = duration / audio_duration if audio_duration > 0 else 0

            print(f"⏱️  处理时间: {duration:.2f}s, 实时因子: {real_time_factor:.2f}")


def optimize_performance():
    """性能优化建议"""

    optimizations = [
        "使用GPU: 确保已安装CUDA版本的PyTorch",
        "模型选择: 根据需求选择合适大小的模型",
        "音频预处理: 将音频转换为16kHz单声道",
        "批量处理: 多个文件一次加载模型",
        "内存管理: 处理大文件时使用流式处理"
    ]

    print("🚀 性能优化建议:")
    for i, opt in enumerate(optimizations, 1):
        print(f"{i}. {opt}")


def check_audio_file(audio_path):
    """检查音频文件是否符合要求"""

    try:
        import librosa

        # 检查音频信息
        y, sr = librosa.load(audio_path, sr=None)
        duration = len(y) / sr

        print(f"📊 音频信息:")
        print(f"   采样率: {sr} Hz")
        print(f"   时长: {duration:.2f} 秒")
        print(f"   声道数: {y.ndim}")

        # 推荐处理
        if sr != 16000:
            print("💡 建议: 将音频转换为16kHz以获得最佳效果")

        return True

    except Exception as e:
        print(f"❌ 音频文件检查失败: {str(e)}")
        return False

# 使用示例
if __name__ == "__main__":
    # 基本使用
    audio_file = "C:\\WordToPic\\WebUI\\stable-diffusion-webui-master\\视频\\【小迪安全】红蓝对抗 _ 网络攻防 _ V2023全栈培训-下 - 27.第217天：蓝队技能-应急响应篇&钓鱼攻击&邮件与文件&EML还原&蠕虫分(Av114063040320979,P27).mp4"  # 替换为你的音频文件路径
    audio_path = "C:\\WordToPic\\WebUI\\stable-diffusion-webui-master\\视频\\1.txt"
    # 选择模型大小（根据硬件条件调整）
    # tiny: 最快但精度较低, base: 平衡选择, small/medium/large: 高精度但需要更多资源
    model_size = "large"

    result = transcribe_audio(audio_file, model_size=model_size, language="zh")#zh

    if result:
        # 显示详细的时间戳信息
        print("\n📊 详细分段信息:")
        for segment in result["segments"]:
            start = segment["start"]
            end = segment["end"]
            text = segment["text"]
            print(f"[{start:.2f}s - {end:.2f}s]: {text}")
    save_results(result, audio_path, output_format="txt")