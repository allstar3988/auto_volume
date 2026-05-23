"""
音响根据环境自动调节音量的研究 —— Python 实现
Auto Volume Control based on Environmental Noise

高一（4）班  王一博  2025年度校级科创课题

功能：
  - 实时采集环境噪声分贝值（使用麦克风 + sounddevice）
  - 根据噪声水平自动调节 Windows 系统音量
  - 分段映射策略（避免音量频繁波动）
  - 实时状态监控显示

依赖：pip install sounddevice numpy pycaw comtypes
"""

import sys
import time
import signal
import threading
from datetime import datetime

import numpy as np
import sounddevice as sd
from pycaw.pycaw import AudioUtilities

# ============================================================
# 配置参数
# ============================================================
SAMPLE_RATE = 44100           # 采样率 (Hz)
CAPTURE_DURATION = 0.5        # 每次采集时长 (秒)
LOOP_INTERVAL = 0.3           # 循环间隔 (秒)
SMOOTHING_ALPHA = 0.3         # 指数平滑系数 (0-1，越小越平滑)
VOLUME_CHANGE_THRESHOLD = 0.02  # 音量变化阈值（避免微小调整）
HYSTERESIS_DB = 3.0           # 迟滞区间 (dB)，防止边界频繁切换
DBFS_TO_SPL_OFFSET = 75.0     # dBFS → dB SPL 的近似偏移量（取决于硬件）

# ============================================================
# 分段映射策略（来自课题研究结果）
# ============================================================
# 格式: (噪声下限dB, 噪声上限dB, 建议音量下限%, 建议音量上限%, 标签)
NOISE_SEGMENTS = [
    (0,   40,  30,  40,  "安静"),
    (40,  55,  45,  55,  "正常交流"),
    (55,  70,  60,  70,  "嘈杂"),
    (70,  85,  75,  85,  "较强噪声"),
    (85,  120, 90,  100, "极嘈杂"),
]


class VolumeController:
    """Windows 系统音量控制器（通过 Core Audio API）"""

    def __init__(self):
        self._vol = AudioUtilities.GetSpeakers().EndpointVolume

    def get(self):
        """获取当前系统音量 (0.0 ~ 1.0)"""
        return self._vol.GetMasterVolumeLevelScalar()

    def set(self, level):
        """设置系统音量 (0.0 ~ 1.0)"""
        self._vol.SetMasterVolumeLevelScalar(
            min(max(level, 0.0), 1.0), None
        )

    def muted(self):
        """检查是否静音"""
        return self._vol.GetMute()

    def unmute(self):
        """取消静音"""
        self._vol.SetMute(False, None)


class NoiseMeter:
    """环境噪声采集与分贝计算"""

    def __init__(self, sample_rate=SAMPLE_RATE):
        self.sample_rate = sample_rate
        self._smoothed = None  # 平滑后的 dB 值

    def measure(self, duration=CAPTURE_DURATION):
        """采集一段音频，返回 (估算dB_SPL, 原始dBFS)"""
        try:
            chunk = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
            )
            sd.wait()
        except sd.PortAudioError:
            return None, None

        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if rms < 1e-10:
            rms = 1e-10

        dbfs = 20.0 * np.log10(rms)
        db_spl = dbfs + DBFS_TO_SPL_OFFSET

        # 指数平滑
        if self._smoothed is None:
            self._smoothed = db_spl
        else:
            self._smoothed = (SMOOTHING_ALPHA * db_spl
                              + (1 - SMOOTHING_ALPHA) * self._smoothed)

        return self._smoothed, dbfs


class VolumeMapper:
    """分段映射策略 + 迟滞逻辑"""

    def __init__(self):
        self._current_idx = 2  # 初始假设正常交流

    def map(self, noise_db):
        """根据噪声水平返回 (目标音量0-1, 分段索引, 标签)"""
        if noise_db is None:
            # 无信号时保持当前值
            seg = NOISE_SEGMENTS[self._current_idx]
            return self._mid_vol(seg), self._current_idx, seg[4]

        for i, (lo, hi, v_lo, v_hi, label) in enumerate(NOISE_SEGMENTS):
            if noise_db < hi:
                # 迟滞判断
                if self._current_idx is not None:
                    if i > self._current_idx:
                        # 尝试升档：需超过新档位下限 + 迟滞余量
                        if noise_db < lo + HYSTERESIS_DB:
                            i = self._current_idx
                    elif i < self._current_idx:
                        # 尝试降档：需低于当前档位下限 + 迟滞余量
                        cur_lo = NOISE_SEGMENTS[self._current_idx][0]
                        if noise_db > cur_lo - HYSTERESIS_DB:
                            i = self._current_idx

                self._current_idx = i
                seg = NOISE_SEGMENTS[i]
                return self._mid_vol(seg), i, seg[4]

        # 超出所有范围，取最高档
        seg = NOISE_SEGMENTS[-1]
        self._current_idx = len(NOISE_SEGMENTS) - 1
        return self._mid_vol(seg), len(NOISE_SEGMENTS) - 1, seg[4]

    @staticmethod
    def _mid_vol(seg):
        """取分段建议音量的中间值"""
        return (seg[2] + seg[3]) / 2.0 / 100.0


class StatusDisplay:
    """控制台实时状态显示"""

    def __init__(self):
        self._lock = threading.Lock()
        # 检测终端是否支持 ANSI 颜色
        self._use_ansi = sys.stdout.isatty() if hasattr(sys.stdout, 'isatty') else False

    def render(self, noise_db, dbfs, target_vol, level_label, current_vol):
        bar = self._noise_bar(noise_db or 0)
        now = datetime.now().strftime("%H:%M:%S")
        ndb = f"{noise_db:5.1f}" if noise_db else "  N/A"
        tpct = int(target_vol * 100)
        cpct = int(current_vol * 100)

        line = (
            f"\r{now}  | 噪声 {ndb} dB  | {level_label:<6s}"
            f"  | 目标 {tpct:>3d}%  实际 {cpct:>3d}%  | {bar}"
        )
        with self._lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def _noise_bar(self, db_val, max_db=100):
        length = 20
        ratio = min(max(db_val / max_db, 0), 1)
        filled = int(ratio * length)
        empty = length - filled

        if self._use_ansi:
            if filled < length // 3:
                bar = f"\033[32m{'#' * filled}{'-' * empty}\033[0m"
            elif filled < length * 2 // 3:
                bar = f"\033[33m{'#' * filled}{'-' * empty}\033[0m"
            else:
                bar = f"\033[31m{'#' * filled}{'-' * empty}\033[0m"
        else:
            bar = f"[{'#' * filled}{'-' * empty}]"
        return bar


# ============================================================
# 主程序
# ============================================================
def main():
    # 尝试设置 UTF-8 输出（兼容 Windows 终端）
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 56)
    print("  音响根据环境自动调节音量的研究")
    print("  Auto Volume Control System v1.0")
    print("=" * 56)
    print()

    # 初始化组件
    try:
        vol = VolumeController()
    except Exception as e:
        print(f"[错误] 无法初始化音量控制器: {e}")
        print("请确认音频设备已连接。")
        sys.exit(1)

    meter = NoiseMeter()
    mapper = VolumeMapper()
    display = StatusDisplay()

    # 取消静音
    if vol.muted():
        vol.unmute()
        print("[提示] 系统已解除静音")

    print("正在启动噪声监测...")
    print("按 Ctrl+C 退出\n")

    # 列标题
    print("  时间     |   噪声水平    |  噪声等级  |  目标/实际音量  |  强度指示")
    print("-" * 56)

    running = True

    def on_interrupt(sig, frame):
        nonlocal running
        running = False
        print("\n\n正在退出...")

    signal.signal(signal.SIGINT, on_interrupt)

    try:
        while running:
            # 1. 采集环境噪声
            noise_db, dbfs = meter.measure()

            # 2. 查映射表获取目标音量
            target_vol, idx, label = mapper.map(noise_db)

            # 3. 调节系统音量（变化超过阈值才调整）
            current_vol = vol.get()
            if abs(target_vol - current_vol) > VOLUME_CHANGE_THRESHOLD:
                vol.set(target_vol)
                current_vol = target_vol

            # 4. 刷新状态显示
            display.render(noise_db, dbfs, target_vol, label, current_vol)

            time.sleep(LOOP_INTERVAL)

    except Exception as e:
        print(f"\n[运行错误] {e}")
    finally:
        print("\n系统已停止。")


if __name__ == "__main__":
    main()
