#!/usr/bin/env python3
"""
pingpong_highlight_rtmdet.py  (RTMDet-960x544 专用分支 v1.0, 基于 pingpong_highlight.py v4.21)
=====================================================================
【与母本 src/pingpong_highlight.py 的唯一差别 = 检测置信度口径】
按 runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_960x544_e300_all22_v3/EVAL_REPORT.md 的
"逐类最佳 F1 阈值" 各自减 0.07 设定（给轨迹关联 / 渲染留余量）:
    球 0.54 -> 0.47 | 其他比赛球 0.16 -> 0.09 | 球员 0.40 -> 0.33
    球拍 0.38 -> 0.31 | 球桌 0.56 -> 0.49 | 球网 0.68 -> 0.61
母本的 0.37/0.60 是按 YOLO s960 的分数分布调的; RTMDet 的分数分布更集中
(球的最佳阈值 0.54 而不是 0.37), 直接沿用旧值会"球漏检 + 球桌引假框"。
回合判定 / 落点 / 特效 / 比分逻辑与母本逐行一致, 母本升级时只同步数值段即可。

pingpong_highlight.py  (优化版 v4.21 - 同半台连续落点改 3 次 | 球拍与主球员实战特效系统 | 集锦/正片特效独立勾选)
=====================================================================
乒乓球比赛 → 自动特效精华集锦

v4.21 在 v4.20 基础上的改动:
  ★ 同半台连续落点结束阈值 2 → 3 (SAME_HALF_END_COUNT):
    - 回合结束状态机、逐帧判罚、以及「无可信最后一拍」时的比分兜底统一使用该常数;
    - 结束原因字符串仍为 same_half_double (兼容旧日志与下游脚本)。

v4.20 在 v4.19 基础上的改动:
  ★ 特效系统重构与球拍/主球员坐标深度联动:
    - 移除冗余干扰特效与死代码: 彻底删除全屏红橙闪屏 (SpeedFlash)、街机英文飘字 (FloatingLabel)、
      无差别脚底呼吸圈 (PlayerFX) 以及未挂载的 ShockwaveSystem / BounceMarker;
    - 读取并利用球拍 (racket) 与对阵双方主球员 (player) 坐标: 基于球台几何与邻台隔离锁定 2 名对阵主球员
      (自动过滤裁判、观众与隔壁台球友), 执行时序关联、EMA 平滑与球拍归属绑定;
    - 精准修正击球事件 (hit): 融合「球拍-乒乓球接触距离」与球速折返联合判定击球帧, 提取挥拍速度与出球合成方向;
    - 新增 4 项实战视觉特效 (加上保留的 3 项经典特效与比分共 8 项):
        经典老特效: trail(球轨迹残影) / dust(触球与落台灰尘) / mini_table(迷你球台落点连线)
        比分: score(迷你球台上/下的实时比分, 可单独关闭, 需配合 mini_table 或 mini_radar)
        升级新特效: hit_impact(拍面定向爆尘与重板瞬光) /
                   mini_radar(迷你球台球员站位雷达与击球线路) / foot_dust(急停救球擦地微尘) /
                   rally_counter(回合连击板数与峰值球速面板)
    - 精彩集锦里的 hit_impact 默认全渲染: 不按 power 筛选, 半径 x1.5, 时长 ceil(fps*0.25) 帧;
    - 前置集锦选片升级: 综合球速、主球员跑动总跨度、挥拍峰值速度与相持板数排序, 兼顾暴冲快球与中远台神仙救球;
    - 支持黑幕前集锦与黑幕后全局正片独立勾选特效: 新增 --prepend-fx (默认 all 全特效) 与
      --main-fx (默认 trail,dust,mini_table,score,mini_radar,rally_counter: 经典三件套 + 比分 + 迷你球台雷达/连击面板),
      WebUI 同步支持逐项勾选。

v4.19 在 v4.18 基础上的改动:
  ★ 回合起点判定新增「过网 + 活跃球」兜底 (--rally-start auto, 默认 auto; 旧行为用 --rally-start bounce):
    - 近台落点漏检导致两半台落点凑不齐时, 若最近 0.32s 真实球检测充分、球速高于慢速阈值、
      球在走廊内, 且明确越过球网, 则从过网前 PRE_ROLL 处开回合;
    - 起点自动 clamp 到上一回合结束 +1.5s、当前镜头起点/最近切镜帧之后;
    - 要求最近 2s 内有过落点、且开回合后至少出现一次落点确认, 避免捡球/滚球误入;
    - 球网附近 4% 网长死区避免贴网抖动; 切镜后 0.2s 内不触发;
    - 每个回合新增 start_reason (bounce_pair / net) 便于调试。

v4.18 在 v4.17 基础上的改动:
  ★ 新增第一阶段「导播切视角 / 多机位球台几何自适应」(--camera-mode auto/single/multi, 默认 auto):
    - 零解码切镜检测与同机位聚类 (detect_camera_timeline): 直接从 jsonl 识别不同球台机位与无球台特写镜头,
      内置半遮挡钉边子框保护、球网静止保护及同帧共存邻台剔除;
    - 单机位零影响保证: auto 模式下仅当确认存在 ≥2 个互斥稳定球台机位时才启用多视角管线,
      固定单机位视频(含多球台球馆、球员走过半遮挡/短暂遮挡) 100% 走原生单机位代码路径, 表现分毫不差;
    - 按镜头(Shot)严格隔离: 每个机位独立拟合 table_geo, 按镜头隔离执行走廊过滤、轨迹关联、重力标定、
      抛物线净化、平滑补帧与落点投影, 屏蔽无球台球员特写镜头误检, 并按像素比例尺归一化跨机位球速;
    - 跨镜头回合衔接与渲染重置: 回合中途切机位不断裂、切入球员特写干脆收尾, 渲染遇切镜帧立即清空残影/光环/粒子缓存。

v4.17 在 v4.16 基础上的改动:
  ★ 球残影 (拖尾/彗尾) 停留时长参数化:
    - 新增 --trail-sec (秒, 默认 0.3; 旧版硬编码 0.2), <=0 表示关闭残影
    - 帧数按 round(fps * trail_sec) 换算, 下限 4 帧保证可抛光/绘制
    - WebUI「视觉效果」组同步提供「球残影时长（秒）」输入框

v4.16 在 v4.15 基础上的改动:
  ★ 重力抛物线轨迹净化与平滑 + 多球台邻台球隔离 (消除误检折线与隔壁台串球):
    - 隔壁球台干扰空域提取 (_extract_neighbor_table_zones): 自动识别非主球台的常驻背景台/侧边台打球区,
      结合主球台表面亲和度、景深球框视直径比例、过网有效高度窗及恢复严格 IoU>=0.15 主判据, 彻底过滤邻台独立轨迹。
    - 防跨台吸球与时空交汇切断 (assoc_cost / _split_switched_subsegs / _ballistic_fill_gap):
      收紧多帧缺口预测门限并拦截非弹跳反重力上窜; 对跨缺口两侧子弧做时空交汇最小距离检验 (δ_meet),
      一旦前景落网球误吸咐到背景隔壁台球立即切断并剔除悬空邻台段; 补帧阶段拒绝强反重力缺口硬连斜直线。
    - 物理重力标定 (estimate_gravity_px_per_frame2): 由球台透视四角反推中台比例尺与俯仰角,
      结合实测干净弧段中位数自动标定像素重力加速度 g_frame (px/帧²)。
    - 关联与主轨迹合并升级 (build_main_ball_track): 多点速度+重力预测、运动学方向代价惩罚、
      按得分时序排他合并 (杜绝多条重叠轨迹逐帧交替跳变)。
    - 多轮物理抛物线离群点剔除 (clean_ball_track_parabolic): 先裁首尾误检折钩, 再用双侧支撑
      (各≥2点) Leave-Block-Out 抛物线桥接剔除 1~3 帧空中误检尖刺, 100% 保护真实台面弹跳与球拍击球顶点。
    - 分段自由飞行抛物线平滑 + 弹跳缺口解析补帧 (interpolate_track):
      在击球/弹跳断点及跨事件缺口处切分自由飞行子弧, 段内做带重力上下界约束的抛物线平滑消除检测框抖动;
      缺口补帧限制重力上界防过冲跑飞, 支持缺口内单次台面弹跳的双段抛物线闭式重建, 拒绝跨击球反向缺口硬连直线。
    - 渲染拖尾断续保护 (render): 修复缺口期间 trail 残留最后 1 个幽灵点导致跨屏拉直线的 bug,
      帧号不连续或跨段时自动清空旧残影。
  ★ 脚本层面其他问题修复:
    - 修复侧拍梯形球台 extract_table_geometry 长边对角扭曲(沙漏化)及 build_corridor 顶部开放导致右侧走廊坍缩的问题
    - 修复 detect_bounce_events 击球判定误限桌面 quad (改为走廊区域)、跨长缺口伪落点/伪击球及 1 帧过短弹跳冷却的问题
    - 修复渲染在分段剪辑切换时粒子/文字/闪屏残留串场、前置集锦无进度输出及未启用特效列表内存泄漏
    - load_detections 支持 .jsonl.gz 透明读取并裁剪无用字段省内存, 主流程提取后及时释放 frames
    - 修复静止球过滤固定窗口边界漏检、回合回退分支缺 duration 字段、Windows 超长音频滤镜命令行上限等问题

v4.15 在 v4.14 基础上的改动:
  ★ 残影 (球拖尾) 透明度与粗细整体 ×0.77:
    TRAIL_ALPHA_SCALE = 0.77  (alpha = (0.15+0.55a) · (0.85+0.15·intensity) · 0.77)
    TRAIL_THICK_SCALE = 0.77  (thick_scale = (1+1.8·snorm) · 2/3 · 0.77)
    只缩放整体浓淡/粗细, 尾部淡 → 球头浓的渐变形状与颜色插值保持不变;
    想再调只需改这两个常数 (1.0 = v4.14 及以前的观感)。

v4.14 在 v4.13 基础上的改动:
  ★ 补帧视野由 0.2s 放宽到 0.3s (interpolate_track):
    max_gap = max(1, int(fps * 0.3))    (30fps → 9 帧, 60fps → 18 帧)
    (v4.13 曾收到 0.2s; 0.3s 回收一部分中等缺口, 保留"超长缺口不猜"的原则)
    关联阶段的 max_gap_frames 仍是 0.5s, 不受影响。

v4.13 在 v4.12 基础上的改动:
  ★ 补帧视野由 0.5s 收窄到 0.2s (interpolate_track):
    max_gap = max(1, int(fps * 0.2))    (30fps → 6 帧, 60fps → 12 帧)
    0.2s 以上的缺口不再用曲线猜 (0.2s 高速球可飞出数米, 平滑曲线注定是错的),
    这些缺口留空; 关联阶段的 max_gap_frames 仍是 0.5s, 不受影响。

v4.12 在 v4.11 基础上的改动:
  ★ 球拖尾 (残影) 时长由 0.15s 调回 0.2s:
    TRAIL_LEN = max(4, int(fps * 0.2))
    (30fps → 6 帧, 60fps → 12 帧; 下限 4 帧用于极低 fps 场景)

v4.11 在 v4.10 基础上的改动:
  ★ 补帧算法升级 (interpolate_track): 无约束多项式拟合 → 端点钉死的弹道插值
    - x 取缺口两端点连线 (静止机位下 x(t) 近似线性, 避免二次项横向过冲)
    - y 取 y0 + v0'·τ + ½·a·τ², a 由缺口两侧实测速度 v0/v1 反解后取均值,
      v0' 再反解一次 → 曲线严格过两端真实检测点
    - 效果: 缺口边界不再有台阶/折角 (旧 polyfit 不过端点),
      只在两端点之间取值 → 无窗口外过冲/跑飞 (旧法用 4 点撑 15 帧窗口)
    - 退化保护: 取不到速度 / a 非有限 / a<=0 (反重力) → 该缺口 y 退回线性弦
    - 调试输出新增: 走弹道的缺口数与退化为弦的缺口数

v4.10 在 v4.9 基础上的改动:
  ★ 球拖尾 (残影) 时长由 0.3s 缩短为 0.15s:
    TRAIL_LEN = max(4, int(fps * 0.15))
    (原为 max(12, int(fps * 0.3)), 12 帧下限使 30fps 下实际为 0.4s,
     现下限降为 4 帧以保证 0.15s 真正生效, 同时仍够 smooth_trail 平滑)

v4.9 在 v4.8 基础上的改动:
  ★ 精彩回合候选池增加"或"条件:
    - 时长 >= --highlight-min-duration (秒) 或
      落点较少半台的落点数 > --highlight-min-bounce-count (默认 5)
    - 满足任一条件即可进入球速排序候选池

v4.8 在 v4.7 基础上的改动:
  ★ 前置精彩回合功能完善:
    - 合并前回合时长 > --highlight-min-duration (默认 10s) 的回合参与排序
    - 按平均球速 (px/s) 降序取前 --highlight-top-n (默认 7) 个回合
    - 复制一份放到视频最前面, 用 --highlight-black-gap (默认 1s) 黑幕隔开
    - 新增 --no-highlight-prepend 可关闭该功能
  ★ _pick_top_speed_segments 效率优化:
    - 将 ball_speed_table 预展平为 numpy 数组 (按帧号索引)
    - 每个回合用切片 + 布尔掩码一次性求均值, 替代逐帧 dict.get 循环
    - 对数千帧的回合列表, 球速计算从 O(n*python_loop) 降为 O(n*numpy_slice)
  ★ 修复前置片段渲染中落点追踪 bug:
    - rid 从硬编码 None 改为 prepend_landing_rally_id 查表
    - 修复前置片段内多回合落点不会正确重置的问题

v4.7 在 v4.6 基础上的改动 (功能/画质不变, 仅精简与提速):
  ★ 渲染热路径去除整帧 frame.copy(): PlayerFX 光环 / 球头辉光改为仅在
    局部 ROI 上 addWeighted, 大幅降低每帧内存分配。
  ★ AMF 编码器探测结果缓存 (避免重复 test-encode); 默认使用 speed 档,
    针对 Ryzen AI Max 395 iGPU (h264_amf) 吞吐更高。
  ★ speed_to_color 结果做 256 级 LUT 缓存, 避免每段拖尾重复插值。
  ★ track↔detection 匈牙利/贪心两条分支合并为单一 greedy-fallback 辅助
    函数, 去除重复代码。
  ★ ffmpeg pipe 直编增加 -threads / 队列参数, 减少管道阻塞。
  ★ 其余几何自愈 / 走廊 / 落点交替过滤 / 速度自适应特效行为完全保留。

v4.6 特效 (脚下光环 / 高透明白色落点圈 / 更淡拖尾 / 按回合重置落点) 全保留。

本次移植跟踪版已验证的高球 (lob) 修复: 走廊顶部开放 (open_top) +
out-of-table-timeout 默认放宽至 2.0s。
"""

import os
import sys
import gzip
import json
import math
import shutil
import bisect
import argparse
import subprocess
import tempfile
import platform
import time
from collections import defaultdict, deque
from enum import Enum, auto

import numpy as np
import cv2

# ==================== 检测置信度口径（RTMDet-960x544）====================
# 来源: runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_960x544_e300_all22_v3/EVAL_REPORT.md §3/§6
# 规则: 一律 == 该类别"最佳 F1 阈值 - 0.07"
OTHER_CONF = 0.09    # 其他比赛球  最佳 0.16
PLAYER_CONF = 0.33   # 球员        最佳 0.40
RACKET_CONF = 0.31   # 球拍        最佳 0.38
BALL_CONF = 0.47     # 乒乓球      最佳 0.54
NET_CONF = 0.61      # 球网        最佳 0.68
TABLE_CONF = 0.49    # 球桌        最佳 0.56

# ---- 可选依赖 ----
try:
    from sklearn.cluster import DBSCAN
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

try:
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
    _HAS_SCIPY_LSA = True
except Exception:
    _linear_sum_assignment = None
    _HAS_SCIPY_LSA = False

_IS_WINDOWS = (platform.system() == "Windows")
_SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if _IS_WINDOWS else 0
_CPU = os.cpu_count() or 8

_SMOOTH_KERNEL = np.array([0.25, 0.5, 0.25], dtype=np.float64)
_PLAYER_CLASS_NAMES = ("person", "player", "players", "people", "human", "athlete", "球员")
_RACKET_CLASS_NAMES = ("racket", "paddle", "paddel", "pingpang paddel", "bat", "球拍")
_BALL_CLASS_ALIASES = ("pingpangball", "pingpongball", "ppball", "乒乓球")

# 特效键定义: 经典三件套 (legacy) + 升级四件套 (new)
LEGACY_FX_KEYS = ("trail", "dust", "mini_table", "score")
NEW_FX_KEYS = ("hit_impact", "mini_radar", "foot_dust", "rally_counter")
ALL_FX_KEYS = LEGACY_FX_KEYS + NEW_FX_KEYS
# 正片默认: 经典三件套 + 迷你球台周围的 HUD (比分/雷达/连击面板)
MAIN_DEFAULT_FX_KEYS = ("trail", "dust", "mini_table", "score", "mini_radar", "rally_counter")
MAIN_DEFAULT_FX_CSV = ",".join(MAIN_DEFAULT_FX_KEYS)

# HUD 配色（BGR）：现代赛事战术玻璃卡（与移动端 fx_core.cpp 1:1 对齐）
_HUD = {
    "card_bg": (36, 22, 14),             # #0E1624, alpha 0.78
    "card_bg_top": (54, 34, 21),         # #152236, alpha 0.82
    "card_border": (184, 153, 122),      # #7A99B8, alpha 0.28
    "card_highlight": (255, 255, 255),   # #FFFFFF, alpha 0.15
    "divider": (212, 180, 148),          # #94B4D4, alpha 0.18
    "apron": (50, 33, 22),               # #162132, alpha 0.62
    "table_top": (74, 75, 35),           # #234B4A, alpha 0.90
    "table_bot": (59, 59, 27),           # #1B3B3B, alpha 0.90
    "table_shadow": (17, 9, 5),          # #050911, alpha 0.42
    "table_line": (247, 242, 235),       # #EBF2F7, alpha 0.92
    "table_center": (224, 208, 184),     # #B8D0E0, alpha 0.42
    "net_core": (245, 227, 79),          # #4FE3F5, alpha 0.95
    "net_glow": (245, 227, 79),          # #4FE3F5, alpha 0.28
    "net_post": (250, 246, 240),         # #F0F6FA, alpha 0.95
    "far_accent": (105, 196, 245),       # #F5C469 暖金
    "near_accent": (245, 227, 79),       # #4FE3F5 电光青
    "text_main": (252, 248, 244),        # #F4F8FC
    "text_muted": (192, 169, 148),       # #94A9C0
    "text_shadow": (18, 10, 6),          # #060A12
    "landing_line": (255, 235, 92),      # #5CEBFF
    "landing_old": (219, 200, 86),       # #56C8DB
    "landing_new_core": (255, 254, 247), # #F7FEFF
    "dot_outline": (30, 18, 11),         # #0B121E
    "slot_bg": (26, 16, 10),             # #0A101A, alpha 0.80
}


def parse_fx_set(spec, default_mode="legacy"):
    """解析特效集合配置字符串 (支持 all / legacy / none 或逗号分隔特效名)。"""
    raw = default_mode if spec is None else str(spec).strip().lower()
    if not raw or raw in ("none", "off", "0", "false"):
        return set()
    if raw == "all":
        return set(ALL_FX_KEYS)
    if raw in ("legacy", "classic", "default"):
        return set(LEGACY_FX_KEYS)
    out = set()
    valid = set(ALL_FX_KEYS)
    for tok in raw.split(","):
        k = tok.strip().lower()
        if not k or k in ("none", "off"):
            continue
        if k == "all":
            out.update(ALL_FX_KEYS)
        elif k in ("legacy", "classic"):
            out.update(LEGACY_FX_KEYS)
        elif k in valid:
            out.add(k)
        else:
            print(f"  ⚠️ 忽略未知特效名: '{tok}' (可选: {', '.join(ALL_FX_KEYS)})", flush=True)
    return out

# 编码器探测缓存 (进程内只探测一次)
_ENC_CACHE = {}

TABLE_LEN_M = 2.74
TABLE_WID_M = 1.525
TABLE_HEIGHT_M = 0.76   # 标准球台高, 用于台外落点的地面高度近似
TABLE_RATIO = TABLE_LEN_M / TABLE_WID_M   # ≈ 1.797

# 落点宽松采纳 (长边延长线放宽):
# 弹跳点即使不在 quad/±80mm 台面内, 只要投影落在台面纵向两端各外延
# _EDGE_EXTEND_RATIO×台长的延长带内 (横向仍限 ±80mm), 且与前一个已采纳落点
# 在 _ALT_WINDOW_SEC 秒内、半台相反(交替), 也计为落点 (供回合结束/精彩球判定用)
_EDGE_EXTEND_RATIO = 0.2
_ALT_WINDOW_SEC = 2.0


# =====================================================================
#  CLI
# =====================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="乒乓球比赛自动特效高光剪辑 (pingpong_highlight.py)")
    p.add_argument("--video", "-v", required=True, help="输入视频路径")
    p.add_argument("--raw-detections", "-r", required=True, help="raw_detections.jsonl 路径")
    p.add_argument("--output", "-o", default="highlight_output.mp4", help="输出 mp4 路径")
    p.add_argument("--output-height", type=int, default=None, help="输出高度像素 (默认原分辨率)")
    p.add_argument("--min-rally-seconds", type=float, default=1.5,
                   help="有效回合最小秒数 (默认 1.5, 按 fps 自动换算成帧; 不随帧率变化)")
    p.add_argument("--min-rally-frames", type=int, default=None,
                   help="[兼容旧命令] 有效回合最小帧数; 显式指定时优先于 --min-rally-seconds")
    p.add_argument("--min-rally-bounce-count", type=int, default=2,
                   help="短回合豁免: 时长<--min-rally-seconds 的回合, 若落点较少半台的"
                        "落点数 >= 该值则不判无效 (与时长条件取或, 默认 2)")
    p.add_argument("--min-rally-speed-top-n", type=int, default=10,
                   help="球速豁免: 平均球速前 N 名的回合无条件视为有效 (0 关闭, 默认 10)")
    p.add_argument("--min-static-ball-count", type=int, default=20, help="静止球过滤最少静止检测数")
    p.add_argument("--pre-buffer", type=float, default=1.5, help="每个回合前缓冲秒数")
    p.add_argument("--post-buffer", type=float, default=2.5, help="每个回合后缓冲秒数")
    p.add_argument("--merge-gap", type=float, default=2.0, help="相邻回合间隔小于该秒数则合并")
    p.add_argument("--corridor-margin", type=float, default=0.5, help="长边走廊横向容差")
    p.add_argument("--table-edge-tol", type=float, default=30.0,
                   help="球台四边等距带容差(px): 落点允许在 quad 四边形外该像素内通过 (排查用, 默认 30)")
    p.add_argument("--corridor-extend", type=float, default=5.0, help="走廊沿长轴向短边外延伸倍数")
    p.add_argument("--out-of-table-timeout", type=float, default=3.0,
                   help="持续出走廊该秒数则回合结束 (默认 3.0, 放宽以容忍放高球滞空时间)")
    p.add_argument("--rally-lost-timeout", type=float, default=1.5,
                   help="球连续丢失该秒数则回合以 ball_lost 结束 (默认 1.5, 高球漏检多可调大)")
    p.add_argument("--no-bounce-timeout", type=float, default=3.0,
                   help="回合内球台连续该秒数无新落点则回合结束 (默认 3.0)")
    p.add_argument("--near-player-timeout", type=float, default=1.0,
                   help="连续该秒数「球贴着球员 或 根本没有球」且贴身占比达标 → 判回合结束"
                        "(捡球间隙, 默认 1.0)")
    p.add_argument("--near-player-held-ratio", type=float, default=0.15,
                   help="上条窗口内「球真正贴人」的最低帧占比 (0~1, 默认 0.15); "
                        "用它与纯漏检的 ball_lost 区隔")
    p.add_argument("--end-confirm-window", type=float, default=0.2,
                   help="结束判定后的复核窗口(秒): 窗口内若还有击球/交叉落点则撤销结束 (默认 0.2)")
    p.add_argument("--fault-confirm-window", type=float, default=0.8,
                   help="own_side_bounce 待定判罚的确认窗口(秒): 窗口内出现新击球或对侧落点则撤销 "
                        "(默认 0.8)")
    p.add_argument("--rally-start", default="auto", choices=["bounce", "auto"],
                   help="回合起点判定: auto=落点不足时用「过网+活跃球」兜底开回合(默认); "
                        "bounce=仅依赖两半台落点(旧行为)")
    p.add_argument("--corridor-max-drop", type=float, default=0.55, help="走廊过滤单次剔除比例上限")
    p.add_argument("--court-cluster", action="store_true",
                   help="启用球台空间聚类过滤 (DBSCAN 只保留最大簇)。"
                        "实测会误删约 47%% 的真球检测 (被删点置信度与保留点同级, "
                        "且只保留最大簇会让球台一侧完全无点), 默认关闭")
    p.add_argument("--center-dist-ratio", type=float, default=0.2,
                   help="实例中心离画面中心超过该比例×长边时丢弃 (0=关闭)")
    p.add_argument("--ball-conf", type=float, default=BALL_CONF,
                   help=f"乒乓球最小置信度 (RTMDet-960x544 all22_v3: {BALL_CONF} = 最佳阈值 0.54 - 0.07), "
                        "低于该值时球候选在收集阶段直接丢弃")
    p.add_argument("--table-conf", type=float, default=TABLE_CONF,
                   help=f"球桌最小置信度 (RTMDet-960x544 all22_v3: {TABLE_CONF} = 最佳阈值 0.56 - 0.07); "
                        "低置信素材 (转载广角等) 可显式下调")
    p.add_argument("--no-audio", action="store_true", help="不保留原声")
    p.add_argument("--cut", action=argparse.BooleanOptionalAction, default=True,
                   help="是否按回合剪辑（默认开启）。--no-cut 时整段视频加特效，"
                        "不裁掉捡球/短回合片段；此时回合仍会用于落点标注")
    p.add_argument("--encoder", default="auto",
                   choices=["auto", "libx264", "h264_amf", "hevc_amf"],
                   help="输出编码器, auto=优先 AMD AMF 硬编")
    p.add_argument("--max-jump-ratio", type=float, default=0.10, help="轨迹最大跳变距离占对角线比例")
    p.add_argument("--match-algo", default="auto", choices=["auto", "hungarian", "greedy"],
                   help="track↔detection 关联算法")
    p.add_argument("--fx-level", default="normal", choices=["minimal", "normal", "max"],
                   help="特效强度 (调节已启用特效的粒子量、流光粗细与浓淡)")
    p.add_argument("--trail-sec", type=float, default=0.3,
                   help="球残影 (拖尾/彗尾) 停留时长 (秒, 默认 0.3); <=0 关闭残影; "
                        "帧数=round(fps*值), 下限 4 帧")
    p.add_argument("--prepend-fx", default="all",
                   help="黑幕前「前置精彩集锦」启用的特效: all(默认, 全部特效) / legacy(仅经典老特效) / "
                        "none(无特效) 或逗号分隔列表 (" + ",".join(ALL_FX_KEYS) + ")")
    p.add_argument("--main-fx", default=MAIN_DEFAULT_FX_CSV,
                   help="黑幕后「全局剪辑正片」启用的特效: 默认 "
                        "trail,dust,mini_table,score,mini_radar,rally_counter "
                        "(经典三件套 + 比分 + 迷你球台雷达/连击面板) / legacy(经典三件套含比分) / "
                        "all / none / 逗号分隔列表")
    p.add_argument("--hit-impact-all", action=argparse.BooleanOptionalAction, default=False,
                   help="调试: 正片也全渲染 hit_impact (精彩集锦默认已全渲染, 不再按 power 筛选)")
    # 兼容旧版预设/命令行遗留参数, 静默忽略不报错
    p.add_argument("--no-player-fx", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--highlight-top-n", type=int, default=7,
                   help="前置精彩回合数量 (按平均球速降序取前 N 个, 默认 7)")
    p.add_argument("--highlight-min-duration", type=float, default=6.0,
                   help="前置精彩回合的最小合并前时长 (秒, 默认 6.0)")
    p.add_argument("--highlight-min-bounce-count", type=int, default=4,
                   help="前置精彩回合的落点条件: 落点较少半台的落点数 > 该值"
                        " (与时长条件取或, 满足任一即可入选, 默认 4)")
    p.add_argument("--highlight-black-gap", type=float, default=1.0,
                   help="前置精彩回合与全顺序视频之间的黑幕间隔 (秒, 默认 1.0)")
    p.add_argument("--no-highlight-prepend", action="store_true",
                   help="关闭前置精彩回合功能 (只输出全顺序视频)")
    p.add_argument("--no-track-smooth", action="store_true",
                   help="关闭分段重力抛物线平滑 (仅保留离群误检剔除与弹道补帧, 排查对比用)")
    p.add_argument("--camera-mode", default="auto", choices=["auto", "single", "multi"],
                   help="机位模式: auto(默认)=自动检测导播切视角(单机位视频100%%走原生管线不改变任何效果, "
                        "检测到>=2个球台视角时自动启用按镜头分段几何与切镜重置); "
                        "single=强制全局单球台; multi=强制开启切镜分段与无球台特写屏蔽")
    p.add_argument("--debug", action="store_true", help="输出调试信息")
    return p.parse_args()


# =====================================================================
#  工具函数
# =====================================================================
def log(msg):
    print(msg, flush=True)


def bbox_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _lerp(a, b, t):
    return a + (b - a) * t


def _lerp_color(c0, c1, t):
    t = _clamp(t, 0.0, 1.0)
    return (int(_lerp(c0[0], c1[0], t)),
            int(_lerp(c0[1], c1[1], t)),
            int(_lerp(c0[2], c1[2], t)))


def _build_speed_lut():
    """预计算 256 级 速度→BGR 颜色 LUT, 避免运行时反复插值。"""
    stops = [(0.00, (255, 200, 60)), (0.35, (120, 240, 80)),
             (0.65, (60, 240, 255)), (1.00, (40, 90, 255))]
    lut = []
    for k in range(256):
        norm = k / 255.0
        col = stops[-1][1]
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if norm <= t1:
                local = (norm - t0) / (t1 - t0 + 1e-9)
                col = _lerp_color(c0, c1, local)
                break
        lut.append(col)
    return lut


_SPEED_LUT = _build_speed_lut()


def speed_to_color(norm):
    return _SPEED_LUT[int(_clamp(norm, 0.0, 1.0) * 255)]


def ffprobe_has_audio(video):
    if not shutil.which("ffprobe"):
        return False
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", video],
            capture_output=True, text=True, timeout=20, creationflags=_SUBPROC_FLAGS)
        return "audio" in (r.stdout or "")
    except Exception:
        return False


def detect_amf_encoder(prefer="auto"):
    if prefer in _ENC_CACHE:
        return _ENC_CACHE[prefer]
    result = _detect_amf_encoder_impl(prefer)
    _ENC_CACHE[prefer] = result
    return result


def _detect_amf_encoder_impl(prefer):
    if prefer == "libx264":
        return "libx264"
    if not shutil.which("ffmpeg"):
        return "libx264"
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                           capture_output=True, text=True, timeout=8,
                           creationflags=_SUBPROC_FLAGS)
        out = (r.stdout or "") + (r.stderr or "")
    except Exception:
        return "libx264"
    cand = []
    if prefer in ("auto", "h264_amf") and "h264_amf" in out:
        cand.append("h264_amf")
    if prefer in ("auto", "hevc_amf") and "hevc_amf" in out:
        cand.append("hevc_amf")
    for enc in cand:
        try:
            probe = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2:r=25",
                 "-c:v", enc, "-f", "null", "-"],
                capture_output=True, text=True, timeout=15,
                creationflags=_SUBPROC_FLAGS)
            if probe.returncode == 0:
                return enc
        except Exception:
            continue
    return "libx264"


def _enc_args(enc):
    if enc == "h264_amf":
        return ["-c:v", "h264_amf", "-usage", "transcoding",
                "-quality", "speed", "-rc", "cqp",
                "-qp_i", "18", "-qp_p", "18", "-bf", "0", "-pix_fmt", "yuv420p"]
    if enc == "hevc_amf":
        return ["-c:v", "hevc_amf", "-usage", "transcoding",
                "-quality", "speed", "-rc", "cqp",
                "-qp_i", "18", "-qp_p", "18", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-threads", str(_CPU), "-pix_fmt", "yuv420p"]


def probe_keyframe_frames(video, fps, total_frames=None):
    """用 ffprobe 读取视频关键帧帧号（升序, 含 0）。失败返回 []。"""
    if not shutil.which("ffprobe"):
        return []
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-skip_frame", "nokey", "-show_entries", "frame=pts_time",
             "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, timeout=120,
            creationflags=_SUBPROC_FLAGS)
    except Exception:
        return []
    if r.returncode != 0:
        return []
    try:
        f_fps = float(fps)
    except Exception:
        f_fps = 0.0
    if f_fps <= 0:
        return []
    kfs = []
    for tok in (r.stdout or "").splitlines():
        tok = tok.strip().strip(",")
        if not tok:
            continue
        try:
            t = float(tok)
        except ValueError:
            continue
        if not math.isfinite(t) or t < 0:
            continue
        fi = int(round(t * f_fps))
        if total_frames and fi >= total_frames:
            fi = int(total_frames) - 1
        if fi >= 0:
            kfs.append(fi)
    if not kfs:
        return []
    kfs = sorted(set(kfs))
    if kfs[0] != 0:
        kfs.insert(0, 0)
    return kfs


def choose_sequential_render(video, fps, total_frames, segments, prepend_segments=None):
    """估算逐段 seek 与顺序单遍解码成本, 返回 (use_seq, keyframes, seek_cost, seq_cost)。

    seek 成本 = Σ (片段起点 - 前一个关键帧) + 片段帧数
    顺序成本 = 所有片段需要的最大源帧号 + 1
    关键帧很少（例如整片只有 1 个关键帧）时，顺序单遍解码量远小于逐段重复 seek。
    """
    kfs = probe_keyframe_frames(video, fps, total_frames)
    ranges = list(segments or []) + list(prepend_segments or [])
    if not kfs or not ranges:
        return False, kfs, 0, 0
    seek_cost = 0
    seq_cost = 0
    for s, e in ranges:
        s = max(0, int(s))
        e = max(s, int(e))
        j = bisect.bisect_right(kfs, s) - 1
        prev_kf = kfs[j] if j >= 0 else 0
        seek_cost += max(0, s - prev_kf) + (e - s + 1)
        seq_cost = max(seq_cost, e + 1)
    use_seq = bool(seq_cost > 0 and seek_cost > seq_cost * 1.2)
    return use_seq, kfs, seek_cost, seq_cost


# =====================================================================
#  1) 读取日志
# =====================================================================
def _open_text_maybe_gz(path):
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def load_detections(path):
    frames = {}
    ball_set = {c.lower() for c in _BALL_CLASS_ALIASES}
    player_set = {c.lower() for c in _PLAYER_CLASS_NAMES}
    racket_set = {c.lower() for c in _RACKET_CLASS_NAMES}
    table_set = {"table", "pingpang table", "pingpong table", "球桌"}
    net_set = {"net", "pingpang net", "pingpong net", "球网"}
    with _open_text_maybe_gz(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            fidx = obj.get("frame")
            if fidx is None:
                continue
            raw_dets = obj.get("detections") or []
            slim_dets = []
            for d in raw_dets:
                cls_low = str(d.get("class", "")).strip().lower()
                if cls_low in ball_set:
                    canon_cls = "pingpangball"
                elif cls_low in table_set:
                    canon_cls = "table"
                elif cls_low in net_set:
                    canon_cls = "net"
                elif cls_low in player_set:
                    canon_cls = "player"
                elif cls_low in racket_set:
                    canon_cls = "racket"
                else:
                    continue
                b = d.get("bbox")
                if not (isinstance(b, (list, tuple)) and len(b) == 4):
                    continue
                try:
                    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                except (TypeError, ValueError):
                    continue
                if bx2 <= bx1 or by2 <= by1:
                    continue
                item = {
                    "class": canon_cls,
                    "confidence": float(d.get("confidence", 0.0)),
                    "bbox": [bx1, by1, bx2, by2],
                }
                if canon_cls in ("table", "net") and d.get("polygon"):
                    item["polygon"] = d["polygon"]
                slim_dets.append(item)
            frames[int(fidx)] = {"frame": int(fidx), "detections": slim_dets}
    if not frames:
        raise RuntimeError("raw_detections.jsonl 为空或无法解析")
    return [frames[k] for k in sorted(frames.keys())]


def estimate_ball_radius(frames):
    """从推理日志的球 bbox 估计一个全片统一半径 (像素)。

    用中位数抵抗遮挡/拖影/错误框；插值帧直接复用该半径。
    返回 (radius, sample_count)。
    """
    vals = []
    for fr in frames or []:
        for d in fr.get("detections", []):
            if d.get("class") != "pingpangball":
                continue
            if float(d.get("confidence", 0.0)) < BALL_CONF:
                continue
            b = d.get("bbox")
            if not (isinstance(b, (list, tuple)) and len(b) == 4):
                continue
            try:
                w = float(b[2]) - float(b[0])
                h = float(b[3]) - float(b[1])
            except (TypeError, ValueError):
                continue
            if w <= 0 or h <= 0:
                continue
            r = min(w, h) / 2.0
            if 1.5 <= r <= 60.0:
                vals.append(r)
    if not vals:
        return 0.0, 0
    vals.sort()
    return float(np.median(np.asarray(vals, dtype=np.float64))), len(vals)


def gather_ball_radius_from_track(main_track):
    """从主球轨迹的检测框提取逐帧球半径 (输入分辨率 px): min(w, h) / 2。

    只使用主轨迹上的真实检测点, 天然排除同帧背景球/误检球; 缺失帧由渲染端邻近回退。
    """
    out = {}
    for fidx, v in (main_track or {}).items():
        if not v or len(v) <= 3:
            continue
        b = v[3]
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        try:
            w = float(b[2]) - float(b[0])
            h = float(b[3]) - float(b[1])
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        r = min(w, h) / 2.0
        if 1.5 <= r <= 60.0:
            out[int(fidx)] = float(r)
    return out


# =====================================================================
#  2) 球台 / 球网几何提取
# =====================================================================
def order_quad(quad):
    quad = np.array(quad, dtype=np.float32)
    c = quad.mean(axis=0)
    ang = np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0])
    q = quad[np.argsort(ang)]
    s = q[:, 0] + q[:, 1]
    q = np.roll(q, -int(np.argmin(s)), axis=0)
    v1 = q[1] - q[0]
    v2 = q[2] - q[0]
    if (v1[0] * v2[1] - v1[1] * v2[0]) < 0:
        q = q[[0, 3, 2, 1]]
    return q.astype(np.float32)


def _get_polygon_pts_single(fr, target_class, conf_min=0.0, img_hw=None,
                            center_dist_max=None):
    """
    取单帧中指定类别的多边形顶点。

    若同一帧识别到多个同类实例（例如多个球台 / 多条球网），
    按各实例几何中心离画面中心最近的原则挑选单个实例返回，
    避免把多个实例的顶点混成一坨导致拟合畸形。

    若指定 center_dist_max（像素），则选中的实例离画面中心超距时
    丢弃该帧（返回 None），防止远端误检污染中位数统计。
    """
    insts = []
    for det in fr.get("detections", []):
        if det["class"] != target_class or det.get("confidence", 0) < conf_min:
            continue
        poly = det.get("polygon")
        if poly and len(poly) >= 4:
            insts.append(np.array(poly, dtype=np.float32))
        else:
            b = det["bbox"]
            insts.append(np.array(
                [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]],
                dtype=np.float32))

    if not insts:
        return None

    # 选实例：单实例直接取；多实例取离画面中心最近的那个
    if len(insts) == 1:
        best = insts[0]
    else:
        if img_hw is not None:
            h, w = img_hw
            cx, cy = w * 0.5, h * 0.5
        else:
            # 退化：以所有点的包围盒中心近似画面中心
            all_pts = np.concatenate(insts, axis=0)
            cx, cy = all_pts[:, 0].mean(), all_pts[:, 1].mean()

        best_idx, best_dist = 0, float("inf")
        for i, poly in enumerate(insts):
            icx, icy = poly[:, 0].mean(), poly[:, 1].mean()
            d = math.hypot(icx - cx, icy - cy)
            if d < best_dist:
                best_dist, best_idx = d, i
        best = insts[best_idx]

    # 离画面中心太远的实例视为误检，直接丢弃
    if center_dist_max is not None and img_hw is not None:
        h, w = img_hw
        cx, cy = w * 0.5, h * 0.5
        bc = best.mean(axis=0)
        d = math.hypot(bc[0] - cx, bc[1] - cy)
        if d > center_dist_max:
            return None

    return best


def _fit_quad_single(pts):
    if pts is None or len(pts) < 4:
        return None
    pts = pts.astype(np.float32)
    hull = cv2.convexHull(pts)
    peri = cv2.arcLength(hull, True)
    for eps_ratio in (0.003, 0.005, 0.008, 0.012, 0.015, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, eps_ratio * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    return cv2.boxPoints(rect).astype(np.float32)


def _quad_is_convex_simple(quad):
    q = np.array(quad, dtype=np.float64)
    signs = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(cross)
    signs = [s for s in signs if abs(s) > 1e-6]
    if not signs:
        return False
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def _quad_quality(quad, img_hw):
    h, w = img_hw
    q = order_quad(quad).astype(np.float64)
    edges = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    min_edge = min(edges)
    area = 0.5 * abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1]
                         for i in range(4)))
    area_frac = area / (w * h)
    side_a = (edges[0] + edges[2]) * 0.5
    side_b = (edges[1] + edges[3]) * 0.5
    ratio = max(side_a, side_b) / (min(side_a, side_b) + 1e-6)
    ok, reason = True, "ok"
    if not _quad_is_convex_simple(q):
        ok, reason = False, "non_convex_or_selfintersect"
    elif min_edge < min(h, w) * 0.04:
        ok, reason = False, f"edge_too_short({min_edge:.0f}px)"
    elif area_frac < 0.01:
        ok, reason = False, f"area_too_small({area_frac:.4f})"
    elif not (0.8 <= ratio <= 3.5):
        ok, reason = False, f"ratio_implausible({ratio:.2f})"
    return {"ok": ok, "reason": reason, "ratio": ratio,
            "area_frac": area_frac, "min_edge": min_edge}


def _edges_are_adjacent(i, j, n=4):
    diff = abs(i - j)
    return diff == 1 or diff == n - 1


def _extend_line(p1, p2, length):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return p1, p2
    ux, uy = dx / norm, dy / norm
    return (p1[0] - ux * length, p1[1] - uy * length), \
           (p2[0] + ux * length, p2[1] + uy * length)


def _segments_intersect(p1, p2, q1, q2):
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1 = cross(q1, q2, p1)
    d2 = cross(q1, q2, p2)
    d3 = cross(p1, p2, q1)
    d4 = cross(p1, p2, q2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
           ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _net_quad_intersections(quad, net_line, img_hw):
    if net_line is None:
        return []
    h, w = img_hw
    edges = [(quad[i], quad[(i + 1) % 4]) for i in range(4)]
    net_ext = _extend_line(net_line[0], net_line[1], length=max(w, h) * 4)
    return [i for i, (a, b) in enumerate(edges)
            if _segments_intersect(net_ext[0], net_ext[1], a, b)]


def _net_bisects_quad(quad, net_line, img_hw):
    if net_line is None:
        return True, []
    inter_idx = _net_quad_intersections(quad, net_line, img_hw)
    if len(inter_idx) != 2 or _edges_are_adjacent(inter_idx[0], inter_idx[1]):
        return False, inter_idx
    return True, inter_idx


def _robust_median_quad(quad_list, img_hw, debug=False):
    if len(quad_list) < 3:
        return None
    ordered = np.stack([order_quad(q) for q in quad_list], axis=0)
    med = np.median(ordered, axis=0)
    devs = np.linalg.norm(ordered - med[None], axis=2).sum(axis=1)
    mad = np.median(np.abs(devs - np.median(devs))) + 1e-6
    keep = devs <= (np.median(devs) + 3.0 * mad)
    if keep.sum() >= 3:
        med = np.median(ordered[keep], axis=0)
    if debug:
        log(f"  时序聚合: {len(quad_list)} 帧 quad, 保留 {int(keep.sum())} 帧 (MAD 剔除离群)")
    return med.astype(np.float32)


def _fit_net_line_single(pts):
    """
    从球网分割轮廓拟合"球网与台面的接触线"(球网下边缘)。

    旧实现靠"找连续 4 点 x 递增 / y 递减"猜左右角点, 在 66~80 点的密集轮廓上
    极不稳定: 轮廓末端常有网柱/夹子的凸起, 会让右角点落在网的上边中段, 从而把
    下边缘拟合成**对角线**(实测成功率仅 2.9%, 角度分布 -35°~+10° 双峰)。

    改为下边缘包络拟合, 不依赖轮廓点序:
      1) PCA 求网的长轴 u (朝右) 与垂直方向 v (朝下)
      2) 沿 u 分箱, 每箱取 v 投影最大的点 → 下边缘采样点
      3) 对采样点做 TLS 直线拟合
      4) 端点取采样点在拟合方向上的投影极值
    返回 ((x1, y1), (x2, y2)) 或 None。
    """
    if pts is None or len(pts) < 4:
        return None
    pts = np.asarray(pts, dtype=np.float64)
    cen = pts.mean(axis=0)
    X = pts - cen
    try:
        u = np.linalg.svd(X, full_matrices=False)[2][0]
    except np.linalg.LinAlgError:
        return None
    if u[0] < 0:
        u = -u
    v = np.array([-u[1], u[0]], dtype=np.float64)
    if v[1] < 0:
        v = -v
    t = X @ u
    s = X @ v
    span = float(t.max() - t.min())
    if span < 10.0:
        return None
    n_bins = 20
    bin_idx = np.clip(((t - t.min()) / span * n_bins).astype(int), 0, n_bins - 1)
    env = [pts[bin_idx == b][int(np.argmax(s[bin_idx == b]))]
           for b in range(n_bins) if (bin_idx == b).any()]
    if len(env) < 2:
        return None
    if len(env) == 2:
        p1 = np.asarray(env[0], dtype=np.float64)
        p2 = np.asarray(env[1], dtype=np.float64)
    else:
        env = np.array(env, dtype=np.float64)
        ecen = env.mean(axis=0)
        try:
            d = np.linalg.svd(env - ecen, full_matrices=False)[2][0]
        except np.linalg.LinAlgError:
            return None
        if d[0] < 0:
            d = -d
        proj = (env - ecen) @ d
        p1 = ecen + d * float(proj.min())
        p2 = ecen + d * float(proj.max())
    if float(np.linalg.norm(p2 - p1)) < 10.0:
        return None
    if p1[0] > p2[0]:
        p1, p2 = p2, p1
    return (tuple(p1.tolist()), tuple(p2.tolist()))


def _infer_end_pair_from_players(quad, sample_frames, img_hw, player_conf=PLAYER_CONF):
    """无球网线时用附近球员相对球台的分布消歧长短边 (旋转不变)。"""
    if quad is None or not sample_frames:
        return None
    h, w = img_hw
    q = np.asarray(quad, dtype=np.float32)
    cen = q.mean(axis=0)
    span = max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))
    if span < 10.0:
        return None

    p_pts = []
    for fr in sample_frames:
        for det in fr.get("detections", []):
            if det.get("class") != "player" or float(det.get("confidence", 0.0)) < player_conf:
                continue
            b = det.get("bbox")
            if not b or len(b) != 4:
                continue
            bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            bw, bh = bx2 - bx1, by2 - by1
            if bh < h * 0.065 or bw < w * 0.018:
                continue
            wx = 0.5 * (bx1 + bx2)
            wy = by2 - 0.46 * bh
            if math.hypot(wx - float(cen[0]), wy - float(cen[1])) <= 2.2 * span:
                p_pts.append((wx, wy))
                if len(p_pts) >= 200:
                    break
        if len(p_pts) >= 200:
            break
    if not p_pts:
        return None

    dst_sq = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float32)
    pts_np = np.array([[[px, py]] for px, py in p_pts], dtype=np.float32)

    def _score_pair(pair_idx):
        i_far = int(pair_idx[0])
        src_sq = np.array(
            [q[i_far], q[(i_far + 1) % 4], q[(i_far + 2) % 4], q[(i_far + 3) % 4]],
            dtype=np.float32,
        )
        try:
            H_sq = cv2.getPerspectiveTransform(src_sq, dst_sq)
        except Exception:
            return 0.0, 0
        denom_c = float(H_sq[2, 0] * cen[0] + H_sq[2, 1] * cen[1] + H_sq[2, 2])
        fl, fr = src_sq[0].astype(np.float64), src_sq[1].astype(np.float64)
        nr, nl = src_sq[2].astype(np.float64), src_sq[3].astype(np.float64)
        far_mid = 0.5 * (fl + fr)
        near_mid = 0.5 * (nl + nr)
        long_v = near_mid - far_mid
        t_len = float(np.linalg.norm(long_v)) + 1e-6
        u_long = long_v / t_len

        proj_pts = cv2.perspectiveTransform(pts_np, H_sq)[:, 0, :]
        votes, used = 0.0, 0
        for idx_pt, (px, py) in enumerate(p_pts):
            pt = np.array([px, py], dtype=np.float64)
            u_rel = float(np.dot(pt - far_mid, u_long)) / t_len
            u_c = _clamp(u_rel, 0.0, 1.0)
            l_pt = fl + u_c * (nl - fl)
            r_pt = fr + u_c * (nr - fr)
            ev = r_pt - l_pt
            v_rel = float(np.dot(pt - l_pt, ev)) / (float(np.dot(ev, ev)) + 1e-6)
            x_n = 2.0 * v_rel - 1.0
            y_n = 2.0 * u_rel - 1.0
            denom = float(H_sq[2, 0] * px + H_sq[2, 1] * py + H_sq[2, 2])
            if denom * denom_c > 0.0 and abs(denom / (denom_c + 1e-9)) > 0.35:
                xh, yh = float(proj_pts[idx_pt, 0]), float(proj_pts[idx_pt, 1])
                if abs(xh) < 6.0 and abs(yh) < 6.0:
                    x_n, y_n = xh, yh
            if max(abs(x_n), abs(y_n)) > 5.0:
                continue
            votes += min(3.0, abs(y_n)) - min(3.0, abs(x_n))
            used += 1
        return votes, used

    s02, n02 = _score_pair((0, 2))
    s13, n13 = _score_pair((1, 3))
    if n02 > 0 and n13 > 0 and abs(s02 - s13) > 0.1 * max(n02, n13):
        return (0, 2) if s02 >= s13 else (1, 3)
    return None


def _net_pts_unit_dir(pts):
    """从球网多边形点集提取 360° 旋转不变的单位主方向向量。"""
    if pts is None or len(pts) < 2:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None
    arr = arr[:, :2]
    X = arr - arr.mean(axis=0)
    C = (X.T @ X) / max(1, len(X))
    try:
        evals, evecs = np.linalg.eigh(C)
    except np.linalg.LinAlgError:
        return None
    lam1 = float(evals[1])
    lam0 = max(float(evals[0]), 0.0)
    if lam1 < 1e-6 or lam1 < 2.2 * max(lam0, 1e-9):
        return None
    u = evecs[:, 1]
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-9:
        return None
    return (float(u[0] / nrm), float(u[1] / nrm))


def _mean_unit_dir(dirs):
    """对一组无向单位向量用 2×2 结构张量求旋转不变平均主轴。"""
    if not dirs:
        return None
    arr = np.asarray(dirs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    norms = np.linalg.norm(arr, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-6)
    if not valid.any():
        return None
    uv = arr[valid] / norms[valid, None]
    M = uv.T @ uv
    try:
        _, evecs = np.linalg.eigh(M)
    except np.linalg.LinAlgError:
        return None
    u = evecs[:, 1]
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-9:
        return None
    return (float(u[0] / nrm), float(u[1] / nrm))


def _median_net_line(line_list):
    """旋转不变的球网线时序聚合：结构张量定主轴 → 剔除异视角离群 → 对齐朝向取中位数。"""
    pts1, pts2, uvs = [], [], []
    for ln in line_list:
        p1 = np.asarray(ln[0], dtype=np.float64)
        p2 = np.asarray(ln[1], dtype=np.float64)
        v = p2 - p1
        L = float(np.linalg.norm(v))
        if L < 10.0 or not np.isfinite(L):
            continue
        pts1.append(p1)
        pts2.append(p2)
        uvs.append(v / L)
    if len(uvs) < 3:
        return None
    uv_arr = np.asarray(uvs, dtype=np.float64)
    p1_arr = np.asarray(pts1, dtype=np.float64)
    p2_arr = np.asarray(pts2, dtype=np.float64)
    try:
        _, evecs = np.linalg.eigh(uv_arr.T @ uv_arr)
    except np.linalg.LinAlgError:
        return None
    u_ref = evecs[:, 1]
    inliers = np.abs(uv_arr @ u_ref) >= 0.866
    if int(inliers.sum()) >= 3:
        uv_in = uv_arr[inliers]
        p1_arr = p1_arr[inliers]
        p2_arr = p2_arr[inliers]
        try:
            _, evecs2 = np.linalg.eigh(uv_in.T @ uv_in)
            u_ref = evecs2[:, 1]
        except np.linalg.LinAlgError:
            pass
    if u_ref[0] < -1e-6 or (abs(u_ref[0]) <= 1e-6 and u_ref[1] < 0):
        u_ref = -u_ref
    flip = np.sum((p2_arr - p1_arr) * u_ref[None, :], axis=1) < 0.0
    if flip.any():
        p1_aligned = np.where(flip[:, None], p2_arr, p1_arr)
        p2_aligned = np.where(flip[:, None], p1_arr, p2_arr)
    else:
        p1_aligned, p2_aligned = p1_arr, p2_arr
    m1 = np.median(p1_aligned, axis=0)
    m2 = np.median(p2_aligned, axis=0)
    if float(np.linalg.norm(m2 - m1)) < 10.0:
        return None
    return (tuple(m1.tolist()), tuple(m2.tolist()))


# =====================================================================
#  几何校验 + 基于约束的重建
# =====================================================================
# [默认关闭约束重建] True = 禁用全部约束重建。
# 3 处调用点(validate_and_refine_quad / 网线二分失败 / 四边形过窄)都会拿到
# None 并自动回退到检测到的中位数四角, 不再用球网线合成台面。
#
# 关闭原因(2026-11 实测 VID_20261104_223026): 重建基于两个不成立的假设 ——
#   ① 球网投影长度 ≈ 台面短边投影长度; ② 台面长轴 ⊥ 球网投影方向。
# 平视机位下二者都失真(网投影 180px vs 台面短边投影 76px), 会把正确的台面
# 四角重建到台面下方并旋转 ~65°, 走廊随之变成一条竖直窄条, 真球被判出台。
# 同一份日志: 启用重建 = 2 片段/10.3s, 关闭重建 = 28 片段/196.5s。
# 需要恢复原来的"校验自愈"行为时改回 False。
DISABLE_QUAD_REBUILD = True


def rebuild_quad_from_constraints(table_pts, net_line, img_hw, debug=False):
    if DISABLE_QUAD_REBUILD:
        return None
    if net_line is not None:
        net_start = np.array(net_line[0], dtype=np.float64)
        net_end = np.array(net_line[1], dtype=np.float64)
        net_vec = net_end - net_start
        net_len = float(np.linalg.norm(net_vec))
        if net_len < 10:
            return None
        net_dir = net_vec / net_len
        long_dir = np.array([-net_dir[1], net_dir[0]], dtype=np.float64)
        if long_dir[1] < 0:
            long_dir = -long_dir
        short_len = net_len * 1.05
        detected_ratio = None
        if table_pts is not None and len(table_pts) >= 4:
            (_, _), (rw, rh), _ = cv2.minAreaRect(table_pts.astype(np.float32))
            if rw > 5 and rh > 5:
                detected_ratio = max(rw, rh) / (min(rw, rh) + 1e-6)
        if detected_ratio is not None and 1.2 < detected_ratio < 4.0:
            blended_ratio = 0.6 * TABLE_RATIO + 0.4 * detected_ratio
        else:
            blended_ratio = TABLE_RATIO
        long_len = short_len * blended_ratio
        half_long = long_dir * (long_len * 0.5)
        corners = np.array([net_start - half_long, net_end - half_long,
                            net_end + half_long, net_start + half_long],
                           dtype=np.float32)
        q = order_quad(corners)
        if debug:
            ratio_str = f"检测比={detected_ratio:.2f}, " if detected_ratio else ""
            log(f"  ◆ 重建台面四角(球网线约束): 短边={short_len:.0f}px "
                f"长边={long_len:.0f}px({ratio_str}ITTF={TABLE_RATIO:.2f})")
        return q
    if table_pts is None or len(table_pts) < 4:
        return None
    pts = table_pts.astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), _ = rect
    if rw < 1 or rh < 1:
        return None
    box = np.array(cv2.boxPoints(rect), dtype=np.float64)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    len0 = np.linalg.norm(e0) + 1e-6
    len1 = np.linalg.norm(e1) + 1e-6
    u0, u1 = e0 / len0, e1 / len1
    if len0 >= len1:
        long_dir, long_len, short_dir, short_len = u0, len0, u1, len1
    else:
        long_dir, long_len, short_dir, short_len = u1, len1, u0, len0
    detected_ratio = long_len / (short_len + 1e-6)
    blended_long = short_len * (0.5 * TABLE_RATIO + 0.5 * detected_ratio)
    cen = np.array([cx, cy], dtype=np.float64)
    hl = long_dir * (blended_long * 0.5)
    hs = short_dir * (short_len * 0.5)
    corners = np.array([cen - hl - hs, cen - hl + hs, cen + hl + hs, cen + hl - hs],
                       dtype=np.float32)
    q = order_quad(corners)
    if debug:
        log(f"  ◆ 重建台面四角(minAreaRect): 检测比={detected_ratio:.2f} "
            f"→ 使用比={blended_long/short_len:.2f} (ITTF={TABLE_RATIO:.2f})")
    return q


def validate_and_refine_quad(quad, table_pts, net_line, img_hw, debug=False):
    qual = _quad_quality(quad, img_hw)
    if qual["ok"]:
        if debug:
            log(f"  ✓ 球台四角校验通过: 长宽比={qual['ratio']:.2f} "
                f"面积占比={qual['area_frac']:.3f} 最短边={qual['min_edge']:.0f}px")
        return order_quad(quad), False
    if DISABLE_QUAD_REBUILD:
        log(f"  ⚠️ 球台四角校验告警 ({qual['reason']}, 长宽比={qual['ratio']:.2f}, "
            f"面积占比={qual['area_frac']:.4f}) → 约束重建已禁用, 沿用检测四角")
        return order_quad(quad), False
    log(f"  ⚠️ 球台四角不合理 ({qual['reason']}, 长宽比={qual['ratio']:.2f}, "
        f"面积占比={qual['area_frac']:.4f}) → 启动约束重建")
    rebuilt = rebuild_quad_from_constraints(table_pts, net_line, img_hw, debug=debug)
    if rebuilt is None:
        log("  ⚠️ 重建失败, 回退使用原始四角 (走廊将启用尺寸兜底)")
        return order_quad(quad), False
    qual2 = _quad_quality(rebuilt, img_hw)
    if qual2["ok"]:
        log(f"  ✓ 重建后四角合理: 长宽比={qual2['ratio']:.2f} 面积占比={qual2['area_frac']:.3f}")
    else:
        log(f"  ⚠️ 重建后仍不理想 ({qual2['reason']}), 仍采用重建结果")
    return rebuilt, True


# =====================================================================
#  长边走廊
# =====================================================================
def build_corridor(far_left, far_right, near_left, near_right,
                   corridor_margin=0.45, corridor_extend=1.2, img_hw=None,
                   open_top=True, debug=False):
    fl = np.array(far_left, dtype=np.float64)
    fr = np.array(far_right, dtype=np.float64)
    nl = np.array(near_left, dtype=np.float64)
    nr = np.array(near_right, dtype=np.float64)
    left_axis, right_axis = fl - nl, fr - nr

    def _unit(v):
        return v / (np.linalg.norm(v) + 1e-8)
    ul, ur = _unit(left_axis), _unit(right_axis)
    body_len_detected = (np.linalg.norm(left_axis) + np.linalg.norm(right_axis)) * 0.5
    near_width_vec = nr - nl
    near_width = np.linalg.norm(near_width_vec) + 1e-8
    body_len = max(body_len_detected, near_width * TABLE_RATIO)
    if debug and body_len > body_len_detected * 1.3:
        log(f"  ◆ 台身长度兜底: 检测={body_len_detected:.0f}px → 采用={body_len:.0f}px")
    ext = corridor_extend * body_len
    far_left_ext = fl + ul * ext
    far_right_ext = fr + ur * ext
    near_left_ext = nl - ul * ext
    near_right_ext = nr - ur * ext
    side_dir = near_width_vec / near_width
    margin_px = corridor_margin * near_width
    far_left_ext -= side_dir * margin_px
    near_left_ext -= side_dir * margin_px
    far_right_ext += side_dir * margin_px
    near_right_ext += side_dir * margin_px
    # 顶部开放: 沿走廊两侧斜边的射线 (near_ext → far_ext) 延长/回缩到 y=-10
    # (略高于画面顶, 避免边界浮点问题), 保持侧边斜率不变, 覆盖放高球 (lob)
    # 飞出走廊上边界的场景; 射线几乎水平时退化为直接钳 Y, 避免除零
    top_y = -10.0
    if open_top:
        u_long = _unit(ul + ur)
        # 纵拍/端线视角 (far 显著在 near 上方): 沿左右两条斜边射线向上延伸到 y=top_y
        if u_long[1] < -0.5:
            for near_pt, far_pt in ((near_left_ext, far_left_ext),
                                    (near_right_ext, far_right_ext)):
                d = far_pt - near_pt
                if d[1] < -1e-6:
                    t = (top_y - near_pt[1]) / d[1]
                    if t > 0:
                        far_pt[0] = near_pt[0] + d[0] * t
                        far_pt[1] = top_y
        else:
            # 横拍/侧视或平视角 (near/far 分处左右两端): 将走廊上侧长边的两个端点抬至 y=top_y,
            # 保留下侧长边在球台下方以继续拦截地面误检, 避免误把右侧上下角同时钳到 y=-10 造成走廊坍缩成斜楔形
            mean_y_left = 0.5 * (near_left_ext[1] + far_left_ext[1])
            mean_y_right = 0.5 * (near_right_ext[1] + far_right_ext[1])
            if mean_y_left <= mean_y_right:
                near_left_ext[1] = min(near_left_ext[1], top_y)
                far_left_ext[1] = min(far_left_ext[1], top_y)
            else:
                near_right_ext[1] = min(near_right_ext[1], top_y)
                far_right_ext[1] = min(far_right_ext[1], top_y)
    corridor = np.array([far_left_ext, far_right_ext, near_right_ext, near_left_ext],
                        dtype=np.float32)
    if debug:
        top_note = f", 顶部开放(远端钳至 y={top_y:.0f})" if open_top else ""
        log(f"  ◆ 长边走廊: 横向容差={margin_px:.0f}px, 纵向延伸={ext:.0f}px{top_note}")
    return corridor


def _extract_neighbor_table_zones(sample_frames, main_quad, img_hw, debug=False):
    """从采样帧检出的其他非主球台中聚合常驻邻台干扰区 [(x1, y1, x2, y2), ...]。

    用于在多球台球馆场景下识别背景球台/侧边球台的打球空域, 防止隔壁台乒乓球混入主球轨迹与残影。
    """
    if main_quad is None or not sample_frames:
        return []
    h, w = img_hw
    diag = math.hypot(w, h)
    mq_x1, mq_y1 = float(main_quad[:, 0].min()), float(main_quad[:, 1].min())
    mq_x2, mq_y2 = float(main_quad[:, 0].max()), float(main_quad[:, 1].max())
    mq_w = max(1.0, mq_x2 - mq_x1)
    mq_h = max(1.0, mq_y2 - mq_y1)
    mq_area = mq_w * mq_h
    min_sep = max(15.0, 0.08 * min(mq_w, mq_h))

    raw_boxes = []
    for fr in sample_frames:
        frame_boxes = []
        for det in fr.get("detections", []):
            if det.get("class") != "table" or det.get("confidence", 0.0) < TABLE_CONF:
                continue
            b = det.get("bbox")
            if not b or len(b) != 4:
                continue
            try:
                bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            except (TypeError, ValueError):
                continue
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 20.0 or bh < 6.0:
                continue
            frame_boxes.append((bx1, by1, bx2, by2))
        # 同帧只有一张球台检测时不存在邻台, 不能把该球台自身在不同帧的位置漂移当成邻台
        if len(frame_boxes) < 2:
            continue
        for bx1, by1, bx2, by2 in frame_boxes:
            bw, bh = bx2 - bx1, by2 - by1
            bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            # 中心在主球台内或与主球台包围盒高度重叠的视为主球台自身
            dist_mq = cv2.pointPolygonTest(main_quad.reshape(-1, 1, 2), (bcx, bcy), True)
            if dist_mq >= -min_sep:
                continue
            ix1, iy1 = max(mq_x1, bx1), max(mq_y1, by1)
            ix2, iy2 = min(mq_x2, bx2), min(mq_y2, by2)
            if ix1 < ix2 and iy1 < iy2:
                inter = (ix2 - ix1) * (iy2 - iy1)
                iou = inter / (mq_area + bw * bh - inter + 1e-6)
                if iou >= 0.15:
                    continue
            raw_boxes.append((bcx, bcy, bx1, by1, bx2, by2))

    if not raw_boxes:
        return []

    # 按邻台中心聚类, 仅保留跨多帧稳定出现的真实隔壁球台
    cluster_rad = diag * 0.08
    clusters = []  # [[box_tuple, ...], ...]
    for item in raw_boxes:
        placed = False
        for cl in clusters:
            mcx = sum(x[0] for x in cl) / len(cl)
            mcy = sum(x[1] for x in cl) / len(cl)
            if math.hypot(item[0] - mcx, item[1] - mcy) <= cluster_rad:
                cl.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])

    min_hits = max(2, len(sample_frames) // 30)
    zones = []
    for cl in clusters:
        if len(cl) < min_hits:
            continue
        arr = np.array([[x[2], x[3], x[4], x[5]] for x in cl], dtype=np.float64)
        nx1, ny1, nx2, ny2 = np.median(arr, axis=0).tolist()
        nw = max(10.0, nx2 - nx1)
        nh = max(nw * 0.18, ny2 - ny1)
        # 覆盖邻台桌面及其上方击球空域、两侧挥拍区
        zx1 = max(0.0, nx1 - 0.25 * nw)
        zy1 = max(0.0, ny1 - 1.15 * nh)
        zx2 = min(float(w), nx2 + 0.25 * nw)
        zy2 = min(float(h), ny2 + 0.20 * nh)
        zones.append((zx1, zy1, zx2, zy2))

    if debug and zones:
        log(f"  ◆ 识别到 {len(zones)} 个隔壁球台干扰空域, 已启用邻台球隔离")
    return zones


def _point_in_neighbor_zones(x, y, neighbor_zones, main_quad=None, safe_main_tol=22.0):
    if not neighbor_zones:
        return False
    if main_quad is not None:
        if cv2.pointPolygonTest(main_quad.reshape(-1, 1, 2), (float(x), float(y)), True) >= -safe_main_tol:
            return False
    for zx1, zy1, zx2, zy2 in neighbor_zones:
        if zx1 <= x <= zx2 and zy1 <= y <= zy2:
            return True
    return False


def _point_in_corridor(pt, corridor):
    if corridor is None:
        return True
    return cv2.pointPolygonTest(corridor.reshape(-1, 1, 2),
                                (float(pt[0]), float(pt[1])), False) >= 0


def extract_table_geometry(frames, img_hw, debug=False, persp_blend=0.0,
                           corridor_margin=0.45, corridor_extend=1.2,
                           center_dist_ratio=0.3, table_conf=TABLE_CONF):
    """
    参数
    ----
    center_dist_ratio : float, default=0.3
        实例中心离画面中心超过 center_dist_ratio × max(w,h) 时丢弃该帧。
        设为 None 或 0 关闭过滤。
    """
    h, w = img_hw
    sample_frames = frames[::10]
    center_dist_max = center_dist_ratio * max(w, h) if center_dist_ratio else None
    all_table_pts, table_quads = [], []
    for fr in sample_frames:
        pts = _get_polygon_pts_single(fr, "table", conf_min=table_conf, img_hw=img_hw,
                                       center_dist_max=center_dist_max)
        if pts is not None and len(pts) >= 4:
            all_table_pts.append(pts)
            quad = _fit_quad_single(pts)
            if quad is not None and len(quad) == 4:
                table_quads.append(quad)
    table_pts_agg = np.concatenate(all_table_pts, axis=0) if all_table_pts else None

    if len(table_quads) < 3:
        log(f"⚠️ 有效球台拟合帧数不足 ({len(table_quads)}<3), 无法做迷你球台 / 落点分析")
        return None

    quad = _robust_median_quad(table_quads, img_hw, debug=debug)
    if quad is None:
        log("⚠️ 球台四角中位数拟合失败")
        return None
    if debug:
        log(f"  检测中位数四角(调整前): {quad.tolist()}")

    def _collect_net_lines(conf_thr):
        lines = []
        for fr in sample_frames:
            pts = _get_polygon_pts_single(fr, "net", conf_min=conf_thr, img_hw=img_hw,
                                           center_dist_max=center_dist_max)
            if pts is not None and len(pts) >= 2:
                line = _fit_net_line_single(pts)
                if line is not None:
                    lines.append(line)
        return lines

    net_lines = _collect_net_lines(NET_CONF)
    min_net_coverage = max(3, int(len(table_quads) * 0.15))
    if len(net_lines) < min_net_coverage:
        net_lines_low = _collect_net_lines(0.25)
        if len(net_lines_low) > len(net_lines):
            if debug:
                log(f"  ◆ 球网主阈值({NET_CONF:.2f})覆盖不足({len(net_lines)}/{len(table_quads)}), "
                    f"降阈值(0.25)重采得 {len(net_lines_low)} 帧")
            net_lines = net_lines_low
    net_line = _median_net_line(net_lines) if len(net_lines) >= 3 else None

    quad, was_rebuilt = validate_and_refine_quad(quad, table_pts_agg, net_line, img_hw, debug=debug)
    if debug:
        log(f"  关卡1校验后四角({'已重建' if was_rebuilt else '未改动'}): {quad.tolist()}")

    if net_line is not None and not was_rebuilt and not DISABLE_QUAD_REBUILD:
        bisects_ok, _ = _net_bisects_quad(quad, net_line, img_hw)
        if not bisects_ok:
            if debug:
                log("  ⚠️ 球网与相邻边相交, 启动约束重建")
            rebuilt = rebuild_quad_from_constraints(table_pts_agg, net_line, img_hw, debug=debug)
            if rebuilt is not None:
                quad, was_rebuilt = rebuilt, True

    if net_line is not None and not was_rebuilt and not DISABLE_QUAD_REBUILD:
        net_len = float(np.hypot(net_line[1][0] - net_line[0][0], net_line[1][1] - net_line[0][1]))
        q = order_quad(quad).astype(np.float64)
        edge_lens = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
        side_a = (edge_lens[0] + edge_lens[2]) * 0.5
        side_b = (edge_lens[1] + edge_lens[3]) * 0.5
        if min(side_a, side_b) < net_len * 0.5:
            if debug:
                log(f"  ⚠️ 短边远小于球网长度, 四边形过窄, 启动约束重建")
            rebuilt = rebuild_quad_from_constraints(table_pts_agg, net_line, img_hw, debug=debug)
            if rebuilt is not None:
                quad, was_rebuilt = rebuilt, True

    quad = order_quad(quad)
    edges = [(quad[i], quad[(i + 1) % 4]) for i in range(4)]
    if net_line is not None:
        nd = np.array([net_line[1][0] - net_line[0][0], net_line[1][1] - net_line[0][1]],
                      dtype=np.float32)
        nd /= np.linalg.norm(nd) + 1e-8
    else:
        nd = None

    edge_info = []
    for i, (a, b) in enumerate(edges):
        ev = np.array([b[0] - a[0], b[1] - a[1]], dtype=np.float32)
        ev_n = ev / (np.linalg.norm(ev) + 1e-8)
        par = abs(float(np.dot(ev_n, nd))) if nd is not None else 0.0
        edge_info.append((i, np.linalg.norm(ev), math.degrees(math.acos(min(1.0, par))), a, b))

    def _pick_near_far_idx(pair_edge_indices):
        i0, i1 = int(pair_edge_indices[0]), int(pair_edge_indices[1])
        m0 = 0.5 * (quad[i0] + quad[(i0 + 1) % 4])
        m1 = 0.5 * (quad[i1] + quad[(i1 + 1) % 4])
        span = float(np.linalg.norm(m1 - m0)) + 1e-6
        dy = float(m0[1] - m1[1])
        # 针孔透视深度规律: 端边中点 y 显著更大者离镜头更近 (NEAR);
        # 纯正侧横向对称机位(|dy|/span <= 0.025, 约 <1.4°)两半台等距, 固定左侧(x 更小)为 NEAR
        if abs(dy) > 0.025 * span:
            return (i0, i1) if dy > 0.0 else (i1, i0)
        return (i0, i1) if float(m0[0]) <= float(m1[0]) else (i1, i0)

    found_end_edges = False
    long_edge_idx = None          # 脚本判定的长边（网线穿过的两条边）索引, 仅用于 debug 输出
    if net_line is not None:
        inter_idx = _net_quad_intersections(quad, net_line, img_hw)
        if len(inter_idx) == 2 and not _edges_are_adjacent(inter_idx[0], inter_idx[1]):
            found_end_edges = True
            long_edge_idx = inter_idx
            non_inter_idx = [i for i in range(4) if i not in inter_idx]
            _, far_edge_idx = _pick_near_far_idx(non_inter_idx)
        elif debug:
            log("  ⚠️ 球网仍与相邻边相交, 回退到角度法判定端边")
    if not found_end_edges:
        # 端边必为四边形的一组对边 (0,2) 或 (1,3), 严禁按单边排序选出相邻两条边!
        if nd is not None:
            ang_02 = 0.5 * (edge_info[0][2] + edge_info[2][2])
            ang_13 = 0.5 * (edge_info[1][2] + edge_info[3][2])
            pair_idx = (0, 2) if ang_02 <= ang_13 else (1, 3)
        else:
            p_pair = _infer_end_pair_from_players(quad, sample_frames, img_hw, player_conf=PLAYER_CONF)
            if p_pair is not None:
                pair_idx = p_pair
                if debug:
                    log(f"  ◆ 无球网线, 依据球员站位先验判定端边对: {pair_idx}")
            else:
                len_02 = 0.5 * (edge_info[0][1] + edge_info[2][1])
                len_13 = 0.5 * (edge_info[1][1] + edge_info[3][1])
                pair_idx = (0, 2) if len_02 <= len_13 else (1, 3)
        _, far_edge_idx = _pick_near_far_idx(pair_idx)

    # 沿着 order_quad 保证的凸顺时针环拓扑循环移位赋值，360° 恒保手性、无沙漏无镜像
    far_left = quad[far_edge_idx]
    far_right = quad[(far_edge_idx + 1) % 4]
    near_right = quad[(far_edge_idx + 2) % 4]
    near_left = quad[(far_edge_idx + 3) % 4]

    if persp_blend > 0:
        near_width = float(near_right[0] - near_left[0])
        if near_width > 10:
            near_slope = (near_right[1] - near_left[1]) / near_width
            old_far_left = np.array(far_left, dtype=np.float32).copy()
            old_far_right = np.array(far_right, dtype=np.float32).copy()
            if far_left[1] < far_right[1]:
                target_x = far_right[0] - near_width
                target_y = far_right[1] - near_slope * near_width
                far_left = np.array([far_left[0] + persp_blend * (target_x - far_left[0]),
                                     far_left[1] + persp_blend * (target_y - far_left[1])],
                                    dtype=np.float32)
            else:
                target_x = far_left[0] + near_width
                target_y = far_left[1] + near_slope * near_width
                far_right = np.array([far_right[0] + persp_blend * (target_x - far_right[0]),
                                      far_right[1] + persp_blend * (target_y - far_right[1])],
                                     dtype=np.float32)
            if (not np.allclose(far_left, old_far_left, atol=0.5) or
                    not np.allclose(far_right, old_far_right, atol=0.5)):
                quad_updated = quad.copy()
                for qi in range(4):
                    if np.linalg.norm(quad[qi] - old_far_left) < 3.0:
                        quad_updated[qi] = far_left
                    elif np.linalg.norm(quad[qi] - old_far_right) < 3.0:
                        quad_updated[qi] = far_right
                quad = quad_updated
                if debug:
                    log(f"  ◆ 透视修正(平行 blend={persp_blend})")

    src = np.array([far_left, far_right, near_right, near_left], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [TABLE_WID_M * 1000, 0.0],
                    [TABLE_WID_M * 1000, TABLE_LEN_M * 1000],
                    [0.0, TABLE_LEN_M * 1000]], dtype=np.float32)
    try:
        H = cv2.getPerspectiveTransform(src, dst)
    except Exception:
        H = None

    net_side_sign = None
    if net_line is not None and H is not None:
        (nx1, ny1), (nx2, ny2) = net_line
        near_mid_x = (near_left[0] + near_right[0]) * 0.5
        near_mid_y = (near_left[1] + near_right[1]) * 0.5
        cross_near = (nx2 - nx1) * (near_mid_y - ny1) - (ny2 - ny1) * (near_mid_x - nx1)
        net_side_sign = 1 if cross_near > 0 else -1

    corridor = build_corridor(far_left, far_right, near_left, near_right,
                              corridor_margin=corridor_margin,
                              corridor_extend=corridor_extend, img_hw=img_hw, debug=debug)
    neighbor_zones = _extract_neighbor_table_zones(sample_frames, quad, img_hw, debug=debug)
    if debug:
        log(f"  球台四角: {quad.tolist()}")
        log(f"  球网线: {net_line}")
        if long_edge_idx:
            long_desc = " | ".join(
                f"e{i} ({edges[i][0][0]:.0f},{edges[i][0][1]:.0f})-"
                f"({edges[i][1][0]:.0f},{edges[i][1][1]:.0f})" for i in long_edge_idx)
            log(f"  长边: {long_desc}")
        log(f"  短边: near ({near_left[0]:.0f},{near_left[1]:.0f})-"
            f"({near_right[0]:.0f},{near_right[1]:.0f})  "
            f"far ({far_left[0]:.0f},{far_left[1]:.0f})-"
            f"({far_right[0]:.0f},{far_right[1]:.0f})")

    return {"quad": quad, "net_line": net_line, "homography": H,
            "net_side_sign": net_side_sign, "corridor": corridor, "rebuilt": was_rebuilt,
            "neighbor_zones": neighbor_zones,
            "far_left": np.array(far_left, dtype=np.float32),
            "far_right": np.array(far_right, dtype=np.float32),
            "near_left": np.array(near_left, dtype=np.float32),
            "near_right": np.array(near_right, dtype=np.float32),
            "far_w": float(far_right[0] - far_left[0]),
            "near_w": float(near_right[0] - near_left[0]),
            "far_mean_y": float((far_left[1] + far_right[1]) / 2.0),
            "near_mean_y": float((near_left[1] + near_right[1]) / 2.0)}


def img_to_table(H_or_geo, pt):
    if H_or_geo is None:
        return None
    if isinstance(H_or_geo, dict):
        geo = H_or_geo
        H = geo.get("homography")
        if H is None:
            return None
        out = cv2.perspectiveTransform(np.array([[[pt[0], pt[1]]]], dtype=np.float32), H)
        x_mm, y_mm = float(out[0, 0, 0]), float(out[0, 0, 1])
        net_line = geo.get("net_line")
        net_side_sign = geo.get("net_side_sign")
        # 网侧镜像校正暂时注释 (排查落点, 观察效果后决定恢复/删除)
        # if net_line is not None and net_side_sign is not None:
        #     (nx1, ny1), (nx2, ny2) = net_line
        #     cross = (nx2 - nx1) * (pt[1] - ny1) - (ny2 - ny1) * (pt[0] - nx1)
        #     is_near_side = (cross * net_side_sign > 0)
        #     half_y = TABLE_LEN_M * 1000 / 2.0
        #     if is_near_side and y_mm < half_y:
        #         y_mm = half_y + (half_y - y_mm)
        #     elif (not is_near_side) and y_mm > half_y:
        #         y_mm = half_y - (y_mm - half_y)
        return (x_mm, y_mm)
    out = cv2.perspectiveTransform(np.array([[[pt[0], pt[1]]]], dtype=np.float32), H_or_geo)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


# =====================================================================
#  2b) 多机位切镜检测 + 同机位聚类几何 (单机位视频零影响透传)
# =====================================================================
def _bbox_iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _same_camera_table_view(ba, na, bb, nb, diag, nda=None, ndb=None):
    """判定两个球台观测框是否来自同一固定机位 (含球员半遮挡桌面容错)。

    区分两类情况:
      - 同机位球员半遮挡: 遮挡框落在完整框内部 (inter/min_area>=0.85) 且未被遮挡的 ≥2 条边位置钉死不变,
        或球网框中心与长度几乎不动 → 归为同一机位!
      - 导播切换机位/焦段: 四边整体位移缩放、长宽比/视角翻转、球网同步跳变 → 判为不同机位!
    """
    # 旋转不变球网方向互斥: 球网主轴夹角超过 35° (|cos| < 0.819) 必为不同视角机位
    if nda is not None and ndb is not None:
        if abs(nda[0] * ndb[0] + nda[1] * ndb[1]) < 0.819:
            return False

    iou = _bbox_iou_xyxy(ba, bb)
    if iou >= 0.62:
        return True
    cxa, cya = 0.5 * (ba[0] + ba[2]), 0.5 * (ba[1] + ba[3])
    cxb, cyb = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
    wa, ha = max(1.0, ba[2] - ba[0]), max(1.0, ba[3] - ba[1])
    wb, hb = max(1.0, bb[2] - bb[0]), max(1.0, bb[3] - bb[1])
    area_a, area_b = wa * ha, wb * hb
    c_dist = math.hypot(cxa - cxb, cya - cyb)

    # 轻微检测框呼吸
    if c_dist <= 0.045 * diag and 0.58 <= (area_a / area_b) <= 1.72:
        if 0.68 <= (wa / wb) <= 1.47 and 0.68 <= (ha / hb) <= 1.47:
            return True

    # 半遮挡子框保护: 小框 ≥85% 被大框包含, 且至少 2 条边钉死在原位 (变焦推拉时四边会同时收缩/扩张, 不会钉死两边)
    ix1, iy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
    ix2, iy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
    if ix2 > ix1 and iy2 > iy1:
        inter = (ix2 - ix1) * (iy2 - iy1)
        contain = inter / max(1.0, min(area_a, area_b))
        edge_tol = max(14.0, 0.015 * diag)
        pinned_edges = sum(1 for k in range(4) if abs(ba[k] - bb[k]) <= edge_tol)
        if contain >= 0.85 and pinned_edges >= 2:
            return True

    # 球网静止保护: 两帧均检出可靠球网且位置/尺度几乎完全重合, 同时球台中心未大幅跳变
    if na is not None and nb is not None and c_dist <= 0.12 * diag:
        ncx_a, ncy_a = 0.5 * (na[0] + na[2]), 0.5 * (na[1] + na[3])
        ncx_b, ncy_b = 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3])
        nlen_a = math.hypot(na[2] - na[0], na[3] - na[1])
        nlen_b = math.hypot(nb[2] - nb[0], nb[3] - nb[1])
        if (math.hypot(ncx_a - ncx_b, ncy_a - ncy_b) <= 0.015 * diag
                and 0.80 <= (nlen_a / max(1.0, nlen_b)) <= 1.25):
            return True

    return False


def _table_view_continuous(ba, bb, diag):
    """判断相邻/短间隔两帧的球台框是否连续 (同一机位缓慢摇镜或变焦)。

    真实导播切机位时球台框位置/尺度会突变; 缓慢平移或推拉镜头相邻帧 IoU 很高,
    应沿用上一帧机位, 避免被静态聚类边界切成伪机位小镜头。
    """
    if ba is None or bb is None:
        return False
    iou = _bbox_iou_xyxy(ba, bb)
    if iou >= 0.85:
        return True
    cxa, cya = 0.5 * (ba[0] + ba[2]), 0.5 * (ba[1] + ba[3])
    cxb, cyb = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
    wa, ha = max(1.0, ba[2] - ba[0]), max(1.0, ba[3] - ba[1])
    wb, hb = max(1.0, bb[2] - bb[0]), max(1.0, bb[3] - bb[1])
    if math.hypot(cxa - cxb, cya - cyb) <= 0.030 * diag:
        if 0.84 <= (wa / wb) <= 1.19 and 0.84 <= (ha / hb) <= 1.19:
            return True
    return False


def detect_camera_timeline(frames, total_frames, img_hw, fps, args):
    """基于检测日志识别导播视角切换与机位聚类。

    核心安全保证:
      - auto 模式下, 只有检测到 ≥2 个「不同帧互斥、各自持续稳定 ≥1.0s」的球台机位时才返回 is_multi=True;
      - 同帧共存的多球台球馆邻台、球员走过半遮挡/短暂全遮挡均不会触发多机位, 确保单机位视频 100% 走原生管线!
    """
    mode = getattr(args, "camera_mode", "auto") or "auto"
    if mode == "single":
        return {"is_multi": False}

    h, w = img_hw
    diag = math.hypot(w, h)
    n_total = max(int(total_frames), (frames[-1]["frame"] + 1) if frames else 0)
    min_shot_frames = max(25, int(round(fps * 1.0)))
    if n_total < min_shot_frames * 2 or len(frames) < 30:
        return {"is_multi": False}

    # 副机位球台可能略偏离画面正中心, 聚类发现阶段适度放宽中心距离上限
    disc_ratio = max(float(args.center_dist_ratio or 0.0), 0.36) if args.center_dist_ratio else None
    disc_dist_max = disc_ratio * max(w, h) if disc_ratio else None
    cx_img, cy_img = w * 0.5, h * 0.5

    # 1) 收集每帧所有候选球台框与最近中心球网框/方向向量
    t_conf = float(getattr(args, "table_conf", TABLE_CONF) or TABLE_CONF)
    min_net_span = min(w, h) * 0.04
    frame_tables = {}   # fidx -> [(dist_center, (x1,y1,x2,y2)), ...]
    frame_net = {}      # fidx -> (x1,y1,x2,y2)
    frame_net_dir = {}  # fidx -> (ux, uy)
    for fr in frames:
        fidx = int(fr["frame"])
        t_list = []
        best_net, best_nd = None, 1e18
        best_net_dir, best_nd_dir = None, 1e18
        for det in fr.get("detections", []):
            cls = det.get("class")
            if cls not in ("table", "net"):
                continue
            conf = float(det.get("confidence", 0.0))
            b = det.get("bbox")
            if not b or len(b) != 4:
                continue
            bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            bw_d, bh_d = bx2 - bx1, by2 - by1
            dc = math.hypot(0.5 * (bx1 + bx2) - cx_img, 0.5 * (by1 + by2) - cy_img)
            if cls == "table":
                if conf < t_conf or bw_d < w * 0.05 or bh_d < h * 0.02:
                    continue
                if disc_dist_max is not None and dc > disc_dist_max:
                    continue
                t_list.append((dc, (bx1, by1, bx2, by2)))
            else:
                if max(bw_d, bh_d) < min_net_span:
                    continue
                if conf >= t_conf and dc < best_nd:
                    best_nd = dc
                    best_net = (bx1, by1, bx2, by2)
                if conf >= 0.25 and dc < best_nd_dir:
                    nd_vec = _net_pts_unit_dir(det.get("polygon"))
                    if nd_vec is None and max(bw_d, bh_d) >= 2.0 * max(1.0, min(bw_d, bh_d)):
                        nd_vec = (1.0, 0.0) if bw_d >= bh_d else (0.0, 1.0)
                    if nd_vec is not None:
                        best_nd_dir = dc
                        best_net_dir = nd_vec
        if t_list:
            t_list.sort(key=lambda x: x[0])
            frame_tables[fidx] = t_list
        if best_net is not None:
            frame_net[fidx] = best_net
        if best_net_dir is not None:
            frame_net_dir[fidx] = best_net_dir

    if not frame_tables:
        return {"is_multi": False}

    # 2) 对采样帧的主候选球台框做机位聚类
    sorted_t_frames = sorted(frame_tables.keys())
    sample_stride = max(1, len(sorted_t_frames) // 600)
    clusters = []  # [{"boxes": [...], "nets": [...], "net_dirs": [...], "med_box": tuple, "med_net": tuple|None, "med_net_dir": tuple|None, "frames": set}]
    for fidx in sorted_t_frames[::sample_stride]:
        primary_box = frame_tables[fidx][0][1]
        net_box = frame_net.get(fidx)
        net_dir = frame_net_dir.get(fidx)
        matched_ci = -1
        for ci, cl in enumerate(clusters):
            if _same_camera_table_view(primary_box, net_box, cl["med_box"], cl["med_net"], diag,
                                       nda=net_dir, ndb=cl["med_net_dir"]):
                matched_ci = ci
                break
        if matched_ci < 0:
            clusters.append({
                "boxes": [primary_box],
                "nets": [net_box] if net_box is not None else [],
                "net_dirs": [net_dir] if net_dir is not None else [],
                "med_box": primary_box,
                "med_net": net_box,
                "med_net_dir": net_dir,
                "frames": {fidx},
            })
        else:
            cl = clusters[matched_ci]
            cl["boxes"].append(primary_box)
            if net_box is not None:
                cl["nets"].append(net_box)
            if net_dir is not None:
                cl["net_dirs"].append(net_dir)
            cl["frames"].add(fidx)
            if len(cl["boxes"]) <= 30 or len(cl["boxes"]) % 15 == 0:
                cl["med_box"] = tuple(np.median(np.array(cl["boxes"], dtype=np.float64), axis=0).tolist())
                if cl["nets"]:
                    cl["med_net"] = tuple(np.median(np.array(cl["nets"], dtype=np.float64), axis=0).tolist())
                if cl["net_dirs"]:
                    cl["med_net_dir"] = _mean_unit_dir(cl["net_dirs"])

    # 合并聚类收敛后彼此靠近的簇
    clusters.sort(key=lambda c: len(c["boxes"]), reverse=True)
    merged_clusters = []
    for cl in clusters:
        merged = False
        for mcl in merged_clusters:
            if _same_camera_table_view(cl["med_box"], cl["med_net"], mcl["med_box"], mcl["med_net"], diag,
                                       nda=cl["med_net_dir"], ndb=mcl["med_net_dir"]):
                mcl["boxes"].extend(cl["boxes"])
                mcl["nets"].extend(cl["nets"])
                mcl["net_dirs"].extend(cl["net_dirs"])
                mcl["frames"] |= cl["frames"]
                mcl["med_box"] = tuple(np.median(np.array(mcl["boxes"], dtype=np.float64), axis=0).tolist())
                if mcl["nets"]:
                    mcl["med_net"] = tuple(np.median(np.array(mcl["nets"], dtype=np.float64), axis=0).tolist())
                if mcl["net_dirs"]:
                    mcl["med_net_dir"] = _mean_unit_dir(mcl["net_dirs"])
                merged = True
                break
        if not merged:
            merged_clusters.append(cl)

    # 3) 同帧共存邻台剔除: 若某次级簇对应的球台在其他帧与更高频主簇「同帧同时出现」,
    #    证明它是球馆里的隔壁球台(主机位被遮挡时短暂成为离中心最近框), 绝非导播切机位!
    non_coexist = []
    for ci, cl in enumerate(merged_clusters):
        is_neighbor_table = False
        for prev_cl in non_coexist:
            co_cnt = 0
            for f_chk in list(prev_cl["frames"])[:300]:
                all_b = frame_tables.get(f_chk, [])
                if len(all_b) < 2:
                    continue
                has_prev = any(_bbox_iou_xyxy(b, prev_cl["med_box"]) >= 0.45 for _, b in all_b)
                has_cur = any(_bbox_iou_xyxy(b, cl["med_box"]) >= 0.45 for _, b in all_b)
                if has_prev and has_cur:
                    co_cnt += 1
                    if co_cnt >= 2:
                        break
            if co_cnt >= 2:
                is_neighbor_table = True
                break
        if not is_neighbor_table:
            non_coexist.append(cl)

    if not non_coexist:
        return {"is_multi": False}

    # 4) 逐帧归属标记 + 连续稳定平台校验
    raw_cam = np.full(n_total, -1, dtype=np.int32)
    prev_f = -1
    prev_cid = -1
    prev_box = None
    prev_net_d = None
    max_cont_gap = max(2, int(round(fps * 0.5)))
    for fidx in sorted(frame_tables.keys()):
        if fidx >= n_total:
            continue
        t_list = frame_tables[fidx]
        primary_box = t_list[0][1]
        net_b = frame_net.get(fidx)
        net_d = frame_net_dir.get(fidx)
        keep_prev = False
        if prev_cid >= 0 and prev_box is not None and 0 < fidx - prev_f <= max_cont_gap:
            if _table_view_continuous(prev_box, primary_box, diag):
                dir_ok = True
                if prev_net_d is not None and net_d is not None:
                    if abs(prev_net_d[0] * net_d[0] + prev_net_d[1] * net_d[1]) < 0.819:
                        dir_ok = False
                if dir_ok:
                    keep_prev = True
        if keep_prev:
            # 连续摇镜/变焦: 沿用上一帧机位, 不因静态聚类边界重判为切机位
            raw_cam[fidx] = prev_cid
        else:
            # 优先匹配与该帧某个检测框同机位的最高频簇
            best_cid = -1
            for cid, cl in enumerate(non_coexist):
                if any(_same_camera_table_view(b, net_b, cl["med_box"], cl["med_net"], diag,
                                               nda=net_d, ndb=cl["med_net_dir"]) for _, b in t_list):
                    best_cid = cid
                    break
            raw_cam[fidx] = best_cid
            if best_cid >= 0:
                prev_cid = best_cid
            else:
                prev_cid = -1
        if raw_cam[fidx] >= 0:
            prev_f = fidx
            prev_box = primary_box
            prev_net_d = net_d if net_d is not None else prev_net_d
        else:
            prev_cid = -1
            prev_box = None

    # 短暂漏检桥接: 若短缺口 (<0.75s) 前后属于同一机位, 视为同镜头内遮挡/漏检而非切特写
    bridge_gap = max(20, int(round(fps * 0.75)))
    close_up_min = max(25, int(round(fps * 0.85)))
    filled_cam = raw_cam.copy()
    idx = 0
    while idx < n_total:
        if filled_cam[idx] != -1:
            idx += 1
            continue
        g_start = idx
        while idx < n_total and filled_cam[idx] == -1:
            idx += 1
        g_end = idx - 1
        left_c = filled_cam[g_start - 1] if g_start > 0 else -1
        right_c = filled_cam[idx] if idx < n_total else -1
        if left_c >= 0 and left_c == right_c and (g_end - g_start + 1) <= bridge_gap:
            filled_cam[g_start:idx] = left_c
        elif (g_end - g_start + 1) < close_up_min:
            # 极短过渡归并到紧邻有效机位, 保证切镜边界干净利落
            fill_c = left_c if left_c >= 0 else right_c
            if fill_c >= 0:
                filled_cam[g_start:idx] = fill_c

    # 吸收切换边缘 <0.25s 的毛刺帧
    min_flicker = max(6, int(round(fps * 0.25)))
    runs = []
    r_s = 0
    for k in range(1, n_total + 1):
        if k == n_total or filled_cam[k] != filled_cam[r_s]:
            runs.append([r_s, k - 1, int(filled_cam[r_s])])
            r_s = k
    for ri in range(len(runs)):
        s_i, e_i, c_i = runs[ri]
        if (e_i - s_i + 1) < min_flicker and len(runs) > 1:
            if ri > 0:
                runs[ri][2] = runs[ri - 1][2]
            else:
                runs[ri][2] = runs[ri + 1][2]

    # 合并同 cam_id 相邻段
    merged_runs = [runs[0][:]]
    for s_i, e_i, c_i in runs[1:]:
        if c_i == merged_runs[-1][2]:
            merged_runs[-1][1] = e_i
        else:
            merged_runs.append([s_i, e_i, c_i])

    # 统计真正满足最小稳定持续时长的有效球台机位集合
    valid_cids = set()
    cam_total_frames = defaultdict(int)
    cam_max_run = defaultdict(int)
    for s_i, e_i, c_i in merged_runs:
        if c_i >= 0:
            dur_f = e_i - s_i + 1
            cam_total_frames[c_i] += dur_f
            if dur_f > cam_max_run[c_i]:
                cam_max_run[c_i] = dur_f
    for c_i, tot_f in cam_total_frames.items():
        if cam_max_run[c_i] >= min_shot_frames and tot_f >= max(30, int(round(fps * 1.2))):
            valid_cids.add(c_i)

    # auto 模式黄金准则: 只有实锤存在 ≥2 个不同球台机位时才进入多机位模式;
    # 单机位视频直接返回 is_multi=False, 100% 保持原单机位逻辑与表现不变!
    has_closeup_cuts = any(c_i == -1 and (e_i - s_i + 1) >= close_up_min for s_i, e_i, c_i in merged_runs)
    if mode == "auto" and len(valid_cids) < 2:
        if args.debug:
            log(f"  📹 机位自检(auto): 仅检出 {len(valid_cids)} 个稳定球台机位 → 保持原生单机位模式")
        return {"is_multi": False}
    if mode == "multi" and len(valid_cids) == 0:
        return {"is_multi": False}
    if mode == "multi" and len(valid_cids) == 1 and not has_closeup_cuts:
        return {"is_multi": False}

    # 清理未达标的极小杂散机位并重新编号 0, 1, ...
    ordered_cids = sorted(valid_cids, key=lambda c: -cam_total_frames[c])
    cid_remap = {old_c: new_c for new_c, old_c in enumerate(ordered_cids)}
    clean_runs = []
    for s_i, e_i, c_i in merged_runs:
        mapped = cid_remap.get(c_i, None)
        if clean_runs and clean_runs[-1][2] == mapped:
            clean_runs[-1][1] = e_i
        else:
            clean_runs.append([s_i, e_i, mapped])

    # 5) 为每个有效球台机位聚合其名下所有帧, 独立提取高精度 table_geo
    shot_of_frame = np.full(n_total, -1, dtype=np.int32)
    cam_of_frame = np.full(n_total, -1, dtype=np.int32)
    shots = []
    for si, (s_i, e_i, mapped_cid) in enumerate(clean_runs):
        shots.append({
            "shot_id": si,
            "start_frame": int(s_i),
            "end_frame": int(e_i),
            "cam_id": mapped_cid,
        })
        shot_of_frame[s_i:e_i + 1] = si
        if mapped_cid is not None:
            cam_of_frame[s_i:e_i + 1] = int(mapped_cid)

    # 连续摇镜/变焦收敛后, 镜头内球台框仍可能大幅平移/缩放; 全局机位中位几何
    # 会随偏 (如网线偏移导致落点半台判断错误)。对这类镜头分配独立局部机位,
    # 用该镜头帧单独提取台面几何, 避免使用全局 cam_geos 的过期几何。
    local_shot_origin = {}   # local_cid -> (shot_index, orig_cid, start_frame, end_frame)
    next_local_cid = len(ordered_cids)
    for si, sh in enumerate(shots):
        cid_orig = sh["cam_id"]
        if cid_orig is None:
            continue
        s_i, e_i = int(sh["start_frame"]), int(sh["end_frame"])
        if (e_i - s_i + 1) < max(25, int(round(fps * 1.0))):
            continue
        boxes = [frame_tables[f][0][1] for f in range(s_i, e_i + 1) if f in frame_tables]
        if len(boxes) < 10:
            continue
        k = max(3, len(boxes) // 5)
        med_early = np.median(np.asarray(boxes[:k], dtype=np.float64), axis=0)
        med_late = np.median(np.asarray(boxes[-k:], dtype=np.float64), axis=0)
        iou_el = _bbox_iou_xyxy(tuple(med_early), tuple(med_late))
        c_e = (0.5 * (med_early[0] + med_early[2]), 0.5 * (med_early[1] + med_early[3]))
        c_l = (0.5 * (med_late[0] + med_late[2]), 0.5 * (med_late[1] + med_late[3]))
        cd_el = math.hypot(c_e[0] - c_l[0], c_e[1] - c_l[1])
        w_ratio = max(1.0, med_late[2] - med_late[0]) / max(1.0, med_early[2] - med_early[0])
        h_ratio = max(1.0, med_late[3] - med_late[1]) / max(1.0, med_early[3] - med_early[1])
        if (iou_el < 0.72 or cd_el > 0.05 * diag
                or w_ratio < 0.80 or w_ratio > 1.25
                or h_ratio < 0.80 or h_ratio > 1.25):
            new_cid = next_local_cid
            next_local_cid += 1
            sh["cam_id"] = new_cid
            cam_of_frame[s_i:e_i + 1] = new_cid
            local_shot_origin[new_cid] = (si, int(cid_orig), s_i, e_i)

    frames_by_cam = defaultdict(list)
    for fr in frames:
        fidx = int(fr["frame"])
        if 0 <= fidx < n_total:
            cid = int(cam_of_frame[fidx])
            if cid >= 0:
                frames_by_cam[cid].append(fr)

    cam_geos = {}
    cam_scales = {}
    for cid in sorted(frames_by_cam.keys()):
        c_frames = frames_by_cam.get(cid, [])
        if len(c_frames) < 3:
            continue
        if args.debug:
            log(f"  📐 提取机位 Cam#{cid} 几何 (覆盖 {len(c_frames)} 帧) ...")
        geo = extract_table_geometry(
            c_frames, img_hw, debug=args.debug,
            corridor_margin=args.corridor_margin, corridor_extend=args.corridor_extend,
            center_dist_ratio=args.center_dist_ratio,
            table_conf=getattr(args, "table_conf", TABLE_CONF))
        if geo is None and args.center_dist_ratio:
            # 副机位球台可能偏离中心超过默认 0.2, 自动放宽重试一次
            geo = extract_table_geometry(
                c_frames, img_hw, debug=args.debug,
                corridor_margin=args.corridor_margin, corridor_extend=args.corridor_extend,
                center_dist_ratio=max(float(args.center_dist_ratio), 0.40),
                table_conf=getattr(args, "table_conf", TABLE_CONF))
        if geo is not None:
            _, s_px_m = estimate_gravity_px_per_frame2(geo, None, fps, w, h, debug=False)
            geo["s_px_m"] = s_px_m
            cam_geos[cid] = geo
            cam_scales[cid] = s_px_m
        elif cid in local_shot_origin:
            # 局部几何提取失败 → 回退原机位
            si_l, orig_cid, s_i, e_i = local_shot_origin[cid]
            shots[si_l]["cam_id"] = orig_cid
            cam_of_frame[s_i:e_i + 1] = orig_cid
    for cid in local_shot_origin:
        if cid not in cam_geos:
            sh = shots[local_shot_origin[cid][0]]
            if sh["cam_id"] == cid:
                sh["cam_id"] = local_shot_origin[cid][1]

    # 若有效拟合出的几何不足 2 套且非显式 multi 特写屏蔽场景, 安全回退单机位原生管线
    if mode == "auto" and len(cam_geos) < 2:
        if args.debug:
            log(f"  📹 机位自检(auto): 成功拟合几何机位数={len(cam_geos)}<2 → 安全回退单机位模式")
        return {"is_multi": False}

    cut_frames = {sh["start_frame"] for sh in shots[1:]}
    n_closeup = sum(1 for sh in shots if sh["cam_id"] is None)
    log(f"📹 检测到多视角切镜: 共 {len(shots)} 个镜头 "
        f"({len(cam_geos)} 个球台机位, {n_closeup} 段无球台特写, {len(cut_frames)} 处切镜点)")
    if args.debug:
        for sh in shots:
            tag = f"Cam#{sh['cam_id']}" if sh["cam_id"] is not None else "NO_TABLE(特写)"
            log(f"    镜头{sh['shot_id']}: [{sh['start_frame']}-{sh['end_frame']}] "
                f"({(sh['end_frame'] - sh['start_frame'] + 1) / fps:.1f}s) → {tag}")

    ref_cid = 0 if 0 in cam_scales else (min(cam_scales.keys()) if cam_scales else None)
    ref_scale = cam_scales.get(ref_cid, diag * 0.16)
    return {
        "is_multi": True,
        "shots": shots,
        "cut_frames": cut_frames,
        "shot_of_frame": shot_of_frame,
        "cam_of_frame": cam_of_frame,
        "cam_geos": cam_geos,
        "cam_scales": cam_scales,
        "ref_scale": ref_scale,
        "primary_geo": cam_geos.get(ref_cid) if ref_cid is not None else None,
    }


def run_multi_camera_track_and_events(cam_timeline, ball_cands, fps, in_w, in_h, args, pr_data=None,
                                     ball_radius=0.0, weak_ball_cands=None):
    """多机位模式下按机位去静止球、按镜头隔离追踪/抛物线净化/平滑补帧/落点检测与跨焦段球速归一化。"""
    shots = cam_timeline["shots"]
    cam_geos = cam_timeline["cam_geos"]
    cam_scales = cam_timeline["cam_scales"]
    ref_scale = max(1.0, float(cam_timeline["ref_scale"]))
    cam_of_frame = cam_timeline["cam_of_frame"]
    n_total = len(cam_of_frame)

    # 1) 按机位分组执行静止球过滤 (排除 NO_TABLE 特写镜头, 且避免机位 A 静止点误杀机位 B 正常球)
    cands_by_cam = defaultdict(list)
    for fidx, cands in ball_cands:
        if 0 <= fidx < n_total:
            cid = int(cam_of_frame[fidx])
            if cid >= 0 and cid in cam_geos:
                cands_by_cam[cid].append((fidx, cands))

    filtered_by_frame = {}
    for cid, ccands in cands_by_cam.items():
        cclean = filter_static_ball_candidates(
            ccands, fps, in_w, in_h,
            min_static_count=args.min_static_ball_count, debug=args.debug)
        for fidx, rem in cclean:
            filtered_by_frame[fidx] = rem

    # 2) 按每个镜头(Shot)严格隔离执行走廊过滤 → 轨迹关联 → 重力抛物线净化 → 补帧 → 落点/击球事件
    main_track_all = {}
    filled_all = {}
    events_all = []
    bounce_halves_all = {}
    raw_px_norm = {}   # 归一化到主机位比例尺后的等效 px/s
    kmh_by_frame = {}

    for sh in shots:
        cid = sh["cam_id"]
        if cid is None or cid not in cam_geos:
            continue
        s_f, e_f = sh["start_frame"], sh["end_frame"]
        geo = cam_geos[cid]
        geo_rebuilt = bool(geo.get("rebuilt"))
        sh_cands = [(f, filtered_by_frame[f])
                    for f in range(s_f, e_f + 1) if f in filtered_by_frame]
        if not sh_cands:
            continue

        corridor = geo.get("corridor")
        if corridor is not None:
            sh_cands = filter_ball_by_corridor(
                sh_cands, corridor, max_drop_ratio=args.corridor_max_drop,
                geo_rebuilt=geo_rebuilt, debug=False)
        if args.court_cluster:
            sh_cands = cluster_ball_by_court(sh_cands, in_w, in_h, debug=False)

        sh_main = build_main_ball_track(
            sh_cands, fps, in_w, in_h, table_geo=geo, debug=False,
            max_jump_ratio=args.max_jump_ratio, match_algo=args.match_algo)
        if not sh_main:
            continue

        sh_g, sh_scale = estimate_gravity_px_per_frame2(
            geo, sh_main, fps, in_w, in_h, debug=False)
        scale_factor = ref_scale / max(1.0, float(cam_scales.get(cid, sh_scale)))
        sh_main = clean_ball_track_parabolic(
            sh_main, fps, in_w, in_h, sh_g,
            table_geo=geo, max_jump_ratio=args.max_jump_ratio, debug=False)
        sh_main = recover_weak_ball_points(
            sh_main, weak_ball_cands, fps, in_w, in_h,
            table_geo=geo, debug=args.debug)
        sh_main = merge_weak_short_tracks(
            sh_main, sh_cands, weak_ball_cands, fps, in_w, in_h,
            table_geo=geo, max_jump_ratio=args.max_jump_ratio,
            frame_lo=s_f, frame_hi=e_f, debug=args.debug,
            racket_by_frame=(pr_data or {}).get("racket_by_frame"),
            players_by_frame=(pr_data or {}).get("players_by_frame"))
        if not sh_main:
            continue
        sh_main = recover_track_gaps_with_candidates(
            sh_main, sh_cands, weak_ball_cands, fps, in_w, in_h,
            table_geo=geo,
            racket_by_frame=(pr_data or {}).get("racket_by_frame"),
            players_by_frame=(pr_data or {}).get("players_by_frame"),
            frame_lo=s_f, frame_hi=e_f, debug=args.debug)
        if not sh_main:
            continue

        main_track_all.update(sh_main)
        sh_filled, sh_bounce_hints = interpolate_track(
            sh_main, fps, in_w, in_h, debug=False,
            table_geo=geo, g_frame=sh_g, smooth=(not args.no_track_smooth))
        filled_all.update(sh_filled)

        sh_evs, sh_bh = detect_bounce_events(
            sh_filled, geo, fps, table_edge_tol=args.table_edge_tol,
            racket_by_frame=(pr_data or {}).get("racket_by_frame"),
            players_by_frame=(pr_data or {}).get("players_by_frame"),
            bounce_hints=sh_bounce_hints, debug=args.debug,
            ball_radius=ball_radius)
        events_all.extend(sh_evs)
        bounce_halves_all.update(sh_bh)

        # 镜头内部计算逐帧球速 (杜绝跨镜头坐标差分, 并按机位比例尺归一化等效像素速度)
        sh_keys = sorted(sh_filled.keys())
        sh_raw_px = {}
        for i in range(1, len(sh_keys)):
            f0, f1 = sh_keys[i - 1], sh_keys[i]
            df = f1 - f0
            if df <= 0 or df > int(fps * 0.4) + 2:
                continue
            x0, y0, _ = sh_filled[f0]
            x1, y1, _ = sh_filled[f1]
            sh_spd = math.hypot(x1 - x0, y1 - y0) / (df / fps)
            sh_raw_px[f1] = sh_spd
            raw_px_norm[f1] = sh_spd * scale_factor
        sh_smoothed_px = {}
        sh_win = max(1, int(fps * 0.08))
        for i, f in enumerate(sh_keys):
            acc = [sh_raw_px[sh_keys[j]]
                   for j in range(max(0, i - sh_win), min(len(sh_keys), i + sh_win + 1))
                   if sh_keys[j] in sh_raw_px]
            if acc:
                sh_smoothed_px[f] = sum(acc) / len(acc)
        sh_arc_kmh = estimate_3d_arc_speeds(
            sh_filled, sh_evs, geo, fps, in_w, in_h,
            smoothed_px_s=sh_smoothed_px, debug=False)
        sh_s_px_m = _estimate_table_px_per_m(geo, math.hypot(in_w, in_h))
        for f in sh_keys:
            if f in sh_arc_kmh:
                kmh_by_frame[f] = sh_arc_kmh[f]
            elif f in sh_smoothed_px and sh_s_px_m > 1.0:
                v_fb = sh_smoothed_px[f] / sh_s_px_m * 3.6
                if 3.0 <= v_fb <= 125.0:
                    kmh_by_frame[f] = v_fb

    events_all.sort(key=lambda e: e["frame"])

    # 3) 汇总全片归一化速度表
    if not raw_px_norm:
        speed_table, sp_stats = {}, (1.0, 1.0)
    else:
        vals = sorted(raw_px_norm.values())
        p50 = vals[len(vals) // 2]
        p95 = max(vals[min(len(vals) - 1, int(len(vals) * 0.95))], p50 * 1.5, 1.0)
        all_keys = sorted(filled_all.keys())
        win = max(1, int(fps * 0.08))
        shot_arr = cam_timeline["shot_of_frame"]
        smoothed = {}
        for i, f in enumerate(all_keys):
            sh_i = shot_arr[f] if 0 <= f < len(shot_arr) else -1
            acc = [raw_px_norm[all_keys[j]]
                   for j in range(max(0, i - win), min(len(all_keys), i + win + 1))
                   if all_keys[j] in raw_px_norm
                   and (0 <= all_keys[j] < len(shot_arr) and shot_arr[all_keys[j]] == sh_i)]
            if acc:
                smoothed[f] = sum(acc) / len(acc)
        speed_table = {}
        for f in all_keys:
            px_s = smoothed.get(f, raw_px_norm.get(f))
            if px_s is None:
                continue
            norm = _clamp((px_s - p50 * 0.4) / (p95 - p50 * 0.4 + 1e-6), 0.0, 1.0)
            speed_table[f] = {"px_s": px_s, "kmh": kmh_by_frame.get(f), "norm": norm}
        sp_stats = (p50, p95)

    return main_track_all, filled_all, speed_table, sp_stats, events_all, bounce_halves_all


# =====================================================================
#  3) 球检测整理 + 错误球过滤
# =====================================================================
def gather_ball_candidates(frames, fps, conf_min=BALL_CONF):
    out = []
    for fr in frames:
        cands = []
        for det in fr.get("detections", []):
            if det["class"] != "pingpangball":
                continue
            if det.get("confidence", 0.0) < conf_min:
                continue
            b = det["bbox"]
            cx, cy = bbox_center(b)
            cands.append((cx, cy, det.get("confidence", 0.0), b))
        out.append((fr["frame"], cands))
    return out


def gather_weak_ball_candidates(frames, high_conf, low_conf):
    """收集置信度在 [low_conf, high_conf) 之间的球检测, 供主轨迹漏检帧补救。"""
    out = {}
    try:
        high_c = float(high_conf)
        low_c = float(low_conf)
    except (TypeError, ValueError):
        return out
    if high_c <= low_c:
        return out
    for fr in frames or []:
        fidx = fr.get("frame")
        if fidx is None:
            continue
        cands = []
        for det in fr.get("detections", []):
            if det.get("class") != "pingpangball":
                continue
            try:
                conf = float(det.get("confidence", 0.0))
            except (TypeError, ValueError):
                continue
            if conf < low_c or conf >= high_c:
                continue
            b = det.get("bbox")
            if not (isinstance(b, (list, tuple)) and len(b) == 4):
                continue
            try:
                bx = [float(v) for v in b]
            except (TypeError, ValueError):
                continue
            if bx[2] <= bx[0] or bx[3] <= bx[1]:
                continue
            cx = (bx[0] + bx[2]) * 0.5
            cy = (bx[1] + bx[3]) * 0.5
            cands.append((cx, cy, conf, tuple(bx)))
        if cands:
            out[int(fidx)] = cands
    return out


def recover_weak_ball_points(main_track, weak_cands, fps, frame_w, frame_h,
                             table_geo=None, debug=False):
    """用低置信球检测填补主轨迹中连续高置信点之间的漏检帧。

    只在两侧都有高置信锚点、候选点贴近锚点连线(向下允许落点/重力弧偏差)、
    球框尺寸与邻近球一致且位于走廊内时采纳, 避免把背景球/噪点混入主轨迹。
    """
    if not main_track or not weak_cands or fps <= 0:
        return main_track
    diag = math.hypot(frame_w, frame_h)
    max_gap = max(3, int(round(fps * 0.6)))
    corridor = table_geo.get("corridor") if table_geo else None

    def _minor(b):
        if not b or len(b) < 4:
            return None
        try:
            return max(1.0, min(abs(float(b[2]) - float(b[0])),
                                abs(float(b[3]) - float(b[1]))))
        except (TypeError, ValueError):
            return None

    def _in_area(x, y):
        if corridor is not None and not _point_in_corridor((x, y), corridor):
            return False
        return True

    keys = sorted(main_track.keys())
    if len(keys) < 2:
        return main_track
    all_minors = []
    for k in keys:
        v = main_track[k]
        mb = _minor(v[3] if len(v) > 3 else None)
        if mb is not None:
            all_minors.append(mb)
    global_med_b = float(np.median(all_minors)) if all_minors else None

    def _local_med_b(fa, fb):
        if global_med_b is None:
            return None
        span = max(2, int(round(fps * 0.4)))
        lo = bisect.bisect_left(keys, min(fa, fb) - span)
        hi = bisect.bisect_right(keys, max(fa, fb) + span)
        vals = []
        for k in keys[lo:hi]:
            v = main_track[k]
            mb = _minor(v[3] if len(v) > 3 else None)
            if mb is not None:
                vals.append(mb)
        return float(np.median(vals)) if vals else global_med_b

    tol_x = max(24.0, diag * 0.025)
    tol_up = max(24.0, diag * 0.022)
    base_down = max(40.0, diag * 0.045)
    max_speed = max(70.0, diag * 0.045)
    n_added = 0
    for ki in range(len(keys) - 1):
        fa, fb = keys[ki], keys[ki + 1]
        gap = fb - fa
        if gap <= 1 or gap > max_gap:
            continue
        xa, ya = float(main_track[fa][0]), float(main_track[fa][1])
        xb, yb = float(main_track[fb][0]), float(main_track[fb][1])
        med_b = _local_med_b(fa, fb)
        for f in range(fa + 1, fb):
            if f in main_track:
                continue
            cands = weak_cands.get(f)
            if not cands:
                continue
            t = (f - fa) / float(gap)
            px = xa + (xb - xa) * t
            py = ya + (yb - ya) * t
            gap_half = min(f - fa, fb - f)
            tol_down = base_down + 6.0 * gap_half
            best = None
            for (cx, cy, conf, b) in cands:
                if not _in_area(cx, cy):
                    continue
                cb = _minor(b)
                if med_b is not None and cb is not None:
                    ratio = cb / max(med_b, 1.0)
                    if ratio < 0.45 or ratio > 2.4:
                        continue
                dx = cx - px
                dy = cy - py
                if abs(dx) > tol_x or dy < -tol_up or dy > tol_down:
                    continue
                sp_l = math.hypot(cx - xa, cy - ya) / max(1, f - fa)
                sp_r = math.hypot(xb - cx, yb - cy) / max(1, fb - f)
                if sp_l > max_speed or sp_r > max_speed:
                    continue
                cost = abs(dx) + 0.6 * abs(dy) + 12.0 * (1.0 - conf)
                if med_b is not None and cb is not None:
                    cost += 8.0 * abs(math.log(max(1e-3, cb / max(med_b, 1.0))))
                if best is None or cost < best[0]:
                    best = (cost, (cx, cy, conf, b))
            if best is not None:
                main_track[f] = best[1]
                n_added += 1
    if n_added:
        log(f"  🛟 低置信球补救: 找回 {n_added} 帧漏检球点")
    elif debug:
        log("  🛟 低置信球补救: 未找到可采纳的漏检球点")
    return main_track


def merge_weak_short_tracks(main_track, ball_cands, weak_cands, fps, frame_w, frame_h,
                            table_geo=None, max_jump_ratio=0.10,
                            frame_lo=None, frame_hi=None, debug=False,
                            racket_by_frame=None, players_by_frame=None):
    """允许 >=1 个高置信球点 + >=2 个低置信球点组成短轨迹, 并在与主轨迹端点
    存在击球方向反转(或平滑衔接)时按击球前后分段合并回主轨迹。"""
    if not main_track or not ball_cands or fps <= 0:
        return main_track
    diag = math.hypot(frame_w, frame_h)
    if frame_lo is None:
        frame_lo = -10 ** 9
    if frame_hi is None:
        frame_hi = 10 ** 9
    corridor = table_geo.get("corridor") if table_geo else None

    # -------------------- P0: 合并衔接的物理约束 --------------------
    # 常规弧段球速约 20~70 px/帧；击球瞬间可到 90~120 px/帧。
    # 常规衔接上限 ~0.045*diag，击球折返(经拍点/击球区确认)上限 ~0.055*diag；
    # 超过上限的衔接意味着跨场瞬移(如 54369→54376 的 866px/7帧=124px/帧)必须拒绝。
    # 速度阈值按 25fps 标定，再按 fps 换算为 px/帧，兼容 25/30/60fps。
    _fps_ratio = 25.0 / max(1e-6, float(fps))
    linear_max_speed = max(80.0, diag * 0.045) * _fps_ratio
    hit_max_speed = max(150.0, diag * 0.070) * _fps_ratio
    has_cue_maps = bool(racket_by_frame) or bool(players_by_frame)
    table_quad = table_geo.get("quad") if table_geo else None
    if table_quad is not None:
        _tq = np.asarray(table_quad, dtype=np.float64)
        _tq_h = max(1.0, float(_tq[:, 1].max() - _tq[:, 1].min()))
    else:
        _tq_h = 0.0

    def _near_hit_zone(f, x, y):
        """判断 (x,y) 是否落在击球区 (球拍附近或球员身形框附近)。"""
        if not has_cue_maps:
            return True
        _hit_pad = max(1, int(round(fps * 0.04)))
        for df in range(-_hit_pad, _hit_pad + 1):
            for r in ((racket_by_frame or {}).get(f + df) or []):
                try:
                    cx, cy = float(r["cx"]), float(r["cy"])
                    rad = max(70.0, 3.5 * float(r.get("diag", 20.0)))
                except (KeyError, TypeError, ValueError):
                    continue
                if math.hypot(x - cx, y - cy) <= rad:
                    return True
        pm = (players_by_frame or {}).get(f) or {}
        for rec in pm.values():
            bb = rec.get("bbox") if isinstance(rec, dict) else None
            if not bb or len(bb) < 4:
                continue
            try:
                x0, y0, x1, y1 = map(float, bb[:4])
            except (TypeError, ValueError):
                continue
            w = max(10.0, x1 - x0)
            h = max(10.0, y1 - y0)
            if (x0 - 0.25 * w) <= x <= (x1 + 0.25 * w) and (y0 - 0.20 * h) <= y <= (y1 + 0.10 * h):
                return True
        return False

    def _near_bounce_zone(x, y):
        """竖直方向折返(台面弹跳)应靠近主球台。"""
        if table_quad is None:
            return True
        sd = cv2.pointPolygonTest(
            np.asarray(table_quad, dtype=np.float32).reshape(-1, 1, 2),
            (float(x), float(y)), True)
        return sd >= -max(45.0, 0.25 * _tq_h)

    def _is_horizontal_reversal(v1, v2):
        return (v1 is not None and v2 is not None
                and v1[0] * v2[0] < 0
                and abs(v1[0]) > 2.0 * _fps_ratio
                and abs(v2[0]) > 2.0 * _fps_ratio)

    main_keys = sorted(main_track.keys())
    main_set = set(main_keys)

    def _minor(b):
        if not b or len(b) < 4:
            return None
        try:
            return max(1.0, min(abs(float(b[2]) - float(b[0])),
                                abs(float(b[3]) - float(b[1]))))
        except (TypeError, ValueError):
            return None

    def _in_area(x, y):
        if corridor is not None and not _point_in_corridor((x, y), corridor):
            return False
        return True

    all_minors = []
    for k in main_keys:
        v = main_track[k]
        mb = _minor(v[3] if len(v) > 3 else None)
        if mb is not None:
            all_minors.append(mb)
    global_med_b = float(np.median(all_minors)) if all_minors else None

    def _local_med_b(f):
        if global_med_b is None:
            return None
        span = max(2, int(round(fps * 0.4)))
        lo = bisect.bisect_left(main_keys, f - span)
        hi = bisect.bisect_right(main_keys, f + span)
        vals = []
        for k in main_keys[lo:hi]:
            v = main_track[k]
            mb = _minor(v[3] if len(v) > 3 else None)
            if mb is not None:
                vals.append(mb)
        return float(np.median(vals)) if vals else global_med_b

    mixed = defaultdict(list)
    for fidx, cands in ball_cands or []:
        fidx = int(fidx)
        if fidx in main_set or fidx < frame_lo or fidx > frame_hi:
            continue
        for cd in cands or []:
            if len(cd) < 4:
                continue
            mixed[fidx].append((float(cd[0]), float(cd[1]), float(cd[2]), cd[3], True))
    if frame_lo > -10 ** 8 and frame_hi < 10 ** 8:
        _weak_items = ((f, weak_cands.get(f)) for f in range(int(frame_lo), int(frame_hi) + 1)
                       if weak_cands.get(f))
    else:
        _weak_items = (weak_cands or {}).items()
    for fidx, cands in _weak_items:
        fidx = int(fidx)
        if fidx in main_set or fidx < frame_lo or fidx > frame_hi:
            continue
        for cd in cands or []:
            if len(cd) < 4:
                continue
            mixed[fidx].append((float(cd[0]), float(cd[1]), float(cd[2]), cd[3], False))
    if not mixed:
        return main_track

    max_link_gap = max(4, int(round(fps * 0.30)))
    max_pred_tol = max(32.0, diag * 0.022)
    max_seed_jump = max(60.0, diag * min(0.20, max(0.05, float(max_jump_ratio) * 2.0)))
    max_speed = max(140.0, diag * max(0.08, float(max_jump_ratio)))
    max_chain_span = max(5, int(round(fps * 0.60)))
    max_chain_pts = max_chain_span + 1
    line_tol = max(30.0, diag * 0.025)

    def _pick(f, px, py, tol, ref_b):
        best = None
        for cand in mixed.get(f, []):
            cx, cy, conf, b, is_high = cand
            if not _in_area(cx, cy):
                continue
            mb = _minor(b)
            if ref_b is not None and mb is not None:
                ratio = mb / max(ref_b, 1.0)
                if ratio < 0.40 or ratio > 2.6:
                    continue
            dist = math.hypot(cx - px, cy - py)
            if dist > tol:
                continue
            cost = dist + 18.0 * (1.0 - conf) + (0.0 if is_high else 4.0)
            if best is None or cost < best[0]:
                best = (cost, cand)
        return best[1] if best is not None else None

    def _extend_forward(chain, ref_b):
        while len(chain) < max_chain_pts:
            last_f, lx, ly, _, _, _ = chain[-1]
            if len(chain) >= 2:
                pf, px0, py0 = chain[-2][0], chain[-2][1], chain[-2][2]
                df = max(1, last_f - pf)
                vx, vy = (lx - px0) / df, (ly - py0) / df
            else:
                vx = vy = None
            found = None
            for step in (1, 2):
                f = last_f + step
                if f in main_set or f < frame_lo or f > frame_hi:
                    break
                if f - chain[0][0] > max_chain_span:
                    break
                if vx is not None:
                    px, py = lx + vx * step, ly + vy * step
                    tol = max_pred_tol + 4.0 * step
                else:
                    px, py = lx, ly
                    tol = max_seed_jump
                cand = _pick(f, px, py, tol, ref_b)
                if cand is not None:
                    found = (f, cand)
                    break
            if found is None:
                break
            f, cand = found
            chain.append((f, cand[0], cand[1], cand[2], cand[3], cand[4]))
        return chain

    def _extend_backward(chain, ref_b):
        while len(chain) < max_chain_pts:
            first_f, fx, fy, _, _, _ = chain[0]
            if len(chain) >= 2:
                nf, nx0, ny0 = chain[1][0], chain[1][1], chain[1][2]
                df = max(1, nf - first_f)
                vx, vy = (nx0 - fx) / df, (ny0 - fy) / df
            else:
                vx = vy = None
            found = None
            for step in (1, 2):
                f = first_f - step
                if f in main_set or f < frame_lo or f > frame_hi:
                    break
                if chain[-1][0] - f > max_chain_span:
                    break
                if vx is not None:
                    px, py = fx - vx * step, fy - vy * step
                    tol = max_pred_tol + 4.0 * step
                else:
                    px, py = fx, fy
                    tol = max_seed_jump
                cand = _pick(f, px, py, tol, ref_b)
                if cand is not None:
                    found = (f, cand)
                    break
            if found is None:
                break
            f, cand = found
            chain.insert(0, (f, cand[0], cand[1], cand[2], cand[3], cand[4]))
        return chain

    seeds = []
    for f in sorted(mixed):
        for cand in mixed[f]:
            if cand[4]:
                seeds.append((f, cand))
    if not seeds:
        return main_track

    used_points = []

    def _point_used(f, cand):
        cx, cy = cand[0], cand[1]
        return any(uf == f and math.hypot(cx - ux, cy - uy) < 15.0
                   for uf, ux, uy in used_points)

    def _dir(a, b):
        df = b[0] - a[0]
        if df <= 0:
            return None
        return ((b[1] - a[1]) / df, (b[2] - a[2]) / df)

    def _is_reversal(v1, v2):
        if v1 is None or v2 is None:
            return False
        vx1, vy1 = v1
        vx2, vy2 = v2
        if (vx1 * vx2 < 0 and abs(vx1) > 2.0 * _fps_ratio
                and abs(vx2) > 2.0 * _fps_ratio):
            return True
        _vy_flip_th = 0.5 * _fps_ratio
        if (vy1 > _vy_flip_th and vy2 < -_vy_flip_th) or (vy1 < -_vy_flip_th and vy2 > _vy_flip_th):
            return True
        return False

    n_added = 0
    n_tracks = 0
    for sf, sc in sorted(seeds, key=lambda x: (x[0], -x[1][2])):
        if sf in main_set or _point_used(sf, sc):
            continue
        ref_b = _local_med_b(sf)
        chain = [(sf, sc[0], sc[1], sc[2], sc[3], True)]
        chain = _extend_forward(chain, ref_b)
        chain = _extend_backward(chain, ref_b)
        n_high = sum(1 for p in chain if p[5])
        n_weak = len(chain) - n_high
        if not (n_high >= 1 and n_weak >= 2 and len(chain) >= 3):
            continue
        if any(chain[i + 1][0] - chain[i][0] > 2 for i in range(len(chain) - 1)):
            continue
        ok_speed = True
        for i in range(len(chain) - 1):
            df = max(1, chain[i + 1][0] - chain[i][0])
            if math.hypot(chain[i + 1][1] - chain[i][1],
                          chain[i + 1][2] - chain[i][2]) / df > max_speed:
                ok_speed = False
                break
        if not ok_speed:
            continue
        for p in chain:
            used_points.append((p[0], p[1], p[2]))

        first_f, last_f = chain[0][0], chain[-1][0]
        x0, y0 = chain[0][1], chain[0][2]
        x1, y1 = chain[-1][1], chain[-1][2]
        tv_start = _dir(chain[0], chain[1])
        tv_end = _dir(chain[-2], chain[-1])
        merged_ok = False

        before_idx = bisect.bisect_left(main_keys, first_f) - 1
        if before_idx >= 0:
            bf = main_keys[before_idx]
            gap = first_f - bf
            if 1 <= gap <= max_link_gap:
                bx, by = float(main_track[bf][0]), float(main_track[bf][1])
                mv = None
                if before_idx - 1 >= 0:
                    pm = main_keys[before_idx - 1]
                    dfm = bf - pm
                    if 0 < dfm <= max(3, int(round(fps * 0.12))):
                        mv = ((bx - float(main_track[pm][0])) / dfm,
                              (by - float(main_track[pm][1])) / dfm)
                link_spd = math.hypot(x0 - bx, y0 - by) / gap
                if link_spd <= max_speed:
                    if _is_reversal(mv, tv_start):
                        # P0: 水平折返只能是击球；要求链首位于球沿 mv 前进方向的前方
                        # (不能越过主轨往回跳)，且落在球拍/球员击球区内。
                        if _is_horizontal_reversal(mv, tv_start):
                            forward = (mv is not None and
                                       ((x0 - bx) * mv[0] + (y0 - by) * mv[1]) > 0.0)
                            if (forward and link_spd <= hit_max_speed
                                    and _near_hit_zone(first_f, x0, y0)):
                                merged_ok = True
                        else:
                            # 竖直折返允许是台面弹跳，但必须靠近球台。
                            if link_spd <= hit_max_speed and _near_bounce_zone(x0, y0):
                                merged_ok = True
                    elif mv is not None and link_spd <= linear_max_speed:
                        predx, predy = bx + mv[0] * gap, by + mv[1] * gap
                        if math.hypot(x0 - predx, y0 - predy) <= line_tol:
                            merged_ok = True

        if not merged_ok:
            after_idx = bisect.bisect_right(main_keys, last_f)
            if after_idx < len(main_keys):
                af = main_keys[after_idx]
                gap = af - last_f
                if 1 <= gap <= max_link_gap:
                    ax, ay = float(main_track[af][0]), float(main_track[af][1])
                    mv = None
                    if after_idx + 1 < len(main_keys):
                        nm = main_keys[after_idx + 1]
                        dfm = nm - af
                        if 0 < dfm <= max(3, int(round(fps * 0.12))):
                            mv = ((float(main_track[nm][0]) - ax) / dfm,
                                  (float(main_track[nm][1]) - ay) / dfm)
                    link_spd = math.hypot(x1 - ax, y1 - ay) / gap
                    if link_spd <= max_speed:
                        if _is_reversal(mv, tv_end):
                            if _is_horizontal_reversal(mv, tv_end):
                                # after 分支: 主轨 af 是击球后的后续飞行方向 mv，
                                # 反推链尾(击球点)应位于 af 的后方，且链尾在击球区内。
                                behind = (mv is not None and
                                          ((ax - x1) * mv[0] + (ay - y1) * mv[1]) > 0.0)
                                if (behind and link_spd <= hit_max_speed
                                        and _near_hit_zone(last_f, x1, y1)):
                                    merged_ok = True
                            else:
                                if link_spd <= hit_max_speed and _near_bounce_zone(x1, y1):
                                    merged_ok = True
                        elif mv is not None and link_spd <= linear_max_speed:
                            predx, predy = ax - mv[0] * gap, ay - mv[1] * gap
                            if math.hypot(x1 - predx, y1 - predy) <= line_tol:
                                merged_ok = True

        if not merged_ok:
            # P1: 与主轨暂未衔接的高质量真球短链 (跨过击球点的孤立强轨迹段)。
            # 仅接受 >=2 个高置信点且跨度/速度达标的链，排除只有 1 个高置信点的
            # 球员手持球假链 (如 54376~54384 仅 54381 一个高置信点)。
            if (n_high >= 2 and len(chain) >= 4
                    and (last_f - first_f) >= max(2, int(round(fps * 0.12)))):
                max_disp = 0.0
                for ci in range(len(chain)):
                    for cj in range(ci + 1, len(chain)):
                        d = math.hypot(chain[cj][1] - chain[ci][1],
                                       chain[cj][2] - chain[ci][2])
                        if d > max_disp:
                            max_disp = d
                span_f = max(1, last_f - first_f)
                avg_spd = max_disp / span_f
                min_disp = max(90.0, diag * 0.050)
                min_spd = max(15.0, diag * 0.008) * _fps_ratio
                if max_disp >= min_disp and avg_spd >= min_spd:
                    merged_ok = True

        if not merged_ok:
            continue
        seg_added = 0
        for p in chain:
            f = p[0]
            if f in main_set or f in main_track:
                continue
            main_track[f] = (p[1], p[2], p[3], p[4])
            main_set.add(f)
            bisect.insort(main_keys, f)
            n_added += 1
            seg_added += 1
        if seg_added:
            n_tracks += 1
    if n_added:
        log(f"  🛟 低置信短轨迹合并: 新增 {n_tracks} 段 / {n_added} 帧")
    elif debug:
        log("  🛟 低置信短轨迹合并: 未找到可合并短轨迹")
    return main_track


def recover_track_gaps_with_candidates(main_track, ball_cands, weak_cands, fps,
                                       frame_w, frame_h, table_geo=None,
                                       racket_by_frame=None, players_by_frame=None,
                                       frame_lo=None, frame_hi=None, debug=False):
    """P1: 用强/弱候选球点填补主轨迹相邻锚点之间的缺口。

    - 常规缺口: 候选点需贴近 A→B 的运动连续轨迹, 且步速不超过物理上限；
    - 击球缺口: 当进入方向指向球拍/球员击球区时, 允许在击球区内发生折返,
      从而把球拍附近的低置信球点(如 54375~54380)接回主轨, 保证 hit 事件可检出。
    - 兼容 25/30/60fps: 速度阈值按 25fps 标定后随 fps 缩放；帧窗口按秒换算。
    """
    if not main_track or fps <= 0:
        return main_track
    diag = math.hypot(frame_w, frame_h)
    fps_ratio = 25.0 / max(1e-6, float(fps))
    # 单步(跨缺口)速度上限: 允许击球瞬间的高速球 (~170 px/帧 @25fps)
    max_step_speed = max(160.0, diag * 0.075) * fps_ratio
    max_step_gap = max(3, int(round(fps * 0.50)))
    max_fill_gap = max(6, int(round(fps * 0.80)))
    if frame_lo is None:
        frame_lo = -10 ** 9
    if frame_hi is None:
        frame_hi = 10 ** 9

    # ---------- 候选球点池 (强+弱, 按帧去重) ----------
    pool = defaultdict(list)

    def _push(fidx, cx, cy, conf, bbox):
        for i, ex in enumerate(pool[fidx]):
            if math.hypot(ex[0] - cx, ex[1] - cy) <= 4.0:
                if conf > ex[2]:
                    pool[fidx][i] = (cx, cy, conf, bbox)
                return
        pool[fidx].append((cx, cy, conf, bbox))

    for fidx, cands in (ball_cands or []):
        try:
            fidx = int(fidx)
        except (TypeError, ValueError):
            continue
        if fidx < frame_lo or fidx > frame_hi:
            continue
        for cd in cands or []:
            try:
                _push(fidx, float(cd[0]), float(cd[1]), float(cd[2]),
                      cd[3] if len(cd) > 3 else None)
            except (TypeError, ValueError, IndexError):
                continue
    if frame_lo > -10 ** 8 and frame_hi < 10 ** 8:
        _weak_items = ((f, weak_cands.get(f)) for f in range(int(frame_lo), int(frame_hi) + 1)
                       if weak_cands.get(f))
    else:
        _weak_items = (weak_cands or {}).items()
    for fidx, cands in _weak_items:
        try:
            fidx = int(fidx)
        except (TypeError, ValueError):
            continue
        if fidx < frame_lo or fidx > frame_hi:
            continue
        for cd in cands or []:
            try:
                _push(fidx, float(cd[0]), float(cd[1]), float(cd[2]),
                      cd[3] if len(cd) > 3 else None)
            except (TypeError, ValueError, IndexError):
                continue

    has_cue_maps = bool(racket_by_frame) or bool(players_by_frame)
    table_quad = table_geo.get("quad") if table_geo else None
    if table_quad is not None:
        _tq = np.asarray(table_quad, dtype=np.float64)
        _tq_h = max(1.0, float(_tq[:, 1].max() - _tq[:, 1].min()))
        _tq_poly = np.asarray(table_quad, dtype=np.float32).reshape(-1, 1, 2)
    else:
        _tq_h = 0.0
        _tq_poly = None

    def _near_hit_zone(f, x, y):
        if not has_cue_maps:
            return False
        _hit_pad = max(1, int(round(fps * 0.04)))
        for df in range(-_hit_pad, _hit_pad + 1):
            for r in ((racket_by_frame or {}).get(f + df) or []):
                try:
                    cx, cy = float(r["cx"]), float(r["cy"])
                    rad = max(70.0, 3.5 * float(r.get("diag", 20.0)))
                except (KeyError, TypeError, ValueError):
                    continue
                if math.hypot(x - cx, y - cy) <= rad:
                    return True
        pm = (players_by_frame or {}).get(f) or {}
        for rec in pm.values():
            bb = rec.get("bbox") if isinstance(rec, dict) else None
            if not bb or len(bb) < 4:
                continue
            try:
                x0, y0, x1, y1 = map(float, bb[:4])
            except (TypeError, ValueError):
                continue
            w = max(10.0, x1 - x0)
            h = max(10.0, y1 - y0)
            if (x0 - 0.25 * w) <= x <= (x1 + 0.25 * w) and (y0 - 0.20 * h) <= y <= (y1 + 0.10 * h):
                return True
        return False

    def _near_bounce_zone(x, y):
        if _tq_poly is None:
            return False
        sd = cv2.pointPolygonTest(_tq_poly, (float(x), float(y)), True)
        return sd >= -max(45.0, 0.25 * _tq_h)

    def _step_delta(prev_x, prev_y, prev_f, prevprev, v_ext,
                    nx, ny, nf, c_conf=None):
        """校验一步衔接并返回得分增量 (None=不合法)。"""
        df = nf - prev_f
        if df <= 0 or df > max_step_gap:
            return None
        dx, dy = nx - prev_x, ny - prev_y
        dist = math.hypot(dx, dy)
        spd = dist / df
        if spd > max_step_speed:
            return None
        if prevprev is not None and prevprev[1] is not None and prev_f > prevprev[1]:
            dfp = prev_f - prevprev[1]
            vpx = (prev_x - prevprev[0]) / dfp
            vpy = (prev_y - prevprev[2]) / dfp
        elif v_ext is not None:
            vpx, vpy = v_ext
        else:
            vpx = vpy = None
        vnx, vny = dx / df, dy / df
        cosang = 1.0
        if vpx is not None:
            sp = math.hypot(vpx, vpy)
            sn = math.hypot(vnx, vny)
            if sp > 1e-6 and sn > 1e-6:
                cosang = (vpx * vnx + vpy * vny) / (sp * sn)
                horiz_flip = (vpx * vnx < 0 and abs(vpx) > 2.0 * fps_ratio
                              and abs(vnx) > 2.0 * fps_ratio)
                # 只对横向折返要求击球区；竖直方向变化可由重力/台面弹跳自然产生，
                # 不做区域限制 (避免把抛物线顶点/轻微抖动误判为非法折返)。
                if horiz_flip:
                    if not _near_hit_zone(prev_f, prev_x, prev_y):
                        return None
                if sn > 4.0 * sp + 8.0 * fps_ratio and dist > 20.0:
                    if not (_near_hit_zone(prev_f, prev_x, prev_y)
                            or _near_bounce_zone(prev_x, prev_y)):
                        return None
        penalty = 8.0 * (spd / max(max_step_speed, 1e-6)) ** 2
        if vpx is not None:
            penalty += 4.0 * (1.0 - cosang)
        if c_conf is None:
            return -penalty
        reward = 10.0 * (0.4 + min(1.0, max(0.0, float(c_conf))))
        return reward - penalty

    keys = sorted(main_track.keys())
    n_added = 0
    n_gaps = 0
    for ki in range(len(keys) - 1):
        fa, fb = keys[ki], keys[ki + 1]
        gap = fb - fa
        if gap < 2 or gap > max_fill_gap:
            continue
        nodes_by_frame = {}
        for f in range(fa + 1, fb):
            cs = pool.get(f)
            if cs:
                nodes_by_frame[f] = cs
        if not nodes_by_frame:
            continue
        xa, ya = float(main_track[fa][0]), float(main_track[fa][1])
        xb, yb = float(main_track[fb][0]), float(main_track[fb][1])
        vA = None
        if ki >= 1:
            fp = keys[ki - 1]
            dfp = fa - fp
            if 0 < dfp <= max(1, int(round(fps * 0.16))):
                vA = ((xa - float(main_track[fp][0])) / dfp,
                      (ya - float(main_track[fp][1])) / dfp)
        vB = None
        if ki + 2 < len(keys):
            fn = keys[ki + 2]
            dfn = fn - fb
            if 0 < dfn <= max(1, int(round(fps * 0.16))):
                vB = ((float(main_track[fn][0]) - xb) / dfn,
                      (float(main_track[fn][1]) - yb) / dfn)

        # DP: 每个候选点保存当前最高分路径 [(f,x,y,conf,bbox), ...]
        states = {}  # (f, idx) -> (score, path)
        frames_sorted = sorted(nodes_by_frame.keys())
        for f in frames_sorted:
            cands_f = nodes_by_frame[f]
            # 可衔接的前驱: 锚点 A + 最近 max_step_gap 帧内已有状态的候选
            pred_nodes = []
            for pf in range(max(fa, f - max_step_gap), f):
                if pf == fa:
                    continue
                for pi, cs_prev in enumerate(nodes_by_frame.get(pf, [])):
                    st = states.get((pf, pi))
                    if st is not None:
                        pred_nodes.append((pf, pi, st[0], st[1]))
            for ci, c in enumerate(cands_f):
                cx, cy, cc = float(c[0]), float(c[1]), float(c[2])
                cb = c[3] if len(c) > 3 else None
                best = None
                # 从锚点 A 出发
                delta = _step_delta(xa, ya, fa, None, vA, cx, cy, f, cc)
                if delta is not None:
                    best = (delta, [(f, cx, cy, cc, cb)])
                # 从前面候选状态延伸
                for pf, pi, pscore, ppath in pred_nodes:
                    last = ppath[-1]
                    if len(ppath) >= 2:
                        pp2 = ppath[-2]
                        prevprev = (float(pp2[1]), int(pp2[0]), float(pp2[2]))
                    else:
                        prevprev = (xa, fa, ya)
                    delta = _step_delta(float(last[1]), float(last[2]), int(last[0]),
                                        prevprev, None, cx, cy, f, cc)
                    if delta is None:
                        continue
                    ns = pscore + delta
                    if best is None or ns > best[0]:
                        best = (ns, ppath + [(f, cx, cy, cc, cb)])
                if best is not None:
                    states[(f, ci)] = best
        if not states:
            continue
        # 收尾: 末候选 → 锚点 B
        best_finish = None
        for (f, ci), (score, path) in states.items():
            last = path[-1]
            if len(path) >= 2:
                pp2 = path[-2]
                prevprev = (float(pp2[1]), int(pp2[0]), float(pp2[2]))
            else:
                prevprev = (xa, fa, ya)
            delta = _step_delta(float(last[1]), float(last[2]), int(last[0]),
                                prevprev, None, xb, yb, fb, None)
            if delta is None:
                continue
            # 到达 B 的方向应与 B 的后续飞行方向一致(除非 B 在击球区)
            if vB is not None and not _near_hit_zone(fb, xb, yb):
                if ((xb - float(last[1])) * vB[0]
                        + (yb - float(last[2])) * vB[1]) <= 0.0:
                    continue
            fs = score + delta
            if best_finish is None or fs > best_finish[0]:
                best_finish = (fs, path)
        if best_finish is None:
            continue
        path = best_finish[1]
        added_here = 0
        for (f, x, y, conf, bbox) in path:
            if f in main_track:
                continue
            main_track[f] = (x, y, conf, bbox)
            added_here += 1
        if added_here:
            n_added += added_here
            n_gaps += 1
            if debug:
                log(f"  🔗 缺口补点 @{fa}→{fb}: +{added_here} 帧 "
                    f"{[(p[0], round(p[1]), round(p[2])) for p in path]}")
    if n_added:
        log(f"  🔗 真球缺口补点: {n_gaps} 段缺口 / 新增 {n_added} 帧")
    return main_track


def gather_player_and_racket_raw(frames, player_conf=PLAYER_CONF,
                                 racket_conf=RACKET_CONF):
    """从帧检测列表中提取原始球员框与球拍框字典 (便于立即释放全量 frames)。"""
    raw_players = {}
    raw_rackets = {}
    for fr in frames:
        fidx = int(fr["frame"])
        plist, rlist = [], []
        for det in fr.get("detections", []):
            cls = det.get("class")
            conf = float(det.get("confidence", 0.0))
            b = det.get("bbox")
            if not b:
                continue
            if cls == "player" and conf >= player_conf:
                plist.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), conf))
            elif cls == "racket" and conf >= racket_conf:
                rlist.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), conf))
        if plist:
            raw_players[fidx] = plist
        if rlist:
            raw_rackets[fidx] = rlist
    return raw_players, raw_rackets


def _estimate_table_px_per_m(table_geo, diag):
    if table_geo is not None and table_geo.get("near_left") is not None:
        if table_geo.get("s_px_m"):
            return float(table_geo["s_px_m"])
        fl = np.asarray(table_geo["far_left"], dtype=np.float64)
        fr = np.asarray(table_geo["far_right"], dtype=np.float64)
        nl = np.asarray(table_geo["near_left"], dtype=np.float64)
        nr = np.asarray(table_geo["near_right"], dtype=np.float64)
        ew = 0.5 * ((nr - nl) + (fr - fl))
        el = 0.5 * ((nl - fl) + (nr - fr))
        s_horiz = math.hypot(float(ew[0]) / TABLE_WID_M, float(el[0]) / TABLE_LEN_M)
        s_edge = max(float(np.linalg.norm(ew)) / TABLE_WID_M,
                     float(np.linalg.norm(el)) / TABLE_LEN_M)
        return _clamp(max(s_horiz, s_edge), diag * 0.05, diag * 0.65)
    return diag * 0.16


def _point_to_seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-8:
        return math.hypot(px - ax, py - ay)
    t = _clamp(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _track_shot_players_and_rackets(s_f, e_f, shot_id, raw_players, raw_rackets,
                                    geo, fps, in_w, in_h, speed_scale=1.0,
                                    out_players=None, out_rackets=None,
                                    out_step_px=None, out_racket_spd=None):
    """单镜头内部锁定对阵双主球员 (屏蔽裁判/观众/隔壁台) + 球拍归属追踪与速度估计。"""
    diag = math.hypot(in_w, in_h)
    s_px_m = _estimate_table_px_per_m(geo, diag)
    has_geo = (geo is not None and geo.get("near_left") is not None)

    if has_geo:
        fl = np.asarray(geo["far_left"], dtype=np.float64)
        fr = np.asarray(geo["far_right"], dtype=np.float64)
        nl = np.asarray(geo["near_left"], dtype=np.float64)
        nr = np.asarray(geo["near_right"], dtype=np.float64)
        far_mid = 0.5 * (fl + fr)
        near_mid = 0.5 * (nl + nr)
        t_center = 0.5 * (far_mid + near_mid)
        long_vec = near_mid - far_mid
        t_len = max(20.0, float(np.linalg.norm(long_vec)))
        u_long = long_vec / t_len
        short_vec = 0.5 * ((nr - nl) + (fr - fl))
        t_wid = max(15.0, float(np.linalg.norm(short_vec)))
        u_lat = short_vec / t_wid
        t_span = max(t_len, t_wid, diag * 0.12)
        anchor_0 = far_mid - 0.22 * long_vec
        anchor_1 = near_mid + 0.22 * long_vec
        quad = geo.get("quad")
        neighbor_zones = geo.get("neighbor_zones") or []
        H = geo.get("homography")
        denom_c = (float(H[2, 0] * t_center[0] + H[2, 1] * t_center[1] + H[2, 2])
                   if H is not None else 1.0)
    else:
        fl = fr = nl = nr = None
        far_mid = np.array([in_w * 0.32, in_h * 0.52], dtype=np.float64)
        near_mid = np.array([in_w * 0.68, in_h * 0.52], dtype=np.float64)
        t_center = np.array([in_w * 0.50, in_h * 0.52], dtype=np.float64)
        u_long = np.array([1.0, 0.0], dtype=np.float64)
        u_lat = np.array([0.0, 1.0], dtype=np.float64)
        t_len, t_wid = in_w * 0.36, in_h * 0.25
        t_span = diag * 0.30
        anchor_0 = far_mid.copy()
        anchor_1 = near_mid.copy()
        quad = None
        neighbor_zones = []
        H = None
        denom_c = 1.0

    def _project_player_to_court(px, py):
        if not has_geo:
            return None
        pt_arr = np.array([px, py], dtype=np.float64)
        u_rel = float(np.dot(pt_arr - far_mid, u_long)) / t_len
        u_c = _clamp(u_rel, 0.0, 1.0)
        l_pt = fl + u_c * (nl - fl)
        r_pt = fr + u_c * (nr - fr)
        ev = r_pt - l_pt
        ev_l2 = float(np.dot(ev, ev)) + 1e-6
        v_rel = float(np.dot(pt_arr - l_pt, ev)) / ev_l2
        x_aff = v_rel * (TABLE_WID_M * 1000.0)
        y_aff = u_rel * (TABLE_LEN_M * 1000.0)
        tx_mm, ty_mm = x_aff, y_aff
        if H is not None:
            denom = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
            if denom * denom_c > 0 and abs(denom / (denom_c + 1e-9)) > 0.28:
                th_xy = img_to_table(geo, (px, py))
                if th_xy is not None:
                    tx_h, ty_h = th_xy
                    if -1600.0 <= tx_h <= 3125.0 and -2400.0 <= ty_h <= 5140.0:
                        out_d = max(0.0, -ty_h, ty_h - 2740.0, -tx_h, tx_h - 1525.0) / 1800.0
                        w_aff = _clamp(out_d * 0.45, 0.0, 0.65)
                        tx_mm = (1.0 - w_aff) * tx_h + w_aff * x_aff
                        ty_mm = (1.0 - w_aff) * ty_h + w_aff * y_aff
        return (_clamp(tx_mm, -430.0, 1955.0), _clamp(ty_mm, -920.0, 3660.0))

    fps_eff = max(float(fps), 1.0)
    alpha_box = 1.0 - (1.0 - 0.42) ** (30.0 / fps_eff)
    alpha_txy = 1.0 - (1.0 - 0.32) ** (30.0 / fps_eff)
    max_p_gap = max(6, int(round(fps_eff * 0.50)))
    max_r_gap = max(4, int(round(fps_eff * 0.25)))

    slot_state = {
        0: {"last_f": -10 ** 9, "box": None, "txy": None},
        1: {"last_f": -10 ** 9, "box": None, "txy": None},
    }
    slot_boxes_seq = {0: {}, 1: {}}
    slot_txy_seq = {0: {}, 1: {}}
    slot_rackets_raw = {0: {}, 1: {}}
    last_racket_state = {
        0: {"last_f": -10 ** 9, "cx": 0.0, "cy": 0.0},
        1: {"last_f": -10 ** 9, "cx": 0.0, "cy": 0.0},
    }

    for f in range(s_f, e_f + 1):
        p_raw = raw_players.get(f)
        r_raw = raw_rackets.get(f)
        if not p_raw and not r_raw:
            continue

        # 1) 过滤邻台/噪点球拍
        r_clean = []
        if r_raw:
            for rx1, ry1, rx2, ry2, rconf in r_raw:
                rw, rh = rx2 - rx1, ry2 - ry1
                if rw < 3.0 or rh < 3.0 or rw > in_w * 0.22 or rh > in_h * 0.28:
                    continue
                rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
                if _point_in_neighbor_zones(rcx, rcy, neighbor_zones, quad):
                    continue
                r_clean.append((rx1, ry1, rx2, ry2, rcx, rcy, math.hypot(rw, rh), rconf))

        # 2) 过滤并评分对阵主球员候选
        p_cands = []
        if p_raw:
            for bx1, by1, bx2, by2, pconf in p_raw:
                bw, bh = bx2 - bx1, by2 - by1
                if bh < in_h * 0.065 or bw < in_w * 0.018:
                    continue
                cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                if _point_in_neighbor_zones(cx, cy, neighbor_zones, quad):
                    continue
                d_seg = _point_to_seg_dist(cx, cy, float(far_mid[0]), float(far_mid[1]),
                                           float(near_mid[0]), float(near_mid[1]))
                if d_seg > 1.75 * t_span:
                    continue
                rel = np.array([cx - t_center[0], cy - t_center[1]], dtype=np.float64)
                s_long = float(np.dot(rel, u_long))
                s_lat = float(np.dot(rel, u_lat))
                has_r = any((bx1 - 0.38 * bw) <= rc[4] <= (bx2 + 0.38 * bw)
                            and (by1 - 0.22 * bh) <= rc[5] <= (by2 + 0.08 * bh)
                            for rc in r_clean)
                # 压制球网延长线旁静坐的裁判/场外人员
                if (not has_r) and abs(s_long) < 0.16 * t_len and abs(s_lat) > 0.78 * t_wid:
                    continue
                p_cands.append({
                    "box": (bx1, by1, bx2, by2), "cx": cx, "cy": cy,
                    "bw": bw, "bh": bh, "conf": pconf,
                    "s_long": s_long, "has_r": has_r,
                })

        if p_cands:
            def _slot_score(slot, cd):
                s_l = cd["s_long"]
                if slot == 0 and s_l > 0.28 * t_len:
                    return -1e9
                if slot == 1 and s_l < -0.28 * t_len:
                    return -1e9
                anc = anchor_0 if slot == 0 else anchor_1
                d_anc = math.hypot(cd["cx"] - float(anc[0]), cd["cy"] - float(anc[1]))
                sc = 1.6 - (d_anc / (t_span + 1e-6))
                if (slot == 0 and s_l <= 0) or (slot == 1 and s_l >= 0):
                    sc += 0.45
                if cd["has_r"]:
                    sc += 0.55
                sc += 0.25 * cd["conf"] + min(0.35, (cd["bw"] * cd["bh"]) / (in_w * in_h * 0.12 + 1e-6))
                st = slot_state[slot]
                if st["box"] is not None and (f - st["last_f"]) <= max_p_gap:
                    pb = st["box"]
                    pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                    jump = math.hypot(cd["cx"] - pcx, cd["cy"] - pcy)
                    if jump > diag * 0.18:
                        sc -= 1.2
                    else:
                        iou = _bbox_iou_xyxy(cd["box"], pb)
                        sc += 1.35 * iou + max(0.0, 0.85 * (1.0 - jump / (diag * 0.14 + 1e-6)))
                return sc

            opts_0 = [(i, _slot_score(0, c)) for i, c in enumerate(p_cands)]
            opts_1 = [(i, _slot_score(1, c)) for i, c in enumerate(p_cands)]
            opts_0 = [(i, s) for i, s in opts_0 if s > 0.0] + [(None, 0.0)]
            opts_1 = [(i, s) for i, s in opts_1 if s > 0.0] + [(None, 0.0)]
            best_pair, best_tot = (None, None), -1.0
            for i0, s0 in opts_0:
                for i1, s1 in opts_1:
                    if i0 is not None and i0 == i1:
                        continue
                    if s0 + s1 > best_tot:
                        best_tot = s0 + s1
                        best_pair = (i0, i1)

            for slot, chosen_i in enumerate(best_pair):
                if chosen_i is None:
                    continue
                cd = p_cands[chosen_i]
                raw_b = np.asarray(cd["box"], dtype=np.float64)
                st = slot_state[slot]
                if st["box"] is not None and (f - st["last_f"]) <= max_p_gap:
                    sm_b = st["box"] * (1.0 - alpha_box) + raw_b * alpha_box
                else:
                    sm_b = raw_b
                st["box"] = sm_b
                st["last_f"] = f
                b_tup = (float(sm_b[0]), float(sm_b[1]), float(sm_b[2]), float(sm_b[3]))
                slot_boxes_seq[slot][f] = b_tup

                # 腰胯高度 (抵消 76cm 台高透视差) 投影至俯视球场坐标
                bh_s = sm_b[3] - sm_b[1]
                waist_x = 0.5 * (sm_b[0] + sm_b[2])
                waist_y = float(sm_b[3] - 0.46 * bh_s)
                txy_raw = _project_player_to_court(waist_x, waist_y)
                if txy_raw is not None:
                    txy_arr = np.asarray(txy_raw, dtype=np.float64)
                    if st["txy"] is not None and (f - st["last_f"]) <= max_p_gap:
                        sm_t = st["txy"] * (1.0 - alpha_txy) + txy_arr * alpha_txy
                    else:
                        sm_t = txy_arr
                    st["txy"] = sm_t
                    slot_txy_seq[slot][f] = (float(sm_t[0]), float(sm_t[1]))

        # 3) 绑定球拍到主球员槽位 (0 / 1)
        if r_clean:
            used_r = set()
            for slot in (0, 1):
                best_ri, best_rsc = None, -1e9
                st_p = slot_state[slot]
                p_active = (st_p["box"] is not None and (f - st_p["last_f"]) <= max(3, int(round(fps_eff * 0.15))))
                st_r = last_racket_state[slot]
                r_active = ((f - st_r["last_f"]) <= max_r_gap)
                for ri, rc in enumerate(r_clean):
                    if ri in used_r:
                        continue
                    rx1, ry1, rx2, ry2, rcx, rcy, rdiag, rconf = rc
                    sc_r = -1e9
                    if p_active:
                        pb = st_p["box"]
                        pw, ph = pb[2] - pb[0], pb[3] - pb[1]
                        if ((pb[0] - 0.42 * pw) <= rcx <= (pb[2] + 0.42 * pw)
                                and (pb[1] - 0.25 * ph) <= rcy <= (pb[3] + 0.12 * ph)):
                            pcx = 0.5 * (pb[0] + pb[2])
                            pcy = pb[1] + 0.42 * ph
                            sc_r = 2.0 - math.hypot(rcx - pcx, rcy - pcy) / (pw + ph + 1e-6) + 0.3 * rconf
                    else:
                        d_tc = math.hypot(rcx - float(t_center[0]), rcy - float(t_center[1]))
                        if d_tc <= 1.35 * t_span:
                            s_l = float(np.dot(np.array([rcx - t_center[0], rcy - t_center[1]]), u_long))
                            if (slot == 0 and s_l <= 0.12 * t_len) or (slot == 1 and s_l >= -0.12 * t_len):
                                sc_r = 0.8 - d_tc / (1.5 * t_span + 1e-6) + 0.3 * rconf
                    if sc_r > -1e8 and r_active:
                        rj = math.hypot(rcx - st_r["cx"], rcy - st_r["cy"])
                        if rj <= diag * 0.12:
                            sc_r += 0.75 * (1.0 - rj / (diag * 0.12 + 1e-6))
                    if sc_r > best_rsc:
                        best_rsc, best_ri = sc_r, ri
                if best_ri is not None and best_rsc > 0.0:
                    used_r.add(best_ri)
                    rc = r_clean[best_ri]
                    slot_rackets_raw[slot][f] = rc
                    last_racket_state[slot] = {"last_f": f, "cx": rc[4], "cy": rc[5]}

    # 4) 后处理主球员脚步速度、急停变向与朝向
    foot_win = max(2, int(round(fps_eff * 0.10)))
    stop_lookback = max(2, int(round(fps_eff * 0.12)))
    dash_ref = max(s_px_m * 2.7, diag * 0.155)
    for slot in (0, 1):
        f_keys = sorted(slot_boxes_seq[slot].keys())
        if not f_keys:
            continue
        runs, cur_r = [], [f_keys[0]]
        for k in f_keys[1:]:
            if k - cur_r[-1] <= max_p_gap:
                cur_r.append(k)
            else:
                runs.append(cur_r)
                cur_r = [k]
        runs.append(cur_r)

        for r_frames in runs:
            m = len(r_frames)
            fxs = np.array([0.5 * (slot_boxes_seq[slot][k][0] + slot_boxes_seq[slot][k][2])
                            for k in r_frames], dtype=np.float64)
            fys = np.array([slot_boxes_seq[slot][k][3] for k in r_frames], dtype=np.float64)
            if m >= 3:
                fxs_s = np.convolve(fxs, _SMOOTH_KERNEL, mode="same")
                fys_s = np.convolve(fys, _SMOOTH_KERNEL, mode="same")
                fxs_s[0], fys_s[0] = fxs[0], fys[0]
                fxs_s[-1], fys_s[-1] = fxs[-1], fys[-1]
            else:
                fxs_s, fys_s = fxs, fys

            vxs = np.zeros(m, dtype=np.float64)
            vys = np.zeros(m, dtype=np.float64)
            snorms = np.zeros(m, dtype=np.float64)
            for idx_k in range(m):
                k_cur = r_frames[idx_k]
                if idx_k >= 1:
                    df_step = k_cur - r_frames[idx_k - 1]
                    if 0 < df_step <= max_p_gap:
                        step_d = math.hypot(float(fxs_s[idx_k] - fxs_s[idx_k - 1]),
                                            float(fys_s[idx_k] - fys_s[idx_k - 1])) * speed_scale
                        out_step_px[k_cur] = out_step_px.get(k_cur, 0.0) + step_d
                j0 = idx_k
                while j0 > 0 and (k_cur - r_frames[j0]) < foot_win:
                    j0 -= 1
                df_v = k_cur - r_frames[j0]
                if df_v > 0:
                    dt_v = df_v / fps_eff
                    vx = float(fxs_s[idx_k] - fxs_s[j0]) / dt_v * speed_scale
                    vy = float(fys_s[idx_k] - fys_s[j0]) / dt_v * speed_scale
                    vxs[idx_k], vys[idx_k] = vx, vy
                    snorms[idx_k] = _clamp(math.hypot(vx, vy) / (dash_ref + 1e-6), 0.0, 1.5)

            for idx_k, k_cur in enumerate(r_frames):
                hard_stop = False
                jb = idx_k
                while jb > 0 and (k_cur - r_frames[jb]) < stop_lookback:
                    jb -= 1
                if jb < idx_k and snorms[jb] >= 0.72:
                    if (vxs[idx_k] * vxs[jb] < 0 and abs(vxs[jb]) > dash_ref * 0.55) or (
                            snorms[idx_k] <= 0.42 * snorms[jb]):
                        hard_stop = True

                txy = slot_txy_seq[slot].get(k_cur)
                if txy is not None:
                    facing_deg = math.degrees(math.atan2(1370.0 - txy[1], 762.5 - txy[0]))
                else:
                    facing_deg = 90.0 if slot == 0 else -90.0

                out_players.setdefault(k_cur, {})[slot] = {
                    "bbox": slot_boxes_seq[slot][k_cur],
                    "foot_xy": (float(fxs_s[idx_k]), float(fys_s[idx_k])),
                    "vx_foot": float(vxs[idx_k]),
                    "vy_foot": float(vys[idx_k]),
                    "foot_snorm": float(snorms[idx_k]),
                    "hard_stop": hard_stop,
                    "table_xy": txy,
                    "facing_deg": facing_deg,
                }

    # 5) 后处理球拍轨迹: 1~2 帧短缺口桥接 + 轻度平滑 + 瞬时挥拍速度
    bridge_max = max(2, int(round(fps_eff * 0.07)))
    swing_ref = max(s_px_m * 9.0, diag * 0.52)
    r_kern = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    for slot in (0, 1):
        r_map = slot_rackets_raw[slot]
        if not r_map:
            continue
        r_keys = sorted(r_map.keys())
        # 桥接极短漏检 (保持高速挥拍弧线不断裂)
        bridged = dict(r_map)
        for a, b in zip(r_keys, r_keys[1:]):
            df = b - a
            if 1 < df <= bridge_max + 1:
                ra, rb = r_map[a], r_map[b]
                if math.hypot(rb[4] - ra[4], rb[5] - ra[5]) <= diag * 0.085:
                    for fk in range(a + 1, b):
                        u = (fk - a) / float(df)
                        bridged[fk] = (
                            _lerp(ra[0], rb[0], u), _lerp(ra[1], rb[1], u),
                            _lerp(ra[2], rb[2], u), _lerp(ra[3], rb[3], u),
                            _lerp(ra[4], rb[4], u), _lerp(ra[5], rb[5], u),
                            _lerp(ra[6], rb[6], u), min(ra[7], rb[7]) * 0.9,
                        )
        b_keys = sorted(bridged.keys())
        runs, cur_r = [], [b_keys[0]]
        for k in b_keys[1:]:
            if k - cur_r[-1] == 1:
                cur_r.append(k)
            else:
                runs.append(cur_r)
                cur_r = [k]
        runs.append(cur_r)

        for r_frames in runs:
            m = len(r_frames)
            cxs = np.array([bridged[k][4] for k in r_frames], dtype=np.float64)
            cys = np.array([bridged[k][5] for k in r_frames], dtype=np.float64)
            if m >= 3:
                cxs_s = np.convolve(cxs, r_kern, mode="same")
                cys_s = np.convolve(cys, r_kern, mode="same")
                cxs_s[0], cys_s[0] = cxs[0], cys[0]
                cxs_s[-1], cys_s[-1] = cxs[-1], cys[-1]
            else:
                cxs_s, cys_s = cxs, cys

            for idx_k, k_cur in enumerate(r_frames):
                if m == 1:
                    rvx = rvy = 0.0
                elif idx_k == 0:
                    dt = (r_frames[1] - k_cur) / fps_eff
                    rvx = float(cxs_s[1] - cxs_s[0]) / dt * speed_scale
                    rvy = float(cys_s[1] - cys_s[0]) / dt * speed_scale
                elif idx_k == m - 1:
                    dt = (k_cur - r_frames[-2]) / fps_eff
                    rvx = float(cxs_s[-1] - cxs_s[-2]) / dt * speed_scale
                    rvy = float(cys_s[-1] - cys_s[-2]) / dt * speed_scale
                else:
                    dt = (r_frames[idx_k + 1] - r_frames[idx_k - 1]) / fps_eff
                    rvx = float(cxs_s[idx_k + 1] - cxs_s[idx_k - 1]) / dt * speed_scale
                    rvy = float(cys_s[idx_k + 1] - cys_s[idx_k - 1]) / dt * speed_scale

                rspd = math.hypot(rvx, rvy)
                rsnorm = _clamp(rspd / (swing_ref + 1e-6), 0.0, 1.0)
                rc = bridged[k_cur]
                out_rackets.setdefault(k_cur, []).append({
                    "slot": slot,
                    "cx": float(cxs_s[idx_k]),
                    "cy": float(cys_s[idx_k]),
                    "bbox": (rc[0], rc[1], rc[2], rc[3]),
                    "diag": float(rc[6]),
                    "vx": float(rvx),
                    "vy": float(rvy),
                    "speed": float(rspd),
                    "snorm": float(rsnorm),
                })
                if rspd > out_racket_spd.get(k_cur, 0.0):
                    out_racket_spd[k_cur] = float(rspd)


def build_player_and_racket_tracks(raw_players, raw_rackets, fps, in_w, in_h,
                                   table_geo=None, cam_timeline=None, debug=False):
    """构建全片对阵双主球员与球拍运动轨迹 (兼容单机位与多机位分段几何)。"""
    players_by_frame = {}
    racket_by_frame = {}
    player_step_px = {}
    racket_speed_px = {}

    if not raw_players and not raw_rackets:
        return {
            "players_by_frame": players_by_frame,
            "racket_by_frame": racket_by_frame,
            "player_step_px": player_step_px,
            "racket_speed_px": racket_speed_px,
        }

    is_multi = bool(cam_timeline and cam_timeline.get("is_multi"))
    if is_multi:
        cam_geos = cam_timeline["cam_geos"]
        cam_scales = cam_timeline["cam_scales"]
        ref_scale = max(1.0, float(cam_timeline["ref_scale"]))
        for sh in cam_timeline["shots"]:
            cid = sh["cam_id"]
            if cid is None or cid not in cam_geos:
                continue
            scale_factor = ref_scale / max(1.0, float(cam_scales.get(cid, ref_scale)))
            _track_shot_players_and_rackets(
                sh["start_frame"], sh["end_frame"], sh["shot_id"],
                raw_players, raw_rackets, cam_geos[cid], fps, in_w, in_h,
                speed_scale=scale_factor,
                out_players=players_by_frame, out_rackets=racket_by_frame,
                out_step_px=player_step_px, out_racket_spd=racket_speed_px)
    else:
        max_f = max(max(raw_players.keys(), default=0), max(raw_rackets.keys(), default=0))
        _track_shot_players_and_rackets(
            0, max_f, 0, raw_players, raw_rackets, table_geo, fps, in_w, in_h,
            speed_scale=1.0,
            out_players=players_by_frame, out_rackets=racket_by_frame,
            out_step_px=player_step_px, out_racket_spd=racket_speed_px)

    if debug:
        log(f"  🏃 主球员/球拍追踪: 对阵球员覆盖 {len(players_by_frame)} 帧, "
            f"球拍覆盖 {len(racket_by_frame)} 帧")
    return {
        "players_by_frame": players_by_frame,
        "racket_by_frame": racket_by_frame,
        "player_step_px": player_step_px,
        "racket_speed_px": racket_speed_px,
    }


def _point_in_player_foot_zone(frame_idx, bx, by, players_by_frame,
                               racket_by_frame=None, fps=25.0):
    """判断点是否落在球员下半身/白鞋区域 (球员框 y>=0.35h, x 在框内 ±5%)。

    白鞋在跑动/弓步/救球时会被抬到球员框中部 (实测约 0.33~0.70h)，旧版只滤
    底部 28% (0.72h 以下) 会漏掉这类误检；若点靠近球拍 (真实低位击球)
    则保留，避免误删击球点。
    """
    if racket_by_frame:
        pad = max(1, int(round(float(fps) * 0.04)))
        for df in range(-pad, pad + 1):
            for r in ((racket_by_frame or {}).get(int(frame_idx) + df) or []):
                try:
                    cx, cy = float(r["cx"]), float(r["cy"])
                    diag0 = float(r.get("diag", 20.0))
                except (KeyError, TypeError, ValueError):
                    continue
                # 正常球拍框对角线约 25~60px；超大框(如 300px)多是误把球员/白鞋当球拍
                if (not math.isfinite(diag0)) or diag0 <= 0.0 or diag0 > 90.0:
                    continue
                diag = min(diag0, 45.0)
                if math.hypot(bx - cx, by - cy) <= max(20.0, 0.90 * diag):
                    return False
    pm = (players_by_frame or {}).get(int(frame_idx)) or {}
    for rec in pm.values():
        bb = rec.get("bbox")
        if not bb or len(bb) < 4:
            continue
        x0, y0, x1, y1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        w = max(10.0, x1 - x0)
        h = max(10.0, y1 - y0)
        if ((x0 - 0.05 * w) <= bx <= (x1 + 0.05 * w)
                and (y0 + 0.35 * h) <= by <= (y1 + 0.15 * h)):
            return True
    return False


def _filter_ball_cands_foot_zone(ball_cands, players_by_frame,
                                 racket_by_frame=None, fps=25.0):
    """剔除落在球员脚部/白鞋区域内的球候选 (白鞋/袜/脚边反光误检)。"""
    if not ball_cands or not players_by_frame:
        return ball_cands, 0
    out, dropped = [], 0
    for fidx, cands in ball_cands:
        kept = [c for c in cands
                if not _point_in_player_foot_zone(
                    fidx, float(c[0]), float(c[1]), players_by_frame,
                    racket_by_frame=racket_by_frame, fps=fps)]
        dropped += len(cands) - len(kept)
        if kept:
            out.append((fidx, kept))
    return out, dropped


def _filter_weak_cands_foot_zone(weak_cands, players_by_frame,
                                 racket_by_frame=None, fps=25.0):
    """剔除弱候选池中落在球员脚部/白鞋区域内的点。"""
    if not weak_cands or not players_by_frame:
        return weak_cands, 0
    out, dropped = {}, 0
    for fidx, cands in weak_cands.items():
        kept = [c for c in cands
                if not _point_in_player_foot_zone(
                    fidx, float(c[0]), float(c[1]), players_by_frame,
                    racket_by_frame=racket_by_frame, fps=fps)]
        dropped += len(cands) - len(kept)
        if kept:
            out[int(fidx)] = kept
    return out, dropped


def filter_static_ball_candidates(ball_cands, fps, frame_w, frame_h,
                                  min_static_count=10, debug=False):
    if not ball_cands:
        return ball_cands
    window_frames = max(300, int(round(fps * 15.0)))
    step_frames = max(150, window_frames // 2)
    img_diag = math.hypot(frame_w, frame_h)
    # 兼容 FP16 / 缩放还原后静止假球 2~4px 的检测框中心微抖
    static_threshold = max(img_diag * 0.002, 3.5)
    cell = max(static_threshold, 1.0)
    flat = []
    for fidx, cands in ball_cands:
        for di, (cx, cy, _c, _b) in enumerate(cands):
            flat.append((fidx, di, cx, cy))
    if not flat:
        return ball_cands
    flat.sort(key=lambda x: x[0])
    flat_frames = [r[0] for r in flat]
    removed_set = set()
    min_f, max_f = flat_frames[0], flat_frames[-1]
    win_start = min_f
    while win_start <= max_f:
        win_end = win_start + window_frames
        lo = bisect.bisect_left(flat_frames, win_start)
        hi = bisect.bisect_right(flat_frames, win_end)
        win = flat[lo:hi]
        win_start += step_frames
        if len(win) < min_static_count:
            continue
        grid = defaultdict(list)
        for rec in win:
            _f, _d, cx, cy = rec
            grid[(int(cx / cell), int(cy / cell))].append(rec)
        handled = set()
        for (gx, gy), _bucket in grid.items():
            if (gx, gy) in handled:
                continue
            neigh = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neigh.extend(grid.get((gx + dx, gy + dy), ()))
            if len(neigh) < min_static_count:
                continue
            cxs = np.array([r[2] for r in neigh])
            cys = np.array([r[3] for r in neigh])
            mcx, mcy = float(np.median(cxs)), float(np.median(cys))
            d = np.hypot(cxs - mcx, cys - mcy)
            close = [neigh[i] for i in range(len(neigh)) if d[i] <= static_threshold]
            distinct_frames = {r[0] for r in close}
            if len(distinct_frames) >= min_static_count:
                for _f, _d, _cx, _cy in close:
                    removed_set.add((_f, _d))
                handled.add((gx, gy))
        if win_end >= max_f:
            break
    if not removed_set:
        return ball_cands
    filtered = []
    for fidx, cands in ball_cands:
        remaining = [det for di, det in enumerate(cands) if (fidx, di) not in removed_set]
        filtered.append((fidx, remaining))
    if debug:
        log(f"  ★ 静止球过滤(滑动窗口网格哈希): 剔除 {len(removed_set)} 个静止球坐标")
    return filtered


def filter_ball_by_corridor(ball_cands, corridor, max_drop_ratio=0.55,
                            geo_rebuilt=False, debug=False):
    if corridor is None or not ball_cands:
        return ball_cands
    n_before = n_after = 0
    filtered = []
    for fidx, cands in ball_cands:
        keep = []
        for det in cands:
            n_before += 1
            if _point_in_corridor((det[0], det[1]), corridor):
                keep.append(det)
                n_after += 1
        filtered.append((fidx, keep))
    if n_before == 0:
        return ball_cands
    drop_ratio = 1.0 - (n_after / n_before)
    effective_max = max_drop_ratio + (0.15 if geo_rebuilt else 0.0)
    if drop_ratio > effective_max:
        log(f"  ⚠️ 走廊过滤将剔除 {drop_ratio*100:.0f}% 的球 (> 上限 "
            f"{effective_max*100:.0f}%), 判定几何不可信 → 跳过走廊过滤")
        return ball_cands
    if debug:
        log(f"  ★ 长边走廊过滤: {n_before} → {n_after} 个球检测")
    return filtered


def cluster_ball_by_court(ball_cands, frame_w, frame_h, debug=False):
    if not ball_cands:
        return ball_cands
    pts, pt_refs = [], []
    for bi, (fidx, cands) in enumerate(ball_cands):
        for ci, (cx, cy, conf, bbox) in enumerate(cands):
            pts.append([cx, cy])
            pt_refs.append((bi, ci))
    if len(pts) <= 1:
        return ball_cands
    pts_arr = np.array(pts, dtype=np.float64)
    diag = math.hypot(frame_w, frame_h)
    eps = diag * 0.005
    method = "DBSCAN" if _HAS_SKLEARN else "网格连通"
    if _HAS_SKLEARN:
        labels = DBSCAN(eps=eps, min_samples=5, n_jobs=-1).fit(pts_arr).labels_
        cluster_counts = {}
        for lb in labels:
            if lb >= 0:
                cluster_counts[lb] = cluster_counts.get(lb, 0) + 1
        if not cluster_counts:
            return ball_cands
        best_label = max(cluster_counts, key=lambda k: cluster_counts[k])
        keep = set(i for i, lb in enumerate(labels) if lb == best_label)
        n_clusters = len(cluster_counts)
    else:
        cell_size = max(15, int(diag / 35))
        cols = max(2, frame_w // cell_size + 1)
        rows = max(2, frame_h // cell_size + 1)
        grid = np.zeros((rows, cols), dtype=np.int32)
        for cx, cy in pts:
            r, c = int(cy / cell_size), int(cx / cell_size)
            if 0 <= r < rows and 0 <= c < cols:
                grid[r, c] += 1
        visited = np.zeros_like(grid, dtype=bool)
        clusters = []
        for r in range(rows):
            for c in range(cols):
                if grid[r, c] > 0 and not visited[r, c]:
                    stack = [(r, c)]
                    visited[r, c] = True
                    cells = []
                    while stack:
                        cr, cc = stack.pop()
                        cells.append((cr, cc))
                        for nr, nc in [(cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)]:
                            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] > 0 and not visited[nr, nc]:
                                visited[nr, nc] = True
                                stack.append((nr, nc))
                    total = int(sum(grid[r2, c2] for r2, c2 in cells))
                    clusters.append((total, set(cells)))
        if len(clusters) <= 1:
            return ball_cands
        clusters.sort(key=lambda x: x[0], reverse=True)
        main_cells = clusters[0][1]
        keep = set(i for i, (cx, cy) in enumerate(pts)
                   if (int(cy / cell_size), int(cx / cell_size)) in main_cells)
        n_clusters = len(clusters)
    filtered_dict = defaultdict(list)
    n_before, n_after = len(pts), 0
    for i in keep:
        bi, ci = pt_refs[i]
        fidx, cands_orig = ball_cands[bi]
        filtered_dict[fidx].append(cands_orig[ci])
        n_after += 1
    filtered = [(fidx, cands) for fidx, cands in sorted(filtered_dict.items())]
    if n_before > n_after:
        log(f"  球台空间聚类 ({method} eps={eps:.0f}px): {n_before} → {n_after} 个检测 ({n_clusters} 个簇)")
    elif not filtered:
        return ball_cands
    return filtered


def estimate_gravity_px_per_frame2(table_geo, track_dict, fps, frame_w, frame_h, debug=False):
    """结合球台透视几何与干净轨迹弧段标定图像竖直向下重力加速度 g_frame (px/帧²)。"""
    diag = math.hypot(frame_w, frame_h)
    fps_sq = max(float(fps) * float(fps), 1.0)
    if table_geo is not None and table_geo.get("near_left") is not None:
        fl = np.asarray(table_geo["far_left"], dtype=np.float64)
        fr = np.asarray(table_geo["far_right"], dtype=np.float64)
        nl = np.asarray(table_geo["near_left"], dtype=np.float64)
        nr = np.asarray(table_geo["near_right"], dtype=np.float64)
        ew = 0.5 * ((nr - nl) + (fr - fl))
        el = 0.5 * ((nl - fl) + (nr - fr))
        px = float(ew[0]) / TABLE_WID_M
        qx = float(el[0]) / TABLE_LEN_M
        s_horiz = math.hypot(px, qx)
        s_edge = max(float(np.linalg.norm(ew)) / TABLE_WID_M,
                     float(np.linalg.norm(el)) / TABLE_LEN_M)
        s_px_m = _clamp(max(s_horiz, s_edge), diag * 0.05, diag * 0.65)
        py = float(ew[1]) / TABLE_WID_M
        qy = float(el[1]) / TABLE_LEN_M
        sin_pitch = _clamp(math.hypot(py, qy) / (s_px_m + 1e-6), 0.0, 0.80)
        cos_pitch = math.sqrt(max(0.12, 1.0 - sin_pitch * sin_pitch))
        g_geo = 9.81 * s_px_m * cos_pitch / fps_sq
    else:
        s_px_m = diag * 0.16
        g_geo = 9.81 * s_px_m * 0.92 / fps_sq

    g_geo = _clamp(g_geo, 0.04, max(0.5, diag * 0.025))

    # 从实测单向无弹跳弧段中提取中位数重力做自适应校准
    a_samples = []
    if isinstance(track_dict, dict) and len(track_dict) >= 10:
        keys = sorted(track_dict.keys())
        runs, cur = [], [keys[0]]
        for k in keys[1:]:
            if k - cur[-1] <= 2:
                cur.append(k)
            else:
                if len(cur) >= 6:
                    runs.append(cur)
                cur = [k]
        if len(cur) >= 6:
            runs.append(cur)

        win = max(6, min(12, int(round(fps * 0.20))))
        step = max(3, win // 2)
        rms_lim = max(4.5, diag * 0.0035)
        for r in runs:
            if len(r) < win:
                continue
            rf = np.array(r, dtype=np.float64)
            rx = np.array([track_dict[k][0] for k in r], dtype=np.float64)
            ry = np.array([track_dict[k][1] for k in r], dtype=np.float64)
            for s in range(0, len(r) - win + 1, step):
                wf = rf[s:s + win]
                wx = rx[s:s + win]
                wy = ry[s:s + win]
                dx = np.diff(wx)
                if not ((dx > 0.5).all() or (dx < -0.5).all()):
                    continue
                # 排除窗口内部含台面弹跳极值点
                dy = np.diff(wy)
                if any(dy[j] > 1.0 and dy[j + 1] < -1.0 for j in range(len(dy) - 1)):
                    continue
                tau = wf - wf.mean()
                try:
                    coef = np.polyfit(tau, wy, 2)
                except Exception:
                    continue
                a_emp = 2.0 * float(coef[0])
                rms = float(np.sqrt(np.mean((wy - np.polyval(coef, tau)) ** 2)))
                if rms <= rms_lim and (0.18 * g_geo <= a_emp <= 3.0 * g_geo):
                    a_samples.append(a_emp)

    if len(a_samples) >= 3:
        med_a = float(np.median(a_samples))
        g_final = (0.4 * g_geo + 0.6 * med_a) if table_geo is not None else med_a
    else:
        g_final = g_geo

    g_final = _clamp(g_final, 0.04, max(0.5, diag * 0.025))
    if debug:
        emp_note = (f", 实测弧段样本={len(a_samples)} 中位={float(np.median(a_samples)):.3f}"
                    if len(a_samples) >= 3 else f", 实测样本不足({len(a_samples)})")
        log(f"  ◆ 重力标定: 比例尺≈{s_px_m:.0f}px/m, 几何g={g_geo:.3f}px/帧²"
            f"{emp_note} → 采用 g={g_final:.3f}px/帧²")
    return g_final, s_px_m


def _fit_constrained_parabola(fs, xs, ys, weights=None,
                              ay_min=0.0, ay_max=5.0, ax_max=2.0):
    """闭式加权有界抛物线拟合:
        x(τ) = cx + vx·τ + ½·ax·τ²,  ax ∈ [-ax_max, +ax_max]
        y(τ) = cy + vy·τ + ½·ay·τ²,  ay ∈ [ay_min,  ay_max]
    目标函数关于 (a, v, c) 严格凸二次: 无约束最优越界时, 精确全局约束最优必落在边界!
    返回 dict(t0, ax, vx, cx, ay, vy, cy)。
    """
    fs = np.asarray(fs, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    t0 = float(fs.mean())
    tau = fs - t0
    sw = np.sqrt(np.clip(weights, 1e-4, None)) if weights is not None else None

    def _solve_1d(vals, a_lo, a_hi):
        if len(tau) >= 3 and float(np.ptp(tau)) >= 1.8:
            M = np.column_stack([0.5 * tau * tau, tau, np.ones_like(tau)])
            try:
                if sw is not None:
                    theta, *_ = np.linalg.lstsq(M * sw[:, None], vals * sw, rcond=None)
                else:
                    theta, *_ = np.linalg.lstsq(M, vals, rcond=None)
                a_hat, v_hat, c_hat = float(theta[0]), float(theta[1]), float(theta[2])
                if a_lo <= a_hat <= a_hi and math.isfinite(a_hat):
                    return a_hat, v_hat, c_hat
                a_c = _clamp(a_hat if math.isfinite(a_hat) else 0.0, a_lo, a_hi)
            except Exception:
                a_c = _clamp(0.0, a_lo, a_hi)
        else:
            a_c = _clamp(0.5 * (a_lo + a_hi) if a_lo > 0 else 0.0, a_lo, a_hi)

        rem = vals - 0.5 * a_c * tau * tau
        if len(tau) >= 2 and float(np.ptp(tau)) >= 0.5:
            M2 = np.column_stack([tau, np.ones_like(tau)])
            try:
                if sw is not None:
                    th2, *_ = np.linalg.lstsq(M2 * sw[:, None], rem * sw, rcond=None)
                else:
                    th2, *_ = np.linalg.lstsq(M2, rem, rcond=None)
                return a_c, float(th2[0]), float(th2[1])
            except Exception:
                pass
        return a_c, 0.0, float(np.mean(rem))

    ax, vx, cx = _solve_1d(xs, -abs(ax_max), abs(ax_max))
    ay, vy, cy = _solve_1d(ys, ay_min, ay_max)
    return {"t0": t0, "ax": ax, "vx": vx, "cx": cx, "ay": ay, "vy": vy, "cy": cy}


def _eval_parabola(model, f_eval):
    dt = np.asarray(f_eval, dtype=np.float64) - model["t0"]
    xh = model["cx"] + model["vx"] * dt + 0.5 * model["ax"] * dt * dt
    yh = model["cy"] + model["vy"] * dt + 0.5 * model["ay"] * dt * dt
    return xh, yh


def build_main_ball_track(ball_cands, fps, frame_w, frame_h, table_geo=None, debug=False,
                          max_jump_ratio=0.05, match_algo="auto"):
    diag = math.hypot(frame_w, frame_h)
    max_jump = max_jump_ratio * diag
    max_gap_frames = max(1, int(fps * 0.5))
    g_prior, _ = estimate_gravity_px_per_frame2(table_geo, None, fps, frame_w, frame_h, debug=False)
    tracks = []
    algo = (match_algo or "auto").lower()
    if algo == "hungarian" and not _HAS_SCIPY_LSA:
        if debug:
            log("  [match] 请求 hungarian 但未安装 scipy, 回退 greedy")
        algo = "greedy"
    if algo == "auto":
        algo = "hungarian" if _HAS_SCIPY_LSA else "greedy"
    if debug:
        log(f"  [match] track↔detection 关联算法 = {algo}")

    def predict(track, fidx):
        pts = track["pts"]
        f1, x1, y1 = pts[-1][0], pts[-1][1], pts[-1][2]
        if len(pts) == 1:
            return x1, y1, None, None
        f0, x0, y0 = pts[-2][0], pts[-2][1], pts[-2][2]
        df1 = max(1, f1 - f0)
        # 弦速度对应区间中点时刻, 加上 ½·g·df1 还原 f1 时刻瞬时竖直速度
        vx = (x1 - x0) / df1
        vy = (y1 - y0) / df1 + 0.5 * g_prior * df1
        if len(pts) >= 3:
            fp, xp, yp = pts[-3][0], pts[-3][1], pts[-3][2]
            df0 = max(1, f0 - fp)
            vx0 = (x0 - xp) / df0
            vy0_at_f1 = (y0 - yp) / df0 + g_prior * (0.5 * df0 + df1)
            # 同向且未发生台面弹跳翻转时, 融合前一步速度抑制单帧检测框抖动
            if vx0 * vx > 0 and not (vy0_at_f1 > 1.5 and vy < -1.0) and df0 <= 4 and df1 <= 4:
                vx = 0.65 * vx + 0.35 * vx0
                vy = 0.65 * vy + 0.35 * vy0_at_f1
        dt = fidx - f1
        decay = 0.88 ** max(0, dt - 1)
        dt_eff = dt * decay
        px = x1 + vx * dt_eff
        py = y1 + vy * dt_eff + 0.5 * g_prior * dt_eff * dt_eff
        return px, py, vx, vy

    main_quad = table_geo.get("quad") if table_geo else None
    neighbor_zones = (table_geo.get("neighbor_zones") or []) if table_geo else []
    if main_quad is not None:
        mq_x1, mq_y1 = float(main_quad[:, 0].min()), float(main_quad[:, 1].min())
        mq_x2, mq_y2 = float(main_quad[:, 0].max()), float(main_quad[:, 1].max())
        mq_w = max(1.0, mq_x2 - mq_x1)
        mq_h = max(1.0, mq_y2 - mq_y1)
    else:
        mq_x1 = mq_y1 = mq_x2 = mq_y2 = mq_w = mq_h = 0.0

    def _bbox_minor(b):
        if not b or len(b) != 4:
            return None
        return max(1.0, min(abs(float(b[2]) - float(b[0])), abs(float(b[3]) - float(b[1]))))

    def _dist_main_quad(x, y):
        if main_quad is None:
            return 0.0
        # pointPolygonTest >= 0 在四边形内; 返回到主球台的距离 (>=0, 台内为 0)
        sd = cv2.pointPolygonTest(main_quad.reshape(-1, 1, 2), (float(x), float(y)), True)
        return 0.0 if sd >= 0.0 else -float(sd)

    def assoc_cost(tr, pred_info, tol, gap, cx, cy, cand_bbox=None):
        px, py, vx, vy = pred_info
        pts = tr["pts"]
        x1, y1 = pts[-1][1], pts[-1][2]
        # 限制跨缺口的绝对位移上限, 防止速度外推在长缺口上瞬移抓到远端/隔壁台噪点
        d_last = math.hypot(cx - x1, cy - y1)
        # gap 换算到 25fps 等效帧数, 让跨帧容差与帧率解耦 (60fps 同 Δt 帧数×2.4)
        gap_ref = gap * 25.0 / max(1e-6, float(fps))
        max_abs_jump = max_jump * (1.0 + 0.30 * min(max(0.0, gap_ref - 1.0), 3.0))
        if d_last > max_abs_jump:
            return None
        d_pred = math.hypot(cx - px, cy - py)
        if d_pred >= tol:
            return None

        # 邻台空域隔离: 从非邻台轨迹跨入邻台空域时, 除非严格落在当前前景抛物线预测点上(如前景高球掠过背景台前方), 否则拒绝串联!
        if neighbor_zones and _point_in_neighbor_zones(cx, cy, neighbor_zones, main_quad):
            prev_in_nb = _point_in_neighbor_zones(x1, y1, neighbor_zones, main_quad)
            if (not prev_in_nb) or gap >= 2:
                if d_pred > max(18.0, diag * 0.012):
                    return None

        # 反重力上窜与景深突变拦截(含 gap==1 单帧遮挡瞬间!):
        # 防止前景球擦网/被遮挡仅 1 帧时, 活跃轨迹直接跳上 100+px 外的背景球台球而被劫持跑偏
        if len(pts) >= 2 and gap >= 1:
            if vy is not None and vy >= -1.0 and cy < y1 - max(26.0, diag * 0.020):
                on_bounce_surface = (main_quad is not None and _dist_main_quad(x1, y1) <= max(24.0, 0.15 * mq_h))
                if not on_bounce_surface and d_pred > max(28.0, diag * 0.020):
                    return None
            # 景深视直径突变拦截: 偏离预测较大且球框短轴尺寸骤缩(远端背景台小球)或骤增(近景邻台大球)时拒绝串联
            if cand_bbox is not None and d_pred > max(24.0, diag * 0.016):
                recent_b = [_bbox_minor(p[4]) for p in pts[-4:] if len(p) > 4 and p[4]]
                recent_b = [v for v in recent_b if v is not None]
                cb = _bbox_minor(cand_bbox)
                if recent_b and cb is not None:
                    med_b = float(np.median(recent_b))
                    ratio_b = cb / max(med_b, 1.0)
                    if ratio_b < 0.54 or ratio_b > 1.90:
                        return None

        cost_val = d_pred
        # 已建立明确横向速度时, 对反向跳变施加软惩罚(同帧有真球时优先选顺向抛物线点, 无真球时仍允许真实击球折返)
        if vx is not None and abs(vx) > 3.0:
            dx = cx - x1
            if dx * vx < 0 and abs(dx) > 8.0:
                cost_val += 0.30 * abs(dx)
        return cost_val

    _BIG = 1e9

    def greedy_assign(fidx, active, cands, used, preds, tols, gaps):
        for i, tr in enumerate(active):
            best_j, best_c = -1, _BIG
            for j, (cx, cy, _c, b) in enumerate(cands):
                if used[j]:
                    continue
                cval = assoc_cost(tr, preds[i], tols[i], gaps[i], cx, cy, b)
                if cval is not None and cval < best_c:
                    best_c, best_j = cval, j
            if best_j >= 0:
                cx, cy, conf, b = cands[best_j]
                tr["pts"].append((fidx, cx, cy, conf, b))
                used[best_j] = True

    for fidx, cands in ball_cands:
        used = [False] * len(cands)
        active = [tr for tr in tracks if 0 < (fidx - tr["pts"][-1][0]) <= max_gap_frames]
        if active and cands:
            preds, tols, gaps = [], [], []
            for tr in active:
                gap = fidx - tr["pts"][-1][0]
                preds.append(predict(tr, fidx))
                if len(tr["pts"]) == 1:
                    if gap == 1:
                        tols.append(max_jump * 0.90)
                    else:
                        # 单点轨无速度先验, 容差随等效时间 gap 放宽 (兼容 25/30/60fps)
                        gap_ref = gap * 25.0 / max(1e-6, float(fps))
                        tols.append(max_jump * min(1.8, 0.65 + 0.35 * max(0.0, gap_ref - 1.0)))
                elif gap == 1:
                    tols.append(max_jump * 0.90)
                else:
                    # 已建立速度矢量的轨迹在多帧缺口上收紧预测门限, 防止球死网后跨空抓取隔壁台球
                    last_x, last_y = tr["pts"][-1][1], tr["pts"][-1][2]
                    near_endline = (main_quad is None or _dist_main_quad(last_x, last_y) <= max(45.0, 0.35 * mq_w))
                    base_pred_tol = max(42.0, diag * (0.042 if (near_endline and gap <= 3) else 0.032))
                    tols.append(min(max_jump * 0.85, base_pred_tol * (1.0 + 0.14 * (gap - 1))))
                gaps.append(gap)
            done = False
            if algo == "hungarian":
                n_a, n_c = len(active), len(cands)
                cost = np.full((n_a, n_c), _BIG, dtype=np.float64)
                for i, tr in enumerate(active):
                    for j, (cx, cy, _c, b) in enumerate(cands):
                        cval = assoc_cost(tr, preds[i], tols[i], gaps[i], cx, cy, b)
                        if cval is not None:
                            cost[i, j] = cval
                try:
                    row_ind, col_ind = _linear_sum_assignment(cost)
                except Exception as e:
                    if debug:
                        log(f"  [match] linear_sum_assignment 失败 ({e}), 当帧回退 greedy")
                else:
                    for i, j in zip(row_ind, col_ind):
                        if cost[i, j] >= _BIG:
                            continue
                        cx, cy, conf, b = cands[j]
                        active[i]["pts"].append((fidx, cx, cy, conf, b))
                        used[j] = True
                    done = True
            if not done:
                greedy_assign(fidx, active, cands, used, preds, tols, gaps)
        for j, (cx, cy, conf, b) in enumerate(cands):
            if not used[j]:
                tracks.append({"pts": [(fidx, cx, cy, conf, b)]})

    if not tracks:
        return {}
    net_line = table_geo["net_line"] if table_geo else None

    def net_cross_count(pts):
        if net_line is None:
            return 0
        (nx1, ny1), (nx2, ny2) = net_line
        count, prev_side, prev_pt = 0, None, None
        for p in pts:
            side = ((nx2 - nx1) * (p[2] - ny1) - (ny2 - ny1) * (p[1] - nx1)) > 0
            if prev_side is not None and side != prev_side and prev_pt is not None:
                mx, my = 0.5 * (prev_pt[1] + p[1]), 0.5 * (prev_pt[2] + p[2])
                # 仅统计主球台有效上空范围内的过网(排除球网直线无限延伸穿过背景球台造成的伪过网加分)
                valid_cross = True
                if main_quad is not None:
                    if not (mq_x1 - 0.30 * mq_w <= mx <= mq_x2 + 0.30 * mq_w
                            and mq_y1 - 1.60 * mq_h <= my <= mq_y2 + 0.25 * mq_h):
                        valid_cross = False
                    elif _point_in_neighbor_zones(mx, my, neighbor_zones, main_quad):
                        valid_cross = False
                if valid_cross:
                    count += 1
            prev_side, prev_pt = side, p
        return count

    def _track_main_table_stats(pts):
        """返回 (min_dist_to_main_quad, frac_in_neighbor_zones, med_bbox_minor)。"""
        if not pts:
            return 1e9, 0.0, None
        min_d = min(_dist_main_quad(p[1], p[2]) for p in pts) if main_quad is not None else 0.0
        nb_cnt = (sum(1 for p in pts if _point_in_neighbor_zones(p[1], p[2], neighbor_zones, main_quad))
                  if neighbor_zones else 0)
        frac_nb = nb_cnt / len(pts)
        bmins = [_bbox_minor(p[4]) for p in pts if len(p) > 4 and p[4]]
        bmins = [v for v in bmins if v is not None]
        med_b = float(np.median(bmins)) if bmins else None
        return min_d, frac_nb, med_b

    def score(tr):
        pts = tr["pts"]
        n = len(pts)
        if n < 3:
            return 0.0
        min_d, frac_nb, _ = _track_main_table_stats(pts)
        # 仅有邻台空域信息(确实检测到多张球台)时才需要主台亲和淘汰;
        # 单球台场景中球飞得高/近景机位球台 quad 很扁时远离 quad 是正常的, 不能判 0 分
        if main_quad is not None and neighbor_zones:
            if frac_nb >= 0.45 and min_d > max(20.0, 0.12 * mq_h):
                return 0.0
            # 全程远离主球台面(如悬在挡板后方背景台或前景角落邻台)的孤立轨迹大幅降权/淘汰
            if min_d > max(55.0, 0.55 * mq_h):
                return 0.0
        span = pts[-1][0] - pts[0][0] + 1
        coverage = n / span
        motion = sum(math.hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2])
                     for i in range(1, n))
        avg_conf = float(np.mean([p[3] for p in pts]))
        base = n * (0.4 + coverage) * (1 + math.log1p(motion)) * (0.5 + avg_conf)
        net_boost = 1.0 + min(2.0, net_cross_count(pts) * 0.5)
        # 紧贴/落入主球台面的轨迹给予主台亲和加成, 确保 anchor 必为主球台回合
        table_affinity = 1.25 if (main_quad is not None and min_d <= max(18.0, 0.10 * mq_h)) else 1.0
        return base * net_boost * table_affinity

    tracks = [tr for tr in tracks if score(tr) >= 6.0]
    if not tracks:
        return {}
    tracks.sort(key=score, reverse=True)
    n_before_filter = len(tracks)
    if len(tracks) >= 2 and table_geo is not None:
        anchor = tracks[0]
        anchor_pts = np.array([[p[1], p[2]] for p in anchor["pts"]])
        ax_min, ay_min = anchor_pts.min(axis=0)
        ax_max, ay_max = anchor_pts.max(axis=0)
        anchor_area = max((ax_max - ax_min) * (ay_max - ay_min), 1.0)
        _, _, anchor_bmin = _track_main_table_stats(anchor["pts"])
        filtered = [anchor]
        n_nb_rejected = 0
        for tr in tracks[1:]:
            tr_pts = np.array([[p[1], p[2]] for p in tr["pts"]])
            tx_min, ty_min = tr_pts.min(axis=0)
            tx_max, ty_max = tr_pts.max(axis=0)
            tr_area = (tx_max - tx_min) * (ty_max - ty_min)
            if tr_area <= 0:
                continue
            min_d, frac_nb, tr_bmin = _track_main_table_stats(tr["pts"])
            if frac_nb >= 0.40 and min_d > max(18.0, 0.10 * mq_h):
                n_nb_rejected += 1
                continue
            # 景深球体尺寸比校验: 排除远端背景小台球(<0.55x)与超近景邻台大球(>1.85x)
            if anchor_bmin and tr_bmin:
                sz_ratio = tr_bmin / max(anchor_bmin, 1.0)
                if (sz_ratio < 0.55 or sz_ratio > 1.85) and min_d > max(15.0, 0.08 * mq_h):
                    n_nb_rejected += 1
                    continue
            ix_min, iy_min = max(ax_min, tx_min), max(ay_min, ty_min)
            ix_max, iy_max = min(ax_max, tx_max), min(ay_max, ty_max)
            if ix_min < ix_max and iy_min < iy_max:
                inter_area = (ix_max - ix_min) * (iy_max - iy_min)
                iou = inter_area / (anchor_area + tr_area - inter_area)
                # 主判据恢复严格 IoU>=0.15(防止背景台小包络框落入 anchor 上空大框被误放行);
                # 短快球豁免仅限真实触达主球台桌面(min_d<=20px)且跨度合理的片段
                touches_main_surface = (
                    min_d <= max(20.0, 0.12 * mq_h)
                    and len(tr["pts"]) >= 4
                    and (tx_max - tx_min) >= 0.18 * mq_w
                )
                if iou >= 0.15 or touches_main_surface:
                    filtered.append(tr)
                else:
                    n_nb_rejected += 1
        tracks = filtered
        if debug:
            log(f"  空间共域+主台亲和过滤: {n_before_filter} → {len(tracks)} 条轨迹 "
                f"(剔除邻台/非共域 {n_nb_rejected})")

    # 时序排他合并: 按轨迹得分由高到低认领时间区间, 禁止并发误检轨迹与主球轨迹逐帧交替穿插造成折线
    score_min = 6.0
    main, n_used = {}, 0
    claimed_spans = []  # [(start_f, end_f), ...]

    def _in_claimed(f, margin=1):
        for s_f, e_f in claimed_spans:
            if (s_f - margin) <= f <= (e_f + margin):
                return True
        return False

    for tr in tracks:
        if score(tr) < score_min:
            continue
        free_pts = [p for p in tr["pts"] if not _in_claimed(p[0], margin=1)]
        if len(free_pts) < 3:
            continue
        # 若被已认领区间截断成多段, 仅保留点数 >= 3 的有效子段
        sub_runs, cur_sub = [], [free_pts[0]]
        for p in free_pts[1:]:
            if p[0] - cur_sub[-1][0] <= max_gap_frames:
                cur_sub.append(p)
            else:
                if len(cur_sub) >= 3:
                    sub_runs.append(cur_sub)
                cur_sub = [p]
        if len(cur_sub) >= 3:
            sub_runs.append(cur_sub)
        if not sub_runs:
            continue
        n_used += 1
        for sub in sub_runs:
            # 校验与紧邻已采用点的边界跳变是否物理相容, 不相容则裁掉边界冲突帧留出干净缺口
            while len(sub) >= 3:
                f_head, x_head, y_head = sub[0][0], sub[0][1], sub[0][2]
                conflict = False
                for df_chk in range(1, max_gap_frames + 1):
                    prev_pt = main.get(f_head - df_chk)
                    if prev_pt is not None:
                        lim = max_jump * (1.0 + 0.12 * (df_chk - 1))
                        if math.hypot(x_head - prev_pt[0], y_head - prev_pt[1]) > lim:
                            conflict = True
                        break
                if conflict and df_chk <= int(fps * 0.3):
                    sub.pop(0)
                else:
                    break
            while len(sub) >= 3:
                f_tail, x_tail, y_tail = sub[-1][0], sub[-1][1], sub[-1][2]
                conflict = False
                for df_chk in range(1, max_gap_frames + 1):
                    next_pt = main.get(f_tail + df_chk)
                    if next_pt is not None:
                        lim = max_jump * (1.0 + 0.12 * (df_chk - 1))
                        if math.hypot(next_pt[0] - x_tail, next_pt[1] - y_tail) > lim:
                            conflict = True
                        break
                if conflict and df_chk <= int(fps * 0.3):
                    sub.pop()
                else:
                    break
            if len(sub) < 3:
                continue
            claimed_spans.append((sub[0][0], sub[-1][0]))
            for (fidx, x, y, conf, b) in sub:
                main[fidx] = (x, y, conf, b)

    if debug:
        log(f"  候选轨迹数={n_before_filter}, 采用={n_used}, 去重后点数={len(main)}")
    return main


# =====================================================================
#  3b) 物理抛物线离群误检净化
# =====================================================================
def clean_ball_track_parabolic(main_track, fps, frame_w, frame_h, g_frame,
                               table_geo=None, max_jump_ratio=0.10, debug=False):
    """剔除主轨迹中破坏重力抛物线的误检折线点 (1~3 帧离群尖刺、双反转折角、首尾误检折钩)。

    核心判据 (Leave-Block-Out 抛物线桥接检验):
      对可疑块 B (长度 1~3 帧), 取其前后紧邻支撑点集 P_pre ∪ P_post 拟合带重力约束的抛物线。
      - 若 P_pre ∪ P_post 自身高度吻合同一条自由飞行抛物线 (残差 <= tol_support),
        而 B 中各点显著偏离该抛物线 (残差 > tol_outlier), 则 B 必为空中误检 (如球拍/白鞋/球网高光)!
      - 真实台面弹跳 (下降转上升, 需强反重力才能单弧拟合) 与真实击球折返 (vx 反向)
        均无法用单条重力抛物线同时拟合 P_pre ∪ P_post, 因此真实弹跳/击球顶点 100% 免疫误删!
    """
    if not main_track or len(main_track) < 3:
        return dict(main_track) if main_track else {}

    diag = math.hypot(frame_w, frame_h)
    max_assoc_gap = max(2, int(round(fps * 0.50)))
    short_gap = max(4, int(round(fps * 0.20)))
    bridge_max_gap = max(6, int(round(fps * 0.35)))
    tol_support = max(10.0, diag * 0.007)
    tol_outlier = max(18.0, diag * 0.013)
    tol_dx_rev = max(9.0, diag * 0.006)
    quad = table_geo.get("quad") if table_geo else None
    neighbor_zones = (table_geo.get("neighbor_zones") or []) if table_geo else []
    mq_h = (max(1.0, float(quad[:, 1].max() - quad[:, 1].min()))
            if quad is not None else 0.0)

    def _near_table(x, y, margin_px):
        if quad is None:
            return True
        return cv2.pointPolygonTest(quad.reshape(-1, 1, 2),
                                    (float(x), float(y)), True) >= -margin_px

    def _split_switched_subsegs(seg_frames):
        """时空交汇检验 (δ_meet): 若同一轨迹段在缺口/大跳变两侧的子弧在 [f_i, f_{i+1}] 任意时刻均无法在空间相交,
        说明发生了跨球串轨(典型如前景球死网消失后吸咐到背景隔壁台正在打的球), 立即在此处切断!
        """
        m_s = len(seg_frames)
        if m_s < 6:
            return [seg_frames]
        s_f = np.array(seg_frames, dtype=np.float64)
        s_x = np.array([main_track[k][0] for k in seg_frames], dtype=np.float64)
        s_y = np.array([main_track[k][1] for k in seg_frames], dtype=np.float64)
        s_c = np.array([main_track[k][2] for k in seg_frames], dtype=np.float64)
        cut_after = []
        for idx in range(2, m_s - 3):
            df = float(s_f[idx + 1] - s_f[idx])
            step_d = math.hypot(float(s_x[idx + 1] - s_x[idx]), float(s_y[idx + 1] - s_y[idx]))
            if df < 2.0 and step_d < max(45.0, diag * 0.032):
                continue
            # 取左侧最多 4 点与右侧最多 4 点各自拟合局部抛物线
            l_idx = [idx]
            j = idx
            while len(l_idx) < 4 and j - 1 >= 0 and (s_f[j] - s_f[j - 1]) <= short_gap:
                j -= 1
                l_idx.append(j)
            l_idx.reverse()
            r_idx = [idx + 1]
            j = idx + 1
            while len(r_idx) < 4 and j + 1 < m_s and (s_f[j + 1] - s_f[j]) <= short_gap:
                j += 1
                r_idx.append(j)
            if len(l_idx) < 3 or len(r_idx) < 3:
                continue
            m_l = _fit_constrained_parabola(
                s_f[l_idx], s_x[l_idx], s_y[l_idx], weights=np.clip(s_c[l_idx], 0.25, 1.0) ** 2,
                ay_min=-0.25 * g_frame, ay_max=3.2 * g_frame, ax_max=0.85 * g_frame)
            m_r = _fit_constrained_parabola(
                s_f[r_idx], s_x[r_idx], s_y[r_idx], weights=np.clip(s_c[r_idx], 0.25, 1.0) ** 2,
                ay_min=-0.25 * g_frame, ay_max=3.2 * g_frame, ax_max=0.85 * g_frame)
            err_l = float(np.max(np.hypot(s_x[l_idx] - _eval_parabola(m_l, s_f[l_idx])[0],
                                          s_y[l_idx] - _eval_parabola(m_l, s_f[l_idx])[1])))
            err_r = float(np.max(np.hypot(s_x[r_idx] - _eval_parabola(m_r, s_f[r_idx])[0],
                                          s_y[r_idx] - _eval_parabola(m_r, s_f[r_idx])[1])))
            if err_l > tol_support * 1.4 or err_r > tol_support * 1.4:
                continue
            t_grid = np.linspace(float(s_f[idx]), float(s_f[idx + 1]), max(7, int(df) * 2 + 1))
            xl, yl = _eval_parabola(m_l, t_grid)
            xr, yr = _eval_parabola(m_r, t_grid)
            d_meet = float(np.min(np.hypot(xl - xr, yl - yr)))
            in_nb = (neighbor_zones and (
                _point_in_neighbor_zones(s_x[idx], s_y[idx], neighbor_zones, quad)
                or _point_in_neighbor_zones(s_x[idx + 1], s_y[idx + 1], neighbor_zones, quad)))
            meet_lim = (max(26.0, diag * 0.018) + 1.8 * df) if in_nb else (max(38.0, diag * 0.026) + 3.0 * df)
            if d_meet > meet_lim:
                cut_after.append(idx)
        if not cut_after:
            return [seg_frames]
        out_s, prev = [], 0
        for c_i in cut_after:
            out_s.append(seg_frames[prev:c_i + 1])
            prev = c_i + 1
        out_s.append(seg_frames[prev:])
        return out_s

    keys = sorted(main_track.keys())
    raw_segs, cur = [], [keys[0]]
    for k in keys[1:]:
        if k - cur[-1] <= max_assoc_gap:
            cur.append(k)
        else:
            raw_segs.append(cur)
            cur = [k]
    raw_segs.append(cur)

    cleaned = {}
    n_removed_bridge = 0
    n_removed_end = 0
    n_removed_orphan = 0

    for seg in raw_segs:
        cur_seg = list(seg)
        # 多轮迭代: 先裁首尾孤立折钩, 再用双侧(各≥2点)抛物线桥接摘除段内 1~3 帧误检块
        for _pass in range(3):
            changed = False
            # A) 首尾孤立折钩裁剪 (例如球被遮挡后首/尾单帧抓到球员白鞋/护腕/球拍)
            for _end_pass in range(2):
                m = len(cur_seg)
                if m < 5:
                    break
                fs = np.array(cur_seg, dtype=np.float64)
                xs = np.array([main_track[k][0] for k in cur_seg], dtype=np.float64)
                ys = np.array([main_track[k][1] for k in cur_seg], dtype=np.float64)
                cs = np.array([main_track[k][2] for k in cur_seg], dtype=np.float64)
                dropped_end = False

                # 检查末端点 m - 1
                if fs[-2] - fs[-5] <= bridge_max_gap:
                    sup = slice(m - 5, m - 1)
                    model = _fit_constrained_parabola(
                        fs[sup], xs[sup], ys[sup], weights=np.clip(cs[sup], 0.25, 1.0) ** 2,
                        ay_min=-0.25 * g_frame, ay_max=3.2 * g_frame, ax_max=0.85 * g_frame)
                    sxh, syh = _eval_parabola(model, fs[sup])
                    if float(np.max(np.hypot(xs[sup] - sxh, ys[sup] - syh))) <= tol_support:
                        px_t, py_t = _eval_parabola(model, fs[-1])
                        dt_t = max(1.0, float(fs[-1] - fs[-2]))
                        err_t = math.hypot(float(xs[-1] - px_t), float(ys[-1] - py_t))
                        vx_end = model["vx"] + model["ax"] * (float(fs[-2]) - model["t0"])
                        dx_last = float(xs[-1] - xs[-2])
                        dy_dev = float(ys[-1] - py_t)
                        lim_t = max(24.0, diag * 0.017) * (1.0 + 0.15 * (dt_t - 1.0))
                        is_rev = (dx_last * vx_end < 0 and abs(dx_last) > tol_dx_rev)
                        is_dive = (dy_dev > max(22.0, diag * 0.015))
                        is_sky_jump = (dy_dev < -max(32.0, diag * 0.022)
                                       and not _near_table(xs[-2], ys[-2], max(45.0, diag * 0.03)))
                        if err_t > lim_t and (is_rev or is_dive or is_sky_jump):
                            cur_seg.pop()
                            n_removed_end += 1
                            dropped_end = True
                            changed = True

                # 检查首端点 0
                m = len(cur_seg)
                if m >= 5:
                    fs = np.array(cur_seg, dtype=np.float64)
                    if fs[4] - fs[1] <= bridge_max_gap:
                        sup = slice(1, 5)
                        xs = np.array([main_track[k][0] for k in cur_seg], dtype=np.float64)
                        ys = np.array([main_track[k][1] for k in cur_seg], dtype=np.float64)
                        cs = np.array([main_track[k][2] for k in cur_seg], dtype=np.float64)
                        model = _fit_constrained_parabola(
                            fs[sup], xs[sup], ys[sup], weights=np.clip(cs[sup], 0.25, 1.0) ** 2,
                            ay_min=-0.25 * g_frame, ay_max=3.2 * g_frame, ax_max=0.85 * g_frame)
                        sxh, syh = _eval_parabola(model, fs[sup])
                        if float(np.max(np.hypot(xs[sup] - sxh, ys[sup] - syh))) <= tol_support:
                            px_h, py_h = _eval_parabola(model, fs[0])
                            dt_h = max(1.0, float(fs[1] - fs[0]))
                            err_h = math.hypot(float(xs[0] - px_h), float(ys[0] - py_h))
                            vx_beg = model["vx"] + model["ax"] * (float(fs[1]) - model["t0"])
                            dx_first = float(xs[1] - xs[0])
                            dy_dev = float(ys[0] - py_h)
                            lim_h = max(24.0, diag * 0.017) * (1.0 + 0.15 * (dt_h - 1.0))
                            is_rev = (dx_first * vx_beg < 0 and abs(dx_first) > tol_dx_rev)
                            is_dive = (dy_dev > max(22.0, diag * 0.015))
                            is_sky_jump = (dy_dev < -max(32.0, diag * 0.022)
                                           and not _near_table(xs[1], ys[1], max(45.0, diag * 0.03)))
                            if err_h > lim_h and (is_rev or is_dive or is_sky_jump):
                                cur_seg.pop(0)
                                n_removed_end += 1
                                dropped_end = True
                                changed = True

                if not dropped_end:
                    break

            # B) 段内 Leave-Block-Out 双侧支撑抛物线桥接检验 (严格要求左右两侧各 ≥2 个支撑点)
            m = len(cur_seg)
            if m < 5:
                break
            fs = np.array(cur_seg, dtype=np.float64)
            xs = np.array([main_track[k][0] for k in cur_seg], dtype=np.float64)
            ys = np.array([main_track[k][1] for k in cur_seg], dtype=np.float64)
            cs = np.array([main_track[k][2] for k in cur_seg], dtype=np.float64)

            candidates = []  # (score, start_idx, end_idx_excl)
            for w in (1, 2, 3):
                if m < w + 4:
                    continue
                for i in range(2, m - w - 1):
                    # 收集左侧紧邻支撑点 (2~4 个)
                    if fs[i] - fs[i - 1] > bridge_max_gap:
                        continue
                    pre_idx = [i - 1]
                    j = i - 1
                    while len(pre_idx) < 4 and j - 1 >= 0:
                        if fs[j] - fs[j - 1] > short_gap:
                            break
                        j -= 1
                        pre_idx.append(j)
                    if len(pre_idx) < 2:
                        continue
                    pre_idx.reverse()

                    # 收集右侧紧邻支撑点 (2~4 个)
                    r0 = i + w
                    if fs[r0] - fs[i + w - 1] > bridge_max_gap:
                        continue
                    if fs[r0] - fs[pre_idx[-1]] > bridge_max_gap + 2:
                        continue
                    post_idx = [r0]
                    j = r0
                    while len(post_idx) < 4 and j + 1 < m:
                        if fs[j + 1] - fs[j] > short_gap:
                            break
                        j += 1
                        post_idx.append(j)
                    if len(post_idx) < 2:
                        continue

                    sup_idx = pre_idx + post_idx
                    sf = fs[sup_idx]
                    sx = xs[sup_idx]
                    sy = ys[sup_idx]
                    sw = np.clip(cs[sup_idx], 0.25, 1.0) ** 2
                    model = _fit_constrained_parabola(
                        sf, sx, sy, weights=sw,
                        ay_min=-0.25 * g_frame, ay_max=3.2 * g_frame,
                        ax_max=0.85 * g_frame)
                    sxh, syh = _eval_parabola(model, sf)
                    err_s = np.hypot(sx - sxh, sy - syh)
                    sup_max = float(err_s.max())
                    sup_rms = float(np.sqrt(np.mean(err_s ** 2)))
                    if sup_max > tol_support:
                        continue

                    blk_slice = slice(i, i + w)
                    bxh, byh = _eval_parabola(model, fs[blk_slice])
                    err_b = np.hypot(xs[blk_slice] - bxh, ys[blk_slice] - byh)
                    eff_tol = tol_outlier
                    if w == 1:
                        dx1 = xs[i] - xs[i - 1]
                        dx2 = xs[i + 1] - xs[i]
                        if dx1 * dx2 < 0 and abs(xs[i] - bxh[0]) > tol_dx_rev:
                            eff_tol = max(12.0, tol_outlier * 0.72)
                    thresh = max(eff_tol, 3.0 * sup_rms)
                    if float(err_b.min()) > thresh:
                        sc = float(err_b.mean()) / (sup_max + 2.0)
                        candidates.append((sc, i, i + w))

            if candidates:
                candidates.sort(key=lambda item: item[0], reverse=True)
                to_drop = set()
                locked = set()
                for _sc, bi, bj in candidates:
                    if any(k in locked for k in range(max(0, bi - 1), min(m, bj + 1))):
                        continue
                    for k in range(bi, bj):
                        to_drop.add(k)
                    for k in range(max(0, bi - 2), min(m, bj + 2)):
                        locked.add(k)
                if to_drop:
                    n_removed_bridge += len(to_drop)
                    cur_seg = [cur_seg[k] for k in range(m) if k not in to_drop]
                    changed = True

            if not changed:
                break

        # 再次按短缺口 + 跨球串轨时空交汇检验切分, 剔除孤立残片及脱离主球台的邻台尾段
        if len(cur_seg) < 3:
            n_removed_orphan += len(cur_seg)
            continue
        sub_segs, sub_cur = [], [cur_seg[0]]
        for k in cur_seg[1:]:
            if k - sub_cur[-1] <= max_assoc_gap:
                sub_cur.append(k)
            else:
                sub_segs.append(sub_cur)
                sub_cur = [k]
        sub_segs.append(sub_cur)
        final_sub_segs = []
        for ss in sub_segs:
            final_sub_segs.extend(_split_switched_subsegs(ss))
        for ss in final_sub_segs:
            if len(ss) < 3:
                n_removed_orphan += len(ss)
                continue
            if quad is not None and neighbor_zones:
                # 切断后若某一段全程悬在背景/侧边邻台而从未靠近主球台面, 直接整段丢弃
                near_any = any(_near_table(main_track[k][0], main_track[k][1], max(50.0, 0.50 * mq_h))
                               for k in ss)
                nb_frac = (sum(1 for k in ss if _point_in_neighbor_zones(
                               main_track[k][0], main_track[k][1], neighbor_zones, quad)) / len(ss)
                           if neighbor_zones else 0.0)
                if (not near_any) or (nb_frac >= 0.45 and not any(
                        _near_table(main_track[k][0], main_track[k][1], max(18.0, 0.10 * mq_h)) for k in ss)):
                    n_removed_orphan += len(ss)
                    continue
            for k in ss:
                cleaned[k] = main_track[k]

    if debug:
        log(f"  ★ 抛物线离群净化: {len(main_track)} → {len(cleaned)} 帧 "
            f"(剔除桥接尖刺 {n_removed_bridge}, 首尾折钩 {n_removed_end}, 孤立残片 {n_removed_orphan})")
    return cleaned


# =====================================================================
#  4) 分段自由飞行抛物线平滑 + 物理弹道补帧
# =====================================================================
def _local_diff_velocity(frames, vals, idx, direction, span=3, max_step=2):
    """用 idx 一侧 (含 idx, 相邻间隔 <= max_step) 最多 span 个点做中值差分, 返回 px/帧。"""
    n = len(frames)
    js = [idx]
    j = idx
    for _ in range(span - 1):
        j += direction
        if not (0 <= j < n):
            break
        if abs(frames[js[-1]] - frames[j]) > max_step:
            break
        js.append(j)
    js.sort()
    if len(js) < 2:
        return None
    dv = []
    for a, b in zip(js, js[1:]):
        df = frames[b] - frames[a]
        if df > 0:
            dv.append((vals[b] - vals[a]) / df)
    return float(np.median(dv)) if dv else None


def _detect_arc_breakpoints(seg_f, seg_x, seg_y, g_frame, diag):
    """在连续检测段内识别物理接触断点 (击球折返 'hit' / 台面弹跳 'bounce')。
    返回 {idx: 'hit' | 'bounce'}。
    """
    m = len(seg_f)
    if m < 3:
        return {}
    raw_bps = []  # (idx, kind, strength)
    dvx_thresh = max(9.0, diag * 0.007)
    dvy_thresh = max(2.5, 1.6 * g_frame)
    for i in range(1, m - 1):
        vx_l = _local_diff_velocity(seg_f, seg_x, i, -1, span=3, max_step=3)
        vx_r = _local_diff_velocity(seg_f, seg_x, i, +1, span=3, max_step=3)
        vy_l = _local_diff_velocity(seg_f, seg_y, i, -1, span=3, max_step=3)
        vy_r = _local_diff_velocity(seg_f, seg_y, i, +1, span=3, max_step=3)

        if vx_l is not None and vx_r is not None:
            if (vx_l * vx_r < 0 and (abs(vx_l) > 1.5 or abs(vx_r) > 1.5)) or abs(vx_r - vx_l) > dvx_thresh:
                raw_bps.append((i, "hit", abs(vx_r - vx_l)))
                continue

        if vy_l is not None and vy_r is not None:
            is_y_peak = (seg_y[i] >= seg_y[i - 1] - 1.5 and seg_y[i] >= seg_y[i + 1] - 1.5)
            if is_y_peak and vy_l > 0.8 and vy_r < -0.8 and (vy_r - vy_l) < -dvy_thresh:
                raw_bps.append((i, "bounce", abs(vy_r - vy_l)))

    # 合并相邻 1 帧内的重复极值点, 取强度最大者
    bps = {}
    for idx, kind, strength in raw_bps:
        if (idx - 1) in bps:
            prev_kind, prev_str = bps[idx - 1]
            if strength > prev_str:
                del bps[idx - 1]
                bps[idx] = (kind, strength)
        else:
            bps[idx] = (kind, strength)
    return {k: v[0] for k, v in bps.items()}


def _smooth_segment_parabolic(seg_f, seg_x, seg_y, seg_c, bps, g_frame, fps, frame_w, frame_h):
    """在接触断点切分出的每一段自由飞行弧内执行带重力约束的抛物线平滑, 并严格钉住弹跳/击球顶点。"""
    m = len(seg_f)
    if m < 3:
        return seg_x.copy(), seg_y.copy()

    diag = math.hypot(frame_w, frame_h)
    sx = seg_x.copy()
    sy = seg_y.copy()
    # 构建自由飞行子弧区间列表 [(b0, b1), ...]:
    #   - 显式接触断点 idx 处左右两侧共享顶点: (..., idx) 与 (idx, ...)
    #   - 若缺口 (i, i+1) 内部发生了弹跳(下降→上升)或击球折返(vx 变号), 则从缺口两侧断开为 (..., i) 与 (i+1, ...),
    #     严禁跨弹跳/跨击球缺口强行拟合单条抛物线把两侧真实速度抹平!
    gap_splits = set()
    for i in range(m - 1):
        if seg_f[i + 1] - seg_f[i] >= 2:
            vx0 = _local_diff_velocity(seg_f, seg_x, i, -1, span=3, max_step=2)
            vx1 = _local_diff_velocity(seg_f, seg_x, i + 1, +1, span=3, max_step=2)
            vy0 = _local_diff_velocity(seg_f, seg_y, i, -1, span=3, max_step=2)
            vy1 = _local_diff_velocity(seg_f, seg_y, i + 1, +1, span=3, max_step=2)
            if (vx0 is not None and vx1 is not None and vx0 * vx1 < 0
                    and (abs(vx0) > 1.5 or abs(vx1) > 1.5)):
                gap_splits.add(i)
            elif vy0 is not None and vy1 is not None and vy0 > 1.0 and vy1 < -1.0:
                gap_splits.add(i)

    arc_ranges = []
    cur_start = 0
    for i in range(m - 1):
        if i in bps and i > cur_start:
            arc_ranges.append((cur_start, i))
            cur_start = i
        if i in gap_splits:
            if i >= cur_start:
                arc_ranges.append((cur_start, i))
            cur_start = i + 1
    if (m - 1) >= cur_start:
        arc_ranges.append((cur_start, m - 1))

    max_single_span = max(8, int(round(fps * 0.38)))
    hw_frames = max(4.0, fps * 0.16)
    max_dev_allow = max(20.0, diag * 0.014)

    for b0, b1 in arc_ranges:
        if b1 - b0 < 2:
            continue
        af = seg_f[b0:b1 + 1]
        ax_in = seg_x[b0:b1 + 1]
        ay_in = seg_y[b0:b1 + 1]
        aw = np.clip(seg_c[b0:b1 + 1], 0.25, 1.0) ** 2
        if b0 in bps or (b0 - 1) in gap_splits:
            aw[0] *= 4.0
        if b1 in bps or b1 in gap_splits:
            aw[-1] *= 4.0

        span_f = float(af[-1] - af[0])
        use_local = (span_f > max_single_span)
        if not use_local:
            model = _fit_constrained_parabola(
                af, ax_in, ay_in, weights=aw,
                ay_min=-0.18 * g_frame, ay_max=3.0 * g_frame, ax_max=0.75 * g_frame)
            xh, yh = _eval_parabola(model, af)
            if float(np.max(np.hypot(ax_in - xh, ay_in - yh))) <= max_dev_allow:
                sx[b0:b1 + 1] = xh
                sy[b0:b1 + 1] = yh
            else:
                use_local = True

        if use_local:
            for k in range(len(af)):
                dt = np.abs(af - af[k])
                mask = dt <= hw_frames
                if int(mask.sum()) < 3:
                    order = np.argsort(dt)[:min(5, len(af))]
                    mask = np.zeros(len(af), dtype=bool)
                    mask[order] = True
                u = np.clip(dt[mask] / ( float(dt[mask].max()) + 1.0 ), 0.0, 0.999)
                tricube = (1.0 - u ** 3) ** 3
                wk = aw[mask] * tricube
                model = _fit_constrained_parabola(
                    af[mask], ax_in[mask], ay_in[mask], weights=wk,
                    ay_min=-0.18 * g_frame, ay_max=3.0 * g_frame, ax_max=0.75 * g_frame)
                xk, yk = _eval_parabola(model, af[k])
                if math.hypot(float(ax_in[k] - xk), float(ay_in[k] - yk)) <= max_dev_allow:
                    sx[b0 + k] = float(xk)
                    sy[b0 + k] = float(yk)

    # 钉住真实接触断点, 确保台面弹跳极值不被削平而漏触发落点事件
    for idx, kind in bps.items():
        sx[idx] = seg_x[idx]
        sy[idx] = seg_y[idx]
        if kind == "bounce" and 0 < idx < m - 1:
            floor_y = max(sy[idx - 1], sy[idx + 1]) + 0.25
            if sy[idx] < floor_y:
                sy[idx] = max(seg_y[idx], floor_y)

    sx = np.clip(sx, 0.0, frame_w - 1.0)
    sy = np.clip(sy, 0.0, frame_h - 1.0)
    return sx, sy


def _ballistic_fill_gap(seg_f, seg_x, seg_y, i, frame_w, frame_h,
                        g_frame=0.5, table_geo=None, bps=None):
    """缺口 (seg_f[i], seg_f[i+1]) 的物理弹道插值:
      1) 跨击球反向缺口 (D>=3 且两侧 vx 异号): 拒绝用直线硬连以免产生跨空折线, 返回空列表留白。
      2) 缺口内含单次台面弹跳 (左侧下降 vy0>0、右侧上升 vy1<0): 闭式求解精确弹跳时刻 τ_b,
         拼接落地前/弹起后两段重力抛物线 (消除旧版弹跳缺口退化为悬空水平弦的问题)。
      3) 常规自由飞行缺口: x 走弦, y 走端点钉死且重力加速度有界的抛物线
         a ∈ [0.20·g_frame, 2.8·g_frame] (无实测速度时采用标定重力 g_frame), 彻底杜绝反重力直弦与失控过冲。
    返回 (pts, mode, contact): mode ∈ {"ballistic", "bounce_2arc", "skipped"};
      contact 仅 bounce_2arc 有效, 为 {frame, x, y} 的台面接触点。
    """
    f0, f1 = int(seg_f[i]), int(seg_f[i + 1])
    x0, y0 = float(seg_x[i]), float(seg_y[i])
    x1, y1 = float(seg_x[i + 1]), float(seg_y[i + 1])
    D = float(f1 - f0)
    if D <= 1:
        return [], "skipped", None

    bps = bps or {}
    # 若 i 是断点, 左侧不再跨越 i 向前取速度; 若 i+1 是断点, 右侧同理
    vx0 = None if i in bps else _local_diff_velocity(seg_f, seg_x, i, -1, span=3, max_step=2)
    vx1 = None if (i + 1) in bps else _local_diff_velocity(seg_f, seg_x, i + 1, +1, span=3, max_step=2)
    vy0 = None if i in bps else _local_diff_velocity(seg_f, seg_y, i, -1, span=3, max_step=2)
    vy1 = None if (i + 1) in bps else _local_diff_velocity(seg_f, seg_y, i + 1, +1, span=3, max_step=2)

    # 1) 缺口内发生球拍击球横向折返: D>=3 时不硬连斜弦
    if D >= 3:
        dx_gap = x1 - x0
        if vx0 is not None and vx1 is not None and vx0 * vx1 < 0 and (abs(vx0) > 2.0 or abs(vx1) > 2.0):
            return [], "skipped", None
        if vx0 is not None and abs(vx0) > 4.0 and dx_gap * vx0 < 0 and abs(dx_gap) > 10.0:
            return [], "skipped", None
        if vx1 is not None and abs(vx1) > 4.0 and dx_gap * vx1 < 0 and abs(dx_gap) > 10.0:
            return [], "skipped", None

    # 2) 缺口内含单次台面弹跳 (下降 -> 弹起): 双段重力抛物线闭式重建
    if vy0 is not None and vy1 is not None and vy0 > 1.5 and vy1 < -1.5:
        denom = vy0 - vy1 + g_frame * D
        if denom > 1e-6:
            tau_b = ((y1 - y0) - vy1 * D + 0.5 * g_frame * D * D) / denom
            if 0.4 <= tau_b <= (D - 0.4):
                xb = x0 + (x1 - x0) * (tau_b / D)
                yb = y0 + vy0 * tau_b + 0.5 * g_frame * tau_b * tau_b
                quad = table_geo.get("quad") if table_geo else None
                diag = math.hypot(frame_w, frame_h)
                near_tbl = (True if quad is None else
                            cv2.pointPolygonTest(quad.reshape(-1, 1, 2),
                                                 (float(xb), float(yb)), True) >= -max(60.0, diag * 0.04))
                if yb > max(y0, y1) and yb < frame_h and near_tbl:
                    vy0_in = (yb - y0 - 0.5 * g_frame * tau_b * tau_b) / tau_b
                    d2 = D - tau_b
                    vy_out = (y1 - yb - 0.5 * g_frame * d2 * d2) / d2
                    pts = []
                    for f in range(f0 + 1, f1):
                        t = float(f - f0)
                        xi = x0 + (x1 - x0) * (t / D)
                        if t <= tau_b:
                            yi = y0 + vy0_in * t + 0.5 * g_frame * t * t
                        else:
                            u = t - tau_b
                            yi = yb + vy_out * u + 0.5 * g_frame * u * u
                        pts.append([_clamp(xi, 0, frame_w - 1), _clamp(yi, 0, frame_h - 1)])
                    return pts, "bounce_2arc", {
                        "frame": int(round(f0 + tau_b)),
                        "x": float(xb), "y": float(yb),
                    }
        if D >= 4:
            return [], "skipped", None

    # 3) 常规同弧自由飞行缺口: 端点钉死 + 有界物理重力
    a_cands = []
    if vy0 is not None:
        a_cands.append(2.0 * (y1 - y0 - vy0 * D) / (D * D))
    if vy1 is not None:
        a_cands.append(2.0 * (y0 - y1 + vy1 * D) / (D * D))
    if a_cands:
        a_raw = sum(a_cands) / len(a_cands)
        if not math.isfinite(a_raw):
            return [], "skipped", None
        # 若跨缺口需要强反重力向上加速(且未通过上方台面弹跳双弧检验, 如从前景落网球跳到高处背景台球), 拒绝硬连直线!
        if D >= 2 and a_raw < -0.65 * g_frame:
            return [], "skipped", None
        a = _clamp(a_raw, 0.20 * g_frame, 2.8 * g_frame)
    else:
        a = g_frame
    vy0_eff = (y1 - y0 - 0.5 * a * D * D) / D

    pts = []
    for f in range(f0 + 1, f1):
        t = float(f - f0)
        xi = x0 + (x1 - x0) * t / D
        yi = y0 + vy0_eff * t + 0.5 * a * t * t
        pts.append([_clamp(xi, 0, frame_w - 1), _clamp(yi, 0, frame_h - 1)])
    return pts, "ballistic", None


def interpolate_track(main_track, fps, frame_w, frame_h, debug=False,
                      table_geo=None, g_frame=None, smooth=True):
    if not main_track:
        # 注意: 调用方是 `filled, bounce_hints = interpolate_track(...)`，
        # 空轨迹时必须返回二元组，否则短片段/无球片段会 ValueError 崩掉
        return {}, []
    if g_frame is None:
        g_frame, _ = estimate_gravity_px_per_frame2(
            table_geo, main_track, fps, frame_w, frame_h, debug=False)
    diag = math.hypot(frame_w, frame_h)
    keys = sorted(main_track.keys())
    # 补帧视野: 只补 ≤0.3s 的缺口; 更长的缺口物理上无法可靠恢复, 直接留空
    max_gap = max(1, int(fps * 0.3))
    segments = []
    cur = [keys[0]]
    for k in keys[1:]:
        if k - cur[-1] <= max_gap:
            cur.append(k)
        else:
            segments.append(cur)
            cur = [k]
    segments.append(cur)

    filled = {}
    bounce_hints = []
    n_ballistic = n_bounce = n_skipped = 0
    for seg in segments:
        if len(seg) == 1:
            k = seg[0]
            filled[k] = (float(main_track[k][0]), float(main_track[k][1]), False)
            continue
        seg_f = np.array(seg, dtype=np.float64)
        seg_x = np.array([main_track[k][0] for k in seg], dtype=np.float64)
        seg_y = np.array([main_track[k][1] for k in seg], dtype=np.float64)
        seg_c = np.array([main_track[k][2] if len(main_track[k]) > 2 else 0.8 for k in seg],
                         dtype=np.float64)

        bps = _detect_arc_breakpoints(seg_f, seg_x, seg_y, g_frame, diag)
        if smooth:
            seg_x, seg_y = _smooth_segment_parabolic(
                seg_f, seg_x, seg_y, seg_c, bps, g_frame, fps, frame_w, frame_h)

        for idx_k, k in enumerate(seg):
            filled[k] = (float(seg_x[idx_k]), float(seg_y[idx_k]), False)

        for i in range(len(seg) - 1):
            gs, ge = seg[i], seg[i + 1]
            if ge - gs <= 1:
                continue
            pts, mode, contact = _ballistic_fill_gap(
                seg_f, seg_x, seg_y, i, frame_w, frame_h,
                g_frame=g_frame, table_geo=table_geo, bps=bps)
            if mode == "ballistic":
                n_ballistic += 1
            elif mode == "bounce_2arc":
                n_bounce += 1
                if contact is not None:
                    bounce_hints.append(contact)
            else:
                n_skipped += 1
                continue
            for k, (xi, yi) in zip(range(gs + 1, ge), pts):
                filled[k] = (xi, yi, True)
    if debug:
        n_interp = sum(1 for v in filled.values() if v[2])
        log(f"  补帧+分段抛物线平滑(smooth={smooth}): 原始 {len(main_track)} 帧 -> 填充后 {len(filled)} 帧 "
            f"(插值 {n_interp}; 弹道缺口 {n_ballistic}, 弹跳双弧缺口 {n_bounce}, "
            f"台面接触提示 {len(bounce_hints)}, 跨反向留白 {n_skipped})")
    return filled, bounce_hints


# =====================================================================
#  4b) 3D 相机标定 + 物理弹道弧段测速 & 逐帧球速表
# =====================================================================
def calibrate_camera_from_table(table_geo, frame_w, frame_h):
    """由标准乒乓球台 4 角点 (Z=0) 反解 3D 相机投影矩阵 P = K[R|t]。"""
    if table_geo is None or table_geo.get("far_left") is None:
        return None
    cache = table_geo.get("_cam_3d_cache")
    if cache is not None and cache.get("size") == (int(frame_w), int(frame_h)):
        return cache.get("cal")
    if int(frame_w) <= 0 or int(frame_h) <= 0:
        return None

    obj = np.array([
        [0.0, 0.0, 0.0],
        [TABLE_WID_M, 0.0, 0.0],
        [TABLE_WID_M, TABLE_LEN_M, 0.0],
        [0.0, TABLE_LEN_M, 0.0],
    ], dtype=np.float64)
    img = np.array([
        table_geo["far_left"],
        table_geo["far_right"],
        table_geo["near_right"],
        table_geo["near_left"],
    ], dtype=np.float64)
    w, h = float(frame_w), float(frame_h)
    cx, cy = w * 0.5, h * 0.5
    diag = math.hypot(w, h)

    net_mid = None
    if table_geo.get("net_line") is not None:
        nl = table_geo["net_line"]
        net_mid = np.array([0.5 * (nl[0][0] + nl[1][0]),
                            0.5 * (nl[0][1] + nl[1][1])], dtype=np.float64)

    mid_0 = np.array([TABLE_WID_M * 0.5, TABLE_LEN_M * 0.5, 0.0], dtype=np.float64)
    mid_z = np.array([TABLE_WID_M * 0.5, TABLE_LEN_M * 0.5, 0.5], dtype=np.float64)
    obj_h = np.hstack([obj, np.ones((4, 1), dtype=np.float64)]).T

    def _eval_f(f):
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        try:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return None
        if not ok or not rvecs:
            return None
        best_loc = None
        for rv, tv in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(rv)
            t = np.asarray(tv, dtype=np.float64).reshape(3)
            p0 = K @ (R @ mid_0 + t)
            if p0[2] <= 0.1:
                continue
            p0 = p0 / p0[2]
            pz = K @ (R @ mid_z + t)
            if pz[2] <= 0.1:
                continue
            pz = pz / pz[2]
            R_use = R.copy()
            # 统一 +Z 轴指向台面正上方 (图像 y 减小)
            if pz[1] > p0[1]:
                R_use[:, 2] = -R_use[:, 2]
                pz = K @ (R_use @ mid_z + t)
                if pz[2] <= 0.1:
                    continue
                pz = pz / pz[2]
                if pz[1] > p0[1]:
                    continue
            cam_pos = -R_use.T @ t
            if cam_pos[2] < 0.08 or not (1.2 < float(np.linalg.norm(cam_pos)) < 60.0):
                continue
            P = K @ np.hstack([R_use, t.reshape(3, 1)])
            proj = (P @ obj_h).T
            if (proj[:, 2] <= 0.1).any():
                continue
            proj_xy = proj[:, :2] / proj[:, 2:3]
            reproj = float(np.sqrt(np.mean(np.sum((proj_xy - img) ** 2, axis=1))))
            net_err = 0.0
            if net_mid is not None:
                pn = P @ np.array([TABLE_WID_M * 0.5, TABLE_LEN_M * 0.5, 0.0, 1.0], dtype=np.float64)
                if pn[2] > 0.1:
                    pn_xy = pn[:2] / pn[2]
                    net_err = float(np.linalg.norm(pn_xy - net_mid))
            f_prior = 1.5 * abs(math.log(f / (0.95 * w)))
            loss = reproj + 0.05 * net_err + f_prior
            if best_loc is None or loss < best_loc[0]:
                best_loc = (loss, {
                    "P": P, "K": K, "R": R_use, "t": t,
                    "f": float(f), "reproj": reproj, "cam_pos": cam_pos,
                })
        return best_loc

    best = None
    for f in np.geomspace(0.55 * w, 2.5 * w, 35):
        cand = _eval_f(float(f))
        if cand is not None and (best is None or cand[0] < best[0]):
            best = cand
    if best is not None:
        f0 = best[1]["f"]
        for f in np.linspace(max(0.45 * w, 0.88 * f0), min(3.0 * w, 1.12 * f0), 11):
            cand = _eval_f(float(f))
            if cand is not None and cand[0] < best[0]:
                best = cand

    cal = None
    if best is not None and best[1]["reproj"] <= max(18.0, diag * 0.012):
        cal = best[1]
    table_geo["_cam_3d_cache"] = {"size": (int(frame_w), int(frame_h)), "cal": cal}
    return cal


def _trim_to_single_arc(pts_fxyi, direction=-1, max_gap=4):
    """从锚点沿指定方向截取纯净自由飞行单弧, 遇水平折返或另一弹跳谷底即截断。"""
    if len(pts_fxyi) < 4:
        return pts_fxyi
    seq = list(reversed(pts_fxyi)) if direction == -1 else list(pts_fxyi)
    kept = [seq[0]]
    ref_vx = None
    for i in range(1, len(seq)):
        f_prev, x_prev, y_prev, _ = seq[i - 1]
        f_cur, x_cur, y_cur, _ = seq[i]
        df = abs(f_cur - f_prev)
        if df <= 0 or df > max_gap:
            break
        vx = (x_cur - x_prev) / df
        if len(kept) >= 3 and ref_vx is None:
            dx_tot = seq[i][1] - seq[0][1]
            if abs(dx_tot) > 12.0:
                ref_vx = 1.0 if dx_tot > 0 else -1.0
        if ref_vx is not None and vx * ref_vx < -3.0 and len(kept) >= 4:
            break
        if len(kept) >= 3:
            dy_prev = seq[i - 1][2] - seq[i - 2][2]
            dy_cur = y_cur - y_prev
            if dy_prev > 2.0 and dy_cur < -2.0:
                break
        kept.append(seq[i])
    if direction == -1:
        kept.reverse()
    return kept


def _fit_3d_parabolic_arc(P, pts_fxyi, f_anchor, xy_anchor_m, fps, diag, s_px_m, g=9.81):
    """以台面触点 (Xa, Ya, 0) 为锚点做 3D 重力抛物线最小二乘反演 (弧段平均速度口径)。"""
    if len(pts_fxyi) < 4 or fps <= 0:
        return None
    dts = [(p[0] - f_anchor) / fps for p in pts_fxyi]
    dur = max(dts) - min(dts)
    if dur < 0.095:
        return None
    n_real = sum(1 for p in pts_fxyi if not p[3])
    if n_real < 3:
        return None
    px_span = math.hypot(pts_fxyi[-1][1] - pts_fxyi[0][1],
                         pts_fxyi[-1][2] - pts_fxyi[0][2])
    if px_span < 16.0:
        return None

    Xa, Ya = float(xy_anchor_m[0]), float(xy_anchor_m[1])
    p1, p2, p3 = P[0], P[1], P[2]
    X_a = np.array([Xa, Ya, 0.0, 1.0], dtype=np.float64)
    w_a = float(np.dot(p3, X_a))
    if w_a <= 0.1:
        return None

    base_w = np.array([0.45 if p[3] else 1.0 for p in pts_fxyi], dtype=np.float64)
    weights = base_w.copy()
    w_depths = np.full(len(pts_fxyi), w_a, dtype=np.float64)

    vx = vy = vz = 0.0
    A = None
    errs = None
    for it in range(2):
        A_rows, b_rows = [], []
        for idx, ((_, u, v, _), dt) in enumerate(zip(pts_fxyi, dts)):
            inv_d = 1.0 / max(0.1, float(w_depths[idx]))
            sw = math.sqrt(max(1e-4, float(weights[idx]))) * inv_d
            base = np.array([Xa, Ya, -0.5 * g * dt * dt, 1.0], dtype=np.float64)
            c1 = p1 - float(u) * p3
            c2 = p2 - float(v) * p3
            A_rows.append(sw * dt * c1[:3])
            b_rows.append(-sw * float(np.dot(c1, base)))
            A_rows.append(sw * dt * c2[:3])
            b_rows.append(-sw * float(np.dot(c2, base)))
        A = np.asarray(A_rows, dtype=np.float64)
        b = np.asarray(b_rows, dtype=np.float64)
        try:
            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        except Exception:
            return None
        vx, vy, vz = float(sol[0]), float(sol[1]), float(sol[2])
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            return None
        errs = []
        new_depths = []
        for (_, u, v, _), dt in zip(pts_fxyi, dts):
            X = np.array([Xa + vx * dt, Ya + vy * dt,
                          vz * dt - 0.5 * g * dt * dt, 1.0], dtype=np.float64)
            pr = P @ X
            if pr[2] <= 0.1:
                return None
            new_depths.append(float(pr[2]))
            errs.append(math.hypot(float(pr[0] / pr[2]) - float(u),
                                   float(pr[1] / pr[2]) - float(v)))
        w_depths = np.asarray(new_depths, dtype=np.float64)
        errs_arr = np.asarray(errs, dtype=np.float64)
        if it == 0:
            med_e = max(2.5, float(np.median(errs_arr)))
            delta = 2.0 * med_e
            huber = np.where(errs_arr <= delta, 1.0, delta / np.maximum(errs_arr, 1e-6))
            weights = base_w * huber

    real_errs = [e for e, p in zip(errs, pts_fxyi) if not p[3]]
    rms = float(np.sqrt(np.mean(np.square(real_errs)))) if real_errs else float(np.sqrt(np.mean(np.square(errs))))
    if rms > max(8.0, diag * 0.004):
        return None

    ATA = A.T @ A
    try:
        cov = np.linalg.inv(ATA)
        sigma_v_mps = math.sqrt(max(0.0, float(np.trace(cov))))
    except np.linalg.LinAlgError:
        return None
    if sigma_v_mps > 2.8:
        return None

    dt_other = min(dts) if abs(min(dts)) >= abs(max(dts)) else max(dts)
    xo = Xa + vx * dt_other
    yo = Ya + vy * dt_other
    zo = vz * dt_other - 0.5 * g * dt_other * dt_other
    z_max = max(vz * dt - 0.5 * g * dt * dt for dt in dts)
    if not (-2.5 <= xo <= TABLE_WID_M + 2.5 and -3.8 <= yo <= TABLE_LEN_M + 3.8):
        return None
    if not (-0.08 <= zo <= 2.2 and -0.02 <= z_max <= 2.4):
        return None

    dt0, dt1 = min(dts), max(dts)
    ts = np.linspace(dt0, dt1, 5)
    v_avg = float(np.mean([math.sqrt(vx * vx + vy * vy + (vz - g * t) ** 2) for t in ts])) * 3.6
    v_2d_kmh = (px_span / dur) / max(float(s_px_m), 1.0) * 3.6
    if not (3.0 <= v_avg <= 145.0) or v_avg > max(35.0, 5.5 * v_2d_kmh):
        return None
    return {
        "v_avg": v_avg,
        "rms": rms,
        "z_max": z_max,
        "start_f": int(pts_fxyi[0][0]),
        "end_f": int(pts_fxyi[-1][0]),
    }


def estimate_3d_arc_speeds(filled_track, events, table_geo, fps, frame_w, frame_h,
                           smoothed_px_s=None, debug=False):
    """统一基于 3D 重力抛物线弧段反演计算事件与逐帧弧段均速, 并做平滑像素兜底。"""
    arc_kmh_by_frame = {}
    if not filled_track or fps <= 0:
        return arc_kmh_by_frame
    diag = math.hypot(frame_w, frame_h)
    s_px_m = _estimate_table_px_per_m(table_geo, diag)
    cam3d = calibrate_camera_from_table(table_geo, frame_w, frame_h)

    ev_list = list(events or [])
    bnc_and_hit = sorted(
        [e for e in ev_list if e.get("type") in ("bounce", "hit")],
        key=lambda e: int(e["frame"]),
    )

    n_bnc_total = 0
    n_arc_in = 0
    n_arc_out = 0
    max_collect_gap = max(3, int(round(fps * 0.08)))
    pair_hit_win = max(2, int(round(fps * 0.90)))
    win_in = int(round(fps * 0.75))
    win_out = int(round(fps * 0.65))

    if cam3d is not None:
        P = cam3d["P"]
        for idx, ev in enumerate(bnc_and_hit):
            if ev.get("type") != "bounce" or ev.get("table_xy") is None:
                continue
            n_bnc_total += 1
            f_b = int(ev["frame"])
            xy_m = (float(ev["table_xy"][0]) / 1000.0, float(ev["table_xy"][1]) / 1000.0)

            # L1 来球段: 从落点往前回溯至上一击球/弹跳
            prev_ev = bnc_and_hit[idx - 1] if idx > 0 else None
            if prev_ev is None:
                f_bound = f_b - win_in
            elif prev_ev.get("type") == "hit":
                f_bound = max(int(prev_ev["frame"]), f_b - win_in)
            else:
                f_bound = max(int(prev_ev["frame"]) + 1, f_b - win_in)

            pts_in = []
            f_cur = f_b
            while f_cur >= f_bound:
                if f_cur in filled_track:
                    x, y, is_i = filled_track[f_cur]
                    pts_in.append((f_cur, float(x), float(y), bool(is_i)))
                elif pts_in and (pts_in[-1][0] - f_cur) > max_collect_gap:
                    break
                f_cur -= 1
            pts_in.reverse()
            pts_in = _trim_to_single_arc(pts_in, direction=-1, max_gap=max_collect_gap)
            res_in = _fit_3d_parabolic_arc(P, pts_in, f_b, xy_m, fps, diag, s_px_m)
            if res_in is not None:
                n_arc_in += 1
                v_in = res_in["v_avg"]
                ev["speed_kmh"] = v_in
                ev["speed_src"] = "3d_arc"
                for f_k in filled_track:
                    if res_in["start_f"] <= f_k <= res_in["end_f"]:
                        arc_kmh_by_frame[f_k] = v_in
                if prev_ev is not None and prev_ev.get("type") == "hit":
                    if 0 < (f_b - int(prev_ev["frame"])) <= pair_hit_win:
                        prev_ev["speed_kmh"] = v_in
                        prev_ev["speed_src"] = "3d_arc"

            # L1 弹起段: 从落点往后追溯至下一击球/弹跳
            next_ev = bnc_and_hit[idx + 1] if idx + 1 < len(bnc_and_hit) else None
            if next_ev is None:
                f_next_bound = f_b + win_out
            elif next_ev.get("type") == "hit":
                f_next_bound = min(int(next_ev["frame"]), f_b + win_out)
            else:
                f_next_bound = min(int(next_ev["frame"]) - 1, f_b + win_out)

            pts_out = []
            f_cur = f_b
            while f_cur <= f_next_bound:
                if f_cur in filled_track:
                    x, y, is_i = filled_track[f_cur]
                    pts_out.append((f_cur, float(x), float(y), bool(is_i)))
                elif pts_out and (f_cur - pts_out[-1][0]) > max_collect_gap:
                    break
                f_cur += 1
            pts_out = _trim_to_single_arc(pts_out, direction=+1, max_gap=max_collect_gap)
            res_out = _fit_3d_parabolic_arc(P, pts_out, f_b, xy_m, fps, diag, s_px_m)
            if res_out is not None:
                n_arc_out += 1
                v_out = res_out["v_avg"]
                for f_k in filled_track:
                    if res_out["start_f"] <= f_k <= res_out["end_f"] and f_k not in arc_kmh_by_frame:
                        arc_kmh_by_frame[f_k] = v_out
                if ev.get("speed_kmh") is None:
                    ev["speed_kmh"] = v_out
                    ev["speed_src"] = "3d_arc_out"

    # L3 安全平滑兜底: 不再走会爆炸的 img_to_table 单应逐帧差分
    n_fb = 0
    if smoothed_px_s and s_px_m > 1.0:
        win_fb = max(2, int(round(fps * 0.18)))
        for ev in ev_list:
            etype = ev.get("type")
            if etype not in ("bounce", "bounce_out", "hit") or ev.get("speed_kmh") is not None:
                continue
            ef = int(ev["frame"])
            if etype == "hit":
                f_rng = range(ef + 1, ef + win_fb + 1)
            else:
                f_rng = range(ef - win_fb, ef)
            vals = [smoothed_px_s[fq] for fq in f_rng if fq in smoothed_px_s]
            if not vals and ef in smoothed_px_s:
                vals = [smoothed_px_s[ef]]
            if vals:
                med_px = float(np.median(vals))
                v_fb = med_px / s_px_m * 3.6
                if 3.0 <= v_fb <= 125.0:
                    ev["speed_kmh"] = v_fb
                    ev["speed_src"] = "px_fallback"
                    n_fb += 1

    if debug:
        all_v = sorted(float(e["speed_kmh"]) for e in ev_list
                       if e.get("type") in ("bounce", "hit") and e.get("speed_kmh") is not None)
        p50_v = all_v[len(all_v) // 2] if all_v else 0.0
        p90_v = all_v[min(len(all_v) - 1, int(len(all_v) * 0.9))] if all_v else 0.0
        reproj_s = f"{cam3d['reproj']:.2f}px" if cam3d is not None else "N/A"
        log(f"   3D弹道测速: 相机重投影={reproj_s}, 来球3D弧={n_arc_in}/{n_bnc_total}, "
            f"弹起3D弧={n_arc_out}, 像素兜底={n_fb}, 事件速度 p50={p50_v:.1f} p90={p90_v:.1f} km/h")
    return arc_kmh_by_frame


def compute_ball_speed_table(filled_track, table_geo, fps, frame_w, frame_h,
                             events=None, debug=False):
    if not filled_track or fps <= 0:
        return {}, (1.0, 1.0)
    keys = sorted(filled_track.keys())
    raw_px = {}
    for i in range(1, len(keys)):
        f0, f1 = keys[i - 1], keys[i]
        df = f1 - f0
        if df <= 0 or df > int(fps * 0.4) + 2:
            continue
        x0, y0, _ = filled_track[f0]
        x1, y1, _ = filled_track[f1]
        raw_px[f1] = math.hypot(x1 - x0, y1 - y0) / (df / fps)
    if not raw_px:
        return {}, (1.0, 1.0)
    vals = sorted(raw_px.values())
    p50 = vals[len(vals) // 2]
    p95 = max(vals[min(len(vals) - 1, int(len(vals) * 0.95))], p50 * 1.5, 1.0)
    smoothed = {}
    win = max(1, int(fps * 0.08))
    for i, f in enumerate(keys):
        acc = [raw_px[keys[j]] for j in range(max(0, i - win), min(len(keys), i + win + 1))
               if keys[j] in raw_px]
        if acc:
            smoothed[f] = sum(acc) / len(acc)

    arc_kmh = (
        estimate_3d_arc_speeds(
            filled_track, events, table_geo, fps, frame_w, frame_h,
            smoothed_px_s=smoothed, debug=debug)
        if events is not None else {}
    )
    s_px_m = _estimate_table_px_per_m(table_geo, math.hypot(frame_w, frame_h))

    table = {}
    for f in keys:
        px_s = smoothed.get(f, raw_px.get(f))
        if px_s is None:
            continue
        norm = _clamp((px_s - p50 * 0.4) / (p95 - p50 * 0.4 + 1e-6), 0.0, 1.0)
        kmh = arc_kmh.get(f)
        if kmh is None and s_px_m > 1.0:
            v_fb = px_s / s_px_m * 3.6
            if 3.0 <= v_fb <= 125.0:
                kmh = v_fb
        table[f] = {"px_s": px_s, "kmh": kmh, "norm": norm}
    return table, (p50, p95)


# =====================================================================
#  5) 回合检测 + 落点/击球事件
# =====================================================================
class RallyState(Enum):
    IDLE = auto()
    IN_PLAY = auto()


def _finalize_rally(rally_periods, current_rally, end_reason, rally_min_duration):
    rally_duration = current_rally["end"] - current_rally["start"]
    if not (current_rally.get("crossed_net", False) and rally_duration >= float(rally_min_duration)):
        return False
    # 过网开回合必须有一次实际落点确认, 否则大概率是捡球/滚球, 直接丢弃
    if (current_rally.get("start_reason") == "net"
            and not current_rally.get("bounce_seen", False)):
        return False
    rally_periods.append({
        "rally_no": len(rally_periods) + 1,     # 1-based, 与日志/片段对照一致
        "start_frame": current_rally["start_frame"],
        "end_frame": current_rally["end_frame"],
        "duration": round(rally_duration, 2),
        "start_reason": current_rally.get("start_reason", "unknown"),
        "ended_reason": end_reason,
        "last_hit": current_rally.get("last_hit"),
        "first_hit": current_rally.get("first_hit"),
        "bounces": list(current_rally.get("bounces") or []),
        "bounce_floor": current_rally.get("bounce_floor"),
        "end_ball_side": current_rally.get("end_ball_side"),
    })
    return True


def _opposite_side(side):
    if side == "FAR":
        return "NEAR"
    if side == "NEAR":
        return "FAR"
    return None


# 同一半台连续落点达到该次数 → 判该半台漏接 (回合结束 + 该分归属对手)。
# 历史日志/结束原因里的字符串仍叫 "same_half_double"，这里只统一次数。
SAME_HALF_END_COUNT = 3


def infer_point_winner(rally):
    """根据最后一拍 / 最后一跳 / 结束时球的位置推断得分方 (FAR/NEAR)。

    规则参考乒乓球:
      - 发球必须先落发球方半台, 再落接发方半台;
      - 非发球回合, 球必须落到对方半台; 落到自己半台 = 失误;
      - 球合法落台后对手没有还击 → 击球方得分;
      - 没有合法落台 (出界/下网) → 击球方失分。
    识别错误兼容: 只信任 high/medium 置信度的最后一拍; 落点区分 strict/edge;
    无法判断时返回 winner_side=None, 不计分。
    """
    reason = rally.get("ended_reason")
    unknown = {"winner_side": None, "loser_side": None,
               "point_reason": reason or "unknown", "confidence": "none"}
    if reason in ("camera_cut_closeup", "video_end", "gap_split", "strong_serve",
                  "ball_near_player"):
        return unknown

    last_hit = rally.get("last_hit") or {}
    first_hit = rally.get("first_hit") or {}
    floor = int(rally.get("bounce_floor") if rally.get("bounce_floor") is not None else -10 ** 9)
    bounces = [b for b in (rally.get("bounces") or [])
               if b.get("half") in ("FAR", "NEAR")
               and int(b.get("frame", -1)) >= floor]
    end_side = rally.get("end_ball_side")
    h_side = last_hit.get("hit_side")
    h_conf = last_hit.get("hit_conf")

    # 没有可信的最后一拍: 只能用同半台连续落点兜底 (接球方没接到)
    if h_side not in ("FAR", "NEAR") or h_conf not in ("high", "medium"):
        tail = bounces[-SAME_HALF_END_COUNT:]
        fail_side = tail[-1].get("half") if tail else None
        if (len(tail) >= SAME_HALF_END_COUNT
                and fail_side in ("FAR", "NEAR")
                and all(b.get("half") == fail_side for b in tail)):
            strict = all(b.get("adopted") == "strict" for b in tail)
            return {"winner_side": _opposite_side(fail_side),
                    "loser_side": fail_side,
                    "point_reason": "double_bounce_no_hit",
                    "confidence": "medium" if strict else "low"}
        return unknown

    h_frame = int(last_hit.get("frame", -1))
    post = [b for b in bounces if int(b.get("frame", -1)) > h_frame]
    first_hit_frame = int(first_hit.get("frame", -1))
    first_bounce_frame = int(bounces[0].get("frame", -1)) if bounces else -1
    # 发球击球必须发生在回合第一跳之前; 否则只是接发/还击
    serve_like = (first_hit_frame == h_frame and first_bounce_frame > 0
                  and h_frame <= first_bounce_frame + 1)

    if reason == "out_first_landing":
        return {"winner_side": _opposite_side(h_side), "loser_side": h_side,
                "point_reason": "hit_out_first_landing",
                "confidence": "high" if h_conf == "high" else "medium"}

    if serve_like:
        # 发球第一跳允许落在自己半台, 先去掉这一跳再按普通回合判断
        post_serve = post[1:] if post and post[0].get("half") == h_side else post
        first_s = post_serve[0] if post_serve else None
        if (first_s is not None and first_s.get("half") != h_side
                and first_s.get("adopted") in ("strict", "edge")):
            return {"winner_side": h_side, "loser_side": _opposite_side(h_side),
                    "point_reason": "receiver_missed_serve",
                    "confidence": "medium"}
        # 发球后连续两跳都在自己半台 = 发球失误
        if (len(post_serve) >= 2
                and post_serve[0].get("half") == h_side
                and post_serve[1].get("half") == h_side):
            return {"winner_side": _opposite_side(h_side), "loser_side": h_side,
                    "point_reason": "serve_fault", "confidence": "medium"}
        if end_side == h_side:
            return {"winner_side": _opposite_side(h_side), "loser_side": h_side,
                    "point_reason": "serve_fault", "confidence": "medium"}
        if end_side in ("FAR", "NEAR") and end_side != h_side:
            # 球已过网但没有检测到第二跳: 可能漏检, 低置信度判发球方得分
            return {"winner_side": h_side, "loser_side": _opposite_side(h_side),
                    "point_reason": "receiver_missed_serve_no_bounce",
                    "confidence": "low"}
        return unknown

    # 普通还击: 只有击球后的第一次落点回到自己半台才是失误
    first_b = post[0] if post else None
    if first_b is not None and first_b.get("half") == h_side:
        return {"winner_side": _opposite_side(h_side), "loser_side": h_side,
                "point_reason": "own_side_bounce",
                "confidence": "high" if h_conf == "high" else "medium"}

    # 合法落到对方半台且之后没有新的击球 (last_hit 已是最新一拍) → 对手没接到
    good = [b for b in post
            if b.get("half") != h_side and b.get("adopted") in ("strict", "edge")]
    if good:
        strict = any(b.get("adopted") == "strict" for b in good)
        return {"winner_side": h_side, "loser_side": _opposite_side(h_side),
                "point_reason": "receiver_missed",
                "confidence": "high" if strict and h_conf == "high" else "medium"}

    # 没有检测到合法落点: 结合结束时球的位置判断是否已过网
    if end_side in ("FAR", "NEAR"):
        if end_side != h_side:
            return {"winner_side": h_side, "loser_side": _opposite_side(h_side),
                    "point_reason": "receiver_missed_no_bounce",
                    "confidence": "medium" if h_conf == "high" else "low"}
        return {"winner_side": _opposite_side(h_side), "loser_side": h_side,
                "point_reason": "no_cross",
                "confidence": "medium" if h_conf == "high" else "low"}

    if reason in ("ball_too_slow", "ball_lost", "no_bounce"):
        return {"winner_side": _opposite_side(h_side), "loser_side": h_side,
                "point_reason": "hit_error", "confidence": "low"}
    return unknown


def assign_scores(rallies, log=None, debug=False):
    """按回合顺序推断得分方, 维护 11 分制比分; 每局结束 (11 分且领先 2 分) 清零。"""
    score = {"FAR": 0, "NEAR": 0}
    game = 1
    judged = 0
    games_done = 0
    for rally_no, r in enumerate(
            sorted(rallies, key=lambda x: int(x.get("start_frame", 0))), start=1):
        r.setdefault("rally_no", rally_no)   # 1-based 回合序号, 供日志/片段对照
        r["score_start"] = {"FAR": score["FAR"], "NEAR": score["NEAR"]}
        r["game"] = game
        res = infer_point_winner(r)
        r["winner_side"] = res["winner_side"]
        r["loser_side"] = res["loser_side"]
        r["point_reason"] = res["point_reason"]
        r["winner_confidence"] = res["confidence"]
        r["game_over"] = False
        if res["winner_side"] in score:
            score[res["winner_side"]] += 1
            judged += 1
            hi, lo = max(score.values()), min(score.values())
            # 11 分制: 先到 11 分且领先 2 分; 10:10 (及之后每次平分) 必须连得 2 分才能结束
            if hi >= 11 and hi - lo >= 2:
                r["game_over"] = True
                r["score_end"] = {"FAR": score["FAR"], "NEAR": score["NEAR"]}
                games_done += 1
                game += 1
                score = {"FAR": 0, "NEAR": 0}
        if "score_end" not in r:
            r["score_end"] = {"FAR": score["FAR"], "NEAR": score["NEAR"]}
    if log:
        if debug:
            for r in rallies:
                log(f"  比分: 回合#{r.get('rally_no')}[{r.get('start_frame')}-{r.get('end_frame')}] "
                    f"{r.get('score_start')} -> {r.get('score_end')} "
                    f"winner={r.get('winner_side')} "
                    f"({r.get('point_reason')}, {r.get('winner_confidence')})")
        log(f"🏆 比分推断: {judged}/{len(rallies)} 回合可判分, 完成 {games_done} 局")
    return rallies


def _get_net_center_x(frames_or_path):
    """稳健获取球网(兜底球台)水平中心坐标: 支持直接传入已加载的 frames 列表或日志路径(.jsonl/.gz)。"""
    net_xs = []
    table_xs = []
    _conf_of = {"net": NET_CONF, "table": TABLE_CONF}   # 球网/球桌各自的置信度口径
    if isinstance(frames_or_path, list):
        sample = frames_or_path[::max(1, len(frames_or_path) // 200)]
        for det in sample:
            for d in det.get("detections", []):
                cls = d.get("class")
                if cls not in _conf_of or d.get("confidence", 0.0) < _conf_of[cls]:
                    continue
                b = d.get("bbox")
                if not b or len(b) != 4:
                    continue
                if cls == "net":
                    net_xs.append((b[0] + b[2]) * 0.5)
                else:
                    table_xs.append((b[0] + b[2]) * 0.5)
    elif frames_or_path and os.path.exists(str(frames_or_path)):
        with _open_text_maybe_gz(frames_or_path) as f:
            for li, line in enumerate(f):
                if li % 10 != 0:
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    det = json.loads(line)
                except Exception:
                    continue
                for d in det.get("detections", []):
                    _cls = d.get("class")
                    if _cls not in _conf_of or d.get("confidence", 0.0) < _conf_of[_cls]:
                        continue
                    b = d.get("bbox")
                    if not b or len(b) != 4:
                        continue
                    if _cls == "net":
                        net_xs.append((b[0] + b[2]) * 0.5)
                    else:
                        table_xs.append((b[0] + b[2]) * 0.5)
                if len(net_xs) >= 50:
                    break
    if net_xs:
        return float(np.median(net_xs))
    if table_xs:
        return float(np.median(table_xs))
    return None


def _estimate_slow_speed_threshold(ball_lookup, fps):
    real_pts = []
    for f in sorted(ball_lookup.keys()):
        entry = ball_lookup.get(f)
        if entry is None:
            continue
        (bx, by), is_real = entry
        if is_real:
            real_pts.append((f, float(bx), float(by)))
    if len(real_pts) < 30 or fps <= 0:
        return 80.0
    speeds = []
    for i in range(1, len(real_pts)):
        f0, x0, y0 = real_pts[i - 1]
        f1, x1, y1 = real_pts[i]
        df = f1 - f0
        if df < 1 or df > int(fps * 0.4) + 2:
            continue
        dt = df / fps
        if dt <= 0:
            continue
        sp = math.hypot(x1 - x0, y1 - y0) / dt
        if sp > 0:
            speeds.append(sp)
    if len(speeds) < 20:
        return 80.0
    speeds.sort()
    p5 = speeds[int(len(speeds) * 0.05)]
    p50 = speeds[len(speeds) // 2]
    return max(min(p5 * 0.3, p50 * 0.1), 80.0)


def detect_bounce_events(filled_track, table_geo, fps, table_edge_tol=30.0,
                         racket_by_frame=None, players_by_frame=None,
                         bounce_hints=None, debug=False, ball_radius=0.0):
    """统一落点/击球检测 (融合球拍触球定位与出球向量估计)。

    落点 (bounce) 两级采纳:
      strict: 图像在 quad 内;
      edge:   投影在长边延长带 (纵向 ±_EDGE_EXTEND, 横向 ±_SURFACE_TOL)
              且与前一个已采纳落点在 _ALT_WINDOW_SEC 秒内且半台相反(交替)。
    击球 (hit): 当前帧未采纳为 bounce 时, 由「vx 显著折返」或「球与球拍紧密接触 + 速度突变/高速挥拍」
                联合判定, 提取合成击球方向 (dir_x, dir_y) 与挥拍强度 racket_snorm。

    返回 (events, bounce_halves):
      events: [{frame, x, y, type('bounce'/'bounce_out'/'hit'), half, adopted,
                table_xy, speed_kmh, ...}, ...]    # 按帧升序
      bounce_halves: {frame: 'FAR'/'NEAR'}         # 仅含 half 非空的落点, 供回合逻辑
    """
    events = []
    if not filled_track or fps <= 0:
        return events, {}
    keys = sorted(filled_track.keys())
    pts = [(k, filled_track[k][0], filled_track[k][1], filled_track[k][2]) for k in keys]
    n = len(pts)
    if n < 3:
        return events, {}
    seg_f = np.array([p[0] for p in pts], dtype=np.float64)
    seg_y = np.array([p[2] for p in pts], dtype=np.float64)
    has_geo = table_geo is not None
    quad = table_geo.get("quad") if has_geo else None
    corridor = table_geo.get("corridor") if has_geo else None
    _TX_MAX = TABLE_WID_M * 1000
    _TY_MAX = TABLE_LEN_M * 1000
    _SURFACE_TOL = 80
    _TY_HALF = TABLE_LEN_M * 1000 / 2.0
    _EDGE_EXTEND = _TY_MAX * _EDGE_EXTEND_RATIO   # 长边延长带深度 (mm)
    _ALT_WIN_FRAMES = max(1, int(round(fps * _ALT_WINDOW_SEC)))
    _TABLE_EDGE_TOL = table_edge_tol   # 落点允许在 quad 四边形外该像素内 (CLI: --table-edge-tol)

    def _in_table(x, y):
        if quad is None:
            return True
        # 测距模式: 点在四边形外但距边界 ≤ _TABLE_EDGE_TOL 像素也算通过
        return cv2.pointPolygonTest(quad.reshape(-1, 1, 2),
                                    (float(x), float(y)), True) >= -_TABLE_EDGE_TOL

    def _in_hit_zone(x, y):
        # 选手常在端线外/台面斜上方挥拍击球, 击球判定应使用走廊区域而非仅限桌面四边形 quad
        if corridor is not None:
            return _point_in_corridor((x, y), corridor)
        return _in_table(x, y)

    def _on_table_surface(txy):
        tx, ty = txy
        return (-_SURFACE_TOL <= tx <= _TX_MAX + _SURFACE_TOL and
                -_SURFACE_TOL <= ty <= _TY_MAX + _SURFACE_TOL)

    def _on_edge_band(txy):
        """长边延长线区域: 纵向(长边方向)允许超出台面 _EDGE_EXTEND, 横向保持 ±_SURFACE_TOL。"""
        tx, ty = txy
        return (-_SURFACE_TOL <= tx <= _TX_MAX + _SURFACE_TOL and
                -_EDGE_EXTEND <= ty <= _TY_MAX + _EDGE_EXTEND)

    def _ground_min_y(x):
        """台外落点的地面高度近似。

        取球台四边形在水平位置 x 处的下包络 y (越出左右端点则钳制在端点最下角),
        加上球台高度(0.76m)对应的旋转不变像素偏移。
        """
        if table_geo is None:
            return None
        q = table_geo.get("quad")
        nl = table_geo.get("near_left")
        nr = table_geo.get("near_right")
        if q is not None and len(q) == 4:
            q_pts = np.asarray(q, dtype=np.float64)
        elif nl is not None and nr is not None:
            q_pts = np.asarray([nl, nr], dtype=np.float64)
        else:
            return None

        xs = q_pts[:, 0]
        ys = q_pts[:, 1]
        xmin, xmax = float(xs.min()), float(xs.max())
        if x <= xmin + 1e-6:
            base_y = float(ys[xs <= xmin + 1.0].max())
        elif x >= xmax - 1e-6:
            base_y = float(ys[xs >= xmax - 1.0].max())
        else:
            n_pts = len(q_pts)
            edge_idx_list = [(0, 1)] if n_pts == 2 else [(i, (i + 1) % n_pts) for i in range(n_pts)]
            cand_ys = []
            for i0, i1 in edge_idx_list:
                x1, y1 = float(q_pts[i0, 0]), float(q_pts[i0, 1])
                x2, y2 = float(q_pts[i1, 0]), float(q_pts[i1, 1])
                if (x1 - x) * (x2 - x) <= 0.0:
                    if abs(x2 - x1) < 1e-6:
                        cand_ys.extend((y1, y2))
                    else:
                        t = (x - x1) / (x2 - x1)
                        cand_ys.append(y1 + t * (y2 - y1))
            base_y = float(max(cand_ys)) if cand_ys else float(ys.max())

        px_per_m = float(table_geo.get("s_px_m") or 0.0)
        if px_per_m <= 1.0:
            fl = table_geo.get("far_left")
            fr = table_geo.get("far_right")
            if fl is not None and fr is not None and nl is not None and nr is not None:
                fl_a = np.asarray(fl, dtype=np.float64)
                fr_a = np.asarray(fr, dtype=np.float64)
                nl_a = np.asarray(nl, dtype=np.float64)
                nr_a = np.asarray(nr, dtype=np.float64)
                w_px = max(float(np.linalg.norm(fr_a - fl_a)), float(np.linalg.norm(nr_a - nl_a)))
                l_px = max(float(np.linalg.norm(nl_a - fl_a)), float(np.linalg.norm(nr_a - fr_a)))
                px_per_m = max(w_px / TABLE_WID_M, l_px / TABLE_LEN_M)
        return base_y + TABLE_HEIGHT_M * px_per_m

    def _near_ground(x, y):
        """球心是否已到地面高度 (允许高于触地点 2 个球半径)。无几何时保留原行为。"""
        gy = _ground_min_y(x)
        if gy is None:
            return True
        return y >= gy - max(2.0, 2.0 * ball_radius)

    bounce_halves = {}
    last_bounce_frame = -10 ** 9
    last_hit_frame = -10 ** 9
    last_hit_ev = None
    # 物理上乒乓球不可能在 <0.12s 内于台面弹跳两次; 避免弹跳峰值轻微平顶在 2 帧内重复计点误触 same_half_double
    bounce_cooldown_frames = max(3, int(round(fps * 0.12)))
    hit_cooldown_frames = max(4, int(round(fps * 0.16)))
    max_adj_gap = max(2, int(round(fps * 0.08)))
    max_tail_gap = max(2, int(round(fps * 0.6)))   # 后侧断开落点的最大缺口 (与 gap_edge 一致)
    peak_win_frames = max(3, int(round(fps * 0.20)))   # 窗口峰检验半宽 (±0.2s)
    peak_prom_min = max(1.5, 0.20 * float(ball_radius))  # 峰值相对左右弧线的最小 prominence
    last_ok_frame = None    # 最近一次已采纳落点帧号 (严格或宽松)
    last_ok_half = None     # 其半台

    def _find_nearby_racket(f_q, bx, by):
        if not racket_by_frame:
            return None
        best = None
        for df in (0, -1, 1, -2, 2):
            rlist = racket_by_frame.get(f_q + df)
            if not rlist:
                continue
            for r in rlist:
                d = math.hypot(bx - r["cx"], by - r["cy"]) + abs(df) * 4.0
                lim = max(18.0, 3.00 * r["diag"])
                if d <= lim and (best is None or d < best[0]):
                    best = (d, r)
        return best

    def _lookup_player_txy(f_q, slot):
        if not players_by_frame or slot is None:
            return None
        for df in (0, -1, 1, -2, 2, -3, 3):
            pm = players_by_frame.get(f_q + df)
            if pm and slot in pm and pm[slot].get("table_xy") is not None:
                return pm[slot]["table_xy"]
        return None

    for i in range(1, n - 1):
        f, x, y, is_interp = pts[i]
        f_p, x_p, y_p, _ = pts[i - 1]
        f_n, x_n, y_n, _ = pts[i + 1]
        prev_gap, next_gap = f - f_p, f_n - f
        # 前侧断开: 拿不到进入速度, 无法判断是不是弹跳 → 跳过
        # 后侧断开: 落点处常被球拍/身体/球台边缘挡住, 记录在落点后断掉;
        #           这种点只用"进入速度 + 之后的球位"做单侧判断 (tail_gap), 且只收严格台面点。
        if prev_gap > max_adj_gap:
            continue
        tail_gap = max_adj_gap < next_gap <= max_tail_gap
        # 后侧缺口过长: pts[i+1] 已不是相邻帧, 拿它做局部极值会把缺口边缘误判成落点
        if next_gap > max_tail_gap:
            continue
        ev_type = None
        vy_prev, vy_next = y - y_p, y_n - y
        # 峰值改窗口峰 + prominence: 候选 y 必须在 ±0.2s 窗口内为局部最大,
        # 且左右两侧各自至少有 peak_prom_min 的高度差, 过滤上升弧上的 1px 抖动伪峰
        vy_gate = 0.05
        w_lo = bisect.bisect_left(keys, f - peak_win_frames)
        w_hi = bisect.bisect_right(keys, f + peak_win_frames)
        is_win_max = False
        prominence = 0.0
        if w_lo < i < w_hi - 1 and (w_hi - w_lo) >= 3:
            y_win = seg_y[w_lo:w_hi]
            is_win_max = (y >= float(y_win.max()) - 0.05)
            if is_win_max:
                left_ys = seg_y[w_lo:i]
                right_ys = seg_y[i + 1:w_hi]
                if len(left_ys) and len(right_ys):
                    prominence = min(y - float(left_ys.min()),
                                     y - float(right_ys.min()))
        is_local_peak = (is_win_max and prominence >= peak_prom_min
                         and vy_prev > vy_gate and vy_next < -vy_gate)
        # 通道 2: 台面接触的窗口速度反向 (不要求严格 3 点局部极大值, 救回平滑抹平的弹跳)
        is_window_peak = False
        if not is_local_peak and is_win_max and prominence >= peak_prom_min:
            vy_l = _local_diff_velocity(seg_f, seg_y, i, -1, span=2, max_step=3)
            vy_r = _local_diff_velocity(seg_f, seg_y, i, +1, span=2, max_step=3)
            wgate = 0.30 if is_interp else 0.50
            if (vy_l is not None and vy_r is not None
                    and vy_l > wgate and vy_r < -wgate):
                is_window_peak = True
        # 缺口前后水平方向反转: 球被击回/遮挡后重新出现, 不是台面落点
        # (真实台面弹跳只反转垂直 vy, 水平 vx 不会翻转)
        if next_gap > 1:
            _vx_prev = x - x_p
            _vx_next = x_n - x
            if (_vx_prev * _vx_next < 0
                    and abs(_vx_prev) > 5.0 and abs(_vx_next) > 5.0):
                is_local_peak = False
                is_window_peak = False
        # 遮挡/补帧接缝: 真实检测点紧邻插值点时, 若下降速度很弱, 这个"局部极大"
        # 多半是补帧线与真实点接头处的伪峰(球被球拍/身体挡住后重新出现),
        # 不是台面落点; 直接清掉两个通道, 避免伪落点触发回合结束。
        if (is_local_peak or is_window_peak) and not is_interp:
            if ((pts[i - 1][3] or pts[i + 1][3]) and vy_prev < 2.0):
                if debug:
                    log(f"    [补帧接缝跳落点] @{f} 球=({x:.0f},{y:.0f}) "
                        f"vy_prev={vy_prev:.1f} vy_next={vy_next:.1f}")
                is_local_peak = False
                is_window_peak = False
        # 后侧断开 (tail_gap): 只用进入速度 + 之后的球位做单侧判断;
        # 必须是明确下降段的末端, 且几何上只收严格台面点, 避免"飞出画面"被当成落点。
        if tail_gap:
            if vy_prev < 2.0 or not is_local_peak:
                continue
        # 拍面触球不是台面落点: 球拍紧贴球 + 速度明显折返, 且球心明显高于台面
        # (不在台面图像四边形内) 时, 这是挥拍把球捞起来, 不是球落到台面。
        paddle_touch = False
        if is_local_peak or is_window_peak:
            _rt = _find_nearby_racket(f, x, y)
            if _rt is not None:
                _rd, _rrec = _rt
                _dv = math.hypot(x_n - x_p, y_n - y_p)
                if (_rd <= max(14.0, 0.50 * _rrec["diag"]) and _dv > 3.0):
                    _tprobe = (img_to_table(table_geo, (x, y + ball_radius))
                               if has_geo else None)
                    if _tprobe is None or not _on_table_surface(_tprobe):
                        paddle_touch = True
                        if debug:
                            log(f"    [拍面触球] @{f} 球=({x:.0f},{y:.0f}) "
                                f"拍=({_rrec['cx']:.0f},{_rrec['cy']:.0f}) "
                                f"d={_rd:.1f} diag={_rrec['diag']:.1f} dv={_dv:.1f}")
        if (is_local_peak or is_window_peak) and not paddle_touch:
            if f - last_bounce_frame >= bounce_cooldown_frames:
                geom_y = y + ball_radius
                txy = img_to_table(table_geo, (x, geom_y)) if has_geo else None
                half = (None if (not has_geo or txy is None)
                        else ('FAR' if txy[1] < _TY_HALF else 'NEAR'))
                accepted = False
                adopted = None
                if not has_geo:
                    accepted = True                     # 退化照收 (原②语义)
                elif txy is not None:
                    if _in_table(x, geom_y):
                        accepted = True                 # ① 图像四边形内
                        adopted = 'strict'
                    elif _on_table_surface(txy):
                        accepted = True                 # ② 球台坐标 ±80mm 容错
                        adopted = 'edge'
                    elif (_on_edge_band(txy)            # ③ 长边延长线放宽
                          and not tail_gap
                          and last_ok_frame is not None
                          and f - last_ok_frame <= _ALT_WIN_FRAMES
                          and half != last_ok_half):    # 2s 内 + 半台交替
                        accepted = True
                        adopted = 'edge'
                if accepted:
                    ev_type = "bounce"
                    last_bounce_frame = f
                    last_ok_frame = f
                    last_ok_half = half
                    hitter_txy = None
                    if last_hit_ev is not None and 0 < (f - last_hit_frame) <= int(round(fps * 0.95)):
                        hitter_txy = last_hit_ev.get("player_table_xy")
                    if hitter_txy is None and half in ("FAR", "NEAR"):
                        opp_slot = 1 if half == "FAR" else 0
                        hitter_txy = _lookup_player_txy(max(0, f - int(round(fps * 0.22))), opp_slot)
                    events.append({"frame": f, "x": x, "y": geom_y, "type": ev_type,
                                   "half": half, "adopted": adopted,
                                   "table_xy": txy, "speed_kmh": None,
                                   "hitter_table_xy": hitter_txy,
                                   "source": ("gap_edge" if tail_gap else
                                              ("local_peak" if is_local_peak else "table_reversal"))})
                    if half is not None:
                        bounce_halves[f] = half
                    if debug and tail_gap:
                        log(f"    [后侧断开落点] @{f} 球=({x:.0f},{y:.0f}) half={half} "
                            f"adopted={adopted} vy_prev={vy_prev:.1f} gap={next_gap}")
                elif (txy is not None and not _on_table_surface(txy)
                      and _near_ground(x, geom_y)):
                    # 台面（含 ±80mm 容错）外的落点: 用于「击球后第一次落点出界」判罚
                    # 要求球心已到地面高度, 避免把台外空中的球投影成台外落点
                    ev_type = "bounce_out"
                    last_bounce_frame = f
                    events.append({"frame": f, "x": x, "y": geom_y, "type": "bounce_out",
                                   "half": None, "adopted": "out",
                                   "table_xy": txy, "speed_kmh": None,
                                   "hitter_table_xy": None, "source": "out"})
        if ev_type is None and (f - last_bounce_frame) >= 2 and (f - last_hit_frame) >= hit_cooldown_frames:
            vx_prev, vx_next = x - x_p, x_n - x
            vy_prev_h, vy_next_h = y - y_p, y_n - y
            is_vx_flip = (vx_prev * vx_next < 0 and abs(vx_prev) > 2.0 and abs(vx_next) > 2.0)
            # 击球必须伴随方向反转: 球被向上击起 (vy 正->负) 或横向折返 (vx 反号);
            # 只有"球拍近 + 速度变化"会把球从拍旁飞过误判成击球。
            dir_reversed = ((vy_prev_h > 0.05 and vy_next_h < -0.05) or is_vx_flip)
            r_match = _find_nearby_racket(f, x, y)
            is_racket_hit = False
            if r_match is not None:
                r_dist, r_rec = r_match
                dv = math.hypot(vx_next - vx_prev, vy_next_h - vy_prev_h)
                # 拍面近 + 速度必须真的折返: 仅靠拍速(snorm)会把"球从拍旁飞过"当成击球
                if (r_dist <= max(14.0, 1.50 * r_rec["diag"])
                        and dv > 1.2 and dir_reversed):
                    is_racket_hit = True
            if (is_vx_flip or is_racket_hit) and dir_reversed and _in_hit_zone(x, y):
                ev_type = "hit"
                last_hit_frame = f
                txy = img_to_table(table_geo, (x, y)) if has_geo else None
                out_norm = math.hypot(vx_next, vy_next)
                if out_norm > 1e-3:
                    dx_u, dy_u = vx_next / out_norm, vy_next / out_norm
                else:
                    in_norm = max(1e-3, math.hypot(vx_prev, vy_prev))
                    dx_u, dy_u = -vx_prev / in_norm, -vy_prev / in_norm
                r_snorm = 0.0
                h_slot = None
                hit_x, hit_y = x, y
                hit_conf = "high" if (is_vx_flip and is_racket_hit) else (
                    "medium" if is_racket_hit else "low")
                hit_side = None
                if txy is not None and abs(txy[1] - _TY_HALF) >= 120:
                    hit_side = 'FAR' if txy[1] < _TY_HALF else 'NEAR'
                if r_match is not None:
                    r_dist, r_rec = r_match
                    r_snorm = float(r_rec["snorm"])
                    h_slot = r_rec["slot"]
                    # 触球点向拍面中心轻度吸附, 使灰尘/瞬光精准贴合球拍
                    if r_dist <= max(20.0, 1.1 * r_rec["diag"]):
                        hit_x = 0.65 * x + 0.35 * r_rec["cx"]
                        hit_y = 0.65 * y + 0.35 * r_rec["cy"]
                    if r_rec["speed"] > 20.0:
                        rux = r_rec["vx"] / r_rec["speed"]
                        ruy = r_rec["vy"] / r_rec["speed"]
                        if (dx_u * rux + dy_u * ruy) >= -0.30:
                            bx_u = 0.65 * dx_u + 0.35 * rux
                            by_u = 0.65 * dy_u + 0.35 * ruy
                            bn = math.hypot(bx_u, by_u)
                            if bn > 1e-4:
                                dx_u, dy_u = bx_u / bn, by_u / bn
                if h_slot is None and txy is not None:
                    h_slot = 0 if txy[1] < _TY_HALF else 1
                p_txy = _lookup_player_txy(f, h_slot)
                # 击球方以"谁在挥拍"为准: 球在击球瞬间可能已经过网, 用球的位置会判反
                if p_txy is not None and abs(p_txy[1] - _TY_HALF) >= 120:
                    hit_side = 'FAR' if p_txy[1] < _TY_HALF else 'NEAR'
                last_hit_ev = {
                    "frame": f, "x": hit_x, "y": hit_y, "type": ev_type,
                    "half": None, "adopted": None,
                    "table_xy": txy, "speed_kmh": None,
                    "dir_x": float(dx_u), "dir_y": float(dy_u),
                    "racket_snorm": r_snorm, "slot": h_slot,
                    "player_table_xy": p_txy,
                    "hit_conf": hit_conf, "hit_side": hit_side,
                    "real_ball": (not is_interp),
                }
                events.append(last_hit_ev)
    # 通道 3: 插值 bounce_2arc 的台面接触点
    if bounce_hints and has_geo:
        for h in bounce_hints:
            try:
                hf = int(h.get("frame", -1))
                hx, hy = float(h["x"]), float(h["y"])
            except (TypeError, ValueError, KeyError):
                continue
            hgeom_y = hy + ball_radius
            if hf <= 0:
                continue
            if any(e.get("type") == "bounce"
                   and abs(int(e.get("frame", -1)) - hf) <= bounce_cooldown_frames
                   for e in events):
                continue
            txy = img_to_table(table_geo, (hx, hgeom_y))
            if txy is None:
                continue
            if not (_in_table(hx, hgeom_y) or _on_table_surface(txy)
                    or _on_edge_band(txy)):
                continue
            half = 'FAR' if txy[1] < _TY_HALF else 'NEAR'
            events.append({"frame": hf, "x": hx, "y": hgeom_y, "type": "bounce",
                           "half": half,
                           "adopted": ("strict" if _in_table(hx, hgeom_y) else "edge"),
                           "table_xy": txy, "speed_kmh": None,
                           "hitter_table_xy": None,
                           "source": "interp_contact"})
            bounce_halves[hf] = half
    events.sort(key=lambda e: e["frame"])
    if debug:
        _bs = [(e.get("frame"), e.get("source"), e.get("half"))
               for e in events if e.get("type") == "bounce"]
        log(f"  落点事件({len(_bs)}): {_bs}")
    return events, bounce_halves


def detect_rallies(filled_track, fps, total_frames, raw_log_path, table_geo=None,
                   rally_lost_timeout=1.0, rally_min_duration=0.6, pre_roll_sec=1.0,
                   slow_speed_window_sec=1.0, slow_speed_min_in_play_sec=0.8,
                   out_of_table_timeout=1.0, no_bounce_timeout=2.0,
                   near_player_timeout=1.0, near_player_held_ratio=0.15,
                   end_confirm_window=0.2, fault_confirm_window=0.8,
                   bounce_halves=None, net_center_x_hint=None,
                   cam_timeline=None, rally_start_mode="auto", debug=False,
                   events=None, ball_radius=0.0, racket_by_frame=None,
                   players_by_frame=None):
    if not filled_track or fps <= 0:
        return []
    is_multi = bool(cam_timeline and cam_timeline.get("is_multi"))
    cut_frames = cam_timeline["cut_frames"] if is_multi else None
    cam_of_frame = cam_timeline["cam_of_frame"] if is_multi else None
    shot_of_frame = cam_timeline["shot_of_frame"] if is_multi else None
    shots_list = cam_timeline["shots"] if is_multi else None
    cam_geos = cam_timeline["cam_geos"] if is_multi else None

    ball_lookup = {f: ((x, y), not interp) for f, (x, y, interp) in filled_track.items()}
    sorted_frames = sorted(ball_lookup.keys())
    events_by_frame = defaultdict(list)
    for ev in (events or []):
        events_by_frame[int(ev["frame"])].append(ev)
    events_sorted_all = sorted(events or [], key=lambda e: int(e.get("frame", 0)))
    _HIT_RANK = {"high": 3, "medium": 2, "low": 1}
    if debug:
        _n_out = sum(1 for ev in (events or []) if ev.get("type") == "bounce_out")
        if _n_out:
            log(f"  台面外落点事件: {_n_out}")

    def _better_hit(a, b):
        # 同一拍内 (击球冷却窗口内) 的重复检测择优; 时间上更晚的击球必然是新的
        # 一拍, 必须替换 last_hit, 否则 last_hit 会停留在旧拍上, 导致
        # own_side_bounce / out_first_landing 用错击球方。
        if int(a.get("frame", -1)) - int(b.get("frame", -1)) >= max(3, int(round(fps * 0.16))):
            return True
        ra, rb = _HIT_RANK.get(a.get("hit_conf"), 0), _HIT_RANK.get(b.get("hit_conf"), 0)
        if ra != rb:
            return ra > rb
        return float(a.get("racket_snorm") or 0.0) > float(b.get("racket_snorm") or 0.0)
    net_line = table_geo.get("net_line") if table_geo else None
    has_any_net = (net_line is not None) or (
        is_multi and any(g.get("net_line") is not None for g in cam_geos.values()))
    net_center_x = (net_center_x_hint if net_center_x_hint is not None
                    else (_get_net_center_x(raw_log_path) if not has_any_net else None))
    if not has_any_net and net_center_x is None and not bounce_halves:
        log("  ⚠️ 无球网且无落点信息, 回退到连续性切分")
        keys = sorted_frames
        max_gap = int(fps * 0.45)
        rallies = []
        cur = [keys[0]]
        for k in keys[1:]:
            if k - cur[-1] <= max_gap:
                cur.append(k)
            else:
                rallies.append({
                    "start_frame": cur[0],
                    "end_frame": cur[-1],
                    "duration": round((cur[-1] - cur[0]) / fps, 2),
                    "ended_reason": "gap_split",
                })
                cur = [k]
        rallies.append({
            "start_frame": cur[0],
            "end_frame": cur[-1],
            "duration": round((cur[-1] - cur[0]) / fps, 2),
            "ended_reason": "gap_split",
        })
        return rallies
    slow_thresh = _estimate_slow_speed_threshold(ball_lookup, fps)
    corridor = table_geo.get("corridor") if table_geo else None
    # L2「过网 + 活跃球」开回合 (--rally-start auto)
    NET_START_ENABLED = (rally_start_mode or "bounce") == "auto"
    START_ACTIVE_WIN_FRAMES = max(3, int(round(fps * 0.32)))
    START_MIN_REAL_RATIO = 0.5
    START_SPEED_FACTOR = 1.5
    START_MIN_GAP_FRAMES = max(1, int(round(fps * 1.5)))
    START_CUT_GUARD_FRAMES = max(1, int(round(fps * 0.2)))
    NET_SIDE_DEADBAND_RATIO = 0.04      # 死区 = 网长 × 4%, 约 15~20px
    NET_CENTER_DEADBAND_PX = 15.0       # 无网线时按画面 x 中心死区
    NO_BOUNCE_FRAMES = max(1, int(round(fps * no_bounce_timeout)))
    BOUNCE_START_WINDOW_FRAMES = max(1, int(round(fps * 2.0)))
    if debug:
        log(f"  落点半台检测: {len(bounce_halves)} 个落点")
    if debug:
        log(f"  慢速阈值: {slow_thresh:.0f} px/s")
    PRE_ROLL_FRAMES = int(round(fps * pre_roll_sec))
    LOST_FRAMES = int(round(fps * rally_lost_timeout))
    SLOW_WIN_FRAMES = max(2, int(round(fps * slow_speed_window_sec)))
    SLOW_MIN_INPLAY_FRAMES = int(round(fps * slow_speed_min_in_play_sec))
    first_frame = sorted_frames[0]
    last_frame = max(sorted_frames[-1], total_frames - 1)
    rally_state = RallyState.IDLE
    rally_num = 0
    current_rally = None
    missing_ball_frames = 0
    prev_side = None
    prev_side_l2 = None
    last_cut_frame = -10 ** 9
    if is_multi and cut_frames:
        prior_cuts = [f for f in cut_frames if f <= first_frame]
        if prior_cuts:
            last_cut_frame = max(prior_cuts)
    slow_run_frames = 0
    near_player_run = 0
    near_player_held_by = {}
    far_gap_run = 0
    no_bounce_last_frame = None
    # 待定判罚: own_side_bounce 先记账, 允许被后续球路推翻 (见 below)
    pending_fault = None
    fault_confirm_frames = max(6, int(round(fps * max(0.0, float(fault_confirm_window)))))
    rallies = []
    traj_buffer = deque(maxlen=max(PRE_ROLL_FRAMES * 3, int(fps * 6)))
    idle_bounces = deque()

    def _geo_for_frame(f_i):
        if not is_multi:
            return table_geo
        if 0 <= f_i < len(cam_of_frame):
            cid = int(cam_of_frame[f_i])
            if cid >= 0:
                return cam_geos.get(cid)
        return None

    TY_HALF_MM = TABLE_LEN_M * 1000 / 2.0

    def _table_side_at(f_i, x, y):
        """用球台坐标判断球在哪一半台; 网附近 120mm 死区返回 None。"""
        g_cur = _geo_for_frame(f_i) if is_multi else table_geo
        if g_cur is None:
            return None
        txy = img_to_table(g_cur, (x, y + ball_radius))
        if txy is None or abs(txy[1] - TY_HALF_MM) < 120.0:
            return None
        return 'FAR' if txy[1] < TY_HALF_MM else 'NEAR'

    def _last_real_ball_side(f_end):
        """结束帧附近最近的真实球位置属于哪一半台 (排除插值帧)。"""
        lookback = max(1, int(round(fps * 1.2)))
        for fr in range(int(f_end), max(first_frame - 1, int(f_end) - lookback), -1):
            ent = ball_lookup.get(fr)
            if ent is not None and ent[1]:
                return _table_side_at(fr, ent[0][0], ent[0][1])
        return None

    def _consume_rally_events(f_i, min_bounce_frame=None):
        if current_rally is None:
            return
        for ev in events_by_frame.get(f_i, []):
            typ = ev.get("type")
            if typ == "hit":
                prev = current_rally.get("last_hit")
                if prev is None or _better_hit(ev, prev):
                    current_rally["last_hit"] = ev
                if current_rally.get("first_hit") is None:
                    current_rally["first_hit"] = ev
            elif typ == "bounce":
                if min_bounce_frame is not None and int(ev.get("frame", 0)) < min_bounce_frame:
                    continue
                b = current_rally.setdefault("bounces", [])
                b.append(ev)
                current_rally["bounce_seen"] = True
                if len(b) > 6:
                    current_rally["bounces"] = b[-6:]

    def _point_loss_now(f_i):
        """在线丢分检查: 命中「出界首落点 / 落回击球方半台 / 发球自己半台双跳」时立即结束回合。"""
        if current_rally is None:
            return None
        last_hit = current_rally.get("last_hit") or {}
        h_side = last_hit.get("hit_side")
        h_conf = last_hit.get("hit_conf")
        if h_side not in ("FAR", "NEAR") or h_conf not in ("high", "medium"):
            return None
        h_frame = int(last_hit.get("frame", -1))
        # 只用「回合真正开始之后」的落点: 开回合时回看 pre-roll 带进来的旧落点
        # 属于上一次交换, 不能拿来判本轮的发球/还击失误。
        floor = int(current_rally.get("bounce_floor", -10 ** 9))
        bounces = [b for b in (current_rally.get("bounces") or [])
                   if int(b.get("frame", -1)) >= floor]
        post = [b for b in bounces if int(b.get("frame", -1)) > h_frame]
        first_hit = current_rally.get("first_hit") or {}
        first_hit_frame = int(first_hit.get("frame", -1))
        first_bounce_frame = int(bounces[0].get("frame", -1)) if bounces else -1
        # 发球击球必须发生在回合第一跳之前; 否则只是接发/还击
        serve_like = (first_hit_frame == h_frame and first_bounce_frame > 0
                      and h_frame <= first_bounce_frame + 1)

        # 1) 击球后第一次落点在球台（含容错）外
        for ev in events_by_frame.get(f_i, []):
            if ev.get("type") != "bounce_out":
                continue
            ef = int(ev.get("frame", f_i))
            prior = [b for b in post
                     if int(b.get("frame", -1)) < ef
                     and b.get("adopted") in ("strict", "edge")]
            if not prior:
                return ("out_first_landing", _opposite_side(h_side))

        # 同侧连续落点(台内+台外, 相邻之间无击球) 达到 SAME_HALF_END_COUNT 次:
        # 该侧球员没接到。必须由当前帧这一跳触发, 不能用 pre-roll 的历史落点凑数。
        streak_side = _same_half_streak_at(f_i)
        if streak_side is not None:
            return ("same_half_double", _opposite_side(streak_side))
        # 2) 台面落点: 只看击球后的第一次落点
        all_b = bounces
        if not any(int(b.get("frame", -1)) == int(f_i) for b in all_b):
            return None
        first_b = post[0] if post else None
        # 发球的第一跳允许落在自己半台, 因此 serve_like 不做「落回自己半台」判罚。
        # (原「发球前两跳都在自己半台 = 发球失误」已删除: 同一次弹跳被两个通道
        #  重复检出时会误判, 实测 49510/49517 相隔 7 帧被当成双跳。)
        if not serve_like:
            # 普通还击: 只有「击球后的第一落点」在自己半台才是失误;
            # 后续落到自己半台的球是对方还击后的正常回球, 不能据此结束回合。
            if first_b is not None and first_b.get("half") == h_side:
                return ("own_side_bounce", _opposite_side(h_side))
        return None

    END_CONFIRM_FRAMES = max(12, int(round(fps * max(0.0, float(end_confirm_window)))))

    def _rally_continues_after(f_i):
        """判定帧之后 END_CONFIRM_FRAMES 内若还有击球或交叉落点, 说明回合未结束。

        所有结束判定统一复核: 只在"判定点之后短时间内确实没有对拉"时才结束。
        """
        if current_rally is None:
            return False
        last_half = None
        for b in reversed(current_rally.get("bounces") or []):
            if int(b.get("frame", -1)) <= f_i:
                last_half = b.get("half")
                break
        for ev in events_sorted_all:
            ef = int(ev.get("frame", -1))
            if ef <= f_i:
                continue
            if ef - f_i > END_CONFIRM_FRAMES:
                break
            typ = ev.get("type")
            if typ == "hit":
                return True
            if typ == "bounce" and ev.get("half"):
                if last_half is not None and ev["half"] != last_half:
                    return True
                last_half = ev.get("half")
        return False

    def _ball_side(x, y, f_i=None, deadband=0.0):
        g_cur = _geo_for_frame(f_i) if is_multi else table_geo
        nl_cur = g_cur.get("net_line") if g_cur else net_line
        if nl_cur is not None:
            (nx1, ny1), (nx2, ny2) = nl_cur
            cross = (nx2 - nx1) * (y - ny1) - (ny2 - ny1) * (x - nx1)
            if deadband > 0.0:
                nl_len = math.hypot(nx2 - nx1, ny2 - ny1)
                if nl_len > 1e-6 and abs(cross) < deadband * nl_len:
                    return None
            return 'A' if cross > 0 else 'B'
        if net_center_x is not None:
            if deadband > 0.0 and abs(x - net_center_x) < NET_CENTER_DEADBAND_PX:
                return None
            return 'L' if x < net_center_x else 'R'
        return None

    # 回合结束用落点: 不限台内, 按球网线分侧。
    # 球台坐标 y 的中线就是球网线, 台外落点(bounce_out)线性外推后同样适用;
    # bounce 事件已带 half, bounce_out 用 table_xy 补侧别。
    landing_sides = {}
    for ev in (events or []):
        if ev.get("type") not in ("bounce", "bounce_out"):
            continue
        ef = int(ev.get("frame", -1))
        if ef < 0:
            continue
        h = ev.get("half")
        if h not in ("FAR", "NEAR"):
            txy = ev.get("table_xy")
            if txy is None:
                continue
            h = 'FAR' if txy[1] < TY_HALF_MM else 'NEAR'
        landing_sides[ef] = h
    landings_sorted = sorted(landing_sides)
    hit_frames_sorted = sorted(int(ev["frame"]) for ev in (events or [])
                               if ev.get("type") == "hit")
    activity_frames_sorted = sorted({int(ev["frame"]) for ev in (events or [])
                                     if ev.get("type") in ("hit", "bounce")})

    def _has_hit_between(f0, f1):
        """(f0, f1) 开区间内是否存在球拍击球事件。"""
        i = bisect.bisect_right(hit_frames_sorted, f0)
        return i < len(hit_frames_sorted) and hit_frames_sorted[i] < f1

    def _has_activity_in_window(f0, f1):
        """闭区间 [f0, f1] 内是否存在击球或台面落点事件。"""
        i = bisect.bisect_left(activity_frames_sorted, f0)
        return i < len(activity_frames_sorted) and activity_frames_sorted[i] <= f1

    def _same_half_streak_at(f_i):
        """以 f_i 这一跳结尾的连续同侧落点, 相邻落点之间不能有击球事件。

        落点含台内(bounce)与台外(bounce_out), 侧别按球网线划分;
        达到 SAME_HALF_END_COUNT 次返回该侧, 否则返回 None。
        """
        f_i = int(f_i)
        if f_i not in landing_sides:
            return None
        i = bisect.bisect_left(landings_sorted, f_i)
        if i < 0 or i >= len(landings_sorted) or landings_sorted[i] != f_i:
            return None
        if i + 1 < SAME_HALF_END_COUNT:
            return None
        seq = landings_sorted[i - SAME_HALF_END_COUNT + 1:i + 1]
        side0 = landing_sides[seq[0]]
        if any(landing_sides[f] != side0 for f in seq[1:]):
            return None
        if seq[-1] - seq[0] > int(round(fps * 4.0)):
            return None
        for a, b in zip(seq, seq[1:]):
            if _has_hit_between(a, b):
                return None
        return side0

    # ---- 强发球检测: 静默 → 触拍(球下落) → 本方台 → 对方台 ----
    # 发球前必然有一段"没有任何落点/击球"的静默期; 相持中不会出现这种空档,
    # 因此该序列能可靠区分「上一分已经结束但没被识别」和真正的连续对拉。
    SERVE_QUIET_FRAMES = max(12, int(round(fps * 0.5)))
    SERVE_DROP_FRAMES = max(8, int(round(fps * 0.5)))   # 触拍前观察下降段的窗口
    SERVE_MIN_DROP_PX = 10.0       # 到触拍时的最小下降高度
    SERVE_NEAR_PLAYER_RATIO = 0.75  # 下落全程"球在球员/球拍附近"的帧占比
    # 触拍到第一跳的最小间隔: 发球时球被击出后要先飞过一小段才落台,
    # 2~3 帧内的"击球+同侧落点"其实是同一次触球被重复检出, 不是发球。
    SERVE_MIN_HIT_TO_BOUNCE = max(4, int(round(fps * 0.08)))
    table_bounces_sorted = [
        ev for ev in events_sorted_all
        if ev.get("type") == "bounce" and ev.get("half") in ("FAR", "NEAR")]
    _tb_frames = [int(ev.get("frame", 0)) for ev in table_bounces_sorted]

    def _ball_near_player(f, bx, by):
        """球是否在某个球员/球拍附近 (抛球时球始终悬在该球员身上方)。"""
        pm = (players_by_frame or {}).get(f) or {}
        for rec in pm.values():
            bb = rec.get("bbox")
            if not bb:
                continue
            x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            w = max(10.0, x1 - x0)
            h = max(10.0, y1 - y0)
            # 水平落在球员身形范围内 (左右各放宽 0.6 个身宽), 竖直允许高出头顶
            if (x0 - 0.6 * w) <= bx <= (x1 + 0.6 * w) and by >= (y0 - 1.5 * h):
                return True
        _hit_pad = max(1, int(round(fps * 0.04)))
        for df in range(-_hit_pad, _hit_pad + 1):
            for r in ((racket_by_frame or {}).get(f + df) or []):
                if math.hypot(bx - r["cx"], by - r["cy"]) <= max(24.0, 3.5 * r["diag"]):
                    return True
        return False

    def _ball_held_by_player(f_i, bx, by):
        """返回球贴着的球员 slot (无则 None)。

        比 _ball_near_player 更严: 球必须落在球员身形方框内(四边各放宽一点),
        不含头顶上方的抛球区、也不含球拍附近的击球区。
        同时落入两个框时取离中心更近的球员。
        """
        pm = (players_by_frame or {}).get(f_i) or {}
        best_slot, best_d2 = None, None
        for slot, rec in pm.items():
            bb = rec.get("bbox")
            if not bb:
                continue
            x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            w = max(10.0, x1 - x0)
            h = max(10.0, y1 - y0)
            if (x0 - 0.05 * w) <= bx <= (x1 + 0.05 * w) and (y0 - 0.05 * h) <= by <= (y1 + 0.05 * h):
                cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                d2 = (bx - cx) ** 2 + (by - cy) ** 2
                if best_slot is None or d2 < best_d2:
                    best_slot, best_d2 = slot, d2
        return best_slot

    def _serve_drop_ok(f_i):
        """触拍前的一段: 球持续下落, 且全程都在球员/球拍附近。

        抛球的上升段在数据层就看不到 —— 球被托起时几乎静止, 会被建轨阶段的
        "静止球过滤"剔除, 只有真正落下(速度变大)才重新进入轨迹。因此这里只
        验证下降段; "这是抛起来的球"由 0.5s 静默期 + 触拍前的球拍接触共同约束。
        """
        ys, near = [], []
        for f in range(max(0, f_i - SERVE_DROP_FRAMES), f_i):
            e = ball_lookup.get(f)
            if e is None:
                continue
            bx, by = float(e[0][0]), float(e[0][1])
            ys.append(by)
            near.append(_ball_near_player(f, bx, by))
        if len(ys) < 3:
            return False, {"n": len(ys)}
        drop = ys[-1] - ys[0]
        ups = sum(1 for a, b in zip(ys, ys[1:]) if b < a - 0.5)
        near_ratio = sum(1 for v in near if v) / len(near)
        ok = (drop >= SERVE_MIN_DROP_PX
              and ups <= max(1, len(ys) // 5)
              and near_ratio >= SERVE_NEAR_PLAYER_RATIO)
        return ok, {"n": len(ys), "drop": round(drop, 1),
                    "near": round(near_ratio, 2), "ups": ups}

    def _strong_serve_at(f_i):
        """以 f_i 这一跳(对方半台)收尾的强发球序列, 命中返回信息 dict。

        判据(全部满足):
          1. 触拍前 0.5s 内没有任何落点/击球事件 (静默期);
          2. 触拍前球在拍前从高向下掉;
          3. 触拍是拍面接触 (hit_conf high/medium);
          4. 第一跳落在发球方自己半台 (台内);
          5. 第二跳落在对方半台 (台内), 两跳之间没有击球。
        """
        f_i = int(f_i)
        i = bisect.bisect_left(_tb_frames, f_i)
        if i <= 0 or i >= len(_tb_frames) or _tb_frames[i] != f_i:
            return None
        b2 = table_bounces_sorted[i]
        b1 = table_bounces_sorted[i - 1]
        h1, h2 = b1.get("half"), b2.get("half")
        if h1 not in ("FAR", "NEAR") or h2 not in ("FAR", "NEAR") or h1 == h2:
            return None
        if b1.get("adopted") not in ("strict", "edge"):
            return None
        if b2.get("adopted") != "strict":
            return None
        f1, f2 = int(b1["frame"]), int(b2["frame"])
        if f2 - f1 > int(round(fps * 1.2)):
            return None
        if _has_hit_between(f1, f2):
            return None
        j = bisect.bisect_right(hit_frames_sorted, f1) - 1
        if j < 0:
            return None
        fh = hit_frames_sorted[j]
        if f1 - fh > int(round(fps * 1.0)) or f1 - fh < SERVE_MIN_HIT_TO_BOUNCE:
            return None
        serve_hit = None
        for ev in events_by_frame.get(fh, []):
            if ev.get("type") == "hit":
                serve_hit = ev
                break
        if serve_hit is None:
            return None
        if serve_hit.get("hit_conf") not in ("high", "medium"):
            return None
        if serve_hit.get("hit_side") not in (None, h1):
            return None
        # 静默期: 触拍前 SERVE_QUIET_FRAMES 内不能有任何落点/击球
        lo = fh - SERVE_QUIET_FRAMES
        for ev in events_sorted_all:
            ef = int(ev.get("frame", -1))
            if ef >= fh:
                break
            if ef < lo:
                continue
            if ev.get("type") in ("bounce", "bounce_out", "hit"):
                return None
        # 触拍前最后一个事件帧 → 上一回合的真正结束点
        prev_ev_f = lo if lo > 0 else 0
        for ev in events_sorted_all:
            ef = int(ev.get("frame", -1))
            if ef >= lo:
                break
            if ev.get("type") in ("bounce", "bounce_out", "hit"):
                prev_ev_f = ef
        _desc_ok, _desc = _serve_drop_ok(fh)
        if debug and _desc.get("n"):
            log(f"    [发球候选{'✅' if _desc_ok else '❌'}] @{f2} 触拍={fh} "
                f"下落{_desc.get('drop')}px 靠人{_desc.get('near')} "
                f"反升{_desc.get('ups')}帧 ({_desc.get('n')}帧)")
        if not _desc_ok:
            return None
        return {"hit_frame": fh, "own_bounce": f1, "opp_bounce": f2,
                "side": h1, "prev_event_frame": prev_ev_f, "desc": _desc}

    def _recent_avg_speed(buf, frame_idx, win_frames):
        lo_frame = frame_idx - win_frames
        pts = [p for p in buf if p[0] >= lo_frame and p[4]]
        if len(pts) < 2:
            return None
        spds = []
        for i in range(1, len(pts)):
            f0, _, x0, y0, _, _ = pts[i - 1]
            f1, _, x1, y1, _, _ = pts[i]
            df = f1 - f0
            if df <= 0 or df > int(fps * 0.4) + 2:
                continue
            spds.append(math.hypot(x1 - x0, y1 - y0) / (df / fps))
        return sum(spds) / len(spds) if spds else None

    def _recent_real_ratio(buf, frame_idx, win_frames):
        pts = [p for p in buf if p[0] >= frame_idx - win_frames]
        if not pts:
            return 0.0, 0
        n_real = sum(1 for p in pts if p[4])
        return n_real / len(pts), n_real

    CLOSEUP_END_WAIT = max(4, int(round(fps * 0.35)))
    # 连续该时长「球贴着球员 或 根本没有球」→ 这一分已经结束(捡球/发球间隙)
    NEAR_PLAYER_END_FRAMES = max(8, int(round(fps * max(0.0, float(near_player_timeout)))))
    # 窗口内至少这么多比例的帧, 球必须真的在球员身边(真检/补帧都算)。
    # 用来和 ball_lost(纯漏检) 区隔: 只有球确实到过球员身上才算"捡球"。
    NEAR_PLAYER_HELD_RATIO = max(0.0, min(1.0, float(near_player_held_ratio)))
    # 容忍连续这么多帧被判"远处"而不打断计数(球贴人时位置常在框边外抖一帧)
    NEAR_PLAYER_MAX_FAR_GAP = 2
    near_player_run = 0
    near_player_held_by = {}
    near_run_start = 0
    far_gap_run = 0

    for frame_idx in range(first_frame, last_frame + 1):
        # 多机位切镜边界自适应重置: 保持进行中回合不断裂, 但清空依赖旧相机坐标系的方位/走廊/速度差分缓存
        if is_multi and frame_idx in cut_frames:
            prev_side = None
            prev_side_l2 = None
            last_cut_frame = frame_idx
            pending_fault = None
            traj_buffer.clear()
            if idle_bounces:
                # 若切镜前刚完成发球第一跳, 将其半台标记转为跨镜通配符 'PRE_CUT', 使切回全景后的接发球第二跳仍能正常触发回合开始
                idle_bounces = deque((bf, "PRE_CUT") for bf, _ in idle_bounces)

        entry = ball_lookup.get(frame_idx)
        if entry is not None:
            (bx, by), is_real = entry
            side = _ball_side(bx, by, frame_idx)
            traj_buffer.append((frame_idx, frame_idx / fps, float(bx), float(by), bool(is_real), side))
            missing_ball_frames = 0
        else:
            is_real, side = False, None
            missing_ball_frames += 1
        side_l2 = None
        if NET_START_ENABLED and entry is not None:
            side_l2 = _ball_side(bx, by, frame_idx, deadband=NET_SIDE_DEADBAND_RATIO)
        if rally_state == RallyState.IDLE:
            rally_start = None
            start_reason = None
            if entry is not None:
                if bounce_halves:
                    # 落点驱动: 2 秒窗口内两半台(FAR/NEAR)都有落点 → 以倒数第二个落点开始回合
                    bh = bounce_halves.get(frame_idx)
                    if bh is not None:
                        idle_bounces.append((frame_idx, bh))
                        cutoff = frame_idx - BOUNCE_START_WINDOW_FRAMES
                        while idle_bounces and idle_bounces[0][0] < cutoff:
                            idle_bounces.popleft()
                        halves = {h for _, h in idle_bounces}
                        if len(idle_bounces) >= 2 and len(halves) == 2:
                            rally_start = idle_bounces[-2][0]
                            start_reason = "bounce_pair"
                recent_bounce_ok = (not bounce_halves) or (
                    bool(idle_bounces)
                    and frame_idx - idle_bounces[-1][0] <= BOUNCE_START_WINDOW_FRAMES)
                # L2: 过网 + 活跃球兜底 (即使已有稀疏落点也生效, 解决近台漏检导致回合起点推迟)
                if (rally_start is None and NET_START_ENABLED
                        and prev_side_l2 is not None and side_l2 is not None
                        and side_l2 != prev_side_l2
                        and recent_bounce_ok
                        and frame_idx - last_cut_frame >= START_CUT_GUARD_FRAMES):
                    geo_cur = _geo_for_frame(frame_idx) if is_multi else table_geo
                    if (not is_multi) or geo_cur is not None:
                        corridor_cur = (geo_cur or {}).get("corridor") if geo_cur else corridor
                        real_ratio, n_real = _recent_real_ratio(
                            traj_buffer, frame_idx, START_ACTIVE_WIN_FRAMES)
                        avg_sp = _recent_avg_speed(traj_buffer, frame_idx, START_ACTIVE_WIN_FRAMES)
                        in_corr = (corridor_cur is None
                                   or _point_in_corridor((bx, by), corridor_cur))
                        prev_end = rallies[-1]["end_frame"] if rallies else -10 ** 9
                        lower = max(0, prev_end + START_MIN_GAP_FRAMES,
                                    (last_cut_frame + 1) if last_cut_frame > -10 ** 8 else 0)
                        min_real = max(2, int(round(START_ACTIVE_WIN_FRAMES * START_MIN_REAL_RATIO)))
                        if (n_real >= min_real and real_ratio >= START_MIN_REAL_RATIO
                                and avg_sp is not None and avg_sp >= slow_thresh * START_SPEED_FACTOR
                                and in_corr and lower <= frame_idx):
                            cand = frame_idx - PRE_ROLL_FRAMES
                            rally_start = max(lower, min(cand, frame_idx))
                            start_reason = "net"
                            if debug:
                                win_n = len([p for p in traj_buffer
                                             if p[0] >= frame_idx - START_ACTIVE_WIN_FRAMES])
                                log(f"  开回合[net] @{rally_start} (过网帧 {frame_idx}, "
                                    f"side {prev_side_l2}->{side_l2}, real {n_real}/{win_n}, "
                                    f"v={avg_sp:.0f}px/s)")
                elif (rally_start is None and not NET_START_ENABLED and not bounce_halves
                        and prev_side is not None and side is not None and side != prev_side):
                    # 无落点信息时跨网兜底 (旧行为, 仅 bounce 模式)
                    rally_start = max(0, frame_idx - PRE_ROLL_FRAMES)
                    start_reason = "net_legacy"
            if rally_start is not None:
                rally_num += 1
                current_rally = {"start_frame": rally_start, "end_frame": frame_idx,
                                 "crossed_net": True, "start_reason": start_reason or "unknown",
                                 "bounce_seen": (start_reason == "bounce_pair") or (not bounce_halves),
                                 "bounce_floor": (rally_start if start_reason == "bounce_pair"
                                                  else frame_idx),
                                 "last_hit": None, "first_hit": None,
                                 "bounces": [], "end_ball_side": None}
                rally_state = RallyState.IN_PLAY
                slow_run_frames = 0
                near_player_run = 0
                near_player_held_by = {}
                far_gap_run = 0
                near_run_start = frame_idx
                pending_fault = None
                no_bounce_last_frame = frame_idx
                idle_bounces.clear()
                while traj_buffer and traj_buffer[0][0] < rally_start:
                    traj_buffer.popleft()
                # 回看开回合前的击球/落点 (发球击球与发球第一跳通常在 rally_start 之前)
                lookback = max(1, int(round(fps * 1.6)))
                prev_end = rallies[-1]["end_frame"] if rallies else -1
                search_start = max(0, rally_start - lookback, prev_end + 1)
                for fr in range(search_start, frame_idx + 1):
                    _consume_rally_events(fr, min_bounce_frame=rally_start)
                if debug:
                    log(f"  回合开始[{current_rally['start_reason']}] @ {rally_start} "
                        f"(触发帧 {frame_idx})")
            if entry is not None:
                prev_side = side
                if NET_START_ENABLED and side_l2 is not None:
                    prev_side_l2 = side_l2
        elif rally_state == RallyState.IN_PLAY:
            if current_rally is None:
                continue
            _consume_rally_events(frame_idx)
            point_loss_end_f = frame_idx
            # —— 强发球切分 —— 回合仍在进行, 但检测到一次完整发球(静默→触拍→本方台→对方台),
            # 说明上一分其实已经结束、只是没被识别: 就地结束上一回合, 立刻从发球开始新回合。
            _serve = _strong_serve_at(frame_idx)
            if (_serve is not None
                    and _serve["hit_frame"] > int(current_rally["start_frame"])
                    and _serve["own_bounce"] > int(current_rally["start_frame"])):
                _prev_end = max(int(current_rally["start_frame"]),
                                int(_serve["prev_event_frame"]))
                current_rally["bounces"] = [
                    b for b in (current_rally.get("bounces") or [])
                    if int(b.get("frame", -1)) <= _prev_end]
                _lh = current_rally.get("last_hit") or {}
                if int(_lh.get("frame", 0)) > _prev_end:
                    current_rally["last_hit"] = None
                current_rally["end_frame"] = _prev_end
                current_rally["end"] = _prev_end / fps
                current_rally["start"] = current_rally["start_frame"] / fps
                current_rally["end_ball_side"] = _last_real_ball_side(_prev_end)
                _finalize_rally(rallies, current_rally, "strong_serve", rally_min_duration)
                if debug:
                    _d = _serve.get("desc") or {}
                    log(f"  🔔 强发球 @{frame_idx}: 触拍 {_serve['hit_frame']} · "
                        f"本方台 {_serve['own_bounce']}({_serve['side']}) · "
                        f"对方台 {_serve['opp_bounce']} · "
                        f"下落 {_d.get('drop')}px/靠人 {_d.get('near')} "
                        f"→ 上一回合结束 @{_prev_end}")
                rally_num += 1
                _new_start = int(_serve["own_bounce"])
                current_rally = {"start_frame": _new_start, "end_frame": frame_idx,
                                 "crossed_net": True, "start_reason": "strong_serve",
                                 "bounce_seen": True, "bounce_floor": _new_start,
                                 "last_hit": None, "first_hit": None,
                                 "bounces": [], "end_ball_side": None}
                rally_state = RallyState.IN_PLAY
                slow_run_frames = 0
                near_player_run = 0
                near_player_held_by = {}
                far_gap_run = 0
                near_run_start = frame_idx
                pending_fault = None
                no_bounce_last_frame = frame_idx
                idle_bounces.clear()
                for fr in range(int(_serve["hit_frame"]), frame_idx + 1):
                    _consume_rally_events(fr, min_bounce_frame=_new_start)
                prev_side = side
                if NET_START_ENABLED:
                    prev_side_l2 = side_l2
                continue
            # —— 待定判罚复核 —— 记下 own_side_bounce 后不立即结束:
            # 若随后出现"新击球"或"落到对方半台", 说明这一拍其实过网了, 撤销判罚;
            # 0.8s 内没有反证才真正结束 (回填到判罚帧)。
            if pending_fault is not None:
                pf = pending_fault
                cancelled = False
                for ev in events_by_frame.get(frame_idx, []):
                    ef = int(ev.get("frame", frame_idx))
                    if ef <= pf["frame"]:
                        continue
                    if ev.get("type") == "hit":
                        cancelled = True
                    elif (ev.get("type") == "bounce"
                          and ev.get("half") == _opposite_side(pf["hit_side"])):
                        cancelled = True
                if cancelled:
                    if debug:
                        log(f"  ↩️ 撤销待定判罚[{pf['reason']}] @{pf['frame']}: "
                            f"之后又出现新击球/球落到对方半台")
                    pending_fault = None
                elif frame_idx - pf["frame"] >= fault_confirm_frames:
                    if debug:
                        log(f"  ✅ 确认判罚[{pf['reason']}] @{pf['frame']} "
                            f"({fault_confirm_frames} 帧内无反证)")
                    point_loss = (pf["reason"], None)
                    point_loss_end_f = pf["frame"]
                    pending_fault = None
                else:
                    point_loss = None
            else:
                point_loss = _point_loss_now(frame_idx)
            if (point_loss is not None and point_loss[0] == "own_side_bounce"
                    and point_loss_end_f == frame_idx):
                _lh = current_rally.get("last_hit", {}) or {}
                pending_fault = {"reason": point_loss[0], "frame": frame_idx,
                                 "hit_side": _lh.get("hit_side")}
                if debug:
                    log(f"  ⏳ 待定判罚[{point_loss[0]}] @ {frame_idx} "
                        f"(last_hit {(current_rally.get('last_hit') or {}).get('frame')} "
                        f"side={_lh.get('hit_side')}, 落点 "
                        f"{[(b.get('frame'), b.get('half')) for b in current_rally.get('bounces', [])]}, "
                        f"等 {fault_confirm_frames} 帧复核)")
                point_loss = None
            if point_loss is not None and debug:
                _lh = current_rally.get("last_hit", {}) or {}
                log(f"  ⚡ 立即结束[{point_loss[0]}] @ {frame_idx} "
                    f"(last_hit {_lh.get('frame')} side={_lh.get('hit_side')} "
                    f"conf={_lh.get('hit_conf')} slot={_lh.get('slot')} "
                    f"pxy={_lh.get('player_table_xy')}, "
                    f"落点 {[(b.get('frame'), b.get('half'), b.get('adopted')) for b in current_rally.get('bounces', [])]})")
            if entry is not None:
                current_rally["end_frame"] = frame_idx
                if prev_side is not None and side is not None and side != prev_side:
                    current_rally["crossed_net"] = True
                prev_side = side
            end_by_lost = (missing_ball_frames >= LOST_FRAMES)
            end_by_slow = False
            in_play_frames = frame_idx - current_rally["start_frame"]
            if in_play_frames >= SLOW_MIN_INPLAY_FRAMES and entry is not None and is_real:
                avg_sp = _recent_avg_speed(traj_buffer, frame_idx, SLOW_WIN_FRAMES)
                if avg_sp is not None and avg_sp < slow_thresh:
                    slow_run_frames += 1
                else:
                    slow_run_frames = 0
                if slow_run_frames >= SLOW_WIN_FRAMES:
                    end_by_slow = True
            # 连续 1s 内每帧都是「球贴着球员」或「根本没有球」, 且窗口内至少 15% 的帧
            # 球确实在球员身边(真检或补帧都算) → 判这一分结束。
            # 容忍连续 <=2 帧的"远处"抖动: 球贴人时位置常被判在框边外一两帧。
            # 窗口内出现击球或台面落点说明球仍在比赛中: 重置近身计数
            near_activity_here = any(
                ev.get("type") in ("hit", "bounce")
                for ev in events_by_frame.get(frame_idx, []))
            if near_activity_here:
                near_player_run = 0
                near_player_held_by = {}
                far_gap_run = 0
            elif entry is None:
                if near_player_run == 0:
                    near_run_start = frame_idx
                near_player_run += 1
                far_gap_run = 0
            else:
                held_slot = _ball_held_by_player(frame_idx, bx, by)
                if held_slot is not None:
                    if near_player_run == 0:
                        near_run_start = frame_idx
                    near_player_run += 1
                    near_player_held_by[held_slot] = near_player_held_by.get(held_slot, 0) + 1
                    far_gap_run = 0
                else:
                    far_gap_run += 1
                    if far_gap_run > NEAR_PLAYER_MAX_FAR_GAP:
                        near_player_run = 0
                        near_player_held_by = {}
                        far_gap_run = 0
            _held_total = sum(near_player_held_by.values())
            # 贴身必须集中在同一名球员；窗口内贴到两个不同球员时不满足“拿球/捡球”语义
            end_by_near_player = (
                near_player_run >= NEAR_PLAYER_END_FRAMES
                and len(near_player_held_by) == 1
                and _held_total >= max(
                    1, int(round(near_player_run * NEAR_PLAYER_HELD_RATIO))))
            if end_by_near_player and _has_activity_in_window(near_run_start, frame_idx):
                near_player_run = 0
                near_player_held_by = {}
                far_gap_run = 0
                end_by_near_player = False
            if end_by_near_player and debug:
                _held_slot, _held_n = next(iter(near_player_held_by.items()))
                log(f"  🖐️ 连续 {near_player_run} 帧无球/贴人 @{frame_idx} "
                    f"(贴身 {_held_n} 帧, 球员 {_held_slot}) → 判回合结束")
            end_by_closeup = False
            if is_multi and 0 <= frame_idx < len(shot_of_frame):
                sh_idx = int(shot_of_frame[frame_idx])
                if sh_idx >= 0 and shots_list[sh_idx]["cam_id"] is None:
                    if missing_ball_frames >= CLOSEUP_END_WAIT:
                        end_by_closeup = True
            # 落点状态机: ① 同侧连续落点(台内+台外, 相邻之间无击球) → 结束;
            #             ② 球台连续无新落点超时 → 结束
            end_by_same_half = False
            end_by_no_bounce = False
            streak_side = _same_half_streak_at(frame_idx)
            if streak_side is not None:
                if debug:
                    log(f"  同侧连续 {SAME_HALF_END_COUNT} 跳(无击球) @{frame_idx} "
                        f"side={streak_side}")
                end_by_same_half = True
            if entry is not None:
                bh = bounce_halves.get(frame_idx)
                if bh is not None:
                    current_rally["bounce_seen"] = True
                    no_bounce_last_frame = frame_idx
            # 窗口内出现击球同样说明球仍在比赛中: 以最近击球帧为锚点, 延后无落点超时
            if any(ev.get("type") == "hit"
                   for ev in events_by_frame.get(frame_idx, [])):
                no_bounce_last_frame = frame_idx
            # 无落点超时不依赖球是否被检测到: 球丢失(漏检/出画)期间同样计时
            if (bounce_halves and no_bounce_last_frame is not None and
                    frame_idx - no_bounce_last_frame >= NO_BOUNCE_FRAMES):
                end_by_no_bounce = True
            _end_triggered = (end_by_lost or end_by_slow or end_by_same_half
                              or end_by_no_bounce or end_by_closeup
                              or end_by_near_player or point_loss is not None)
            if _end_triggered and _rally_continues_after(frame_idx):
                # 统一复核: 判定点之后 0.2s 内仍有击球/交叉落点 → 上一判定作废
                if debug:
                    log(f"  ↩️ 撤销结束判定 @{frame_idx}: 之后仍有击球/交叉落点")
                point_loss = None
                end_by_lost = end_by_slow = False
                end_by_same_half = end_by_no_bounce = end_by_closeup = False
                end_by_near_player = False
                pending_fault = None
                _end_triggered = False
            if _end_triggered:
                # 待定判罚还没被推翻就赶上别的结束条件 (如球丢失): 以判罚为准
                pf_used = None
                if point_loss is None and pending_fault is not None:
                    pf_used = pending_fault
                    pending_fault = None
                    if debug:
                        log(f"  ⏳ 回合因其他原因结束, 采用待定判罚[{pf_used['reason']}] "
                            f"@{pf_used['frame']}")
                if pf_used is not None:
                    end_reason = pf_used["reason"]
                elif point_loss is not None:
                    end_reason = point_loss[0]
                elif end_by_same_half:
                    end_reason = "same_half_double"
                elif end_by_closeup:
                    end_reason = "camera_cut_closeup"
                elif end_by_no_bounce:
                    end_reason = "no_bounce"
                elif end_by_near_player:
                    end_reason = "ball_near_player"
                elif end_by_lost:
                    end_reason = "ball_lost"
                else:
                    end_reason = "ball_too_slow"
                if pf_used is not None:
                    end_f = pf_used["frame"]
                elif point_loss is not None:
                    end_f = point_loss_end_f
                elif end_by_same_half:
                    end_f = frame_idx
                elif end_by_closeup:
                    end_f = current_rally["start_frame"]
                    for f in range(frame_idx, current_rally["start_frame"] - 1, -1):
                        if ball_lookup.get(f) is not None:
                            end_f = f
                            break
                elif end_by_no_bounce:
                    end_f = no_bounce_last_frame  # 回退到最后一次落点/击球帧, 裁掉无落点空窗
                elif end_by_near_player:
                    # 结束点回退到「球开始贴人/消失」的那一帧, 剪掉捡球画面
                    end_f = max(current_rally["start_frame"], near_run_start)
                elif end_by_lost and missing_ball_frames > 0:
                    end_f = current_rally["start_frame"]
                    for f in range(frame_idx - missing_ball_frames, current_rally["start_frame"] - 1, -1):
                        if ball_lookup.get(f) is not None:
                            end_f = f
                            break
                else:
                    end_f = frame_idx
                current_rally["end_frame"] = end_f
                current_rally["end"] = end_f / fps
                current_rally["start"] = current_rally["start_frame"] / fps
                current_rally["end_ball_side"] = _last_real_ball_side(end_f)
                _finalize_rally(rallies, current_rally, end_reason, rally_min_duration)
                rally_state = RallyState.IDLE
                current_rally = None
                slow_run_frames = 0
                near_player_run = 0
                near_player_held_by = {}
                far_gap_run = 0
                no_bounce_last_frame = None
                prev_side = side
                if NET_START_ENABLED:
                    prev_side_l2 = side_l2
    if rally_state == RallyState.IN_PLAY and current_rally is not None:
        current_rally["start"] = current_rally["start_frame"] / fps
        current_rally["end"] = current_rally["end_frame"] / fps
        current_rally["end_ball_side"] = _last_real_ball_side(current_rally["end_frame"])
        _finalize_rally(rallies, current_rally, "video_end", rally_min_duration)
    if debug:
        log(f"  回合检测 (跨网+球速+出台): {len(rallies)} 个回合")
        for ri, r in enumerate(rallies):
            log(f"    回合#{r.get('rally_no', ri + 1)}: [{r['start_frame']}-{r['end_frame']}] "
                f"{r['duration']}s 起点={r.get('start_reason', '?')} "
                f"结束原因={r['ended_reason']}")
    return rallies





# =====================================================================
#  5b) 落点半台判定 + 两半台交替过滤
# =====================================================================
def _landing_half(landing):
    txy = landing.get("table_xy")
    if txy is None:
        return None
    return 'FAR' if txy[1] < TABLE_LEN_M * 1000 / 2.0 else 'NEAR'


def filter_alternating_landings(landings, debug=False, cut_splits=None):
    if not landings:
        return []
    ordered = sorted(landings, key=lambda lp: lp["frame"])
    kept, last_half, last_f, n_drop = [], None, None, 0
    for lp in ordered:
        f_cur = lp["frame"]
        # 若两落点之间跨越了导播切镜边界, 重置半台交替状态(兼容正反机位 NEAR/FAR 对调)
        if cut_splits and last_f is not None:
            ci = bisect.bisect_right(cut_splits, last_f)
            if ci < len(cut_splits) and cut_splits[ci] <= f_cur:
                last_half = None
        half = lp.get("half") or _landing_half(lp)
        if half is None or half == last_half:
            n_drop += 1
            continue
        kept.append(lp)
        last_half = half
        last_f = f_cur
    if debug and n_drop > 0:
        log(f"    落点交替过滤: {len(ordered)} → {len(kept)} 个落点 (剔除 {n_drop})")
    return kept


def build_landing_rally_index(segments, rally_starts_by_seg, landing_all,
                              debug=False, cut_frames=None):
    cut_splits = sorted(cut_frames) if cut_frames else None

    def seg_of_frame(f):
        for i, (s, e) in enumerate(segments):
            if s <= f <= e:
                return i
        return -1

    raw_by_seg = defaultdict(list)
    for lp in landing_all:
        si = seg_of_frame(lp["frame"])
        if si >= 0:
            raw_by_seg[si].append(lp)

    landing_by_seg = defaultdict(list)
    landing_rally_id = {}
    for si, (s, e) in enumerate(segments):
        seg_landings = sorted(raw_by_seg.get(si, []), key=lambda lp: lp["frame"])
        if not seg_landings:
            continue
        rally_starts = sorted(rally_starts_by_seg.get(si, []))
        bounds = rally_starts if rally_starts else [s]
        if debug:
            log(f"    片段{si}: 落点交替过滤 (回合边界帧={bounds})")
        for bi in range(len(bounds)):
            lo = bounds[bi]
            hi = bounds[bi + 1] if bi + 1 < len(bounds) else (e + 1)
            group = [lp for lp in seg_landings if lo <= lp["frame"] < hi]
            if not group:
                continue
            kept = filter_alternating_landings(group, debug=debug, cut_splits=cut_splits)
            for lp in kept:
                landing_rally_id[(si, lp["frame"])] = bi
            landing_by_seg[si].extend(kept)
        landing_by_seg[si].sort(key=lambda lp: lp["frame"])
    return landing_by_seg, landing_rally_id


# =====================================================================
#  6) 剪辑片段计算
# =====================================================================
def _min_side_bounce_count(r, bounce_far, bounce_near):
    """回合 [start,end] 区间内两半台各自落点数, 取较少一侧; 无落点信息返回 0。"""
    if not bounce_far and not bounce_near:
        return 0
    s, e = r["start_frame"], r["end_frame"]
    return min(bisect.bisect_right(bounce_far, e) - bisect.bisect_left(bounce_far, s),
               bisect.bisect_right(bounce_near, e) - bisect.bisect_left(bounce_near, s))


def _rally_avg_speeds_px(rallies, ball_speed_table):
    """计算每个回合的平均球速 (px/s, 仅非零帧), 返回 [(avg_sp, r)] 按球速降序。

    效率: ball_speed_table 预展平为 numpy 数组 (按帧号索引), 每个回合切片+掩码求一次均值。
    回合区间外/缺失速度数据帧不参与平均; 无速度数据的回合返回 0.0。"""
    if ball_speed_table:
        max_f = max(ball_speed_table.keys()) + 1
        px_s_arr = np.zeros(max_f, dtype=np.float64)
        for f, st in ball_speed_table.items():
            v = st.get("px_s")
            if v and v > 0:
                px_s_arr[f] = v
    else:
        px_s_arr = np.zeros(0, dtype=np.float64)
    arr_len = px_s_arr.shape[0]
    out = []
    for r in rallies:
        s = r["start_frame"]
        e = min(r["end_frame"] + 1, arr_len)
        if s >= arr_len or e <= s:
            out.append((0.0, r))
            continue
        slice_sp = px_s_arr[s:e]
        mask = slice_sp > 0
        out.append((float(slice_sp[mask].mean()) if mask.any() else 0.0, r))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def rally_number_map(rallies):
    """回合起始帧 → 1-based 回合序号 (按开始时间排序), 供片段日志对照。"""
    ordered = sorted(rallies or [], key=lambda x: int(x.get("start_frame", 0)))
    return {int(r.get("start_frame", -1)): int(r.get("rally_no") or i + 1)
            for i, r in enumerate(ordered)}


def _fmt_rally_nos(nums):
    """把回合序号列表压成紧凑区间文本: [1,2,3,5] → '1-3,5'。"""
    nums = sorted(set(int(n) for n in nums if n))
    if not nums:
        return "?"
    parts, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        parts.append(f"{start}-{prev}" if prev > start else str(start))
        start = prev = n
    parts.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(parts)


def build_segments(rallies, fps, total_frames, args, bounce_halves=None,
                   min_bounce_count=0, ball_speed_table=None, speed_top_n=0):
    # 优先级: --min-rally-frames (旧参数, 帧) > --min-rally-seconds (秒, 默认 1.5)
    _legacy_frames = getattr(args, "min_rally_frames", None)
    if _legacy_frames:
        min_frames = int(_legacy_frames)
        log(f"   有效回合阈值: {min_frames} 帧 (--min-rally-frames 旧参数)")
    else:
        min_seconds = float(getattr(args, "min_rally_seconds", 1.5) or 1.5)
        min_frames = max(1, int(round(min_seconds * fps)))
        log(f"   有效回合阈值: {min_seconds:.2f}s = {min_frames} 帧 (@{fps:.2f}fps)")
    pre = int(args.pre_buffer * fps)
    post = int(args.post_buffer * fps)
    merge_gap = int(args.merge_gap * fps)
    # 落点半台索引 (短回合豁免用)
    bounce_far = []
    bounce_near = []
    if bounce_halves:
        bounce_far = sorted(f for f, h in bounce_halves.items() if h == "FAR")
        bounce_near = sorted(f for f, h in bounce_halves.items() if h == "NEAR")
    # 球速豁免: 平均球速前 speed_top_n 名的回合无条件视为有效
    speed_top_ids = set()
    if ball_speed_table and speed_top_n > 0 and rallies:
        speed_top_ids = {id(r) for _, r in
                         _rally_avg_speeds_px(rallies, ball_speed_table)[:speed_top_n]}
    valid_rallies = []
    for r in rallies:
        dur_frames = r["end_frame"] - r["start_frame"] + 1
        if dur_frames >= min_frames:
            valid_rallies.append(r)                       # 时长达标
        elif _min_side_bounce_count(r, bounce_far, bounce_near) >= min_bounce_count:
            valid_rallies.append(r)                       # 短回合豁免: 落点充分
        elif id(r) in speed_top_ids:
            valid_rallies.append(r)                       # 球速 top-N 豁免
    if not valid_rallies:
        return [], {}
    buffed = []
    for r in valid_rallies:
        bs = max(0, r["start_frame"] - pre)
        be = min(total_frames - 1, r["end_frame"] + post)
        buffed.append((bs, be, r["start_frame"]))
    buffed.sort(key=lambda x: (x[0], x[1]))
    merged = [[buffed[0][0], buffed[0][1], [buffed[0][2]]]]
    for bs, be, raw_s in buffed[1:]:
        if bs - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], be)
            merged[-1][2].append(raw_s)
        else:
            merged.append([bs, be, [raw_s]])
    segments = [(int(s), int(e)) for s, e, _ in merged]
    rally_starts_by_seg = {si: sorted(set(int(x) for x in raw_starts))
                           for si, (_, _, raw_starts) in enumerate(merged)}
    return segments, rally_starts_by_seg


def build_rally_shots_in_window(events_sorted, ev_frames, lo_f, hi_f, fps):
    """统计 [lo_f, hi_f) 区间内的逻辑回合击球板序 [(trigger_frame, shot_kmh), ...]。

    规则:
      - hit 计为一板起点; 紧随其后 0.90s 内的落台 bounce 归入同一板 (发球首板允许吸收两半台连续两跳);
      - 若某板球拍被遮挡漏检 hit, 则独立的台面 bounce 自动补计为一板。
    """
    if not events_sorted or hi_f <= lo_f:
        return []
    i0 = bisect.bisect_left(ev_frames, lo_f)
    i1 = bisect.bisect_left(ev_frames, hi_f)
    if i0 >= i1:
        return []
    pair_win = max(2, int(round(fps * 0.90)))
    serve_b2_win = max(2, int(round(fps * 0.70)))
    shots = []
    pending_hit_idx = None
    pending_hit_f = -10 ** 9
    serve_b1_f = None
    for k in range(i0, i1):
        ev = events_sorted[k]
        ef = ev["frame"]
        spd = float(ev.get("speed_kmh") or 0.0)
        if ev["type"] == "hit":
            shots.append([ef, spd])
            pending_hit_idx = len(shots) - 1
            pending_hit_f = ef
        elif ev["type"] == "bounce":
            if pending_hit_idx is not None and (ef - pending_hit_f) <= pair_win:
                if spd > shots[pending_hit_idx][1]:
                    shots[pending_hit_idx][1] = spd
                if len(shots) == 1 and serve_b1_f is None:
                    serve_b1_f = ef
                else:
                    pending_hit_idx = None
            elif len(shots) == 1 and serve_b1_f is not None and (ef - serve_b1_f) <= serve_b2_win:
                if spd > shots[0][1]:
                    shots[0][1] = spd
                serve_b1_f = None
                pending_hit_idx = None
            else:
                shots.append([ef, spd])
                if len(shots) == 1:
                    serve_b1_f = ef
                pending_hit_idx = None
    return shots


def _pick_top_speed_segments(rallies, ball_speed_table, fps, total_frames,
                              top_n=7, min_duration=10.0,
                              pre_buffer=0.5, post_buffer=1.5,
                              bounce_halves=None, min_bounce_count=0,
                              pr_data=None, events=None):
    """筛选并综合排序前置精彩回合:
    候选门槛: 合并前时长 >= min_duration 或 落点数较少半台的落点数 > min_bounce_count。
    综合高光打分: 融合平均球速 + 对阵双方跑动总跨度 + 挥拍峰值速度 + 相持板数,
    既保留暴冲快球, 也能选出中远台大范围跑动救球/放高球攻防的神仙回合。
    """
    if top_n <= 0 or not rallies:
        return [], {}
    bounce_far = []
    bounce_near = []
    if bounce_halves:
        bounce_far = sorted(f for f, h in bounce_halves.items() if h == "FAR")
        bounce_near = sorted(f for f, h in bounce_halves.items() if h == "NEAR")

    valid = [r for r in rallies if (r.get("duration", 0) >= min_duration
                                    or _min_side_bounce_count(r, bounce_far, bounce_near) > min_bounce_count)]
    if not valid:
        return [], {}

    sp_map = {id(r): sp for sp, r in _rally_avg_speeds_px(valid, ball_speed_table)}
    # 高光球速门槛: 平均球速处于候选回合后 50% 的回合不参与高光挑选
    n_before_speed_filter = len(valid)
    speed_vals = [sp_map.get(id(r), 0.0) for r in valid]
    speed_cutoff = 0.0
    if len(valid) >= 2 and any(v > 0 for v in speed_vals):
        speed_cutoff = float(np.percentile(speed_vals, 50))
        if speed_cutoff > 0:
            kept = [r for r, v in zip(valid, speed_vals) if v >= speed_cutoff]
        else:
            kept = [r for r, v in zip(valid, speed_vals) if v > 0]
        if kept:
            valid = kept
        log(f"🎯 高光球速过滤: 中位线 {speed_cutoff:.0f}px/s, "
            f"剔除后50%回合 {n_before_speed_filter - len(valid)} 个 "
            f"({n_before_speed_filter} → {len(valid)})")
    if not valid:
        return [], {}
    step_px_dict = (pr_data or {}).get("player_step_px") or {}
    rspd_dict = (pr_data or {}).get("racket_speed_px") or {}

    max_f_needed = max((r["end_frame"] for r in valid), default=0) + 2
    if step_px_dict:
        step_prefix = np.zeros(max_f_needed + 1, dtype=np.float64)
        for fk, sv in step_px_dict.items():
            if 0 <= fk < max_f_needed:
                step_prefix[fk + 1] = sv
        np.cumsum(step_prefix, out=step_prefix)
    else:
        step_prefix = None

    if rspd_dict:
        rspd_arr = np.zeros(max_f_needed, dtype=np.float64)
        for fk, rv in rspd_dict.items():
            if 0 <= fk < max_f_needed:
                rspd_arr[fk] = rv
    else:
        rspd_arr = None

    events_sorted = sorted(events, key=lambda e: e["frame"]) if events else []
    ev_frames = [e["frame"] for e in events_sorted]

    metrics = []
    for r in valid:
        s, e = int(r["start_frame"]), int(r["end_frame"])
        sp_v = sp_map.get(id(r), 0.0)
        mv_v = float(step_prefix[min(e + 1, max_f_needed)] - step_prefix[min(s, max_f_needed)]) if step_prefix is not None else 0.0
        sw_v = 0.0
        if rspd_arr is not None and e >= s and s < max_f_needed:
            sl = rspd_arr[s:min(e + 1, max_f_needed)]
            nz = sl[sl > 0]
            if nz.size > 0:
                top_k = np.sort(nz)[-min(3, nz.size):]
                sw_v = float(top_k.mean())
        sh_cnt = len(build_rally_shots_in_window(events_sorted, ev_frames, s, e + 1, fps))
        metrics.append((r, sp_v, mv_v, sw_v, sh_cnt))

    max_sp = max((m[1] for m in metrics), default=0.0)
    max_mv = max((m[2] for m in metrics), default=0.0)
    max_sw = max((m[3] for m in metrics), default=0.0)
    has_pr = (max_mv > 1.0 or max_sw > 1.0)

    scored = []
    for r, sp_v, mv_v, sw_v, sh_cnt in metrics:
        n_sp = sp_v / (max_sp + 1e-6) if max_sp > 0 else 0.0
        n_mv = mv_v / (max_mv + 1e-6) if max_mv > 0 else 0.0
        n_sw = sw_v / (max_sw + 1e-6) if max_sw > 0 else 0.0
        n_sh = min(1.0, sh_cnt / 14.0)
        if has_pr:
            total_sc = 0.45 * n_sp + 0.25 * n_mv + 0.15 * n_sw + 0.15 * n_sh
        else:
            total_sc = 0.85 * n_sp + 0.15 * n_sh
        scored.append((total_sc, sp_v, sh_cnt, r))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    top = scored[:top_n]
    pre = int(pre_buffer * fps)
    post = int(post_buffer * fps)
    segments = []
    rally_starts_by_seg = {}
    for si, (_sc, _sp, _sh, r) in enumerate(top):
        bs = max(0, r["start_frame"] - pre)
        be = min(total_frames - 1, r["end_frame"] + post)
        segments.append((int(bs), int(be)))
        rally_starts_by_seg[si] = [r["start_frame"]]

    if top:
        sp_vals = [x[1] for x in top]
        sh_vals = [x[2] for x in top]
        rank_mode = "球速+跑动+挥拍+板数" if has_pr else "球速+板数"
        log(f"🎯 前置精彩回合: {len(rallies)}回合中{len(valid)}个通过筛选 "
            f"(时长>={min_duration}s 或 少落点半台落点>{min_bounce_count}), "
            f"按[{rank_mode}]综合排序取top{len(top)}, "
            f"球速{min(sp_vals):.0f}~{max(sp_vals):.0f}px/s, 板数{min(sh_vals)}~{max(sh_vals)}")
    return segments, rally_starts_by_seg


# =====================================================================
#  7) 渲染 — 特效系统（现代赛事战术玻璃卡：与移动端 fx_core.cpp 1:1 对齐）
# =====================================================================
_VECTOR_GLYPHS = {
    " ": (2.8, ()),
    "-": (4.0, (((0.8, 3.5), (3.2, 3.5)),)),
    ".": (2.6, (((1.2, 6.3), (1.4, 6.3)),)),
    "/": (3.8, (((3.1, 0.4), (0.9, 6.6)),)),
    ":": (2.6, (((1.2, 2.2), (1.4, 2.2)), ((1.2, 5.4), (1.4, 5.4)))),
    "0": (4.6, (((0.6, 1.2), (1.3, 0.4), (3.3, 0.4), (4.0, 1.2), (4.0, 5.8), (3.3, 6.6), (1.3, 6.6), (0.6, 5.8), (0.6, 1.2)),)),
    "1": (4.6, (((1.1, 1.6), (2.5, 0.4), (2.5, 6.6)), ((1.1, 6.6), (3.7, 6.6)))),
    "2": (4.6, (((0.7, 1.5), (1.4, 0.4), (3.3, 0.4), (4.0, 1.3), (4.0, 2.5), (0.6, 6.6), (4.1, 6.6)),)),
    "3": (4.6, (((0.7, 1.2), (1.4, 0.4), (3.2, 0.4), (3.9, 1.2), (3.9, 2.6), (3.1, 3.3), (1.8, 3.3)),
                ((3.1, 3.3), (4.0, 4.1), (4.0, 5.7), (3.2, 6.6), (1.3, 6.6), (0.6, 5.8)))),
    "4": (4.6, (((3.4, 6.6), (3.4, 0.4), (0.5, 4.6), (4.2, 4.6)),)),
    "5": (4.6, (((3.9, 0.4), (0.8, 0.4), (0.8, 3.2), (3.1, 3.2), (4.0, 4.0), (4.0, 5.7), (3.2, 6.6), (1.3, 6.6), (0.6, 5.8)),)),
    "6": (4.6, (((3.7, 1.0), (3.0, 0.4), (1.5, 0.4), (0.7, 1.3), (0.7, 5.7), (1.4, 6.6), (3.3, 6.6), (4.0, 5.7), (4.0, 4.1), (3.3, 3.3), (1.4, 3.3), (0.7, 4.1)),)),
    "7": (4.6, (((0.6, 0.4), (4.0, 0.4), (1.8, 6.6)),)),
    "8": (4.6, (((1.4, 3.4), (0.7, 2.6), (0.7, 1.2), (1.4, 0.4), (3.2, 0.4), (3.9, 1.2), (3.9, 2.6), (3.2, 3.4),
                 (1.4, 3.4), (0.6, 4.2), (0.6, 5.8), (1.4, 6.6), (3.2, 6.6), (4.0, 5.8), (4.0, 4.2), (3.2, 3.4)),)),
    "9": (4.6, (((0.9, 6.0), (1.6, 6.6), (3.1, 6.6), (3.9, 5.7), (3.9, 1.3), (3.2, 0.4), (1.3, 0.4), (0.6, 1.3), (0.6, 2.9), (1.3, 3.7), (3.2, 3.7), (3.9, 2.9)),)),
    "A": (4.6, (((0.4, 6.6), (2.3, 0.4), (4.2, 6.6)), ((1.1, 4.6), (3.5, 4.6)))),
    "B": (4.6, (((0.7, 6.6), (0.7, 0.4), (2.9, 0.4), (3.7, 1.1), (3.7, 2.6), (2.9, 3.4), (0.7, 3.4)),
                ((2.9, 3.4), (3.9, 4.2), (3.9, 5.8), (2.9, 6.6), (0.7, 6.6)))),
    "C": (4.6, (((4.0, 1.3), (3.2, 0.4), (1.4, 0.4), (0.6, 1.3), (0.6, 5.7), (1.4, 6.6), (3.2, 6.6), (4.0, 5.7)),)),
    "D": (4.6, (((0.7, 6.6), (0.7, 0.4), (2.7, 0.4), (3.9, 1.5), (3.9, 5.5), (2.7, 6.6), (0.7, 6.6)),)),
    "E": (4.4, (((3.9, 0.4), (0.7, 0.4), (0.7, 6.6), (3.9, 6.6)), ((0.7, 3.4), (3.3, 3.4)))),
    "F": (4.3, (((3.9, 0.4), (0.7, 0.4), (0.7, 6.6)), ((0.7, 3.5), (3.3, 3.5)))),
    "G": (4.6, (((4.0, 1.3), (3.2, 0.4), (1.4, 0.4), (0.6, 1.3), (0.6, 5.7), (1.4, 6.6), (3.4, 6.6), (4.0, 5.8), (4.0, 3.7), (2.4, 3.7)),)),
    "H": (4.6, (((0.7, 0.4), (0.7, 6.6)), ((3.9, 0.4), (3.9, 6.6)), ((0.7, 3.4), (3.9, 3.4)))),
    "I": (2.8, (((1.4, 0.4), (1.4, 6.6)),)),
    "J": (4.3, (((3.6, 0.4), (3.6, 5.5), (2.8, 6.6), (1.3, 6.6), (0.6, 5.7)),)),
    "K": (4.5, (((0.7, 0.4), (0.7, 6.6)), ((3.9, 0.4), (0.8, 3.6), (4.0, 6.6)))),
    "L": (4.3, (((0.7, 0.4), (0.7, 6.6), (3.9, 6.6)),)),
    "M": (4.8, (((0.6, 6.6), (0.6, 0.4), (2.4, 4.2), (4.2, 0.4), (4.2, 6.6)),)),
    "N": (4.6, (((0.7, 6.6), (0.7, 0.4), (3.9, 6.6), (3.9, 0.4)),)),
    "O": (4.6, (((0.6, 1.3), (1.4, 0.4), (3.2, 0.4), (4.0, 1.3), (4.0, 5.7), (3.2, 6.6), (1.4, 6.6), (0.6, 5.7), (0.6, 1.3)),)),
    "P": (4.5, (((0.7, 6.6), (0.7, 0.4), (3.1, 0.4), (3.9, 1.2), (3.9, 2.8), (3.1, 3.6), (0.7, 3.6)),)),
    "Q": (4.6, (((0.6, 1.3), (1.4, 0.4), (3.2, 0.4), (4.0, 1.3), (4.0, 5.7), (3.2, 6.6), (1.4, 6.6), (0.6, 5.7), (0.6, 1.3)),
                ((2.8, 5.1), (4.3, 6.8)))),
    "R": (4.6, (((0.7, 6.6), (0.7, 0.4), (3.1, 0.4), (3.9, 1.2), (3.9, 2.7), (3.1, 3.5), (0.7, 3.5)),
                ((2.5, 3.5), (4.0, 6.6)))),
    "S": (4.6, (((3.9, 1.2), (3.2, 0.4), (1.4, 0.4), (0.7, 1.2), (0.7, 2.4), (1.4, 3.2), (3.2, 3.6), (4.0, 4.4), (4.0, 5.8), (3.2, 6.6), (1.4, 6.6), (0.6, 5.8)),)),
    "T": (4.6, (((0.4, 0.4), (4.2, 0.4)), ((2.3, 0.4), (2.3, 6.6)))),
    "U": (4.6, (((0.7, 0.4), (0.7, 5.7), (1.5, 6.6), (3.1, 6.6), (3.9, 5.7), (3.9, 0.4)),)),
    "V": (4.6, (((0.5, 0.4), (2.3, 6.6), (4.1, 0.4)),)),
    "W": (5.0, (((0.4, 0.4), (1.4, 6.6), (2.5, 2.6), (3.6, 6.6), (4.6, 0.4)),)),
    "X": (4.6, (((0.6, 0.4), (4.0, 6.6)), ((4.0, 0.4), (0.6, 6.6)))),
    "Y": (4.6, (((0.6, 0.4), (2.3, 3.6), (4.0, 0.4)), ((2.3, 3.6), (2.3, 6.6)))),
    "Z": (4.6, (((0.6, 0.4), (4.0, 0.4), (0.6, 6.6), (4.0, 6.6)),)),
}

_VEC_MASK_CACHE = {}
_VEC_SPRITE_CACHE = {}
_CONE_SPRITE_CACHE = {}


def _measure_vec_text(text, height_px):
    if not text:
        return 0.0
    sc = height_px / 7.0
    tracking = 1.35
    total = 0.0
    n = len(text)
    for idx, ch in enumerate(text):
        g = _VECTOR_GLYPHS.get(ch.upper(), _VECTOR_GLYPHS[" "])
        total += g[0] * sc
        if idx + 1 < n:
            total += tracking * sc
    return total


def _premul_to_u8_pair(premul_bgra_f32):
    """将 (H, W, 4) 预乘 BGRA float32 转为 OpenCV C++ SIMD 定点混合对 (pre_u8, inv_u8)。"""
    pre_u8 = np.ascontiguousarray(
        np.clip(np.rint(premul_bgra_f32[:, :, :3]), 0.0, 255.0).astype(np.uint8)
    )
    inv_a = np.clip(np.rint((1.0 - premul_bgra_f32[:, :, 3]) * 255.0), 0.0, 255.0).astype(np.uint8)
    inv_u8 = np.ascontiguousarray(np.repeat(inv_a[:, :, None], 3, axis=2))
    return pre_u8, inv_u8


def _blend_u8_pair_roi(frame, x0, y0, pre_u8, inv_u8):
    """使用 OpenCV SIMD 定点指令将预乘对 (pre_u8, inv_u8) 原地混合到 frame(uint8)。"""
    fh, fw = frame.shape[:2]
    lh, lw = pre_u8.shape[:2]
    ix0, iy0 = int(x0), int(y0)
    cx0, cy0 = max(0, ix0), max(0, iy0)
    cx1, cy1 = min(fw, ix0 + lw), min(fh, iy0 + lh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    dst = frame[cy0:cy1, cx0:cx1]
    pre_s = pre_u8[cy0 - iy0:cy1 - iy0, cx0 - ix0:cx1 - ix0]
    inv_s = inv_u8[cy0 - iy0:cy1 - iy0, cx0 - ix0:cx1 - ix0]
    tmp = cv2.multiply(dst, inv_s, scale=1.0 / 255.0)
    cv2.add(tmp, pre_s, dst=dst)


def _get_vec_text_mask(text, height_px, stroke_ratio):
    h_q = round(height_px, 2)
    r_q = round(stroke_ratio, 3)
    key = (text, h_q, r_q)
    cached = _VEC_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    thick = max(1.1, height_px * stroke_ratio)
    tw = _measure_vec_text(text, height_px)
    pad = thick + 2.0
    mw = max(2, int(math.ceil(tw + pad * 2.0)))
    mh = max(2, int(math.ceil(height_px + pad * 2.0)))
    ss = 3
    canvas = np.zeros((mh * ss, mw * ss), dtype=np.uint8)
    sc = height_px / 7.0
    tracking = 1.35
    r_ss = max(1, int(round(thick * ss * 0.5)))
    cx = pad
    for ch in text:
        g = _VECTOR_GLYPHS.get(ch.upper(), _VECTOR_GLYPHS[" "])
        for st in g[1]:
            pts_ss = [(int(round((cx + px * sc) * ss)),
                       int(round((pad + py * sc) * ss))) for px, py in st]
            if len(pts_ss) == 1:
                cv2.circle(canvas, pts_ss[0], r_ss, 255, -1, cv2.LINE_AA)
            elif len(pts_ss) >= 2:
                if len(pts_ss) == 2 and pts_ss[0] == pts_ss[1]:
                    cv2.circle(canvas, pts_ss[0], r_ss, 255, -1, cv2.LINE_AA)
                else:
                    for j in range(1, len(pts_ss)):
                        cv2.line(canvas, pts_ss[j - 1], pts_ss[j], 255,
                                 max(1, r_ss * 2), cv2.LINE_AA)
                    for pt in pts_ss:
                        cv2.circle(canvas, pt, r_ss, 255, -1, cv2.LINE_AA)
        cx += (g[0] + tracking) * sc
    mask_1x = cv2.resize(canvas, (mw, mh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    cached = (pad, mask_1x)
    if len(_VEC_MASK_CACHE) > 512:
        _VEC_MASK_CACHE.clear()
    _VEC_MASK_CACHE[key] = cached
    return cached


def _paint_vec_text_premul(buf, ox, oy, x, y, height_px, stroke_ratio, text, bgr, alpha=1.0, shadow=True):
    """直接将矢量文本（含可选阴影）合成到预乘 BGRA float32 缓冲 buf 上。"""
    if not text or height_px < 1.5 or alpha <= 1e-4:
        return
    pad, mask_1x = _get_vec_text_mask(text, height_px, stroke_ratio)
    lh, lw = buf.shape[:2]
    mh, mw = mask_1x.shape[:2]

    def _stamp(px, py, col, al):
        ix0, iy0 = int(round(px - pad)) - ox, int(round(py - pad)) - oy
        cx0, cy0 = max(0, ix0), max(0, iy0)
        cx1, cy1 = min(lw, ix0 + mw), min(lh, iy0 + mh)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        m = mask_1x[cy0 - iy0:cy1 - iy0, cx0 - ix0:cx1 - ix0]
        _paint_premul_over(buf[cy0:cy1, cx0:cx1], m, np.array(col, dtype=np.float32), al)

    if shadow:
        thick = max(1.1, height_px * stroke_ratio)
        sh_off = max(0.8, thick * 0.42)
        _stamp(x + sh_off, y + sh_off, _HUD["text_shadow"], alpha * 0.72)
    _stamp(x, y, bgr, alpha)


def _draw_vec_text(frame, x, y, height_px, stroke_ratio, text, bgr, alpha=1.0, shadow=True):
    """整串矢量文字 Sprite 缓存（含阴影合并），命中时单次 OpenCV SIMD 混合。"""
    if not text or height_px < 1.5 or alpha <= 1e-4:
        return
    bgr_k = (int(round(bgr[0])), int(round(bgr[1])), int(round(bgr[2])))
    key = (text, round(height_px, 2), round(stroke_ratio, 3), bgr_k, round(alpha, 2), bool(shadow))
    cached = _VEC_SPRITE_CACHE.get(key)
    if cached is None:
        pad, mask_1x = _get_vec_text_mask(text, height_px, stroke_ratio)
        thick = max(1.1, height_px * stroke_ratio)
        sh_off = max(0.8, thick * 0.42) if shadow else 0.0
        sh_px = int(round(sh_off))
        mh, mw = mask_1x.shape[:2]
        buf = np.zeros((mh + max(0, sh_px), mw + max(0, sh_px), 4), dtype=np.float32)
        if shadow:
            _paint_premul_over(buf[sh_px:sh_px + mh, sh_px:sh_px + mw],
                               mask_1x, np.array(_HUD["text_shadow"], dtype=np.float32), alpha * 0.72)
        _paint_premul_over(buf[0:mh, 0:mw], mask_1x, np.array(bgr, dtype=np.float32), alpha)
        pre_u8, inv_u8 = _premul_to_u8_pair(buf)
        cached = (pad, pre_u8, inv_u8)
        if len(_VEC_SPRITE_CACHE) > 512:
            _VEC_SPRITE_CACHE.clear()
        _VEC_SPRITE_CACHE[key] = cached
    pad, pre_u8, inv_u8 = cached
    _blend_u8_pair_roi(frame, round(x - pad), round(y - pad), pre_u8, inv_u8)


def _draw_cone_sprite(frame, cx, cy, r_in, r_out, ang_rad, half_span, slot, es, bgr, a_in=0.42):
    """按 5° 分箱缓存球员 ±38° 径向渐变光锥 Sprite，单次 SIMD 贴图。"""
    ang_bin = int(round(math.degrees(ang_rad) / 5.0)) % 72
    key = (slot, ang_bin, round(es, 2))
    cached = _CONE_SPRITE_CACHE.get(key)
    if cached is None:
        pad = int(math.ceil(r_out + 2.0))
        sz = pad * 2 + 1
        ang_c = math.radians(ang_bin * 5.0)
        xs = (np.arange(sz, dtype=np.float32) - pad)[None, :]
        ys = (np.arange(sz, dtype=np.float32) - pad)[:, None]
        dist = np.hypot(xs, ys)
        ang = np.arctan2(ys, xs)
        da = np.arctan2(np.sin(ang - ang_c), np.cos(ang - ang_c))
        t_ang = da / half_span
        ang_cov = np.clip((half_span - np.abs(da)) * np.maximum(dist, 1.0) + 0.5, 0.0, 1.0)
        edge = np.clip(1.0 - 0.55 * (t_ang * t_ang), 0.0, 1.0)
        rad_cov = np.clip(r_out + 0.5 - dist, 0.0, 1.0) * np.clip(dist - r_in + 0.5, 0.0, 1.0)
        rt = np.clip((dist - r_in) / max(1e-4, r_out - r_in), 0.0, 1.0)
        a = ang_cov * rad_cov * edge * (a_in * (1.0 - rt))
        buf = np.zeros((sz, sz, 4), dtype=np.float32)
        col = np.array(bgr, dtype=np.float32).reshape(1, 1, 3)
        buf[:, :, :3] = col * a[:, :, None]
        buf[:, :, 3] = a
        pre_u8, inv_u8 = _premul_to_u8_pair(buf)
        cached = (pad, pre_u8, inv_u8)
        if len(_CONE_SPRITE_CACHE) > 256:
            _CONE_SPRITE_CACHE.clear()
        _CONE_SPRITE_CACHE[key] = cached
    pad, pre_u8, inv_u8 = cached
    _blend_u8_pair_roi(frame, round(cx) - pad, round(cy) - pad, pre_u8, inv_u8)


def _sdf_rounded_box_mask(xs, ys, x0, y0, x1, y1, radius):
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hw = max(0.0, 0.5 * (x1 - x0))
    hh = max(0.0, 0.5 * (y1 - y0))
    r = _clamp(radius, 0.0, min(hw, hh))
    qx = np.abs(xs - cx) - (hw - r)
    qy = np.abs(ys - cy) - (hh - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _paint_premul_over(dst, mask, bgr, alpha):
    """dst 为 (H, W, 4) 预乘 BGRA float32，在其上做 source-over 合成纯色/渐变层。"""
    a = np.clip(mask, 0.0, 1.0) * float(alpha)
    col = bgr.reshape(1, 1, 3) if bgr.ndim == 1 else bgr
    dst[:, :, :3] = col * a[:, :, None] + dst[:, :, :3] * (1.0 - a[:, :, None])
    dst[:, :, 3] = a + dst[:, :, 3] * (1.0 - a)


def _paint_rounded_rect_grad(dst, ox, oy, x0, y0, x1, y1, r, bgr_top, a_top, bgr_bot, a_bot):
    lh, lw = dst.shape[:2]
    xs = (np.arange(lw, dtype=np.float32) + ox + 0.5)[None, :]
    ys = (np.arange(lh, dtype=np.float32) + oy + 0.5)[:, None]
    dist = _sdf_rounded_box_mask(xs, ys, x0, y0, x1, y1, r)
    cov = np.clip(0.5 - dist, 0.0, 1.0)
    t = np.clip((ys - y0) / max(1e-4, y1 - y0), 0.0, 1.0)
    c0 = np.array(bgr_top, dtype=np.float32).reshape(1, 1, 3)
    c1 = np.array(bgr_bot, dtype=np.float32).reshape(1, 1, 3)
    grad_bgr = c0 * (1.0 - t[:, :, None]) + c1 * t[:, :, None]
    a = cov * (a_top * (1.0 - t) + a_bot * t)
    dst[:, :, :3] = grad_bgr * a[:, :, None] + dst[:, :, :3] * (1.0 - a[:, :, None])
    dst[:, :, 3] = a + dst[:, :, 3] * (1.0 - a)


def _paint_rounded_rect_stroke(dst, ox, oy, x0, y0, x1, y1, r, thick, bgr, alpha):
    lh, lw = dst.shape[:2]
    xs = (np.arange(lw, dtype=np.float32) + ox + 0.5)[None, :]
    ys = (np.arange(lh, dtype=np.float32) + oy + 0.5)[:, None]
    d_out = _sdf_rounded_box_mask(xs, ys, x0, y0, x1, y1, r)
    d_in = _sdf_rounded_box_mask(xs, ys, x0 + thick, y0 + thick, x1 - thick, y1 - thick, max(0.0, r - thick))
    cov = np.clip(0.5 - d_out, 0.0, 1.0) * np.clip(d_in + 0.5, 0.0, 1.0)
    _paint_premul_over(dst, cov, np.array(bgr, dtype=np.float32), alpha)


def _paint_rect_grad_premul(dst, ox, oy, x0, y0, x1, y1, bgr_top, a_top, bgr_bot, a_bot):
    lh, lw = dst.shape[:2]
    xs = (np.arange(lw, dtype=np.float32) + ox + 0.5)[None, :]
    ys = (np.arange(lh, dtype=np.float32) + oy + 0.5)[:, None]
    cov_x = np.clip(xs - x0 + 0.5, 0.0, 1.0) * np.clip(x1 - xs + 0.5, 0.0, 1.0)
    cov_y = np.clip(ys - y0 + 0.5, 0.0, 1.0) * np.clip(y1 - ys + 0.5, 0.0, 1.0)
    cov = cov_x * cov_y
    t = np.clip((ys - y0) / max(1e-4, y1 - y0), 0.0, 1.0)
    c0 = np.array(bgr_top, dtype=np.float32).reshape(1, 1, 3)
    c1 = np.array(bgr_bot, dtype=np.float32).reshape(1, 1, 3)
    grad_bgr = c0 * (1.0 - t[:, :, None]) + c1 * t[:, :, None]
    a = cov * (a_top * (1.0 - t) + a_bot * t)
    dst[:, :, :3] = grad_bgr * a[:, :, None] + dst[:, :, :3] * (1.0 - a[:, :, None])
    dst[:, :, 3] = a + dst[:, :, 3] * (1.0 - a)


def _paint_segment_premul(dst, ox, oy, x0, y0, x1, y1, thick, bgr, alpha, round_cap=True):
    lh, lw = dst.shape[:2]
    xs = (np.arange(lw, dtype=np.float32) + ox + 0.5)[None, :]
    ys = (np.arange(lh, dtype=np.float32) + oy + 0.5)[:, None]
    dx, dy = float(x1 - x0), float(y1 - y0)
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        dist = np.hypot(xs - x0, ys - y0)
    else:
        proj = ((xs - x0) * dx + (ys - y0) * dy) / l2
        t = np.clip(proj, 0.0, 1.0)
        dist = np.hypot(xs - (x0 + t * dx), ys - (y0 + t * dy))
        if not round_cap:
            dist = np.where((proj >= 0.0) & (proj <= 1.0), dist, 1e6)
    cov = np.clip(max(0.4, thick * 0.5) + 0.5 - dist, 0.0, 1.0)
    _paint_premul_over(dst, cov, np.array(bgr, dtype=np.float32), alpha)


def _paint_dashed_premul(dst, ox, oy, x0, y0, x1, y1, thick, dash, gap, bgr, alpha):
    dx, dy = float(x1 - x0), float(y1 - y0)
    length = math.hypot(dx, dy)
    if length < 0.5:
        return
    ux, uy = dx / length, dy / length
    step = max(2.0, float(dash + gap))
    d = 0.0
    while d < length:
        d2 = min(length, d + dash)
        _paint_segment_premul(dst, ox, oy, x0 + ux * d, y0 + uy * d, x0 + ux * d2, y0 + uy * d2,
                              thick, bgr, alpha, round_cap=True)
        d += step


def _paint_circle_premul(dst, ox, oy, cx, cy, rad, bgr, alpha):
    lh, lw = dst.shape[:2]
    xs = (np.arange(lw, dtype=np.float32) + ox + 0.5)[None, :]
    ys = (np.arange(lh, dtype=np.float32) + oy + 0.5)[:, None]
    cov = np.clip(rad + 0.5 - np.hypot(xs - cx, ys - cy), 0.0, 1.0)
    _paint_premul_over(dst, cov, np.array(bgr, dtype=np.float32), alpha)


class MiniTable:
    """右上角现代赛事战术玻璃卡（造型 A · 悬浮正交精修 + 按时序着色）。"""
    def __init__(self, frame_w, frame_h, fps=25.0):
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.fps = max(1.0, float(fps))
        self.ui_scale = _clamp(frame_h / 1080.0, 0.55, 2.2)
        self.margin_x = max(12.0, round(frame_w * 0.016))
        self.margin_y = max(12.0, round(frame_h * 0.022))
        self._x_max = TABLE_WID_M * 1000.0
        self._y_max = TABLE_LEN_M * 1000.0

        self._breadcrumbs = {0: deque(maxlen=18), 1: deque(maxlen=18)}
        self._card_cache = {}
        self._ripple_key = None
        self._ripple_age = -1
        self._prev_score_far = None
        self._prev_score_near = None
        self._far_pulse = 0
        self._near_pulse = 0

        self.last_card_w = min(210.0 * self.ui_scale, frame_w * 0.34)
        self.last_es = self.ui_scale
        self.last_speed_kmh = 0.0
        self.last_has_card = False

    def reset_breadcrumbs(self):
        self._breadcrumbs[0].clear()
        self._breadcrumbs[1].clear()
        self._ripple_key = None
        self._ripple_age = -1

    def _compute_layout(self, show_table_area, show_radar, show_score):
        us = self.ui_scale
        card_x1 = self.frame_w - self.margin_x
        card_y0 = self.margin_y
        card_pad_x = 10.0 * us
        card_pad_y = 8.0 * us
        score_h = 34.0 * us
        card_radius = 10.0 * us
        tbl_w = tbl_h = pad_x = pad_y = arena_w = arena_h = 0.0
        has_main_card = False

        if show_table_area:
            has_main_card = True
            if show_radar:
                tbl_h = 232.0 * us
                tbl_w = tbl_h / TABLE_RATIO
                pad_x = tbl_w * 0.32
                pad_y = tbl_h * 0.18
            else:
                tbl_h = 260.0 * us
                tbl_w = tbl_h / TABLE_RATIO
                pad_x = 24.0 * us
                pad_y = 16.0 * us
            arena_w = tbl_w + 2.0 * pad_x
            arena_h = tbl_h + 2.0 * pad_y
            raw_card_w = arena_w + 2.0 * card_pad_x
            max_card_w = self.frame_w * 0.36
            card_s = (max_card_w / raw_card_w) if (raw_card_w > max_card_w and raw_card_w > 1.0) else 1.0
            es = us * card_s
            tbl_w *= card_s
            tbl_h *= card_s
            pad_x *= card_s
            pad_y *= card_s
            arena_w *= card_s
            arena_h *= card_s
            card_pad_x *= card_s
            card_pad_y *= card_s
            score_h *= card_s
            card_radius *= card_s
            card_w = arena_w + 2.0 * card_pad_x
            bar_sum = (2.0 * score_h) if show_score else 0.0
            card_h = card_pad_y * 2.0 + bar_sum + arena_h
        elif show_score:
            has_main_card = True
            card_w = min(188.0 * us, self.frame_w * 0.34)
            card_s = min(1.0, card_w / max(1.0, 188.0 * us))
            es = us * card_s
            score_h = 34.0 * es
            card_pad_x = 10.0 * es
            card_pad_y = 8.0 * es
            card_radius = 10.0 * es
            card_h = 2.0 * score_h + 2.0 * card_pad_y + 4.0 * es
        else:
            card_w = min(210.0 * us, self.frame_w * 0.34)
            card_s = min(1.0, card_w / max(1.0, 210.0 * us))
            es = us * card_s
            card_pad_x = 10.0 * es
            card_pad_y = 8.0 * es
            card_radius = 10.0 * es
            card_h = 0.0

        card_x0 = max(2.0, card_x1 - card_w)
        card_y1 = card_y0 + card_h
        return {
            "has_main_card": has_main_card,
            "show_table_area": show_table_area,
            "show_radar": show_radar,
            "show_score": show_score,
            "es": es,
            "card_x0": card_x0, "card_y0": card_y0,
            "card_x1": card_x1, "card_y1": card_y1,
            "card_w": card_w, "card_h": card_h,
            "card_pad_x": card_pad_x, "card_pad_y": card_pad_y,
            "score_h": score_h, "card_radius": card_radius,
            "tbl_w": tbl_w, "tbl_h": tbl_h,
            "pad_x": pad_x, "pad_y": pad_y,
            "arena_w": arena_w, "arena_h": arena_h,
        }

    def _get_baked_card(self, lay):
        key = (lay["show_table_area"], lay["show_radar"], lay["show_score"])
        cached = self._card_cache.get(key)
        if cached is not None:
            return cached
        es = lay["es"]
        cx0, cy0, cx1, cy1 = lay["card_x0"], lay["card_y0"], lay["card_x1"], lay["card_y1"]
        ox = int(math.floor(cx0 - 4.0 * es))
        oy = int(math.floor(cy0 - 4.0 * es))
        ox1 = int(math.ceil(cx1 + 8.0 * es))
        oy1 = int(math.ceil(cy1 + 10.0 * es))
        buf = np.zeros((max(2, oy1 - oy), max(2, ox1 - ox), 4), dtype=np.float32)

        # 1) 圆角渐变玻璃底 + 1px 外边框 + 顶部 1px 高光
        _paint_rounded_rect_grad(buf, ox, oy, cx0, cy0, cx1, cy1, lay["card_radius"],
                                 _HUD["card_bg_top"], 0.82, _HUD["card_bg"], 0.78)
        _paint_rounded_rect_stroke(buf, ox, oy, cx0, cy0, cx1, cy1, lay["card_radius"],
                                   max(1.0, 1.0 * es), _HUD["card_border"], 0.28)
        _paint_segment_premul(buf, ox, oy, cx0 + lay["card_radius"], cy0 + 1.0 * es,
                              cx1 - lay["card_radius"], cy0 + 1.0 * es,
                              max(0.9, 1.0 * es), _HUD["card_highlight"], 0.15, round_cap=False)

        if lay["show_table_area"]:
            top_bar_h = lay["score_h"] if lay["show_score"] else 0.0
            ax0 = cx0 + lay["card_pad_x"]
            ay0 = cy0 + lay["card_pad_y"] + top_bar_h
            ax1 = ax0 + lay["arena_w"]
            ay1 = ay0 + lay["arena_h"]
            tx0 = ax0 + lay["pad_x"]
            ty0 = ay0 + lay["pad_y"]
            tx1 = tx0 + lay["tbl_w"]
            ty1 = ty0 + lay["tbl_h"]
            mid_y = 0.5 * (ty0 + ty1)
            mid_x = 0.5 * (tx0 + tx1)

            # 2) 雷达外扩沙盘 + 球网左右淡青短刻度
            if lay["show_radar"]:
                _paint_rounded_rect_grad(buf, ox, oy, ax0, ay0, ax1, ay1, 7.0 * es,
                                         _HUD["apron"], 0.62, _HUD["apron"], 0.62)
                _paint_rounded_rect_stroke(buf, ox, oy, ax0, ay0, ax1, ay1, 7.0 * es,
                                           max(0.8, 0.9 * es), _HUD["divider"], 0.18)
                tick_w = 8.0 * es
                _paint_segment_premul(buf, ox, oy, tx0 - 6.0 * es - tick_w, mid_y, tx0 - 6.0 * es, mid_y,
                                      max(1.0, 1.1 * es), _HUD["net_core"], 0.40, round_cap=True)
                _paint_segment_premul(buf, ox, oy, tx1 + 6.0 * es, mid_y, tx1 + 6.0 * es + tick_w, mid_y,
                                      max(1.0, 1.1 * es), _HUD["net_core"], 0.40, round_cap=True)

            # 3) 球台 2 层柔和偏移暗色外投影
            _paint_rounded_rect_grad(buf, ox, oy, tx0 + 2.0 * es, ty0 + 4.0 * es,
                                     tx1 + 5.0 * es, ty1 + 7.0 * es, 3.0 * es,
                                     _HUD["table_shadow"], 0.24, _HUD["table_shadow"], 0.24)
            _paint_rounded_rect_grad(buf, ox, oy, tx0 + 1.0 * es, ty0 + 2.0 * es,
                                     tx1 + 2.5 * es, ty1 + 3.5 * es, 2.0 * es,
                                     _HUD["table_shadow"], 0.42, _HUD["table_shadow"], 0.42)

            # 4) 球台深翡翠竖向渐变台面
            _paint_rect_grad_premul(buf, ox, oy, tx0, ty0, tx1, ty1,
                                    _HUD["table_top"], 0.90, _HUD["table_bot"], 0.90)

            # 5) 淡中线 + 白边线 + 形象球网（外晕 + 亮青核心 + 虚线网眼 + 双白网柱）
            lw_edge = max(1.4, 2.0 * es)
            lw_mid = max(0.8, 1.0 * es)
            _paint_segment_premul(buf, ox, oy, mid_x, ty0, mid_x, ty1, lw_mid,
                                  _HUD["table_center"], 0.42, round_cap=False)
            _paint_rounded_rect_stroke(buf, ox, oy, tx0, ty0, tx1, ty1, 1.0 * es, lw_edge,
                                       _HUD["table_line"], 0.92)
            net_ext = 5.0 * es
            nx0, nx1 = tx0 - net_ext, tx1 + net_ext
            _paint_segment_premul(buf, ox, oy, nx0, mid_y, nx1, mid_y,
                                  max(3.2, 4.4 * es), _HUD["net_glow"], 0.28, round_cap=True)
            _paint_segment_premul(buf, ox, oy, nx0, mid_y, nx1, mid_y,
                                  max(1.4, 1.8 * es), _HUD["net_core"], 0.95, round_cap=True)
            _paint_dashed_premul(buf, ox, oy, tx0 + 3.0 * es, mid_y, tx1 - 3.0 * es, mid_y,
                                 max(0.9, 1.0 * es), 3.2 * es, 3.0 * es, _HUD["net_post"], 0.55)
            post_r = max(1.8, 2.3 * es)
            for npx in (nx0, nx1):
                _paint_circle_premul(buf, ox, oy, npx, mid_y, post_r + 0.8 * es, _HUD["dot_outline"], 0.96)
                _paint_circle_premul(buf, ox, oy, npx, mid_y, post_r, _HUD["net_post"], 0.95)

        if lay["show_score"]:
            row_x0 = cx0 + lay["card_pad_x"]
            row_x1 = cx1 - lay["card_pad_x"]
            lw_div = max(0.8, 1.0 * es)
            if lay["show_table_area"]:
                div_top_y = cy0 + lay["card_pad_y"] + lay["score_h"]
                div_bot_y = cy1 - lay["card_pad_y"] - lay["score_h"]
                _paint_segment_premul(buf, ox, oy, row_x0, div_top_y, row_x1, div_top_y,
                                      lw_div, _HUD["divider"], 0.18, round_cap=False)
                _paint_segment_premul(buf, ox, oy, row_x0, div_bot_y, row_x1, div_bot_y,
                                      lw_div, _HUD["divider"], 0.18, round_cap=False)
            else:
                div_mid_y = cy0 + lay["card_pad_y"] + lay["score_h"] + 2.0 * es
                _paint_segment_premul(buf, ox, oy, row_x0, div_mid_y, row_x1, div_mid_y,
                                      lw_div, _HUD["divider"], 0.18, round_cap=False)
            far_cy = cy0 + lay["card_pad_y"] + lay["score_h"] * 0.5
            near_cy = (cy1 - lay["card_pad_y"] - lay["score_h"] * 0.5 if lay["show_table_area"]
                       else cy0 + lay["card_pad_y"] + lay["score_h"] + 4.0 * es + lay["score_h"] * 0.5)
            lbl_x = row_x0 + 3.5 * es + 6.5 * es
            lbl_h = 10.5 * es
            _paint_vec_text_premul(buf, ox, oy, lbl_x, far_cy - lbl_h * 0.5,
                                   lbl_h, 0.135, "FAR", _HUD["text_muted"])
            _paint_vec_text_premul(buf, ox, oy, lbl_x, near_cy - lbl_h * 0.5,
                                   lbl_h, 0.135, "NEAR", _HUD["text_muted"])

        pre_u8, inv_u8 = _premul_to_u8_pair(buf)
        self._card_cache[key] = (ox, oy, pre_u8, inv_u8)
        return self._card_cache[key]

    def _to_uv(self, txy):
        if txy is None:
            return None
        u = float(txy[0]) / self._x_max
        v = float(txy[1]) / self._y_max
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        return u, v

    def draw(self, frame, current_rally_points, show_landings=True,
             show_radar=False, frame_players=None,
             score_far=None, score_near=None):
        """绘制现代赛事战术玻璃卡, 返回卡片最底部像素 Y 坐标（无主卡片时返回 None）。"""
        show_table_area = bool(show_landings or show_radar)
        show_score = (score_far is not None or score_near is not None)
        lay = self._compute_layout(show_table_area, bool(show_radar), show_score)
        es = lay["es"]
        self.last_card_w = lay["card_w"]
        self.last_es = es
        self.last_has_card = lay["has_main_card"]

        # 更新最新单板球速（供下方融合胶囊速度区使用）
        last_sp = 0.0
        if show_landings and current_rally_points:
            for lp in reversed(current_rally_points):
                sp = lp.get("speed_kmh")
                if sp is not None and float(sp) >= 3.0:
                    last_sp = float(sp)
                    break
        self.last_speed_kmh = last_sp

        if not lay["has_main_card"]:
            return None

        # 合成静态预烘焙玻璃卡底图（图层 1-5 + 静态 FAR/NEAR 标签，单次 OpenCV SIMD 混合）
        ox, oy, pre_u8, inv_u8 = self._get_baked_card(lay)
        _blend_u8_pair_roi(frame, ox, oy, pre_u8, inv_u8)

        cx0, cy0, cx1, cy1 = lay["card_x0"], lay["card_y0"], lay["card_x1"], lay["card_y1"]
        if show_table_area:
            top_bar_h = lay["score_h"] if show_score else 0.0
            ax0 = cx0 + lay["card_pad_x"]
            ay0 = cy0 + lay["card_pad_y"] + top_bar_h
            ax1 = ax0 + lay["arena_w"]
            ay1 = ay0 + lay["arena_h"]
            tx0 = ax0 + lay["pad_x"]
            ty0 = ay0 + lay["pad_y"]
            tbl_w, tbl_h = lay["tbl_w"], lay["tbl_h"]
            mid_x = tx0 + 0.5 * tbl_w
            mid_y = ty0 + 0.5 * tbl_h

            def _uv_to_px(u, v, clamp_tbl=True):
                if clamp_tbl:
                    uc = _clamp(u, 0.0, 1.0)
                    vc = _clamp(v, 0.0, 1.0)
                    return tx0 + uc * tbl_w, ty0 + vc * tbl_h
                uc = _clamp(u, -0.28, 1.28)
                vc = _clamp(v, -0.18, 1.18)
                safe = 4.0 * es
                return (_clamp(tx0 + uc * tbl_w, ax0 + safe, ax1 - safe),
                        _clamp(ty0 + vc * tbl_h, ay0 + safe, ay1 - safe))

            mpts = []
            last_lp = None
            if show_landings and current_rally_points:
                for lp in current_rally_points:
                    uv = self._to_uv(lp.get("table_xy"))
                    if uv is None:
                        continue
                    bu, bv = uv
                    if not (-0.05 <= bu <= 1.05 and -0.05 <= bv <= 1.05):
                        continue
                    lpx, lpy = _uv_to_px(bu, bv, clamp_tbl=True)
                    mpts.append((lpx, lpy, lp))
                    last_lp = lp

            cur_radar = {}
            if show_radar and frame_players:
                for slot in (0, 1):
                    pinfo = frame_players.get(slot)
                    if pinfo and pinfo.get("table_xy") is not None:
                        uv = self._to_uv(pinfo["table_xy"])
                        if uv is not None:
                            rpx, rpy = _uv_to_px(uv[0], uv[1], clamp_tbl=False)
                            cur_radar[slot] = (rpx, rpy)
                            tr = self._breadcrumbs[slot]
                            if not tr or math.hypot(rpx - tr[-1][0], rpy - tr[-1][1]) >= 1.2 * es:
                                tr.append((rpx, rpy))

            rx0 = max(0, int(math.floor(ax0)))
            ry0 = max(0, int(math.floor(ay0)))
            rx1 = min(self.frame_w, int(math.ceil(ax1)))
            ry1 = min(self.frame_h, int(math.ceil(ay1)))
            arena_ok = (rx1 > rx0 and ry1 > ry0)

            def _lpt(px, py):
                return (int(round((px - rx0) * 16.0)), int(round((py - ry0) * 16.0)))

            def _gpt(px, py):
                return (int(round(px * 16.0)), int(round(py * 16.0)))

            def _r4(rad):
                return max(1, int(round(rad * 16.0)))

            has_trail = show_radar and any(len(self._breadcrumbs[s]) >= 2 for s in (0, 1))
            has_dash = (show_radar and show_landings and last_lp is not None
                        and bool(mpts) and last_lp.get("hitter_table_xy") is not None)
            has_lines = show_landings and len(mpts) >= 2
            has_old_pts = show_landings and len(mpts) >= 2
            has_cur_pt = show_landings and bool(mpts)

            # 6a) 淡层批量混合（alpha=0.36）：球员尾迹后半段 + 历史落点连线 + 最新连线外晕 + 最新落点外晕
            if arena_ok and (has_trail or has_lines or has_cur_pt):
                arena_roi = frame[ry0:ry1, rx0:rx1]
                roi_dim = arena_roi.copy()
                if has_trail:
                    for slot in (0, 1):
                        tr = list(self._breadcrumbs[slot])
                        n_tr = len(tr)
                        if n_tr < 2:
                            continue
                        base_c = _HUD["far_accent"] if slot == 0 else _HUD["near_accent"]
                        mid_bi = max(1, n_tr // 2)
                        for bi in range(1, mid_bi + 1):
                            t = bi / float(n_tr - 1)
                            cv2.line(roi_dim, _lpt(tr[bi - 1][0], tr[bi - 1][1]),
                                     _lpt(tr[bi][0], tr[bi][1]), base_c,
                                     max(1, int(round((1.0 + 1.4 * t) * es))), cv2.LINE_AA, shift=4)
                if has_lines:
                    n_m = len(mpts)
                    for i in range(1, n_m - 1):
                        x0_l, y0_l = mpts[i - 1][0], mpts[i - 1][1]
                        x1_l, y1_l = mpts[i][0], mpts[i][1]
                        if math.hypot(x1_l - x0_l, y1_l - y0_l) < 1.0:
                            continue
                        t = i / float(max(1, n_m - 1))
                        col = _lerp_color(_HUD["card_bg"], _HUD["landing_old"], 0.48 + 0.52 * t)
                        cv2.line(roi_dim, _lpt(x0_l, y0_l), _lpt(x1_l, y1_l), col,
                                 max(1, int(round((1.2 + 0.6 * t) * es))), cv2.LINE_AA, shift=4)
                    x0_l, y0_l = mpts[-2][0], mpts[-2][1]
                    x1_l, y1_l = mpts[-1][0], mpts[-1][1]
                    if math.hypot(x1_l - x0_l, y1_l - y0_l) >= 1.0:
                        cv2.line(roi_dim, _lpt(x0_l, y0_l), _lpt(x1_l, y1_l),
                                 _HUD["landing_line"], max(2, int(round(4.4 * es))), cv2.LINE_AA, shift=4)
                if has_cur_pt:
                    cv2.circle(roi_dim, _lpt(mpts[-1][0], mpts[-1][1]), _r4(9.0 * es),
                               _HUD["landing_line"], -1, cv2.LINE_AA, shift=4)
                cv2.addWeighted(roi_dim, 0.36, arena_roi, 0.64, 0, arena_roi)

            # 6b/7/8) 亮层批量混合（alpha=0.78）：尾迹前半段 + 击球站位虚线 + 最新连线核心 + 历史落点
            if arena_ok and (has_trail or has_dash or has_lines or has_old_pts):
                arena_roi = frame[ry0:ry1, rx0:rx1]
                roi_br = arena_roi.copy()
                if has_trail:
                    for slot in (0, 1):
                        tr = list(self._breadcrumbs[slot])
                        n_tr = len(tr)
                        if n_tr < 2:
                            continue
                        base_c = _HUD["far_accent"] if slot == 0 else _HUD["near_accent"]
                        mid_bi = max(1, n_tr // 2)
                        for bi in range(mid_bi + 1, n_tr):
                            t = bi / float(n_tr - 1)
                            cv2.line(roi_br, _lpt(tr[bi - 1][0], tr[bi - 1][1]),
                                     _lpt(tr[bi][0], tr[bi][1]), base_c,
                                     max(1, int(round((1.2 + 1.8 * t) * es))), cv2.LINE_AA, shift=4)
                if has_dash:
                    htxy = last_lp.get("hitter_table_xy")
                    huv = self._to_uv(htxy)
                    if huv is not None:
                        hx, hy = _uv_to_px(huv[0], huv[1], clamp_tbl=False)
                        hslot = last_lp.get("hitter_side")
                        if hslot not in (0, 1):
                            half = last_lp.get("half")
                            if half == "FAR":
                                hslot = 1
                            elif half == "NEAR":
                                hslot = 0
                            else:
                                hslot = 0 if float(htxy[1]) < self._y_max * 0.5 else 1
                        hc = _HUD["far_accent"] if hslot == 0 else _HUD["near_accent"]
                        dx, dy = mpts[-1][0] - hx, mpts[-1][1] - hy
                        dlen = math.hypot(dx, dy)
                        if dlen >= 0.5:
                            ux, uy = dx / dlen, dy / dlen
                            dash_l, gap_l = 5.0 * es, 4.0 * es
                            step_l = max(2.0, dash_l + gap_l)
                            lw_d = max(1, int(round(1.5 * es)))
                            d = 0.0
                            while d < dlen:
                                d2 = min(dlen, d + dash_l)
                                cv2.line(roi_br, _lpt(hx + ux * d, hy + uy * d),
                                         _lpt(hx + ux * d2, hy + uy * d2),
                                         hc, lw_d, cv2.LINE_AA, shift=4)
                                d += step_l
                if has_lines:
                    x0_l, y0_l = mpts[-2][0], mpts[-2][1]
                    x1_l, y1_l = mpts[-1][0], mpts[-1][1]
                    if math.hypot(x1_l - x0_l, y1_l - y0_l) >= 1.0:
                        for k in range(3):
                            t0_s, t1_s = k / 3.0, (k + 1) / 3.0
                            sx0, sy0 = _lerp(x0_l, x1_l, t0_s), _lerp(y0_l, y1_l, t0_s)
                            sx1, sy1 = _lerp(x0_l, x1_l, t1_s), _lerp(y0_l, y1_l, t1_s)
                            scol = _lerp_color(_HUD["landing_line"], _HUD["landing_new_core"], 0.5 * (t0_s + t1_s))
                            cv2.line(roi_br, _lpt(sx0, sy0), _lpt(sx1, sy1),
                                     scol, max(1, int(round((2.0 + 0.4 * t1_s) * es))), cv2.LINE_AA, shift=4)
                if has_old_pts:
                    n_m = len(mpts)
                    for i in range(n_m - 1):
                        t = (i / float(n_m - 2)) if n_m > 2 else 1.0
                        col_old = _lerp_color(_HUD["card_bg"], _HUD["landing_old"], 0.65 + 0.35 * t)
                        pt_l = _lpt(mpts[i][0], mpts[i][1])
                        cv2.circle(roi_br, pt_l, _r4(5.2 * es), _HUD["dot_outline"], -1, cv2.LINE_AA, shift=4)
                        cv2.circle(roi_br, pt_l, _r4(4.0 * es), col_old, -1, cv2.LINE_AA, shift=4)
                cv2.addWeighted(roi_br, 0.78, arena_roi, 0.22, 0, arena_roi)

            # 8b) 终端方向箭头
            if has_lines:
                x0_l, y0_l = mpts[-2][0], mpts[-2][1]
                x1_l, y1_l = mpts[-1][0], mpts[-1][1]
                seg_len = math.hypot(x1_l - x0_l, y1_l - y0_l)
                if seg_len > 14.0 * es:
                    ux = (x1_l - x0_l) / seg_len
                    uy = (y1_l - y0_l) / seg_len
                    nx, ny = -uy, ux
                    tip = _gpt(x1_l - ux * 6.5 * es, y1_l - uy * 6.5 * es)
                    bx, by = x1_l - ux * 13.5 * es, y1_l - uy * 13.5 * es
                    hw_a = 3.6 * es
                    tri_pts = np.array([tip, _gpt(bx + nx * hw_a, by + ny * hw_a),
                                        _gpt(bx - nx * hw_a, by - ny * hw_a)], dtype=np.int32)
                    cv2.fillConvexPoly(frame, tri_pts, _HUD["landing_new_core"], cv2.LINE_AA, shift=4)

            # 9) 球员定位图标：±38° 光锥 Sprite + 深描边圆 + 主色圆 + 冰白核心
            if show_radar:
                cone_ang = math.radians(38.0)
                cone_r = 16.0 * es
                for slot in (0, 1):
                    if slot in cur_radar:
                        rpx, rpy = cur_radar[slot]
                    elif self._breadcrumbs[slot]:
                        rpx, rpy = self._breadcrumbs[slot][-1]
                    else:
                        continue
                    pc = _HUD["far_accent"] if slot == 0 else _HUD["near_accent"]
                    ang = math.atan2(mid_y - rpy, mid_x - rpx)
                    _draw_cone_sprite(frame, rpx, rpy, 3.0 * es, cone_r, ang, cone_ang, slot, es, pc, 0.42)
                    pg = _gpt(rpx, rpy)
                    cv2.circle(frame, pg, _r4(6.2 * es), _HUD["dot_outline"], -1, cv2.LINE_AA, shift=4)
                    cv2.circle(frame, pg, _r4(5.0 * es), pc, -1, cv2.LINE_AA, shift=4)
                    cv2.circle(frame, pg, _r4(1.9 * es), _HUD["landing_new_core"], -1, cv2.LINE_AA, shift=4)

            # 10) 最新台面落点（0.35s 扩散涟漪 + 3 层高亮核心）
            if show_landings and mpts:
                cpx, cpy, clp = mpts[-1]
                r_key = (clp.get("frame"), round(cpx), round(cpy))
                if r_key != self._ripple_key:
                    self._ripple_key = r_key
                    self._ripple_age = 0
                ripple_dur = max(4, int(round(0.35 * self.fps)))
                if 0 <= self._ripple_age <= ripple_dur:
                    rt = self._ripple_age / float(ripple_dur)
                    r_rip = (6.0 + 13.0 * rt) * es
                    a_rip = 0.85 * (1.0 - rt)
                    r_pad = int(math.ceil(r_rip + 4.0))
                    rx0_r = max(0, int(round(cpx)) - r_pad)
                    ry0_r = max(0, int(round(cpy)) - r_pad)
                    rx1_r = min(self.frame_w, int(round(cpx)) + r_pad + 1)
                    ry1_r = min(self.frame_h, int(round(cpy)) + r_pad + 1)
                    if rx1_r > rx0_r and ry1_r > ry0_r and a_rip > 0.02:
                        dst_r = frame[ry0_r:ry1_r, rx0_r:rx1_r]
                        ov_r = dst_r.copy()
                        cv2.circle(ov_r, (int(round((cpx - rx0_r) * 16.0)), int(round((cpy - ry0_r) * 16.0))),
                                   _r4(max(0.8, r_rip - 0.8 * es)), _HUD["landing_line"],
                                   max(1, int(round(1.6 * es))), cv2.LINE_AA, shift=4)
                        cv2.addWeighted(ov_r, a_rip, dst_r, 1.0 - a_rip, 0, dst_r)
                    self._ripple_age += 1
                cg = _gpt(cpx, cpy)
                cv2.circle(frame, cg, _r4(6.8 * es), _HUD["dot_outline"], -1, cv2.LINE_AA, shift=4)
                cv2.circle(frame, cg, _r4(5.6 * es), _HUD["landing_line"], -1, cv2.LINE_AA, shift=4)
                cv2.circle(frame, cg, _r4(2.6 * es), _HUD["landing_new_core"], -1, cv2.LINE_AA, shift=4)
            elif show_landings:
                self._ripple_key = None
                self._ripple_age = -1

        # 11) 顶部 FAR / 底部 NEAR 比分带（静态标签已在底图，仅画竖光条 + 右对齐数字 Sprite）
        if show_score:
            f_val = int(score_far or 0)
            n_val = int(score_near or 0)
            pulse_dur = max(4, int(round(0.25 * self.fps)))
            if self._prev_score_far is not None and f_val > self._prev_score_far:
                self._far_pulse = pulse_dur
            if self._prev_score_near is not None and n_val > self._prev_score_near:
                self._near_pulse = pulse_dur
            self._prev_score_far = f_val
            self._prev_score_near = n_val

            def _pulse_boost(attr):
                pf = getattr(self, attr)
                if pf <= 0:
                    return 1.0
                t = pf / float(pulse_dur)
                setattr(self, attr, pf - 1)
                return 1.0 + 0.18 * math.sin(t * math.pi)

            far_boost = _pulse_boost("_far_pulse")
            near_boost = _pulse_boost("_near_pulse")
            row_x0 = cx0 + lay["card_pad_x"]
            row_x1 = cx1 - lay["card_pad_x"]
            far_cy = cy0 + lay["card_pad_y"] + lay["score_h"] * 0.5
            near_cy = (cy1 - lay["card_pad_y"] - lay["score_h"] * 0.5 if show_table_area
                       else cy0 + lay["card_pad_y"] + lay["score_h"] + 4.0 * es + lay["score_h"] * 0.5)

            for val, cy, acc, boost in (
                (f_val, far_cy, _HUD["far_accent"], far_boost),
                (n_val, near_cy, _HUD["near_accent"], near_boost),
            ):
                bar_w = 3.5 * es
                bar_h = 18.0 * es * (1.0 + 0.12 * (boost - 1.0) / 0.18)
                delta = (boost - 1.0) * 1.2 * 255.0
                bar_c = (int(min(255, acc[0] + delta)), int(min(255, acc[1] + delta)), int(min(255, acc[2] + delta)))
                bx_s4 = int(round((row_x0 + bar_w * 0.5) * 16.0))
                by0_s4 = int(round((cy - bar_h * 0.5 + bar_w * 0.5) * 16.0))
                by1_s4 = int(round((cy + bar_h * 0.5 - bar_w * 0.5) * 16.0))
                cv2.line(frame, (bx_s4, by0_s4), (bx_s4, by1_s4), bar_c,
                         max(1, int(round(bar_w))), cv2.LINE_AA, shift=4)
                s_txt = str(val)
                num_h = 21.0 * es * boost
                num_w = _measure_vec_text(s_txt, num_h)
                _draw_vec_text(frame, row_x1 - num_w, cy - num_h * 0.5,
                               num_h, 0.148, s_txt, _HUD["text_main"])

        return int(round(cy1))


class RallyCounterBadge:
    """右上角等宽融合数据胶囊（整卡预烘焙缓存 + OpenCV SIMD 混合）。"""
    def __init__(self, frame_w, frame_h, fps):
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.fps = max(1.0, float(fps))
        self.ui_scale = _clamp(frame_h / 1080.0, 0.55, 2.2)
        self.margin_x = max(12.0, round(frame_w * 0.016))
        self.margin_y = max(12.0, round(frame_h * 0.022))
        self.pop_max = max(3, int(round(self.fps * 0.14)))
        self._last_count = 0
        self._pop_t = 0
        self._cap_cache = {}

    def reset(self):
        self._last_count = 0
        self._pop_t = 0

    def draw(self, frame, shot_count, peak_kmh=0.0, anchor_y=None,
             last_speed_kmh=None, card_w=None, es=None,
             show_shots=True, show_speed=False, show_peak=True):
        shots = int(shot_count or 0)
        spd = float(last_speed_kmh or 0.0)
        pk = float(peak_kmh or 0.0)

        eff_show_shots = bool(show_shots and shots >= 2)
        eff_show_speed = bool(show_speed and spd >= 3.0)
        eff_show_peak = bool(show_peak and pk >= 15.0)
        if not (eff_show_shots or eff_show_speed or eff_show_peak):
            self._last_count = shots
            return

        if eff_show_shots and shots > self._last_count:
            self._pop_t = self.pop_max
        self._last_count = shots
        cur_pop = self._pop_t
        pop_boost = 1.0 + 0.16 * (cur_pop / float(max(1, self.pop_max)))
        if self._pop_t > 0:
            self._pop_t -= 1

        us = self.ui_scale
        if card_w is None or es is None:
            cw = min(210.0 * us, self.frame_w * 0.34)
            cs = min(1.0, cw / max(1.0, 210.0 * us))
            es = us * cs
        else:
            cw = float(card_w)
            es = float(es)

        cap_x1 = self.frame_w - self.margin_x
        cap_x0 = max(2.0, cap_x1 - cw)
        cap_gap = 8.0 * es
        cap_y0 = (float(anchor_y) + cap_gap) if anchor_y is not None else self.margin_y
        cap_pad_x = 10.0 * es
        cap_pad_y = 7.0 * es
        main_row_h = (36.0 * es) if (eff_show_shots or eff_show_speed) else 0.0
        bar_row_h = (6.0 * es) if eff_show_speed else 0.0
        peak_row_h = (22.0 * es) if eff_show_peak else 0.0
        cap_h = cap_pad_y * 2.0 + main_row_h + bar_row_h + peak_row_h
        cap_y1 = min(self.frame_h - 4.0, cap_y0 + cap_h)
        if cap_y1 - cap_y0 < 14.0 or cap_x1 - cap_x0 < 30.0:
            return

        spd_q = int(round(spd)) if eff_show_speed else 0
        pk_q = int(round(pk)) if eff_show_peak else 0
        sh_q = shots if eff_show_shots else 0
        key = (round(cap_x0, 1), round(cap_y0, 1), round(cw, 1), round(es, 2),
               eff_show_shots, eff_show_speed, eff_show_peak, sh_q, spd_q, pk_q, cur_pop)
        cached = self._cap_cache.get(key)
        if cached is None:
            cap_r = 9.0 * es
            long_rally = bool(eff_show_shots and shots >= 8)
            ox = int(math.floor(cap_x0 - 3.0 * es))
            oy = int(math.floor(cap_y0 - 3.0 * es))
            ox1 = int(math.ceil(cap_x1 + 3.0 * es))
            oy1 = int(math.ceil(cap_y1 + 3.0 * es))
            buf = np.zeros((max(2, oy1 - oy), max(2, ox1 - ox), 4), dtype=np.float32)

            _paint_rounded_rect_grad(buf, ox, oy, cap_x0, cap_y0, cap_x1, cap_y1, cap_r,
                                     _HUD["card_bg_top"], 0.82, _HUD["card_bg"], 0.78)
            b_col = _HUD["near_accent"] if long_rally else _HUD["card_border"]
            b_alpha = 0.55 if long_rally else 0.28
            _paint_rounded_rect_stroke(buf, ox, oy, cap_x0, cap_y0, cap_x1, cap_y1, cap_r,
                                       max(1.0, 1.0 * es), b_col, b_alpha)
            _paint_segment_premul(buf, ox, oy, cap_x0 + cap_r, cap_y0 + 1.0 * es,
                                  cap_x1 - cap_r, cap_y0 + 1.0 * es,
                                  max(0.9, 1.0 * es), _HUD["card_highlight"], 0.15, round_cap=False)

            in_x0 = cap_x0 + cap_pad_x
            in_x1 = cap_x1 - cap_pad_x
            cur_y = cap_y0 + cap_pad_y
            sp_norm = _clamp(spd / 110.0, 0.08, 1.0)
            c_sp = speed_to_color(sp_norm) if eff_show_speed else _HUD["near_accent"]

            if eff_show_shots or eff_show_speed:
                row_cy = cur_y + main_row_h * 0.5
                bar_w = 3.5 * es
                bar_h = 20.0 * es
                if eff_show_shots and eff_show_speed:
                    mid_div_x = cap_x0 + (cap_x1 - cap_x0) * 0.48
                    s_bar_c = _HUD["near_accent"] if long_rally else _HUD["far_accent"]
                    _paint_segment_premul(buf, ox, oy, in_x0 + bar_w * 0.5, row_cy - bar_h * 0.5 + bar_w * 0.5,
                                          in_x0 + bar_w * 0.5, row_cy + bar_h * 0.5 - bar_w * 0.5,
                                          bar_w, s_bar_c, 1.0, round_cap=True)
                    lbl_h = 8.5 * es
                    _paint_vec_text_premul(buf, ox, oy, in_x0 + bar_w + 5.5 * es, row_cy - lbl_h * 0.5,
                                           lbl_h, 0.135, "SHOTS", _HUD["text_muted"])
                    sh_txt = str(shots)
                    sh_h = 18.0 * es * pop_boost
                    sh_w = _measure_vec_text(sh_txt, sh_h)
                    _paint_vec_text_premul(buf, ox, oy, mid_div_x - 7.0 * es - sh_w, row_cy - sh_h * 0.5,
                                           sh_h, 0.148, sh_txt, s_bar_c)

                    lw_div = max(0.8, 1.0 * es)
                    _paint_segment_premul(buf, ox, oy, mid_div_x, cur_y + 5.0 * es,
                                          mid_div_x, cur_y + main_row_h - 5.0 * es,
                                          lw_div, _HUD["divider"], 0.18, round_cap=False)

                    sp_txt = str(spd_q)
                    unit_h = 8.2 * es
                    unit_w = _measure_vec_text("KM/H", unit_h)
                    sp_h = 18.0 * es
                    sp_w = _measure_vec_text(sp_txt, sp_h)
                    avail_r = (in_x1 - (mid_div_x + 7.0 * es)) - unit_w - 3.5 * es
                    if sp_w > avail_r and avail_r > 8.0:
                        shrink = avail_r / sp_w
                        sp_h *= shrink
                        sp_w *= shrink
                    _paint_vec_text_premul(buf, ox, oy, in_x1 - unit_w, row_cy + sp_h * 0.5 - unit_h,
                                           unit_h, 0.135, "KM/H", _HUD["text_muted"])
                    _paint_vec_text_premul(buf, ox, oy, in_x1 - unit_w - 3.5 * es - sp_w, row_cy - sp_h * 0.5,
                                           sp_h, 0.148, sp_txt, _HUD["text_main"])
                elif eff_show_shots:
                    s_bar_c = _HUD["near_accent"] if long_rally else _HUD["far_accent"]
                    _paint_segment_premul(buf, ox, oy, in_x0 + bar_w * 0.5, row_cy - bar_h * 0.5 + bar_w * 0.5,
                                          in_x0 + bar_w * 0.5, row_cy + bar_h * 0.5 - bar_w * 0.5,
                                          bar_w, s_bar_c, 1.0, round_cap=True)
                    lbl_h = 10.5 * es
                    _paint_vec_text_premul(buf, ox, oy, in_x0 + bar_w + 6.5 * es, row_cy - lbl_h * 0.5,
                                           lbl_h, 0.135, "SHOTS", _HUD["text_muted"])
                    sh_txt = str(shots)
                    sh_h = 21.0 * es * pop_boost
                    sh_w = _measure_vec_text(sh_txt, sh_h)
                    _paint_vec_text_premul(buf, ox, oy, in_x1 - sh_w, row_cy - sh_h * 0.5,
                                           sh_h, 0.148, sh_txt, s_bar_c)
                else:
                    _paint_segment_premul(buf, ox, oy, in_x0 + bar_w * 0.5, row_cy - bar_h * 0.5 + bar_w * 0.5,
                                          in_x0 + bar_w * 0.5, row_cy + bar_h * 0.5 - bar_w * 0.5,
                                          bar_w, c_sp, 0.96, round_cap=True)
                    lbl_h = 10.0 * es
                    _paint_vec_text_premul(buf, ox, oy, in_x0 + bar_w + 6.5 * es, row_cy - lbl_h * 0.5,
                                           lbl_h, 0.135, "SPEED", _HUD["text_muted"])
                    sp_txt = str(spd_q)
                    unit_h = 9.0 * es
                    unit_w = _measure_vec_text("KM/H", unit_h)
                    sp_h = 20.0 * es
                    sp_w = _measure_vec_text(sp_txt, sp_h)
                    _paint_vec_text_premul(buf, ox, oy, in_x1 - unit_w, row_cy + sp_h * 0.5 - unit_h,
                                           unit_h, 0.135, "KM/H", _HUD["text_muted"])
                    _paint_vec_text_premul(buf, ox, oy, in_x1 - unit_w - 4.0 * es - sp_w, row_cy - sp_h * 0.5,
                                           sp_h, 0.148, sp_txt, _HUD["text_main"])
                cur_y += main_row_h

            if eff_show_speed:
                bar_h_px = 3.0 * es
                bar_y0 = cur_y + 1.0 * es
                bar_y1 = bar_y0 + bar_h_px
                _paint_rounded_rect_grad(buf, ox, oy, in_x0, bar_y0, in_x1, bar_y1,
                                         bar_h_px * 0.5, _HUD["slot_bg"], 0.80, _HUD["slot_bg"], 0.80)
                fill_x1 = in_x0 + (in_x1 - in_x0) * sp_norm
                if fill_x1 > in_x0 + bar_h_px:
                    _paint_rounded_rect_grad(buf, ox, oy, in_x0, bar_y0, fill_x1, bar_y1,
                                             bar_h_px * 0.5, c_sp, 0.96, c_sp, 0.96)
                cur_y += bar_row_h

            if eff_show_peak:
                if eff_show_shots or eff_show_speed:
                    lw_div = max(0.8, 1.0 * es)
                    _paint_segment_premul(buf, ox, oy, in_x0, cur_y + 1.0 * es, in_x1, cur_y + 1.0 * es,
                                          lw_div, _HUD["divider"], 0.18, round_cap=False)
                p_cy = cur_y + peak_row_h * 0.5 + (1.0 * es if (eff_show_shots or eff_show_speed) else 0.0)
                p_lbl_h = 9.0 * es
                _paint_vec_text_premul(buf, ox, oy, in_x0, p_cy - p_lbl_h * 0.5, p_lbl_h, 0.135, "PEAK", _HUD["text_muted"])
                pk_txt = f"{pk_q} KM/H"
                p_val_h = 10.5 * es
                p_val_w = _measure_vec_text(pk_txt, p_val_h)
                _paint_vec_text_premul(buf, ox, oy, in_x1 - p_val_w, p_cy - p_val_h * 0.5,
                                       p_val_h, 0.142, pk_txt, _HUD["text_main"])

            pre_u8, inv_u8 = _premul_to_u8_pair(buf)
            if len(self._cap_cache) >= 128:
                self._cap_cache.clear()
            cached = (ox, oy, pre_u8, inv_u8)
            self._cap_cache[key] = cached

        ox, oy, pre_u8, inv_u8 = cached
        _blend_u8_pair_roi(frame, ox, oy, pre_u8, inv_u8)


class ParticleSystem:
    """触球与落台物理灰尘粒子系统: 支持经典全向喷灰及沿挥拍向量的扇形锥角爆尘。"""
    def __init__(self, intensity=1.0):
        self.particles = []
        self.intensity = intensity

    def emit(self, x, y, n=18, kind="bounce", speed_norm=0.3,
             dir_vec=None, racket_snorm=0.0, ball_scale=1.0):
        n = int(round(n * self.intensity))
        ball_scale = max(0.1, float(ball_scale or 1.0))
        base_col = speed_to_color(speed_norm)
        spd_scale = 1.0 + speed_norm * 1.6
        if kind == "hit_directional" and dir_vec is not None:
            dx, dy = float(dir_vec[0]), float(dir_vec[1])
            base_ang = math.atan2(dy, dx)
            boost = 1.15 + 0.45 * racket_snorm
            for k in range(n):
                # 80% 粒子集中在出球/挥拍锥角 (±38°) 喷出, 20% 为胶皮切向摩擦碎屑
                spread = 0.66 if (k % 5 != 0) else 1.28
                ang = base_ang + np.random.uniform(-spread, spread)
                spd = np.random.uniform(2.0, 6.8) * spd_scale * boost
                vx, vy = math.cos(ang) * spd, math.sin(ang) * spd
                warm_core = _lerp_color((235, 245, 255), base_col, 0.35 + 0.45 * speed_norm)
                life = np.random.randint(8, 18 + int(speed_norm * 10))
                self.particles.append({
                    "x": x, "y": y, "vx": vx, "vy": vy,
                    "life": life, "maxlife": life,
                    "size": np.random.uniform(1.1, 3.2 + speed_norm * 1.4) * ball_scale,
                    "color": warm_core,
                })
            return

        for _ in range(n):
            ang = np.random.uniform(0, 2 * math.pi)
            spd = np.random.uniform(1.5, 6.0) * spd_scale
            if kind == "bounce":
                vy = -abs(math.sin(ang) * spd) - 1.0
                vx = math.cos(ang) * spd
                color = _lerp_color((230, 240, 255), base_col, 0.5 * speed_norm)
            else:
                vx, vy = math.cos(ang) * spd, math.sin(ang) * spd
                color = base_col
            life = np.random.randint(8, 20 + int(speed_norm * 12))
            self.particles.append({"x": x, "y": y, "vx": vx, "vy": vy,
                                   "life": life, "maxlife": life,
                                   "size": np.random.uniform(1.0, 3.0 + speed_norm * 1.5) * ball_scale,
                                   "color": color})

    def update_and_draw(self, frame):
        alive = []
        h, w = frame.shape[:2]
        for p in self.particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += 0.35
            p["vx"] *= 0.96
            p["life"] -= 1
            if p["life"] <= 0:
                continue
            a = (p["life"] / float(p["maxlife"])) ** 0.85
            alpha = _clamp(0.55 * a * (0.85 + 0.15 * self.intensity), 0.04, 0.62)
            r = max(1, int(round(p["size"] * (0.55 + 0.45 * a))))
            xi, yi = int(round(p["x"])), int(round(p["y"]))
            x0, x1 = max(0, xi - r - 1), min(w, xi + r + 2)
            y0, y1 = max(0, yi - r - 1), min(h, yi + r + 2)
            if x0 < x1 and y0 < y1:
                roi = frame[y0:y1, x0:x1]
                ov = roi.copy()
                cv2.circle(ov, (xi - x0, yi - y0), r, p["color"], -1, cv2.LINE_AA)
                cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, roi)
            alive.append(p)
        self.particles = alive


class HitImpactRenderer:
    """重板暴冲/扣杀拍面触球瞬光: 局部椭圆冲击波纹 + 微星芒 (默认 5 帧; 集锦全渲染模式 ceil(fps*0.25) 帧)。"""
    def __init__(self, frame_w, frame_h, intensity=1.0, unfiltered=False, fps=25.0):
        self.impacts = []
        self.ui_scale = _clamp(frame_h / 1080.0, 0.60, 2.2)
        self.intensity = intensity
        self.unfiltered = bool(unfiltered)
        self.fps = max(float(fps), 1.0)
        self.life_frames = max(1, int(math.ceil(self.fps * 0.25)))

    def emit(self, x, y, speed_norm=0.5, racket_snorm=0.0, dir_vec=(1.0, 0.0)):
        power = max(speed_norm, 0.55 * speed_norm + 0.45 * racket_snorm)
        if not self.unfiltered and power < 0.58:
            return
        if self.unfiltered:
            # 全渲染: 所有 hit 都出现, 低 power 抬到可见下限
            power = max(power, 0.72)
        dx, dy = float(dir_vec[0]), float(dir_vec[1])
        ang_deg = math.degrees(math.atan2(dy, dx))
        max_r = max(10, int(round((14 + 14 * power) * self.ui_scale * (0.85 + 0.15 * self.intensity))))
        if self.unfiltered:
            max_r = int(round(max_r * 1.5))
        life = self.life_frames if self.unfiltered else 5
        self.impacts.append({
            "x": float(x), "y": float(y),
            "ang": ang_deg, "power": power,
            "max_r": max_r, "life": life, "maxlife": life,
        })

    def update_and_draw(self, frame):
        if not self.impacts:
            return
        alive = []
        h, w = frame.shape[:2]
        for imp in self.impacts:
            age = imp["maxlife"] - imp["life"]
            imp["life"] -= 1
            if imp["life"] < 0:
                continue
            prog = (age + 1) / float(imp["maxlife"])
            fade = (1.0 - prog * 0.82) ** 1.3
            cx, cy = int(round(imp["x"])), int(round(imp["y"]))
            r_cur = max(3, int(round(imp["max_r"] * (0.32 + 0.68 * prog))))
            pad = r_cur + 6
            x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
            y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            roi = frame[y0:y1, x0:x1]
            ov = roi.copy()
            lcx, lcy = cx - x0, cy - y0
            ring_col = _lerp_color((255, 255, 255), (120, 230, 255), 0.5 * imp["power"])
            if self.unfiltered:
                # 调试: 中心也加一块短促亮斑, 避免只有细环看不见
                cv2.circle(ov, (lcx, lcy), max(2, int(round(r_cur * 0.38))),
                           ring_col, -1, cv2.LINE_AA)
            # 垂直于出球方向的拍面冲击椭圆环
            ring_th = max(1, int(round((3.0 if self.unfiltered else 2.0) * fade)))
            cv2.ellipse(ov, (lcx, lcy), (r_cur, max(2, int(round(r_cur * 0.52)))),
                        imp["ang"] + 90.0, 0.0, 360.0, ring_col,
                        ring_th, cv2.LINE_AA)
            # 前 2 帧触球中心短促十字微星芒
            if age <= 1:
                rad = math.radians(imp["ang"])
                ux, uy = math.cos(rad), math.sin(rad)
                px, py = -uy, ux
                arm1 = max(4, int(round(r_cur * 0.85)))
                arm2 = max(3, int(round(r_cur * 0.50)))
                star_th = 2 if self.unfiltered else 1
                cv2.line(ov, (int(round(lcx - px * arm1)), int(round(lcy - py * arm1))),
                         (int(round(lcx + px * arm1)), int(round(lcy + py * arm1))),
                         (255, 255, 255), star_th, cv2.LINE_AA)
                cv2.line(ov, (int(round(lcx - ux * arm2)), int(round(lcy - uy * arm2))),
                         (int(round(lcx + ux * arm2)), int(round(lcy + py * 0 + uy * arm2))),
                         (230, 250, 255), star_th, cv2.LINE_AA)
            alpha = _clamp(0.46 * fade * self.intensity * (1.25 if self.unfiltered else 1.0),
                           0.05, 0.75 if self.unfiltered else 0.62)
            cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, roi)
            if imp["life"] > 0:
                alive.append(imp)
        self.impacts = alive


def _circle_overlaps_quad(quad, x, y, radius):
    """圆/椭圆与球台四边形区域是否重叠: 圆心到四边形的有符号距离 >= -radius。"""
    if quad is None:
        return False
    try:
        dist = cv2.pointPolygonTest(quad.reshape(-1, 1, 2), (float(x), float(y)), True)
    except Exception:
        return False
    return dist >= -max(0.0, float(radius))


class FootDustSystem:
    """急停救球脚底擦地微尘: 仅在主球员高速横向冲刺或急停变向时于脚跟扬起贴地轻尘。"""
    def __init__(self, fps, frame_w, frame_h, intensity=1.0):
        self.puffs = []
        self.ui_scale = _clamp(frame_h / 1080.0, 0.60, 2.2)
        self.cooldown = max(4, int(round(max(float(fps), 1.0) * 0.15)))
        self.intensity = intensity
        self._last_emit = {0: -10 ** 9, 1: -10 ** 9}

    def reset(self):
        self.puffs.clear()
        self._last_emit = {0: -10 ** 9, 1: -10 ** 9}

    def maybe_emit(self, f, frame_players, scale=1.0, table_quad=None):
        if not frame_players:
            return
        for slot in (0, 1):
            p = frame_players.get(slot)
            if not p:
                continue
            sn = float(p.get("foot_snorm", 0.0))
            is_stop = bool(p.get("hard_stop", False))
            if (sn < 0.82 and not is_stop) or (f - self._last_emit[slot]) < self.cooldown:
                continue
            fx, fy = p["foot_xy"][0] * scale, p["foot_xy"][1] * scale
            # 脚底/扬尘落点与球台四边形重叠时不生成
            if _circle_overlaps_quad(table_quad, fx, fy, max(5.0, 6.0 * self.ui_scale)):
                continue
            self._last_emit[slot] = f
            vxf = float(p.get("vx_foot", 0.0))
            dir_sign = -1.0 if vxf >= 0 else 1.0
            n_puffs = max(4, int(round((5 + 3 * min(1.0, sn)) * self.intensity)))
            for _ in range(n_puffs):
                r_p = np.random.uniform(2.2, 4.8) * self.ui_scale
                px = fx + np.random.uniform(-8.0, 8.0) * self.ui_scale
                py = fy + np.random.uniform(-3.0, 2.0) * self.ui_scale
                # 单颗尘团也不要压在球台上
                if _circle_overlaps_quad(table_quad, px, py, max(2.0, r_p * 1.25)):
                    continue
                vx_p = (dir_sign * np.random.uniform(1.0, 3.4) + np.random.uniform(-0.7, 0.7)) * self.ui_scale
                vy_p = np.random.uniform(-1.35, -0.25) * self.ui_scale
                life = np.random.randint(9, 17)
                self.puffs.append({
                    "x": px, "y": py,
                    "vx": vx_p, "vy": vy_p,
                    "r": r_p,
                    "life": life, "maxlife": life,
                })

    def update_and_draw(self, frame, table_quad=None):
        if not self.puffs:
            return
        alive = []
        h, w = frame.shape[:2]
        for pf in self.puffs:
            pf["x"] += pf["vx"]
            pf["y"] += pf["vy"]
            pf["vx"] *= 0.90
            pf["vy"] = pf["vy"] * 0.92 + 0.04 * self.ui_scale
            pf["r"] += 0.18 * self.ui_scale
            pf["life"] -= 1
            if pf["life"] <= 0:
                continue
            a = (pf["life"] / float(pf["maxlife"])) ** 1.25
            alpha = _clamp(0.30 * a * self.intensity, 0.03, 0.40)
            cx, cy = int(round(pf["x"])), int(round(pf["y"]))
            rx = max(2, int(round(pf["r"] * 1.25)))
            ry = max(1, int(round(pf["r"] * 0.72)))
            # 尘团漂到球台四边形区域时直接停止渲染
            if _circle_overlaps_quad(table_quad, cx, cy, max(rx, ry)):
                continue
            x0, x1 = max(0, cx - rx - 2), min(w, cx + rx + 3)
            y0, y1 = max(0, cy - ry - 2), min(h, cy + ry + 3)
            if x0 < x1 and y0 < y1:
                roi = frame[y0:y1, x0:x1]
                ov = roi.copy()
                cv2.ellipse(ov, (cx - x0, cy - y0), (rx, ry), 0.0, 0.0, 360.0,
                            (222, 228, 235), -1, cv2.LINE_AA)
                cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, roi)
            alive.append(pf)
        self.puffs = alive


# 残影 (球拖尾) 整体浓淡/粗细系数
# 1.0 = v4.14 及以前的观感; <1 表示整体更透明 / 更细 (形状与渐变比例不变)
TRAIL_ALPHA_SCALE = 0.77
TRAIL_THICK_SCALE = 0.77


class SpeedTrailRenderer:
    """速度自适应彗星拖尾 (细/淡/偏白)。"""
    def __init__(self, intensity=1.0):
        self._cache = {}
        self.intensity = intensity

    def draw(self, frame, trail_pts, speed_norm=0.3, ball_scale=1.0):
        n = len(trail_pts)
        if n < 2:
            return
        ball_scale = max(0.1, float(ball_scale or 1.0))
        h, w = frame.shape[:2]
        key = (h, w)
        if key not in self._cache:
            self._cache[key] = (np.empty((h, w, 3), dtype=np.uint8),
                                np.zeros((h, w), dtype=np.float32))
        overlay, alpha_mask = self._cache[key]
        xs = [p[0] for p in trail_pts]
        ys = [p[1] for p in trail_pts]
        pad = max(16, int(math.ceil(16 * max(1.0, ball_scale))))
        x0 = max(0, int(min(xs)) - pad)
        x1 = min(w, int(max(xs)) + pad + 1)
        y0 = max(0, int(min(ys)) - pad)
        y1 = min(h, int(max(ys)) + pad + 1)
        alpha_mask[y0:y1, x0:x1] = 0.0
        overlay[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
        trail_col = speed_to_color(speed_norm)
        thick_scale = (1.0 + speed_norm * 1.8) * (2.0 / 3.0) * TRAIL_THICK_SCALE * ball_scale
        for i in range(1, n):
            a = i / n
            alpha = (0.15 + 0.55 * a) * (0.85 + 0.15 * self.intensity) * TRAIL_ALPHA_SCALE
            thick = max(1, int((1 + 4 * a) * thick_scale))
            p0 = (int(trail_pts[i - 1][0]), int(trail_pts[i - 1][1]))
            p1 = (int(trail_pts[i][0]), int(trail_pts[i][1]))
            seg_col = _lerp_color((255, 255, 255), trail_col,
                                  a * (0.55 * 0.6 + 0.45 * speed_norm) * 0.75)
            cv2.line(overlay, p0, p1, seg_col, thick, cv2.LINE_AA)
            cv2.line(alpha_mask, p0, p1, alpha, thick, cv2.LINE_AA)
        roi_a = alpha_mask[y0:y1, x0:x1]
        if (roi_a > 0).any():
            roi_f = frame[y0:y1, x0:x1]
            roi_o = overlay[y0:y1, x0:x1]
            a3 = roi_a[..., np.newaxis]
            blended = roi_f.astype(np.float32) * (1.0 - a3) + roi_o.astype(np.float32) * a3
            roi_f[:] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
        cx, cy = int(trail_pts[-1][0]), int(trail_pts[-1][1])
        glow_r = int((3 + speed_norm * 9 * self.intensity) * (2.0 / 3.0) * ball_scale)
        if speed_norm > 0.3 and glow_r >= 2:
            gy0, gy1 = max(0, cy - glow_r * 2), min(h, cy + glow_r * 2 + 1)
            gx0, gx1 = max(0, cx - glow_r * 2), min(w, cx + glow_r * 2 + 1)
            if gy0 < gy1 and gx0 < gx1:
                glow = frame[gy0:gy1, gx0:gx1].copy()
                lcx, lcy = cx - gx0, cy - gy0
                glow_col = _lerp_color((255, 255, 255), trail_col, 0.6)
                for layer in range(3):
                    rr = glow_r - layer * (glow_r // 3 + 1)
                    if rr < 1:
                        continue
                    cv2.circle(glow, (lcx, lcy), rr, glow_col, -1, cv2.LINE_AA)
                cv2.addWeighted(glow, 0.28, frame[gy0:gy1, gx0:gx1], 0.72, 0, frame[gy0:gy1, gx0:gx1])


_TRAIL_POLISH_KERNEL = np.array([0.15, 0.70, 0.15], dtype=np.float64)


def smooth_trail(points):
    if len(points) < 3:
        return points
    pts = np.array(points, dtype=np.float64)
    xs = np.convolve(pts[:, 0], _TRAIL_POLISH_KERNEL, mode="same")
    ys = np.convolve(pts[:, 1], _TRAIL_POLISH_KERNEL, mode="same")
    xs[0], ys[0] = pts[0]
    xs[-1], ys[-1] = pts[-1]
    # 保护真实台面弹跳峰值与球拍击球折返顶点不被二次圆角削平而悬空
    for i in range(1, len(pts) - 1):
        dx1 = pts[i, 0] - pts[i - 1, 0]
        dx2 = pts[i + 1, 0] - pts[i, 0]
        dy1 = pts[i, 1] - pts[i - 1, 1]
        dy2 = pts[i + 1, 1] - pts[i, 1]
        if (dx1 * dx2 < 0 and (abs(dx1) > 1.5 or abs(dx2) > 1.5)) or (dy1 > 1.0 and dy2 < -1.0):
            xs[i], ys[i] = pts[i, 0], pts[i, 1]
    return list(zip(xs, ys))


def render(args, segments, rally_starts_by_seg, filled_track, events, table_geo,
           in_w, in_h, fps, total_frames, ball_speed_table, pr_data=None,
           prepend_segments=None, prepend_rally_starts_by_seg=None,
           black_gap_sec=1.0, cut_frames=None, cam_timeline=None, rallies=None,
           ball_radius=0.0, ball_radius_by_frame=None):
    out_h = args.output_height or in_h
    out_w = int(round(in_w * out_h / in_h))
    if out_w % 2:
        out_w += 1
    if out_h % 2:
        out_h += 1
    scale = out_w / in_w

    # 特效尺寸按检测球半径缩放 (对齐 mobile fx_core): 1080p 典型球半径约 8px 为基准,
    # ui_scale 与 mobile 一致限制在 [0.55, 2.2], 基础线宽/粒子再乘 ui_scale
    ui_scale = _clamp(out_h / 1080.0, 0.55, 2.2)
    fx_ref_r = max(2.0, 8.0 * ui_scale)
    _rb_frames = sorted(ball_radius_by_frame.keys()) if ball_radius_by_frame else []
    _rb_max_df = max(3, int(round(float(fps) * 0.2)))

    def _ball_scale_at(f_i):
        r = None
        if ball_radius_by_frame:
            r = ball_radius_by_frame.get(f_i)
            if r is None and _rb_frames:
                j = bisect.bisect_left(_rb_frames, f_i)
                cand = None
                if j < len(_rb_frames):
                    cand = (_rb_frames[j] - f_i, ball_radius_by_frame[_rb_frames[j]])
                if j > 0:
                    df = f_i - _rb_frames[j - 1]
                    rv = ball_radius_by_frame[_rb_frames[j - 1]]
                    if cand is None or df < cand[0]:
                        cand = (df, rv)
                if cand is not None and cand[0] <= _rb_max_df:
                    r = cand[1]
        if (r is None or r <= 0) and ball_radius and ball_radius > 0:
            r = ball_radius
        if r is None or r <= 0:
            return 1.0
        return _clamp(float(r) * scale / fx_ref_r, 0.35, 4.0)

    def _table_quad_at(fi):
        """当前帧所属机位的球台四边形 (输入坐标系); 无球台镜头返回 None。"""
        if cam_timeline and cam_timeline.get("is_multi"):
            cof = cam_timeline.get("cam_of_frame")
            geos = cam_timeline.get("cam_geos") or {}
            if cof is not None and 0 <= fi < len(cof):
                cid = int(cof[fi])
                geo = geos.get(cid)
                if geo is not None and geo.get("quad") is not None:
                    return geo["quad"]
            return None
        return table_geo.get("quad") if table_geo else None

    fx_level = args.fx_level
    fx_intensity = {"minimal": 0.72, "max": 1.35}.get(fx_level, 1.0)
    prepend_fx_set = parse_fx_set(getattr(args, "prepend_fx", "all"), default_mode="all")
    main_fx_set = parse_fx_set(getattr(args, "main_fx", MAIN_DEFAULT_FX_CSV),
                               default_mode=MAIN_DEFAULT_FX_CSV)
    if getattr(args, "hit_impact_all", False):
        log("💥 重板瞬光调试模式: 所有 hit 都渲染, 不按 power 筛选")

    players_by_frame = (pr_data or {}).get("players_by_frame") or {}

    events_sorted = sorted(events, key=lambda e: e["frame"])
    ev_frames_sorted = [e["frame"] for e in events_sorted]

    ev_by_frame = defaultdict(list)
    landing_all = []
    for ev in events_sorted:
        ev_by_frame[ev["frame"]].append(ev)
        if ev["type"] == "bounce":
            landing_all.append(ev)

    kmh_vals = [ev["speed_kmh"] for ev in events_sorted
                if ev.get("speed_kmh") and ev.get("type") in ("hit", "bounce")]
    kmh_p95 = 1.0
    if kmh_vals:
        kmh_vals_sorted = sorted(kmh_vals)
        kmh_p95 = max(1.0, kmh_vals_sorted[min(len(kmh_vals_sorted) - 1,
                                               int(len(kmh_vals_sorted) * 0.9))])

    def event_speed_norm(ev):
        s = ev.get("speed_kmh")
        if s and kmh_p95 > 0:
            return _clamp(s / kmh_p95, 0.0, 1.0)
        st = ball_speed_table.get(ev["frame"])
        return st["norm"] if st else 0.3

    scaled_ev_by_frame = defaultdict(list)
    for f, evs in ev_by_frame.items():
        for ev in evs:
            if ev.get("type") not in ("hit", "bounce"):
                continue
            dx = ev.get("dir_x")
            dy = ev.get("dir_y")
            scaled_ev_by_frame[f].append({
                "x": ev["x"] * scale, "y": ev["y"] * scale, "type": ev["type"],
                "snorm": event_speed_norm(ev), "kmh": ev.get("speed_kmh"),
                "dir_vec": (dx, dy) if (dx is not None and dy is not None) else None,
                "racket_snorm": float(ev.get("racket_snorm") or 0.0),
            })

    landing_by_seg, landing_rally_id = build_landing_rally_index(
        segments, rally_starts_by_seg, landing_all,
        debug=args.debug, cut_frames=cut_frames)
    prepend_landing_by_seg, prepend_landing_rally_id = (None, None)
    if prepend_segments:
        prepend_landing_by_seg, prepend_landing_rally_id = build_landing_rally_index(
            prepend_segments, prepend_rally_starts_by_seg or {},
            landing_all, debug=False, cut_frames=cut_frames)

    scaled_track = {f: (x * scale, y * scale) for f, (x, y, _) in filled_track.items()}

    want_seq, keyframes, seek_cost, seq_cost = choose_sequential_render(
        args.video, fps, total_frames, segments, prepend_segments)
    if keyframes:
        if want_seq:
            log(f"🎬 关键帧探测: {len(keyframes)} 个; "
                f"seek 估算 {seek_cost} 帧 vs 顺序单遍 {seq_cost} 帧 → 采用顺序单遍渲染")
        else:
            log(f"🎬 关键帧探测: {len(keyframes)} 个; "
                f"seek 估算 {seek_cost} 帧 vs 顺序单遍 {seq_cost} 帧 → 保持逐段 seek")
    else:
        log("ℹ️ 关键帧探测不可用, 保持逐段 seek")

    tmp_dir = tempfile.mkdtemp(prefix="pphl_")
    silent_path = os.path.join(tmp_dir, "silent.mp4")
    enc = detect_amf_encoder(args.encoder)
    use_pipe = False
    pipe_proc = None
    writer = None
    cap = None
    seq_open_writers = []
    seq_closed_procs = set()
    use_seq = False
    try:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {args.video}")
        shared_card_cache = {}
        shared_badge_cache = {}
        trail_renderer = SpeedTrailRenderer(intensity=fx_intensity)
        # 残影 (球拖尾) 时长: --trail-sec (默认 0.3s); <=0 关闭残影; 下限 4 帧保证可平滑/绘制
        trail_sec = float(getattr(args, "trail_sec", 0.3))
        TRAIL_LEN = 0 if trail_sec <= 0 else max(4, int(round(fps * trail_sec)))
        max_trail_step = getattr(args, "max_jump_ratio", 0.10) * math.hypot(out_w, out_h) * 0.85

        prepend_frame_count = sum(e - ps + 1 for ps, e in (prepend_segments or []))
        black_frame_count = int(round(fps * black_gap_sec)) if prepend_segments else 0
        total_render = (prepend_frame_count + black_frame_count +
                        sum(e - s + 1 for s, e in segments))

        # ---- 淡入淡出参数 ----
        fade_duration = 0.3  # 淡入淡出时长（秒）
        fade_frames = int(round(fps * fade_duration))
        main_start = prepend_frame_count + black_frame_count
        black_img = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        badge_linger_frames = max(15, int(round(fps * 1.4)))

        def _apply_fade(frame, fidx):
            """对帧应用淡入淡出 (in-place), fidx 为 0-based 全局帧序号。"""
            if total_render <= fade_frames * 2 or fade_frames <= 0:
                return
            alpha = 1.0
            if fidx < fade_frames:
                alpha = fidx / fade_frames
            elif prepend_segments and prepend_frame_count - fade_frames <= fidx < prepend_frame_count:
                alpha = (prepend_frame_count - fidx) / fade_frames
            elif prepend_segments and main_start <= fidx < main_start + fade_frames:
                alpha = (fidx - main_start) / fade_frames
            elif fidx >= total_render - fade_frames:
                alpha = (total_render - fidx) / fade_frames
            if alpha < 1.0:
                cv2.addWeighted(frame, alpha, black_img, 1.0 - alpha, 0, dst=frame)

        def _fmt_fx_set(fset):
            ordered = [k for k in ALL_FX_KEYS if k in fset]
            return ",".join(ordered) if ordered else "none"

        score_rallies = sorted(
            [r for r in (rallies or []) if r.get("score_start")],
            key=lambda r: int(r.get("start_frame", 0)))
        score_starts = [int(r.get("start_frame", 0)) for r in score_rallies]

        def _score_at_frame(f_i):
            idx = bisect.bisect_right(score_starts, f_i) - 1
            if idx < 0 or not score_rallies:
                return 0, 0
            r = score_rallies[idx]
            sc = (r.get("score_end")
                  if f_i >= int(r.get("end_frame", r.get("start_frame", 0)))
                  else r.get("score_start"))
            sc = sc or {"FAR": 0, "NEAR": 0}
            return int(sc.get("FAR", 0)), int(sc.get("NEAR", 0))

        def _build_seg_shot_groups(s_f, e_f, r_starts):
            bounds = sorted(r_starts) if r_starts else [s_f]
            groups = []
            for bi, lo in enumerate(bounds):
                hi = bounds[bi + 1] if (bi + 1 < len(bounds)) else (e_f + 1)
                sh_list = build_rally_shots_in_window(events_sorted, ev_frames_sorted, lo, hi, fps)
                groups.append((lo, hi, sh_list))
            return groups

        class _SegRenderer:
            """单个输出片段的逐帧特效状态机 (seek / 顺序单遍共用, 保证两条路径输出一致)。"""

            def __init__(self, idx_seg, seg_range, seg_landings_map, seg_rally_id_map,
                         seg_rally_starts_map, fx_set, hit_impact_unfiltered,
                         out_base_index):
                self.idx_seg = idx_seg
                self.s_f, self.e_f = int(seg_range[0]), int(seg_range[1])
                self.out_base_index = int(out_base_index)
                self.use_trail = ("trail" in fx_set) and (TRAIL_LEN > 0)
                self.use_dust = ("dust" in fx_set)
                self.use_hit_impact = ("hit_impact" in fx_set)
                self.use_foot_dust = ("foot_dust" in fx_set)
                self.use_mini_table = ("mini_table" in fx_set)
                self.use_mini_radar = ("mini_radar" in fx_set)
                self.use_score = ("score" in fx_set)
                self.use_rally_counter = ("rally_counter" in fx_set)
                self.particles = ParticleSystem(intensity=fx_intensity)
                self.hit_impacts = HitImpactRenderer(
                    out_w, out_h, intensity=fx_intensity,
                    unfiltered=bool(hit_impact_unfiltered), fps=fps)
                self.foot_dust = FootDustSystem(fps, out_w, out_h, intensity=fx_intensity)
                self.mini = MiniTable(out_w, out_h, fps=fps)
                self.mini._card_cache = shared_card_cache
                self.rally_badge = RallyCounterBadge(out_w, out_h, fps)
                self.rally_badge._cap_cache = shared_badge_cache
                self.trail = deque(maxlen=TRAIL_LEN) if self.use_trail else deque()
                self.last_trail_f = None
                self.cur_landings_sorted = sorted(
                    seg_landings_map.get(idx_seg, []), key=lambda lp: lp["frame"])
                self.seg_rally_id_map = seg_rally_id_map
                self.lp_idx = 0
                self.cur_lp_so_far = []
                self.cur_rally_id = None
                r_starts_seg = sorted((seg_rally_starts_map or {}).get(idx_seg, []))
                self.r_start_set = set(r_starts_seg)
                self.shot_groups = (_build_seg_shot_groups(self.s_f, self.e_f, r_starts_seg)
                                    if self.use_rally_counter else [])
                self.sg_idx = 0
                self.sg_shot_idx = 0
                self.cur_shot_count = 0
                self.cur_peak_kmh = 0.0
                self.last_shot_frame = -10 ** 9

            def render(self, f, frame):
                # 片段内部跨越导播切镜点时, 立即清空依赖旧视角的空间状态缓存
                if cut_frames and f in cut_frames and f > self.s_f:
                    self.trail.clear()
                    self.last_trail_f = None
                    self.particles.particles.clear()
                    self.hit_impacts.impacts.clear()
                    self.foot_dust.reset()
                    self.mini.reset_breadcrumbs()

                # 新回合起点边界重置小地图面包屑与落点组
                if f in self.r_start_set and f > self.s_f:
                    self.mini.reset_breadcrumbs()

                frame_players = players_by_frame.get(f)
                ball_scale = _ball_scale_at(f)
                ball_px_scale = ball_scale * ui_scale

                # 1) 地面层: 急停救球脚底擦地微尘
                if self.use_foot_dust:
                    quad_cur = _table_quad_at(f)
                    quad_cur_out = (np.asarray(quad_cur, dtype=np.float32) * scale
                                    if quad_cur is not None else None)
                    self.foot_dust.maybe_emit(f, frame_players, scale=scale,
                                              table_quad=quad_cur_out)
                    self.foot_dust.update_and_draw(frame, table_quad=quad_cur_out)

                # 2) 乒乓球彗星残影层
                if self.use_trail:
                    if f in scaled_track:
                        pt = scaled_track[f]
                        if self.last_trail_f is not None and (
                            (f - self.last_trail_f) > 1
                            or (self.trail and math.hypot(pt[0] - self.trail[-1][0],
                                                          pt[1] - self.trail[-1][1]) > max_trail_step)
                        ):
                            self.trail.clear()
                        self.trail.append(pt)
                        self.last_trail_f = f
                    elif self.trail:
                        self.trail.popleft()
                        if not self.trail:
                            self.last_trail_f = None
                    if len(self.trail) >= 2:
                        st = ball_speed_table.get(f)
                        snorm = st["norm"] if st else 0.3
                        trail_renderer.draw(frame, smooth_trail(list(self.trail)),
                                            speed_norm=snorm, ball_scale=ball_px_scale)

                # 4) 触球与落台接触反馈层: 灰尘粒子 + 定向爆尘与重板瞬光
                if self.use_dust or self.use_hit_impact:
                    for sev in scaled_ev_by_frame.get(f, []):
                        snorm = sev["snorm"]
                        if sev["type"] == "bounce":
                            if self.use_dust:
                                self.particles.emit(sev["x"], sev["y"], n=22,
                                                    kind="bounce", speed_norm=snorm,
                                                    ball_scale=ball_px_scale)
                        elif sev["type"] == "hit":
                            if self.use_hit_impact:
                                dvec = sev["dir_vec"]
                                self.particles.emit(
                                    sev["x"], sev["y"], n=22,
                                    kind="hit_directional" if dvec else "hit",
                                    speed_norm=snorm, dir_vec=dvec,
                                    racket_snorm=sev["racket_snorm"],
                                    ball_scale=ball_px_scale)
                                self.hit_impacts.emit(
                                    sev["x"], sev["y"], speed_norm=snorm,
                                    racket_snorm=sev["racket_snorm"],
                                    dir_vec=dvec or (1.0, 0.0))
                            elif self.use_dust:
                                self.particles.emit(sev["x"], sev["y"], n=16,
                                                    kind="hit", speed_norm=snorm,
                                                    ball_scale=ball_px_scale)
                    self.particles.update_and_draw(frame)
                    if self.use_hit_impact:
                        self.hit_impacts.update_and_draw(frame)

                # 5) 右上角战术 HUD 层: 迷你球台 / 球员站位雷达 / 回合连击与峰值球速
                while (self.lp_idx < len(self.cur_landings_sorted)
                       and self.cur_landings_sorted[self.lp_idx]["frame"] <= f):
                    lp = self.cur_landings_sorted[self.lp_idx]
                    rid = self.seg_rally_id_map.get((self.idx_seg, lp["frame"]))
                    if self.cur_rally_id is not None and rid != self.cur_rally_id:
                        self.cur_lp_so_far = []
                    self.cur_rally_id = rid
                    self.cur_lp_so_far.append(lp)
                    self.lp_idx += 1

                hud_bottom_y = None
                if self.use_mini_table or self.use_mini_radar or self.use_score:
                    if self.use_score:
                        score_far, score_near = _score_at_frame(f)
                    else:
                        score_far, score_near = None, None
                    hud_bottom_y = self.mini.draw(
                        frame, self.cur_lp_so_far,
                        show_landings=self.use_mini_table,
                        show_radar=self.use_mini_radar,
                        frame_players=frame_players,
                        score_far=score_far, score_near=score_near)

                if self.use_rally_counter and self.shot_groups:
                    while (self.sg_idx + 1 < len(self.shot_groups)
                           and f >= self.shot_groups[self.sg_idx + 1][0]):
                        self.sg_idx += 1
                        self.sg_shot_idx = 0
                        self.cur_shot_count = 0
                        self.cur_peak_kmh = 0.0
                        self.rally_badge.reset()
                    _glo, _ghi, sh_list = self.shot_groups[self.sg_idx]
                    while self.sg_shot_idx < len(sh_list) and sh_list[self.sg_shot_idx][0] <= f:
                        self.cur_shot_count += 1
                        if sh_list[self.sg_shot_idx][1] > self.cur_peak_kmh:
                            self.cur_peak_kmh = sh_list[self.sg_shot_idx][1]
                        self.last_shot_frame = sh_list[self.sg_shot_idx][0]
                        self.sg_shot_idx += 1

                linger_ok = bool(self.use_rally_counter and self.shot_groups
                                 and (f - self.last_shot_frame) <= badge_linger_frames)
                eff_shots = self.cur_shot_count if linger_ok else 0
                eff_peak = self.cur_peak_kmh if linger_ok else 0.0
                eff_speed = (self.mini.last_speed_kmh
                             if (self.use_mini_table and self.cur_lp_so_far) else 0.0)
                show_shots_flag = bool(self.use_rally_counter and eff_shots >= 2)
                show_speed_flag = bool(self.use_mini_table and eff_speed >= 3.0)
                show_peak_flag = bool(self.use_rally_counter and eff_peak >= 15.0)
                if show_shots_flag or show_speed_flag or show_peak_flag:
                    self.rally_badge.draw(
                        frame, eff_shots, peak_kmh=eff_peak,
                        anchor_y=hud_bottom_y,
                        last_speed_kmh=eff_speed,
                        card_w=(self.mini.last_card_w if hud_bottom_y is not None else None),
                        es=(self.mini.last_es if hud_bottom_y is not None else None),
                        show_shots=show_shots_flag,
                        show_speed=show_speed_flag,
                        show_peak=show_peak_flag)

                _apply_fade(frame, self.out_base_index + (f - self.s_f))
                return frame

        def _spawn_pipe(out_path):
            ffmpeg_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-thread_queue_size", "512",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
            ] + _enc_args(enc) + [out_path]
            return subprocess.Popen(
                ffmpeg_cmd, stdin=subprocess.PIPE, creationflags=_SUBPROC_FLAGS)

        def _close_seq_proc(proc):
            if proc is None or proc in seq_closed_procs:
                return
            seq_closed_procs.add(proc)
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait()
            except Exception:
                pass

        use_seq = bool(want_seq and shutil.which("ffmpeg"))
        if want_seq and not use_seq:
            log("⚠️ 未找到 ffmpeg, 顺序单遍渲染不可用, 回退逐段 seek")
        if not use_seq:
            if shutil.which("ffmpeg"):
                try:
                    pipe_proc = _spawn_pipe(silent_path)
                    use_pipe = True
                except Exception:
                    use_pipe = False
            if not use_pipe:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(silent_path, fourcc, fps, (out_w, out_h))
                if not writer.isOpened():
                    raise RuntimeError("无法创建临时视频写入器")

        pipe_method = ("顺序单遍读取 → ffmpeg pipe 直编" if use_seq else
                       ("ffmpeg pipe 直编" if use_pipe else "cv2.VideoWriter"))
        log(f"🎬 渲染: {len(segments)} 个片段, 约 {total_render} 帧 @ {out_w}x{out_h} "
            f"{fps:.2f}fps [{pipe_method} → {enc}]  fx={fx_level}")
        if prepend_segments:
            log(f"✨ 特效组合: 精彩集锦=[{_fmt_fx_set(prepend_fx_set)}] | "
                f"全局剪辑=[{_fmt_fx_set(main_fx_set)}]")
        else:
            log(f"✨ 特效组合: 全局剪辑=[{_fmt_fx_set(main_fx_set)}]")

        written = 0
        t_start = time.time()
        last_progress_time = t_start
        do_resize = (scale != 1.0)

        def _progress_tick():
            nonlocal last_progress_time
            now = time.time()
            if written % 100 == 0 or written == total_render or (now - last_progress_time) >= 0.5:
                elapsed = now - t_start
                fps_render = written / elapsed if elapsed > 0 else 0
                pct = written / total_render * 100 if total_render > 0 else 100
                eta = (total_render - written) / fps_render if fps_render > 0 else 0
                sys.stdout.write(
                    f"\r  渲染进度: {written}/{total_render} ({pct:5.1f}%)"
                    f" | {fps_render:6.1f} fps | ETA {eta:5.0f}s   ")
                sys.stdout.flush()
                last_progress_time = now

        def _write_frame_and_progress(frm):
            nonlocal use_pipe, writer, written
            if use_pipe:
                try:
                    pipe_proc.stdin.write(frm.tobytes())
                except (BrokenPipeError, OSError):
                    log("⚠️ ffmpeg pipe 断开, 回退到 cv2.VideoWriter")
                    try:
                        pipe_proc.stdin.close()
                    except Exception:
                        pass
                    try:
                        pipe_proc.wait(timeout=5)
                    except Exception:
                        pass
                    use_pipe = False
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(silent_path, fourcc, fps, (out_w, out_h))
                    if not writer.isOpened():
                        raise RuntimeError("无法创建回退视频写入器")
                    writer.write(frm)
            else:
                writer.write(frm)
            written += 1
            _progress_tick()

        def _write_seq_frame(proc, path, frm):
            nonlocal written
            try:
                proc.stdin.write(frm.tobytes())
            except (BrokenPipeError, OSError) as e:
                raise RuntimeError(f"ffmpeg 管道写入失败 ({path}): {e}")
            written += 1
            _progress_tick()

        def _render_segment_batch(seg_list, seg_landings_map, seg_rally_id_map,
                                  seg_rally_starts_map, fx_set,
                                  hit_impact_unfiltered=False):
            """seek 模式: 逐段 cap.set 到片段起点再渲染。"""
            nonlocal written
            for idx_seg, (s_f, e_f) in enumerate(seg_list):
                out_base = written
                seg_r = _SegRenderer(
                    idx_seg, (s_f, e_f), seg_landings_map, seg_rally_id_map,
                    seg_rally_starts_map, fx_set, hit_impact_unfiltered, out_base)
                cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)
                for f in range(s_f, e_f + 1):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if do_resize:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    seg_r.render(f, frame)
                    _write_frame_and_progress(frame)

        def _render_sequential_all():
            """顺序单遍模式: 源视频按时间顺序解码一次, 所有片段按源帧顺序截取渲染,
            前一阶段/正片结果写临时片段, 最后按输出顺序无损 concat 拼接。"""
            nonlocal written
            jobs = []
            pre_bases = []
            acc = 0
            for s, e in (prepend_segments or []):
                pre_bases.append(acc)
                acc += e - s + 1
            for i, (s, e) in enumerate(prepend_segments or []):
                jobs.append({
                    "kind": "pre", "idx": i, "s": int(s), "e": int(e),
                    "landings": prepend_landing_by_seg,
                    "rally_ids": prepend_landing_rally_id,
                    "rally_starts": prepend_rally_starts_by_seg or {},
                    "fx_set": prepend_fx_set, "unfiltered": True,
                    "out_base": pre_bases[i],
                    "path": os.path.join(tmp_dir, f"chunk_pre_{i:03d}.mp4"),
                })
            main_bases = []
            acc = prepend_frame_count + black_frame_count
            for s, e in segments:
                main_bases.append(acc)
                acc += e - s + 1
            main_path = os.path.join(tmp_dir, "chunk_main.mp4")
            for i, (s, e) in enumerate(segments):
                jobs.append({
                    "kind": "main", "idx": i, "s": int(s), "e": int(e),
                    "landings": landing_by_seg,
                    "rally_ids": landing_rally_id,
                    "rally_starts": rally_starts_by_seg or {},
                    "fx_set": main_fx_set,
                    "unfiltered": bool(getattr(args, "hit_impact_all", False)),
                    "out_base": main_bases[i],
                    "path": main_path,
                })
            jobs.sort(key=lambda j: (j["s"], j["e"], 0 if j["kind"] == "pre" else 1))

            main_proc = None
            if any(j["kind"] == "main" for j in jobs):
                main_proc = _spawn_pipe(main_path)
                seq_open_writers.append(main_proc)
                # 主剪辑输出在拼接映射中位于前置集锦之后, 黑幕帧先写进主片段头部
                for _ in range(black_frame_count):
                    _write_seq_frame(main_proc, main_path, black_img)

            active = []
            job_ptr = 0
            max_end = max((j["e"] for j in jobs), default=-1)
            for f in range(0, max_end + 1):
                while job_ptr < len(jobs) and jobs[job_ptr]["s"] <= f:
                    job = jobs[job_ptr]
                    job_ptr += 1
                    renderer = _SegRenderer(
                        job["idx"], (job["s"], job["e"]), job["landings"],
                        job["rally_ids"], job["rally_starts"], job["fx_set"],
                        job["unfiltered"], job["out_base"])
                    if job["kind"] == "main":
                        proc = main_proc
                    else:
                        proc = _spawn_pipe(job["path"])
                        seq_open_writers.append(proc)
                    active.append({"job": job, "renderer": renderer, "proc": proc})
                if active:
                    if not cap.grab():
                        break
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    if do_resize:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    n_act = len(active)
                    for ai, ent in enumerate(active):
                        frm = frame if ai == n_act - 1 else frame.copy()
                        ent["renderer"].render(f, frm)
                        _write_seq_frame(ent["proc"], ent["job"]["path"], frm)
                    ended = [ent for ent in active if ent["job"]["e"] <= f]
                    for ent in ended:
                        if ent["job"]["kind"] == "pre":
                            _close_seq_proc(ent["proc"])
                        active.remove(ent)
                else:
                    if not cap.grab():
                        break

            for proc in seq_open_writers:
                _close_seq_proc(proc)

            chunk_paths = []
            if prepend_segments:
                chunk_paths.extend(
                    os.path.join(tmp_dir, f"chunk_pre_{i:03d}.mp4")
                    for i in range(len(prepend_segments)))
            if segments:
                chunk_paths.append(main_path)
            missing = [p for p in chunk_paths
                       if (not os.path.isfile(p)) or os.path.getsize(p) == 0]
            if missing:
                raise RuntimeError(f"顺序渲染临时片段缺失: {[os.path.basename(p) for p in missing]}")
            if len(chunk_paths) == 1:
                os.replace(chunk_paths[0], silent_path)
            elif chunk_paths:
                list_path = os.path.join(tmp_dir, "concat_list.txt")
                with open(list_path, "w", encoding="utf-8") as f_list:
                    for p in chunk_paths:
                        ap = os.path.abspath(p).replace("\\", "/").replace("'", "'\\''")
                        f_list.write(f"file '{ap}'\n")
                concat_cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                    "-f", "concat", "-safe", "0", "-i", list_path,
                    "-c", "copy", "-movflags", "+faststart", silent_path,
                ]
                r = subprocess.run(concat_cmd, capture_output=True, text=True,
                                   creationflags=_SUBPROC_FLAGS)
                if r.returncode != 0:
                    raise RuntimeError(f"顺序渲染片段拼接失败: {(r.stderr or '').strip()}")

        # — 顺序单遍 / 逐段 seek 两条渲染路径 —
        if use_seq:
            log(f"🎬 顺序单遍渲染: 前置 {len(prepend_segments or [])} 段 + 正片 {len(segments)} 段")
            _render_sequential_all()
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            # — 前置精彩回合 (黑幕前: 使用 prepend_fx_set, 默认全特效) —
            if prepend_segments:
                log(f"🎬 渲染前置精彩回合: {len(prepend_segments)} 段")
                _render_segment_batch(prepend_segments, prepend_landing_by_seg,
                                      prepend_landing_rally_id,
                                      prepend_rally_starts_by_seg or {},
                                      prepend_fx_set,
                                      hit_impact_unfiltered=True)
                # 黑幕间隔
                for _ in range(black_frame_count):
                    _write_frame_and_progress(black_img)
                sys.stdout.write("\n")
                sys.stdout.flush()
                log(f"⏯️  前置 {len(prepend_segments)} 段 + 黑幕 {black_gap_sec}s 完成, "
                    f"进入全顺序视频")

            # — 全局主剪辑 (黑幕后: 使用 main_fx_set, 默认仅保留经典三件套) —
            _render_segment_batch(segments, landing_by_seg, landing_rally_id,
                                  rally_starts_by_seg or {}, main_fx_set,
                                  hit_impact_unfiltered=bool(getattr(args, "hit_impact_all", False)))
            sys.stdout.write("\n")
            sys.stdout.flush()
        elapsed_total = time.time() - t_start
        log(f"✅ 无声视频渲染完成: {written} 帧, 耗时 {elapsed_total:.1f}s "
            f"({written / max(elapsed_total, 1e-6):.1f} fps)")
    finally:
        if cap is not None:
            cap.release()
        if use_pipe and pipe_proc is not None:
            try:
                pipe_proc.stdin.close()
            except Exception:
                pass
            try:
                pipe_proc.wait()
            except Exception:
                pass
        for proc in seq_open_writers:
            _close_seq_proc(proc)
        if writer is not None:
            writer.release()

    try:
        finalize_output(args, silent_path, segments, fps, written, tmp_dir,
                        already_encoded=(use_seq or use_pipe), enc=enc,
                        prepend_segments=prepend_segments,
                        black_gap_sec=black_gap_sec if prepend_segments else 0.0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def finalize_output(args, silent_path, segments, fps, written, tmp_dir,
                    already_encoded=False, enc="libx264",
                    prepend_segments=None, black_gap_sec=0.0):
    has_ffmpeg = bool(shutil.which("ffmpeg"))
    if not has_ffmpeg:
        log("🎞️ 未检测到 ffmpeg, 直接输出渲染视频 (mp4v, 无音频)")
        shutil.copy2(silent_path, args.output)
        return
    has_audio = (not args.no_audio) and ffprobe_has_audio(args.video)
    if not has_audio:
        if already_encoded:
            log(f"🎞️ 无音频, 直接复制已编码视频 ({enc})")
            shutil.copy2(silent_path, args.output)
        else:
            if enc == "libx264":
                enc = detect_amf_encoder(args.encoder)
            log(f"🎞️ 无音频, 编码 ({enc})")
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                   "-i", silent_path] + _enc_args(enc) + [args.output]
            subprocess.run(cmd, check=True, creationflags=_SUBPROC_FLAGS)
        return
    # 构建完整音频滤镜: 前置精彩剪辑 + 静音间隔 + 全顺序剪辑
    parts, filt = [], []
    aidx = 0
    # 前置片段
    if prepend_segments:
        for ps, pe in prepend_segments:
            t0 = ps / fps
            t1 = (pe + 1) / fps
            filt.append(
                f"[1:a]atrim=start={t0:.4f}:end={t1:.4f},"
                f"asetpts=PTS-STARTPTS[a{aidx}]")
            parts.append(f"[a{aidx}]")
            aidx += 1
    # 黑幕静音 (与实际渲染黑幕帧数严格对齐, 消除浮点取整累计的音画微偏)
    if black_gap_sec > 0:
        exact_black_sec = int(round(fps * black_gap_sec)) / fps
        if exact_black_sec > 0:
            filt.append(
                f"anullsrc=r=48000:cl=stereo,atrim=0:{exact_black_sec:.4f},"
                f"asetpts=PTS-STARTPTS[a{aidx}]")
            parts.append(f"[a{aidx}]")
            aidx += 1
    # 主片段
    for i, (s, e) in enumerate(segments):
        t0 = s / fps
        t1 = (e + 1) / fps
        filt.append(
            f"[1:a]atrim=start={t0:.4f}:end={t1:.4f},"
            f"asetpts=PTS-STARTPTS[a{aidx}]")
        parts.append(f"[a{aidx}]")
        aidx += 1
    concat = "".join(parts) + f"concat=n={aidx}:v=0:a=1[aout]"
    filter_complex = ";".join(filt + [concat])
    # Windows CreateProcess 命令行上限 32767 字符: 多片段长视频改走脚本文件传递滤镜图
    if len(filter_complex) > 8000:
        fc_script = os.path.join(tmp_dir, "audio_filter.txt")
        with open(fc_script, "w", encoding="utf-8") as f_fc:
            f_fc.write(filter_complex)
        fc_args = ["-filter_complex_script", fc_script]
    else:
        fc_args = ["-filter_complex", filter_complex]

    if already_encoded:
        log(f"🔊 重建音频 ({len(segments)} 段) 并 mux (视频 copy, 音频 aac)")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
               "-i", silent_path, "-i", args.video] + fc_args + [
               "-map", "0:v:0", "-map", "[aout]",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
               "-shortest", "-movflags", "+faststart", args.output]
    else:
        if enc == "libx264":
            enc = detect_amf_encoder(args.encoder)
        log(f"🔊 重建音频 ({len(segments)} 段) 并 mux ({enc})")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
               "-i", silent_path, "-i", args.video] + fc_args + [
               "-map", "0:v:0", "-map", "[aout]"] + _enc_args(enc) + [
               "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
               "-shortest", "-movflags", "+faststart", args.output]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, creationflags=_SUBPROC_FLAGS)
    except subprocess.CalledProcessError as e:
        log("⚠️ 音频 mux 失败, 退回输出无声视频")
        log(f"⚠️ FFmpeg 返回码: {e.returncode}")
        if e.stderr:
            log(f"⚠️ FFmpeg 错误详情:\n{e.stderr}")
        else:
            log(f"⚠️ FFmpeg 无 Stderr 输出, Stdout 详情:\n{e.stdout}")
        if already_encoded:
            shutil.copy2(silent_path, args.output)
        else:
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                   "-i", silent_path] + _enc_args(enc) + [args.output]
            subprocess.run(cmd, check=True, creationflags=_SUBPROC_FLAGS)


# =====================================================================
#  main
# =====================================================================
def main():
    args = parse_args()
    if not os.path.exists(args.video):
        log(f"❌ 视频不存在: {args.video}")
        sys.exit(1)
    if not os.path.exists(args.raw_detections):
        gz_alt = str(args.raw_detections) + ".gz"
        if os.path.exists(gz_alt):
            log(f"ℹ️ 未找到 {args.raw_detections}, 自动读取压缩日志: {gz_alt}")
            args.raw_detections = gz_alt
        else:
            log(f"❌ 检测日志不存在: {args.raw_detections}")
            sys.exit(1)
    out_parent = os.path.dirname(os.path.abspath(args.output))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    log("=" * 60)
    log("🏓 PingPong Highlight Generator (v4.21 同半台连续落点改 3 次 | 球拍/主球员实战特效 | 集锦/正片特效独立勾选)")
    log("=" * 60)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        log(f"❌ 无法打开视频: {args.video}")
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    log(f"📹 {in_w}x{in_h} @ {fps:.2f}fps, {total_frames} 帧")

    log("📖 读取检测日志 ...")
    frames = load_detections(args.raw_detections)
    ball_radius, radius_samples = estimate_ball_radius(frames)
    if args.debug:
        log(f"统一球半径: {ball_radius:.1f}px (样本 {radius_samples})")
    log(f"   {len(frames)} 条帧记录")
    weak_ball_conf = min(0.10, float(args.ball_conf) - 0.25)
    weak_ball_cands = gather_weak_ball_candidates(frames, args.ball_conf, weak_ball_conf)

    cam_timeline = detect_camera_timeline(frames, total_frames, (in_h, in_w), fps, args)
    is_multi_cam = bool(cam_timeline.get("is_multi"))

    if not is_multi_cam:
        # ==================== 原生单机位管线 ====================
        log("📐 提取球台/球网几何 + 校验自愈 + 长边走廊 ...")
        table_geo = extract_table_geometry(
            frames, (in_h, in_w), debug=args.debug,
            corridor_margin=args.corridor_margin, corridor_extend=args.corridor_extend,
            center_dist_ratio=args.center_dist_ratio,
            table_conf=getattr(args, "table_conf", TABLE_CONF))
        geo_rebuilt = bool(table_geo.get("rebuilt")) if table_geo else False
        net_center_x_hint = (_get_net_center_x(frames)
                             if (table_geo is None or table_geo.get("net_line") is None) else None)

        raw_players, raw_rackets = gather_player_and_racket_raw(frames)
        log("⚪ 提取主球轨迹 + 对阵主球员/球拍运动状态 ...")
        ball_cands = gather_ball_candidates(frames, fps, conf_min=args.ball_conf)
        # 及时释放全量帧检测字典, 降低长视频渲染阶段常驻内存占用
        del frames

        pr_data = build_player_and_racket_tracks(
            raw_players, raw_rackets, fps, in_w, in_h,
            table_geo=table_geo, cam_timeline=None, debug=args.debug)
        del raw_players, raw_rackets
        _pbf = pr_data.get("players_by_frame") or {}
        if _pbf:
            ball_cands, _n_fc = _filter_ball_cands_foot_zone(ball_cands, _pbf, racket_by_frame=pr_data.get("racket_by_frame"), fps=fps)
            weak_ball_cands, _n_fw = _filter_weak_cands_foot_zone(weak_ball_cands, _pbf, racket_by_frame=pr_data.get("racket_by_frame"), fps=fps)
            if args.debug and (_n_fc + _n_fw):
                log(f"  🦶 脚部区域过滤: 剔除球候选 {_n_fc} 点 / 弱候选 {_n_fw} 点")

        ball_cands = filter_static_ball_candidates(
            ball_cands, fps, in_w, in_h,
            min_static_count=args.min_static_ball_count, debug=args.debug)
        corridor = table_geo.get("corridor") if table_geo else None
        if corridor is not None:
            ball_cands = filter_ball_by_corridor(
                ball_cands, corridor, max_drop_ratio=args.corridor_max_drop,
                geo_rebuilt=geo_rebuilt, debug=args.debug)
        if args.court_cluster:
            ball_cands = cluster_ball_by_court(ball_cands, in_w, in_h, debug=args.debug)
        main_track = build_main_ball_track(
            ball_cands, fps, in_w, in_h, table_geo=table_geo, debug=args.debug,
            max_jump_ratio=args.max_jump_ratio, match_algo=args.match_algo)
        g_frame, _ = estimate_gravity_px_per_frame2(
            table_geo, main_track, fps, in_w, in_h, debug=args.debug)
        main_track = clean_ball_track_parabolic(
            main_track, fps, in_w, in_h, g_frame,
            table_geo=table_geo, max_jump_ratio=args.max_jump_ratio, debug=args.debug)
        main_track = recover_weak_ball_points(
            main_track, weak_ball_cands, fps, in_w, in_h,
            table_geo=table_geo, debug=args.debug)
        main_track = merge_weak_short_tracks(
            main_track, ball_cands, weak_ball_cands, fps, in_w, in_h,
            table_geo=table_geo, max_jump_ratio=args.max_jump_ratio,
            debug=args.debug,
            racket_by_frame=pr_data.get("racket_by_frame"),
            players_by_frame=pr_data.get("players_by_frame"))
        main_track = recover_track_gaps_with_candidates(
            main_track, ball_cands, weak_ball_cands, fps, in_w, in_h,
            table_geo=table_geo,
            racket_by_frame=pr_data.get("racket_by_frame"),
            players_by_frame=pr_data.get("players_by_frame"),
            debug=args.debug)
        log(f"   主轨迹净化后点数: {len(main_track)}")

        log("🧩 分段重力抛物线平滑 + 物理弹道补帧 ...")
        filled, bounce_hints = interpolate_track(
            main_track, fps, in_w, in_h, debug=args.debug,
            table_geo=table_geo, g_frame=g_frame, smooth=(not args.no_track_smooth))

        log("🎾 检测回合与落点/击球事件 (融合球拍触球修正) ...")
        events, hl_bounce_halves = detect_bounce_events(
            filled, table_geo, fps, table_edge_tol=args.table_edge_tol,
            racket_by_frame=pr_data["racket_by_frame"],
            players_by_frame=pr_data["players_by_frame"],
            bounce_hints=bounce_hints, debug=args.debug,
            ball_radius=ball_radius)

        log("⚡ 计算逐帧球速表与 3D 弧段平均速度 (速度自适应特效) ...")
        ball_speed_table, (p50, p95) = compute_ball_speed_table(
            filled, table_geo, fps, in_w, in_h, events=events, debug=args.debug)
        if args.debug:
            log(f"   球速基准: p50={p50:.0f}px/s  p95={p95:.0f}px/s  (共 {len(ball_speed_table)} 帧速度)")

        rallies = detect_rallies(filled, fps, total_frames, args.raw_detections,
                                 table_geo=table_geo, bounce_halves=hl_bounce_halves,
                                 net_center_x_hint=net_center_x_hint,
                                 out_of_table_timeout=args.out_of_table_timeout,
                                 rally_lost_timeout=args.rally_lost_timeout,
                                 no_bounce_timeout=args.no_bounce_timeout,
                                 near_player_timeout=args.near_player_timeout,
                                 near_player_held_ratio=args.near_player_held_ratio,
                                 end_confirm_window=args.end_confirm_window,
                                 fault_confirm_window=args.fault_confirm_window,
                                 rally_start_mode=args.rally_start,
                                 debug=args.debug, events=events,
                                 ball_radius=ball_radius,
                                 racket_by_frame=pr_data["racket_by_frame"],
                                 players_by_frame=pr_data["players_by_frame"])
        assign_scores(rallies, log=log, debug=args.debug)
        cut_frames_for_render = None
    else:
        # ==================== 多机位分段几何管线 (导播切视角视频) ====================
        table_geo = cam_timeline.get("primary_geo")
        net_center_x_hint = _get_net_center_x(frames)
        raw_players, raw_rackets = gather_player_and_racket_raw(frames)

        log("⚪ 按镜头(Shot)提取多视角主球轨迹 + 对阵主球员/球拍追踪 + 弹道补帧 ...")
        ball_cands = gather_ball_candidates(frames, fps, conf_min=args.ball_conf)
        del frames

        pr_data = build_player_and_racket_tracks(
            raw_players, raw_rackets, fps, in_w, in_h,
            table_geo=table_geo, cam_timeline=cam_timeline, debug=args.debug)
        del raw_players, raw_rackets
        _pbf = pr_data.get("players_by_frame") or {}
        if _pbf:
            ball_cands, _n_fc = _filter_ball_cands_foot_zone(ball_cands, _pbf, racket_by_frame=pr_data.get("racket_by_frame"), fps=fps)
            weak_ball_cands, _n_fw = _filter_weak_cands_foot_zone(weak_ball_cands, _pbf, racket_by_frame=pr_data.get("racket_by_frame"), fps=fps)
            if args.debug and (_n_fc + _n_fw):
                log(f"  🦶 脚部区域过滤: 剔除球候选 {_n_fc} 点 / 弱候选 {_n_fw} 点")

        main_track, filled, ball_speed_table, (p50, p95), events, hl_bounce_halves = (
            run_multi_camera_track_and_events(
                cam_timeline, ball_cands, fps, in_w, in_h, args, pr_data=pr_data,
                ball_radius=ball_radius, weak_ball_cands=weak_ball_cands))
        log(f"   多机位主轨迹净化后点数: {len(main_track)}, 补帧后点数: {len(filled)}")
        if args.debug:
            log(f"   归一化球速基准: p50={p50:.0f}px/s  p95={p95:.0f}px/s  (共 {len(ball_speed_table)} 帧速度)")

        log("🎾 跨视角检测回合与落点/击球事件 ...")
        rallies = detect_rallies(filled, fps, total_frames, args.raw_detections,
                                 table_geo=table_geo, bounce_halves=hl_bounce_halves,
                                 net_center_x_hint=net_center_x_hint,
                                 out_of_table_timeout=args.out_of_table_timeout,
                                 rally_lost_timeout=args.rally_lost_timeout,
                                 no_bounce_timeout=args.no_bounce_timeout,
                                 near_player_timeout=args.near_player_timeout,
                                 near_player_held_ratio=args.near_player_held_ratio,
                                 end_confirm_window=args.end_confirm_window,
                                 fault_confirm_window=args.fault_confirm_window,
                                 cam_timeline=cam_timeline,
                                 rally_start_mode=args.rally_start,
                                 debug=args.debug, events=events,
                                 ball_radius=ball_radius,
                                 racket_by_frame=pr_data["racket_by_frame"],
                                 players_by_frame=pr_data["players_by_frame"])
        assign_scores(rallies, log=log, debug=args.debug)
        cut_frames_for_render = cam_timeline["cut_frames"]
    log(f"   回合: {len(rallies)}, 事件: {len(events)}")
    ball_radius_by_frame = gather_ball_radius_from_track(main_track)
    if args.debug:
        _src_counts = {}
        for _e in events:
            if _e.get("type") == "bounce":
                _k = _e.get("source", "?")
                _src_counts[_k] = _src_counts.get(_k, 0) + 1
        if _src_counts:
            log(f"   落点来源: {_src_counts}")

    if args.cut:
        segments, rally_starts_by_seg = build_segments(
            rallies, fps, total_frames, args,
            bounce_halves=hl_bounce_halves,
            min_bounce_count=args.min_rally_bounce_count,
            ball_speed_table=ball_speed_table,
            speed_top_n=args.min_rally_speed_top_n)
        if not segments:
            log("❌ 没有检测到有效回合, 无法生成高光。可尝试放宽 --min-rally-seconds, "
                "或用 --no-cut 输出整段加特效视频")
            sys.exit(2)
    else:
        # --no-cut: 不裁剪，整段视频加特效（保留捡球/短回合/走动片段）。
        # 回合仍然保留，只用于落点标注的分组边界，让特效与原剪辑模式一致。
        if total_frames <= 0:
            log("❌ --no-cut 需要已知总帧数，但当前视频帧数读取失败")
            sys.exit(1)
        segments = [(0, int(total_frames) - 1)]
        rally_starts_by_seg = {0: sorted(int(r["start_frame"]) for r in rallies)}
        log("✂️ 已关闭剪辑 (--no-cut): 整段视频加特效, 不剔除捡球/短回合片段")

    rally_no = rally_number_map(rallies)
    rally_by_start = {int(r.get("start_frame", -1)): r for r in (rallies or [])}

    def _seg_rally_nos(si):
        nums = [rally_no.get(int(f)) for f in (rally_starts_by_seg.get(si) or [])]
        return [n for n in nums if n]

    total_out = sum(e - s + 1 for s, e in segments)
    log(f"✂️  有效片段: {len(segments)} 个, 共 {total_out} 帧 (~{total_out / fps:.1f}s)")
    if segments:
        mapping = "; ".join(
            f"片段{si}=回合{_fmt_rally_nos(_seg_rally_nos(si))}"
            for si in range(len(segments)))
        log(f"🔢 片段↔回合: {mapping}")
    if args.debug:
        for si, (s, e) in enumerate(segments):
            log(f"    片段{si}: [{s}-{e}] ({s / fps:.2f}s~{e / fps:.2f}s) "
                f"回合={_fmt_rally_nos(_seg_rally_nos(si))}")

    # 综合球速 + 跑动 + 挥拍 + 相持板数选取精彩回合作为前置
    if args.no_highlight_prepend or not args.cut:
        top_segs, top_rally_starts = [], {}
        if not args.cut:
            log("ℹ️ --no-cut 模式下不做前置精彩集锦（整段即完整内容）")
        else:
            log("ℹ️ 已通过 --no-highlight-prepend 关闭前置精彩回合功能")
    else:
        top_segs, top_rally_starts = _pick_top_speed_segments(
            rallies, ball_speed_table, fps, total_frames,
            top_n=args.highlight_top_n, min_duration=args.highlight_min_duration,
            pre_buffer=args.pre_buffer, post_buffer=args.post_buffer,
            bounce_halves=hl_bounce_halves,
            min_bounce_count=args.highlight_min_bounce_count,
            pr_data=pr_data, events=events)
        if top_segs:
            for si, (s, e) in enumerate(top_segs):
                starts = top_rally_starts.get(si) or []
                r = rally_by_start.get(int(starts[0])) if starts else None
                if r is not None:
                    log(f"    ★ 精彩片段{si + 1}: 回合#{r.get('rally_no')} "
                        f"[{r['start_frame']}-{r['end_frame']}] "
                        f"→ 输出片段[{s}-{e}] ({s / fps:.2f}s~{e / fps:.2f}s)")
                else:
                    log(f"    ★ 精彩片段{si + 1}: 回合#? [{s}-{e}] "
                        f"({s / fps:.2f}s~{e / fps:.2f}s)")

    render(args, segments, rally_starts_by_seg, filled, events, table_geo,
           in_w, in_h, fps, total_frames, ball_speed_table, pr_data=pr_data,
           prepend_segments=top_segs or None,
           prepend_rally_starts_by_seg=top_rally_starts,
           black_gap_sec=args.highlight_black_gap,
           cut_frames=cut_frames_for_render,
           cam_timeline=cam_timeline, rallies=rallies,
           ball_radius=ball_radius, ball_radius_by_frame=ball_radius_by_frame)
    log(f"🎉 完成! 输出: {args.output}")


if __name__ == "__main__":
    main()