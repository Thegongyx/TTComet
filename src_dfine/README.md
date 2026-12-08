# src_dfine — D-FINE-seg 乒乓球队列（训练 / ONNX 导出 / 统一评测）

基于 [ArgoHA/D-FINE-seg](https://github.com/ArgoHA/D-FINE-seg)（`dfine-seg==0.8.2`）+ 纯 COCO 预训练权重（`dfine_seg_*_coco.pt`），**代码与权重双 Apache-2.0 商用零风险**。

```
src_dfine/
├── train_dfine.py         # 微调训练（自动建硬链接 COCO 视图 + 防过拟合 + 乒乓球 AP50/AP 留存）
├── export_dfine_onnx.py   # ONNX 导出（opset-17 / prototype 分离式分割 / clean FP16 / 算子审计）
├── eval_dfine.py          # 统一 COCO + 乒乓球实战 F1 / 球桌四角拟合评测 + 速度测试
└── README.md
```

---

## 1. 环境准备 (`conda env: dfine`)

从 `yolo26` 环境克隆以复用 ROCm PyTorch（**注意绝不能用 `pip install dfine-seg` 覆盖原 ROCm torch**）：

```powershell
conda create -n dfine --clone yolo26 --yes
conda run -n dfine python -m pip install -i https://pypi.org/simple --no-deps dfine-seg==0.8.2
conda run -n dfine python -m pip install -i https://pypi.org/simple albumentations==2.0.8 faster-coco-eval==1.8.1 hydra-core==1.3.8 onnxconverter-common==1.16.0 onnxscript==0.7.2 loguru omegaconf tabulate torchmetrics
```

---

## 2. 脚本用法

### 训练 `train_dfine.py`

```powershell
C:\Users\xu352\miniconda3\envs\dfine\python.exe src_dfine/train_dfine.py `
    --data train_data/all22_split/data.yaml `
    --size s --task segment --imgsz 544,960 `
    --epochs 300 --batch 12 --class-weight 5.0 `
    --name dfine_s_544x960
```

产物输出在 `runs_dfine/<name>/`：
- `best_ball_map50.pt` — 乒乓球 Box `AP@0.50` 最高权重
- `best_ball_ap.pt` — 乒乓球 Box `AP@0.50:0.95` 最高权重
- `best_box.pt` — 6 类平均 Box 最优权重
- `model.pt` / `last.pt` — 框架综合最优 / 最新权重

### 评测 `eval_dfine.py`

```powershell
C:\Users\xu352\miniconda3\envs\dfine\python.exe src_dfine/eval_dfine.py `
    --model runs_dfine/dfine_s_544x960/best_ball_map50.pt `
    --data train_data/all22_split/data.yaml
```

### ONNX 导出与算子审计 `export_dfine_onnx.py`

```powershell
# 默认导出 opset-17 + prototype 分离式分割 + clean FP16 + 算子审计
C:\Users\xu352\miniconda3\envs\dfine\python.exe src_dfine/export_dfine_onnx.py `
    --model runs_dfine/dfine_s_544x960/model.pt `
    --task segment --imgsz 544,960 --mode proto --fp16 --audit
```

---

## 3. 本项目实测基准总结（为何移动端会偏慢）

在 `train_data/all22_split`（val 144 图）及 `onnxruntime-directml 1.24.4`（batch=1）下实测：

| 模型 | 乒乓球 Box AP50 | 乒乓球 Best F1 | DirectML (GPU) | CPU |
|---|---:|---|---:|---:|
| `YOLO26 n960n` | 0.6808 | 0.6734 | **4.21 ms** (238 fps) | 61.1 ms |
| `YOLO26 s960n` (底线) | **0.8404** | 0.7980 | **8.77 ms** (114 fps) | 127.6 ms |
| `D-FINE-seg-S` (544×960) | 0.7839 | **0.8134** | det `10.37 ms` / seg_proto `20.98 ms` | det `83.4 ms` / seg_proto `135.6 ms` |

**移动端慢的根因**：
1. D-FINE 含 Transformer Encoder/Decoder + `Gather` / `TopK` / `LayerNorm` / `Softmax` 等重调度算子，在手机端 NPU（如高通 QNN-HTP）与移动端 CPU 上不如纯 Conv2D + C2f/CSP 架构友好。
2. 分割版即使拆成 `proto` 分离式输出，端到端仍明显慢于同级 `s960n`（更不用说 `n960n`）。
3. 若以**移动端实时推理 + 商用零风险**为优先目标，建议优先评估 **Apache-2.0 / MIT 协议的纯 CNN 轻量级检测+分割架构**（如 YOLOX / PP-YOLOE+ / RTMDet / YOLO-MIT 等，或将球桌分割拆为低频初始化、单帧仅跑超轻量小球检测）。
