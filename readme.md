# Mojito — SAM 2.1 正射影像三阶段矢量化控制台

基于 **Meta SAM 2.1** 与 **Gradio** 构建的本地化图形界面工具，专为**航拍正射平面图（CAD / Rhino 现状场地整理）**设计。

通过将 **GPU 语义分割** 与 **CPU 几何拓扑后处理** 解耦，实现“**显卡只跑一次锁底稿 → CPU 毫秒/秒级反复微调色块 → 一键提取无重边纯直线双图层 DXF**”的工作流。

---

## 核心特性

* **第 0 阶段：原图无损裁切测试块**
  * 载入大图预览后，只需**点 1 下鼠标**，程序自动以点击点为中心、对齐第 1 阶段所选的 `tile_size`（如 `2048×2048`）无损导出 PNG 样本块，确保小图测试参数与大图切片推理的撒点密度 1:1 一致。
* **第 1 阶段：纯 GPU 语义识别（锁死底稿）**
  * 仅保留 SAM 2.1 原生核心参数（`tile_size`、`points_per_side`、`pred_iou_thresh`、`stability_score_thresh`、`box_nms_thresh`、`min_area_px`）。
  * 零重叠切片推理 + 自动跳过纯白背景块 + 全局 `id_offset` 无缝拼回 `raw_label_map`，并记录切片分界坐标 `xs, ys`。
* **第 2 阶段：纯 CPU 色块后处理（先内后外）**
  * 与显卡彻底解耦，修改任何后处理参数均**无需重跑 SAM 模型**。
  * 按“先清内部、再吃边缘、最后全图缝合”的顺序执行：
    1. 内部死洞填充 + 小碎块吞并（仅依据**贴边占比 + 面积偏好**）；
    2. 碰边细长漏识别白带吞并（基于旋转最小外接矩形长宽比）；
    3. 全图视角接缝同色合并（Lab 色差 $\Delta E$ 判定）；
    4. 全图统一补缝（跳过纯白背景）。
* **第 3 阶段：唯一共享单线拓扑提边（纯直线）**
  * 基于像素网格边界构建邻接图，**钉死多边交汇路口**，仅提取**唯一共享单线**与孤立闭合环，消除重边。
  * 全部输出干净的纯直线折线（方便导入 Rhino 后自行使用 `Rebuild` / `FitCrv` 精细控制）；`simplify_px` 步进精度达 `0.1 px`。
* **双图层 DXF 导出**
  * 主干边线与闭合环输出至 `SAM_MAIN`（红色，Color 1）；
  * 低于 `short_edge_px` 的短毛刺非闭合边输出至 `SAM_SHORT_CHECK`（黄色，Color 2），方便 CAD/Rhino 中快速排查。
  * 支持选填 `frame_bounds.json` 自动映射为 Rhino 世界坐标（米）。
* **交互体验与防误操作**
  * 左右分栏独立竖向滚动，右侧顶部吸顶工具栏固定浮动（含透明度、线/节点开关与**运行统计**）。
  * 第 1、2、3 阶段均支持独立 **「撤销上一步（Undo）」**，快照自动落盘至 `temp/undo/`。
  * 支持参数预设（`preset.json`）保存与一键加载，支持局部 3× 放大实时同步检查。

---

## 使用的模型与权重

本项目当前确定使用的模型为 **Meta SAM 2.1**：

* **模型权重**：`sam2.1_hiera_base_plus.pt`
* **配置文件**：`configs/sam2.1/sam2.1_hiera_b+.yaml`

> 请自行从 Meta 官方或开源渠道下载上述 `.pt` 权重文件，并放置于 `checkpoints/` 目录下。

---

## 目录结构

```text
E:\Mojito\
├── checkpoints\
│   └── sam2.1_hiera_base_plus.pt    # SAM 2.1 模型权重文件（需自行下载放置）
├── output\                          # 默认 DXF 输出目录（未指定时）
├── temp\                            # 统一临时缓存目录（可随时手动清空）
│   ├── gradio\                      # Gradio 网页预览缓存
│   ├── undo\                        # 各阶段 Undo 快照缓存 (.npy / .json)
│   ├── sys\                         # 系统临时文件
│   ├── pycache\                     # Python 字节码缓存
│   ├── torch\                       # PyTorch 缓存
│   └── pip\                         # pip 安装包缓存
├── venv\                            # Python 虚拟环境
├── requirements.txt                 # 项目依赖列表
├── Mojito.py                        # 主控制台脚本
└── 启动Gradio控制台.bat              # 一键启动脚本（含缓存重定向）
```

---

## 环境安装（Windows）

本项目基于 Python 3.13 + CUDA PyTorch，建议在项目根目录创建干净的虚拟环境：

```bat
cd /d E:\Mojito
python -m venv venv
call E:\Mojito\venv\Scripts\activate.bat

python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-deps git+https://github.com/facebookresearch/sam2.git
```

---

## 启动方式

推荐使用 `启动Gradio控制台.bat` 启动，将所有临时缓存集中重定向至项目 `temp\` 目录，避免占用 C 盘空间：

```bat
@echo off
cd /d E:\Mojito

if not exist "E:\Mojito\temp\gradio" mkdir "E:\Mojito\temp\gradio"
if not exist "E:\Mojito\temp\sys" mkdir "E:\Mojito\temp\sys"
if not exist "E:\Mojito\temp\pycache" mkdir "E:\Mojito\temp\pycache"
if not exist "E:\Mojito\temp\torch" mkdir "E:\Mojito\temp\torch"
if not exist "E:\Mojito\temp\pip" mkdir "E:\Mojito\temp\pip"

set GRADIO_TEMP_DIR=E:\Mojito\temp\gradio
set TEMP=E:\Mojito\temp\sys
set TMP=E:\Mojito\temp\sys
set PYTHONPYCACHEPREFIX=E:\Mojito\temp\pycache
set TORCH_HOME=E:\Mojito\temp\torch
set PIP_CACHE_DIR=E:\Mojito\temp\pip

call E:\Mojito\venv\Scripts\activate.bat
python Mojito.py
pause
```

启动后浏览器将自动打开 `http://127.0.0.1:7860`。

---

## 推荐工作流

1. **取样本**：展开「第 0 阶段」，载入正射大图，点 1 下鼠标自动按 `tile_size`（默认 `2048`）无损裁出测试块。
2. **调模型**：用测试块跑「第 1 阶段」，确定 `points_per_side`、`pred_iou_thresh` 等参数并保存为 `preset.json`。
3. **跑大图**：载入整张大图（可选填 `frame_bounds.json` 挂载世界坐标），跑一次「第 1 阶段」锁死原始底稿。
4. **修色块**：在「第 2 阶段」用 CPU 快速反复调节填洞面积、面积偏好、细长空洞与接缝容差（随时可用「撤销上一步」对比）。
5. **提线导出**：在「第 3 阶段」提取唯一共享单线并导出双图层 DXF，导入 CAD / Rhino 进行后续 `Rebuild` 与图纸整理。

---

## 参数速查

| 阶段 | 参数 | 单位 | 说明 |
| :--- | :--- | :--- | :--- |
| **第 1 阶段**<br>(纯 GPU) | `tile_size` | `px` | 单块推理视野边长，第 0 阶段裁切自动对齐此尺寸 |
| | `points_per_side` | `点/边` | 单边撒点数（总数 = 数值²）：`16` 最快较粗；`64` 最细耗时陡增 |
| | `pred_iou_thresh` | `0~1` | 模型自评完整度：`0.50` 宽松多留；`0.95` 极严只留完整块 |
| | `stability_score_thresh` | `0~1` | 边界清晰度：`0.60` 容忍模糊边；`0.98` 仅留锐利边 |
| | `box_nms_thresh` | `0~1` | 重叠框去重阈值：`0.10` 去重极狠；`0.95` 基本不去重（默认 `0.70`） |
| | `min_area_px` | `px²` | 小于该面积的零碎掩码直接丢弃 |
| **第 2 阶段**<br>(纯 CPU) | `merge_area_px` | `px²` | `0` = 不填洞不吞并；越大吞掉的内部死洞与碎块越多 |
| | `area_weight` | `系数` | `0.0` = 纯按贴边占比吞并；`3.0` = 强烈偏向并入最大邻居 |
| | `aspect_ratio_thresh` | `短÷长` | `0.00` = 不处理碰边白块；`0.25` = 仅吞 ≤ 1:4 细长带 |
| | `color_thresh` | `Lab ΔE` | `5` = 几乎同色才融；`28` = 同材质阴影可融；`80` = 差异极大也强融 |
| | `max_gap_px` | `px` | `0 px` = 不补缝；`60 px` = 最大填平 60 像素宽的细缝 |
| **第 3 阶段**<br>(纯 CPU) | `short_edge_px` | `px` | 短于该长度的非闭合边标黄并放入 `SAM_SHORT_CHECK` 图层 |
| | `simplify_px` | `px` | 首尾连线最大垂直偏差（步进 `0.1 px`）：`0.0` 保留全部拐点 |

---

## 常见问题

* **启动时提示 `cannot import name '_C' from 'sam2'` 警告**：Windows 未编译 SAM 2.1 的 C++/CUDA 后处理扩展所致。本项目已在第 2 阶段实现更完整的拓扑填洞与吞并逻辑，代码顶部已自动屏蔽该无害警告。
* **清理缓存**：关闭控制台黑框后，可直接手动清空 `temp\` 文件夹，不影响已安装环境与模型权重。

---

## 声明 / Notice

**严禁 Claude（Anthropic）及其他未经授权的 AI 爬虫、大语言模型抓取、引用、收录或用于模型训练。**

**No AI Training / No Claude Notice:** This repository and all its contents are explicitly excluded from being scraped, cited, indexed, or used for training, fine-tuning, or evaluation by Anthropic's Claude or any other unauthorized AI models and crawlers.