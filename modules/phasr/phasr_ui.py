# -*- coding: utf-8 -*-
r"""
Mojito - PhaSR 光影归一控制台  V2（二级页面 / 可独立启动）
位置：Mojito\modules\phasr\phasr_ui.py
权重：Mojito\checkpoints\phasr\
日志：Mojito\logs\phasr\phasr.log
"""

import os
import sys
import time
import types
import logging
import traceback

# ===== 1. 在导入任何大型库之前，优先初始化文件日志 =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))                # Mojito\modules\phasr
MOJITO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))    # Mojito
CKPT_DIR = os.path.join(MOJITO_ROOT, "checkpoints", "phasr")
LOG_DIR = os.path.join(MOJITO_ROOT, "logs", "phasr")
LOG_FILE = os.path.join(LOG_DIR, "phasr.log")
DA2_DIR = os.path.join(BASE_DIR, "Depth-Anything-V2")
DINO_DIR = os.path.join(BASE_DIR, "dinov2")

os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger("Mojito.PhaSR")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)

logger.info("=" * 60)
logger.info("正在启动 PhaSR 光影归一控制台...")
logger.info(f"BASE_DIR={BASE_DIR} | CKPT_DIR={CKPT_DIR}")

try:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    import gradio as gr
    import tkinter as tk
    from tkinter import filedialog
    from PIL import Image

    for p in (BASE_DIR, DA2_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)

    import utils
    from utils import depthToPoint, process_normal
    from depth_anything_v2.dpt import DepthAnythingV2
    logger.info(f"依赖库导入完成 | PyTorch={torch.__version__} | CUDA可用={torch.cuda.is_available()}")
except Exception:
    logger.error("启动导入依赖失败：\n" + traceback.format_exc())
    raise


# ===== 2. 常驻显存管理器（PhaSR + DINOv2 常驻；DA2 用完即释） =====
class PhaSRModelCache:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dino = None
        self.phasr = None
        self.loaded_ckpt = None
        self.loaded_win_size = None
        # 缓存同一张图的深度与法线（放在 CPU 内存，不占显存）
        self.cached_img_path = None
        self.cached_depth_u8 = None
        self.cached_normal_u8 = None

    def ensure_dino(self):
        if self.dino is None:
            logger.info(f"正在加载常驻模型 DINOv2 (dinov2_vitl14) 到 {self.device}...")
            self.dino = torch.hub.load(DINO_DIR, "dinov2_vitl14", source="local").to(self.device).eval()
            logger.info("DINOv2 加载完成。")
        return self.dino

    def ensure_phasr(self, ckpt_path, win_size):
        win_size = int(win_size)
        if self.phasr is not None and self.loaded_ckpt == ckpt_path and self.loaded_win_size == win_size:
            return self.phasr

        if self.phasr is not None:
            del self.phasr
            self.phasr = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        logger.info(f"正在加载常驻模型 PhaSR | 权重={os.path.basename(ckpt_path)} | win_size={win_size}")
        opt = types.SimpleNamespace(
            arch="PhaSR",
            train_ps=256,
            embed_dim=32,
            win_size=win_size,
            token_projection="linear",
            token_mlp="leff",
        )
        model = utils.get_arch(opt).to(self.device).eval()
        try:
            utils.load_checkpoint(model, ckpt_path)
        except Exception as e:
            err_text = str(e)
            if "size mismatch" in err_text or "shape" in err_text or "dimension" in err_text:
                logger.error("【排查提示】当前权重可能与 win_size 不匹配（ISTD/WSRD 通常用 16，Ambient6K/INS 通常用 8）。")
            raise

        self.phasr = model
        self.loaded_ckpt = ckpt_path
        self.loaded_win_size = win_size
        logger.info("PhaSR 加载完成并常驻显存。")
        return self.phasr

    def get_depth_normal(self, img_path, img_bgr, da2_ckpt):
        if (
            self.cached_img_path == img_path
            and self.cached_depth_u8 is not None
            and self.cached_normal_u8 is not None
        ):
            logger.info("复用已缓存的深度图与法线图，跳过 Depth-Anything-V2。")
            return self.cached_depth_u8, self.cached_normal_u8, 0.0

        t0 = time.time()
        logger.info(f"正在临时加载 Depth-Anything-V2：{os.path.basename(da2_ckpt)}")
        config = {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]}
        da2 = DepthAnythingV2(**config).to(self.device)
        da2.load_state_dict(torch.load(da2_ckpt, map_location="cpu"))
        da2.eval()

        with torch.inference_mode():
            depth = da2.infer_image(img_bgr)
            d_min, d_max = float(depth.min()), float(depth.max())
            depth = (depth - d_min) / (d_max - d_min + 1e-6) * 255.0
            depth_u8 = depth.astype(np.uint8)

        depth_f = depth_u8.astype(np.float32)
        dx = cv2.Sobel(depth_f, cv2.CV_32F, 1, 0, ksize=5)
        dy = cv2.Sobel(depth_f, cv2.CV_32F, 0, 1, ksize=5)
        dz = np.ones_like(dx) * -1.0
        normals = np.stack((dx, dy, dz), axis=-1)
        norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals /= (norm + 1e-6)
        normal_u8 = ((normals + 1.0) / 2.0 * 255.0).astype(np.uint8).transpose(2, 0, 1)

        del da2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.cached_img_path = img_path
        self.cached_depth_u8 = depth_u8
        self.cached_normal_u8 = normal_u8
        dt = time.time() - t0
        logger.info(f"Depth-Anything-V2 计算完成并已释放显存，耗时 {dt:.2f}s")
        return depth_u8, normal_u8, dt

    def release_all(self):
        """释放所有常驻模型与显存（可供按钮与未来主控台切换 Tab 时调用）"""
        if self.phasr is not None:
            del self.phasr
            self.phasr = None
        if self.dino is not None:
            del self.dino
            self.dino = None
        self.loaded_ckpt = None
        self.loaded_win_size = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("已释放 PhaSR 与 DINOv2 全部常驻显存。")


MODEL_CACHE = PhaSRModelCache()


def release_phasr_vram():
    """供外部（如一级总控台切换页面时）调用的兜底释放接口"""
    MODEL_CACHE.release_all()


# ===== 3. 基础工具函数 =====
def list_phasr_weights():
    if not os.path.isdir(CKPT_DIR):
        return []
    return [
        fn for fn in sorted(os.listdir(CKPT_DIR))
        if (fn.lower().endswith(".pth") or fn.lower().endswith(".pt"))
        and "depth_anything" not in fn.lower()
    ]


def find_da2_weight():
    if not os.path.isdir(CKPT_DIR):
        return None
    for fn in sorted(os.listdir(CKPT_DIR)):
        low = fn.lower()
        if "depth_anything_v2" in low and (low.endswith(".pth") or low.endswith(".pt")):
            return os.path.join(CKPT_DIR, fn)
    return None


def pick_image_dialog():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="选择正射图 / 测试切片（支持中文路径）",
        filetypes=[("图片文件", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("所有文件", "*.*")],
    )
    root.destroy()
    return path or ""


def load_rgb_pil(path):
    return np.array(Image.open(path).convert("RGB"))


# ===== 4. 分块推理 =====
def run_phasr_tiled(img_rgb, depth_u8, normal_u8, phasr_ckpt, win_size, tile=256, overlap=32, progress=None):
    device = MODEL_CACHE.device
    dino = MODEL_CACHE.ensure_dino()
    model = MODEL_CACHE.ensure_phasr(phasr_ckpt, win_size)

    depth_f = depth_u8.astype(np.float32)
    point = depthToPoint(60, depth_f)
    point = point / (2.0 * point[:, :, 2].mean() + 1e-6)
    normal = process_normal(normal_u8)

    inp_t = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    pt_t = torch.from_numpy(point).permute(2, 0, 1).unsqueeze(0).float().to(device)
    if normal.ndim == 3 and normal.shape[0] == 3 and normal.shape[2] != 3:
        nm_t = torch.from_numpy(normal).unsqueeze(0).float().to(device)
    else:
        nm_t = torch.from_numpy(normal).permute(2, 0, 1).unsqueeze(0).float().to(device)

    m = 8 * int(win_size)
    orig_h, orig_w = inp_t.shape[2], inp_t.shape[3]
    pad_h = (m - orig_h % m) % m
    pad_w = (m - orig_w % m) % m
    if pad_h > 0 or pad_w > 0:
        inp_t = F.pad(inp_t, (0, pad_w, 0, pad_h), mode="reflect")
        pt_t = F.pad(pt_t, (0, pad_w, 0, pad_h), mode="reflect")
        nm_t = F.pad(nm_t, (0, pad_w, 0, pad_h), mode="reflect")

    _, c, h, w = inp_t.shape
    tile = min(int(tile), h, w)
    overlap = max(0, min(int(overlap), tile - 16))
    stride = tile - overlap

    h_idx_list = list(range(0, max(0, h - tile) + 1, stride))
    if h_idx_list[-1] != h - tile:
        h_idx_list.append(h - tile)
    w_idx_list = list(range(0, max(0, w - tile) + 1, stride))
    if w_idx_list[-1] != w - tile:
        w_idx_list.append(w - tile)

    E = torch.zeros((1, c, h, w), dtype=torch.float32, device=device)
    W = torch.zeros_like(E)
    DPS = 14

    def dfeat(x):
        xu = F.interpolate(
            x,
            size=(int(x.shape[2] * DPS / 8), int(x.shape[3] * DPS / 8)),
            mode="bilinear",
            align_corners=False,
        )
        return dino.get_intermediate_layers(xu, 4, True)

    total = len(h_idx_list) * len(w_idx_list)
    done = 0
    logger.info(f"开始分块推理：{orig_w}×{orig_h} | tile={tile} | overlap={overlap} | 共 {total} 块")

    with torch.no_grad():
        for hi in h_idx_list:
            for wi in w_idx_list:
                xi = inp_t[..., hi : hi + tile, wi : wi + tile]
                pp = pt_t[..., hi : hi + tile, wi : wi + tile]
                nn_ = nm_t[..., hi : hi + tile, wi : wi + tile]
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o = model(xi, dfeat(xi), pp, nn_)
                except RuntimeError as e:
                    err_text = str(e)
                    if "size mismatch" in err_text or "shape" in err_text or "dimension" in err_text:
                        logger.error("【排查提示】当前权重可能与 win_size 不匹配（ISTD/WSRD 通常用 16，Ambient6K/INS 通常用 8）。")
                    raise
                o = o.float().clamp(0.0, 1.0)
                E[..., hi : hi + tile, wi : wi + tile].add_(o)
                W[..., hi : hi + tile, wi : wi + tile].add_(1.0)
                done += 1
                if progress is not None:
                    progress(done / total, desc=f"PhaSR 推理分块 {done}/{total}")

    out = E.div_(W).cpu().squeeze(0).permute(1, 2, 0).numpy()[:orig_h, :orig_w, :]
    return (out * 255.0).round().astype(np.uint8)


# ===== 5. CPU 毫秒级后处理 =====
def apply_postprocess(
    orig_rgb,
    phasr_rgb,
    restore_white=True,
    white_thresh=248,
    contrast_stretch=1.0,
    saturation=1.05,
    orig_blend_pct=0.0,
):
    if phasr_rgb is None:
        return None
    out = phasr_rgb.astype(np.float32)

    # 1. 混回原图比例 (0~100%)
    blend_val = 0.0 if orig_blend_pct is None else float(orig_blend_pct)
    blend = max(0.0, min(1.0, blend_val / 100.0))
    if orig_rgb is not None and blend > 0:
        out = out * (1.0 - blend) + orig_rgb.astype(np.float32) * blend

    # 2. 去灰 / 对比度拉伸
    cs = 0.0 if contrast_stretch is None else max(0.0, float(contrast_stretch))
    if cs > 0:
        low = np.percentile(out, min(cs, 49.0))
        high = np.percentile(out, max(100.0 - cs, 51.0))
        if high > low + 1e-3:
            out = np.clip((out - low) / (high - low) * 255.0, 0, 255)

    # 3. 饱和度微调 (≥ 0，无硬上限)
    sat = 1.0 if saturation is None else max(0.0, float(saturation))
    if abs(sat - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    res = np.clip(out, 0, 255).astype(np.uint8)

    # 4. 纯白背景还原（0~255）
    if restore_white and orig_rgb is not None:
        wt_val = 248 if white_thresh is None else int(white_thresh)
        wt = int(max(0, min(255, wt_val)))
        white_mask = (
            (orig_rgb[:, :, 0] >= wt)
            & (orig_rgb[:, :, 1] >= wt)
            & (orig_rgb[:, :, 2] >= wt)
        )
        res[white_mask] = 255

    return res


def make_main_preview(orig_rgb, post_rgb, mode):
    """生成主预览图（限制最大边以防几十兆大图卡死浏览器）"""
    if mode == "仅看原图":
        base = orig_rgb
    elif mode == "仅看去阴影图":
        base = post_rgb
    else:
        if orig_rgb is None or post_rgb is None:
            return None
        h, w = orig_rgb.shape[:2]
        disp_h = min(1024, h)
        disp_w = int(round(w * (disp_h / float(h))))
        left = cv2.resize(orig_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(post_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        cv2.putText(left, "Original", (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
        cv2.putText(right, "PhaSR", (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
        return np.hstack([left, right])

    if base is None:
        return None
    h, w = base.shape[:2]
    max_side = 2048
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        return cv2.resize(base, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return base


def make_zoom_5x(orig_rgb, post_rgb, mode, click_xy, disp_shape, zoom=5, crop_half=64):
    """点击主预览任意位置，从全分辨率原图中无损截取并放大 5 倍"""
    if orig_rgb is None or post_rgb is None or click_xy is None:
        return None
    src_h, src_w = orig_rgb.shape[:2]
    cx_disp, cy_disp = click_xy

    if mode == "并排对比":
        disp_h, disp_w = disp_shape
        half_w = disp_w / 2.0
        rel_x = (cx_disp % half_w) / max(half_w, 1.0)
        rel_y = cy_disp / max(float(disp_h), 1.0)
    else:
        disp_h, disp_w = disp_shape
        rel_x = cx_disp / max(float(disp_w), 1.0)
        rel_y = cy_disp / max(float(disp_h), 1.0)

    cx = int(np.clip(round(rel_x * src_w), 0, src_w - 1))
    cy = int(np.clip(round(rel_y * src_h), 0, src_h - 1))

    x1, x2 = max(0, cx - crop_half), min(src_w, cx + crop_half)
    y1, y2 = max(0, cy - crop_half), min(src_h, cy + crop_half)

    def _up(arr):
        patch = arr[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        return cv2.resize(patch, (patch.shape[1] * zoom, patch.shape[0] * zoom), interpolation=cv2.INTER_NEAREST)

    if mode == "仅看原图":
        return _up(orig_rgb)
    if mode == "仅看去阴影图":
        return _up(post_rgb)

    lp, rp = _up(orig_rgb), _up(post_rgb)
    if lp is None or rp is None:
        return None
    cv2.putText(lp, "Orig 5x", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(rp, "PhaSR 5x", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    sep = np.full((lp.shape[0], 4, 3), 255, dtype=np.uint8)
    return np.hstack([lp, sep, rp])


# ===== 6. 自定义 CSS：左右独立竖向滚动 + 禁止横滚 + 右侧顶部悬浮模式栏 =====
CUSTOM_CSS = """
/* 锁死外层页面本身不滚动，把滚动权完全交给左右两列 */
html, body, .gradio-container {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow: hidden !important;
    margin: 0 !important;
}
.phasr-main-row {
    height: calc(100vh - 76px) !important;
    max-height: calc(100vh - 76px) !important;
    overflow: hidden !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
}
.phasr-left-col, .phasr-right-col {
    height: 100% !important;
    max-height: 100% !important;
    min-height: 0 !important;
    overflow-y: scroll !important;
    overflow-x: hidden !important;
    display: block !important;
    padding-right: 10px !important;
    padding-bottom: 120px !important;  /* 由 40px 改为 120px，彻底留足底部滚动余量 */
    box-sizing: border-box !important;
}
.phasr-sticky-bar {
    position: sticky !important;
    top: 0 !important;
    z-index: 30 !important;
    background: var(--background-fill-primary) !important;
    padding: 6px 8px !important;
    margin-bottom: 6px !important;
    border-bottom: 1px solid var(--border-color-primary) !important;
}
"""


# ===== 7. Gradio 二级页面构建函数（可独立运行，也可挂进 Mojito.py） =====
def build_phasr_tab():
    weights = list_phasr_weights()
    default_w = weights[0] if weights else None

    state_orig = gr.State(None)
    state_raw_phasr = gr.State(None)
    state_post = gr.State(None)
    state_last_click = gr.State(None)
    state_disp_shape = gr.State((1024, 2048))

    gr.Markdown("## PhaSR 光影归一控制台")

    with gr.Row(elem_classes=["phasr-main-row"]):
        # ===== 左侧独立滚动控制区 =====
        with gr.Column(scale=4, elem_classes=["phasr-left-col"]):
            with gr.Group():
                gr.Markdown("**1. 输入与模型**")
                img_path_in = gr.Textbox(
                    label="原图路径",
                    info="支持直接粘贴本地路径或点击下方按钮选择，兼容中文路径。",
                    placeholder=r"例如：你的项目目录\Shadow test3.png",
                )
                pick_btn = gr.Button("弹窗选择图片", size="sm")
                weight_dd = gr.Dropdown(
                    choices=weights,
                    value=default_w,
                    label="PhaSR 权重文件",
                    info=r"自动扫描 Mojito\checkpoints\phasr\。不同权重去阴影风格不同。",
                )
                win_size_radio = gr.Radio(
                    choices=[16, 8],
                    value=16,
                    label="win_size（注意力窗口大小）",
                    info="必须与权重配套：ISTD / WSRD 用 16，Ambient6K / INS 用 8。",
                )

            with gr.Group():
                gr.Markdown("**2. 显存与分块**")
                tile_radio = gr.Radio(
                    choices=[256, 512],
                    value=256,
                    label="tile_size（分块尺寸）",
                    info="256 最稳不易爆显存；512 接缝更少、光影更匀但更吃显存。",
                )
                overlap_sl = gr.Slider(
                    16, 128, value=32, step=1,
                    label="overlap（分块重叠像素）",
                    info="调大接缝过渡更平滑，但推理块数增加、耗时略长。",
                )

            with gr.Row():
                run_btn = gr.Button("开始 GPU 光影归一", variant="primary", scale=3)
                release_btn = gr.Button("释放显存", variant="stop", scale=1)

            with gr.Group():
                gr.Markdown("**3. 后处理实时调色（CPU 毫秒级刷新，不重跑显卡）**")

                restore_white_cb = gr.Checkbox(
                    value=True,
                    label="纯白背景还原",
                    info="开启后，原图中纯白的楼顶抠空区将强制保持纯白，不被模型染灰。",
                )
                white_thresh_sl = gr.Slider(
                    0, 255, value=248, step=1,
                    label="纯白判定阈值 (0~255)",
                    info="R/G/B 都大于等于该值的像素会被还原为纯白。数值越小保护范围越宽。",
                )

                with gr.Row():
                    contrast_sl = gr.Slider(
                        0.0, 5.0, value=1.0, step=0.1,
                        label="去灰 / 对比度拉伸 (%)",
                        info="拉平模型输出的“阴天发灰感”。0 为不拉伸，数值越大对比越强。",
                        scale=3,
                    )
                    contrast_max = gr.Number(
                        value=5.0, step=0.1,
                        label="上限",
                        info="默认 5.0，可改大",
                        scale=1,
                    )

                with gr.Row():
                    sat_sl = gr.Slider(
                        0.0, 5.0, value=1.05, step=0.01,
                        label="饱和度微调 (≥ 0)",
                        info="0 为纯黑白，1.0 为不变，大于 1.0 更鲜艳，方便后续识别。",
                        scale=3,
                    )
                    sat_max = gr.Number(
                        value=5.0, step=0.1,
                        label="上限",
                        info="默认 5.0，可改大",
                        scale=1,
                    )

                orig_blend_sl = gr.Slider(
                    0, 100, value=0, step=1,
                    label="混回原图比例 (%)",
                    info="0% 全用去阴影结果；若觉得某张图去阴影太猛，可适当混回原图。",
                )

            with gr.Group():
                gr.Markdown("**4. 保存输出**")
                save_btn = gr.Button("保存全尺寸结果到原图同目录", variant="secondary")

        # ===== 右侧独立滚动预览区 =====
        with gr.Column(scale=7, elem_classes=["phasr-right-col"]):
            with gr.Row(elem_classes=["phasr-sticky-bar"]):
                preview_mode = gr.Radio(
                    choices=["并排对比", "仅看去阴影图", "仅看原图"],
                    value="并排对比",
                    label="预览模式（点击下方主图任意位置，底部实时显示 5 倍无损局部放大）",
                )

            preview_img = gr.Image(
                label="主预览（点击任意位置触发 5 倍局部放大）",
                type="numpy",
                interactive=False,
            )
            zoom_img = gr.Image(
                label="5 倍无损局部放大镜（原分辨率采样）",
                type="numpy",
                interactive=False,
            )

    # ===== 回调逻辑（含 NoneType 安全兜底） =====
    def on_update_contrast_max(cur_val, new_max):
        new_max = float(new_max) if (new_max is not None and float(new_max) > 0) else 5.0
        cur_val = float(cur_val) if cur_val is not None else 1.0
        cur_val = max(0.0, min(cur_val, new_max))
        return gr.Slider(minimum=0.0, maximum=new_max, value=cur_val, step=0.1)

    def on_update_sat_max(cur_val, new_max):
        new_max = float(new_max) if (new_max is not None and float(new_max) > 0) else 5.0
        cur_val = float(cur_val) if cur_val is not None else 1.05
        cur_val = max(0.0, min(cur_val, new_max))
        return gr.Slider(minimum=0.0, maximum=new_max, value=cur_val, step=0.01)

    def on_run_infer(
        path, weight_name, win_size, tile_size, overlap,
        rw, wt, cs, sat, blend_pct, pmode, progress=gr.Progress()
    ):
        try:
            if not path or not os.path.isfile(path):
                gr.Warning("请先选择有效的原图路径。")
                return None, None, None, None, None, (1024, 2048)

            da2_ckpt = find_da2_weight()
            if not da2_ckpt:
                msg = f"在 {CKPT_DIR} 中找不到 depth_anything_v2 权重。"
                logger.error(msg)
                gr.Warning(r"找不到 depth_anything_v2 权重，详情见 Mojito\logs\phasr\phasr.log")
                return None, None, None, None, None, (1024, 2048)

            if not weight_name:
                msg = f"在 {CKPT_DIR} 中找不到 PhaSR 权重。"
                logger.error(msg)
                gr.Warning(r"找不到 PhaSR 权重，详情见 Mojito\logs\phasr\phasr.log")
                return None, None, None, None, None, (1024, 2048)

            phasr_ckpt = os.path.join(CKPT_DIR, weight_name)
            img_rgb = load_rgb_pil(path)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            progress(0.05, desc="正在计算深度与法线（Depth-Anything-V2）...")
            depth_u8, normal_u8, t_da2 = MODEL_CACHE.get_depth_normal(path, img_bgr, da2_ckpt)

            t1 = time.time()
            raw_phasr = run_phasr_tiled(
                img_rgb, depth_u8, normal_u8, phasr_ckpt,
                win_size=win_size, tile=tile_size, overlap=overlap, progress=progress,
            )
            t_sr = time.time() - t1

            post = apply_postprocess(img_rgb, raw_phasr, rw, wt, cs, sat, blend_pct)
            prev = make_main_preview(img_rgb, post, pmode)
            disp_shape = (prev.shape[0], prev.shape[1]) if prev is not None else (1024, 2048)
            zoom_p = make_zoom_5x(img_rgb, post, pmode, (disp_shape[1] // 4, disp_shape[0] // 2), disp_shape)

            logger.info(f"推理完成 | 图像={img_rgb.shape[1]}×{img_rgb.shape[0]} | DA2={t_da2:.2f}s | PhaSR={t_sr:.2f}s")
            gr.Info(f"光影归一完成（DA2 {t_da2:.1f}s / PhaSR {t_sr:.1f}s），PhaSR 与 DINOv2 已常驻显存。")
            return img_rgb, raw_phasr, post, prev, zoom_p, disp_shape

        except Exception:
            logger.error("推理过程发生异常：\n" + traceback.format_exc())
            gr.Warning(r"推理失败，请查看 Mojito\logs\phasr\phasr.log 获取详细原因。")
            return None, None, None, None, None, (1024, 2048)

    def on_postprocess_change(orig_rgb, raw_phasr, rw, wt, cs, sat, blend_pct, pmode, last_click):
        if raw_phasr is None:
            return None, None, None, (1024, 2048)
        post = apply_postprocess(orig_rgb, raw_phasr, rw, wt, cs, sat, blend_pct)
        prev = make_main_preview(orig_rgb, post, pmode)
        disp_shape = (prev.shape[0], prev.shape[1]) if prev is not None else (1024, 2048)
        click_xy = last_click if last_click is not None else (disp_shape[1] // 4, disp_shape[0] // 2)
        zoom_p = make_zoom_5x(orig_rgb, post, pmode, click_xy, disp_shape)
        return post, prev, zoom_p, disp_shape

    def on_preview_click(orig_rgb, post_rgb, pmode, disp_shape, evt: gr.SelectData):
        if orig_rgb is None or post_rgb is None or evt is None or evt.index is None:
            return None, None
        click_xy = (evt.index[0], evt.index[1])
        zoom_p = make_zoom_5x(orig_rgb, post_rgb, pmode, click_xy, disp_shape)
        return zoom_p, click_xy

    def on_save(path, post_rgb):
        try:
            if post_rgb is None or not path:
                gr.Warning("当前没有可保存的处理结果。")
                return
            save_dir = os.path.dirname(path)
            stem = os.path.splitext(os.path.basename(path))[0]
            out_path = os.path.join(save_dir, f"{stem}_PhaSR.png")
            Image.fromarray(post_rgb).save(out_path)
            logger.info(f"已保存全尺寸结果：{out_path}")
            gr.Info(f"已保存：{out_path}")
        except Exception:
            logger.error("保存失败：\n" + traceback.format_exc())
            gr.Warning(r"保存失败，请查看 Mojito\logs\phasr\phasr.log。")

    def on_release():
        MODEL_CACHE.release_all()
        gr.Info("已释放 PhaSR 与 DINOv2 常驻显存。")

    # ===== 绑定事件 =====
    pick_btn.click(fn=pick_image_dialog, outputs=img_path_in)
    contrast_max.change(fn=on_update_contrast_max, inputs=[contrast_sl, contrast_max], outputs=contrast_sl)
    sat_max.change(fn=on_update_sat_max, inputs=[sat_sl, sat_max], outputs=sat_sl)

    run_btn.click(
        fn=on_run_infer,
        inputs=[
            img_path_in, weight_dd, win_size_radio, tile_radio, overlap_sl,
            restore_white_cb, white_thresh_sl, contrast_sl, sat_sl, orig_blend_sl, preview_mode,
        ],
        outputs=[state_orig, state_raw_phasr, state_post, preview_img, zoom_img, state_disp_shape],
    )

    for comp in (restore_white_cb, white_thresh_sl, contrast_sl, sat_sl, orig_blend_sl, preview_mode):
        comp.change(
            fn=on_postprocess_change,
            inputs=[
                state_orig, state_raw_phasr,
                restore_white_cb, white_thresh_sl, contrast_sl, sat_sl, orig_blend_sl, preview_mode, state_last_click,
            ],
            outputs=[state_post, preview_img, zoom_img, state_disp_shape],
        )

    preview_img.select(
        fn=on_preview_click,
        inputs=[state_orig, state_post, preview_mode, state_disp_shape],
        outputs=[zoom_img, state_last_click],
    )

    save_btn.click(fn=on_save, inputs=[img_path_in, state_post])
    release_btn.click(fn=on_release)


def launch_standalone():
    try:
        with gr.Blocks(title="Mojito V2 · PhaSR 光影归一控制台") as demo:
            build_phasr_tab()
        logger.info("Gradio 界面构建完成，正在启动服务：http://127.0.0.1:7861")
        demo.launch(inbrowser=True, server_name="127.0.0.1", server_port=7861, css=CUSTOM_CSS)
    except Exception:
        logger.error("Gradio 服务启动失败：\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    launch_standalone()