# -*- coding: utf-8 -*-
r"""
SAM 2.1 本地 Gradio 控制台（v12）
- 第 0 阶段：点击原图自动按分块尺寸无损裁切测试块（修复 PIL LANCZOS）
- 第 1 阶段（纯 GPU）：零重叠分块识别 + box_nms_thresh 去重 + 全局 id_offset 原样拼回 raw_label_map（记录切片边界 xs, ys）
- 第 2 阶段（纯 CPU，先内后外）：内部填洞与碎块吞并（仅贴边占比 + 面积偏好，已移除 color_weight）-> 碰边细长带吞并 -> 全图接缝同色合并 -> 全图统一补缝
- 第 3 阶段（纯 CPU，纯直线）：唯一共享单线拓扑提边（钉死交汇路口，孤立闭合环）+ 去毛刺（步进 0.1）+ 双图层纯直线导出
- 交互：第 1/2/3 阶段独立 Undo 撤销（快照缓存统一落盘 E:\SAM_Ortho\temp\undo\）+ 右侧吸顶两行工具栏（含运行统计）+ 参数单位与极值说明
- 导出：双图层纯 DXF（SAM_MAIN 红 / SAM_SHORT_CHECK 黄），支持自定义保存位置
"""

import json
import os
import time
from collections import defaultdict
import cv2
import numpy as np
import torch
import gradio as gr
import ezdxf
from PIL import Image
import tkinter as tk
from tkinter import filedialog
import warnings

warnings.filterwarnings("ignore", message=".*cannot import name '_C'.*")

Image.MAX_IMAGE_PIXELS = None

BASE_DIR = r"E:\SAM_Ortho"
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "sam2.1_hiera_base_plus.pt")
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
FALLBACK_OUT_DIR = os.path.join(BASE_DIR, "output")
UNDO_DIR = os.path.join(BASE_DIR, "temp", "undo")

MAX_PREVIEW_SIDE = 2500
OVERLAP = 0

CUSTOM_CSS = """
.left-scroll-pane,
.right-scroll-pane {
    display: block !important;
    height: calc(100vh - 100px) !important;
    max-height: calc(100vh - 100px) !important;
    overflow-y: scroll !important;
    overflow-x: hidden !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
}
.left-scroll-pane {
    padding-right: 10px !important;
}
.right-scroll-pane {
    padding-left: 10px !important;
}
.left-scroll-pane .form,
.right-scroll-pane .form,
.sticky-toolbar > .form {
    min-width: 0 !important;
    flex-wrap: wrap !important;
}
.sticky-toolbar {
    position: sticky !important;
    top: 0 !important;
    z-index: 100 !important;
    background: var(--background-fill-primary) !important;
    padding: 8px 6px !important;
    border-bottom: 1px solid var(--border-color-primary) !important;
    border-radius: 6px !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
}
.left-scroll-pane::-webkit-scrollbar,
.right-scroll-pane::-webkit-scrollbar {
    width: 8px;
}
.left-scroll-pane::-webkit-scrollbar-thumb,
.right-scroll-pane::-webkit-scrollbar-thumb {
    background: #52525b;
    border-radius: 4px;
}
"""

print("正在加载 SAM 2.1 模型到显卡，请稍候...")
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAM_MODEL = build_sam2(MODEL_CFG, CHECKPOINT_PATH, device=DEVICE, apply_postprocessing=False)
print(f"模型加载完成！当前设备: {DEVICE}")


# ===================== Undo 快照落盘工具（E:\SAM_Ortho\temp\undo\） =====================
def _ensure_undo_dir():
    os.makedirs(UNDO_DIR, exist_ok=True)


def save_stage1_undo(raw_label_map, img_rgb, img_shape, xs, ys, src_path, b_path, info, params_dict):
    if raw_label_map is None or img_rgb is None:
        return
    _ensure_undo_dir()
    np.save(os.path.join(UNDO_DIR, "s1_raw_label_map.npy"), raw_label_map)
    np.save(os.path.join(UNDO_DIR, "s1_img_rgb.npy"), img_rgb)
    meta = {
        "img_shape": list(img_shape) if img_shape is not None else None,
        "xs": [int(v) for v in (xs or [])],
        "ys": [int(v) for v in (ys or [])],
        "src_path": src_path or "",
        "b_path": b_path or "",
        "info": info or "",
        "params": params_dict or {},
    }
    with open(os.path.join(UNDO_DIR, "s1_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def save_stage2_undo(merged_label_map, info, params_dict):
    if merged_label_map is None:
        return
    _ensure_undo_dir()
    np.save(os.path.join(UNDO_DIR, "s2_merged_label_map.npy"), merged_label_map)
    meta = {"info": info or "", "params": params_dict or {}}
    with open(os.path.join(UNDO_DIR, "s2_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def save_stage3_undo(edge_items, info, params_dict):
    if edge_items is None:
        return
    _ensure_undo_dir()
    meta = {"edge_items": edge_items, "info": info or "", "params": params_dict or {}}
    with open(os.path.join(UNDO_DIR, "s3_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


# ===================== Windows 原生置顶弹窗点选 =====================
def pick_image_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="选择图片文件（建议单张 ≤ 150 MB）",
        filetypes=[("图片文件", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("所有文件", "*.*")],
    )
    root.destroy()
    return path if path else gr.update()


def pick_json_file(title="选择 frame_bounds.json 坐标文件"):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title=title,
        filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")],
    )
    root.destroy()
    return path if path else gr.update()


def pick_folder(title="选择文件夹"):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(title=title)
    root.destroy()
    return folder if folder else gr.update()


# ===================== 第 0 阶段：原图无损裁切测试块 =====================
def load_crop_preview(local_img_path, tile_size):
    src_path = (local_img_path or "").strip().strip('"').strip("'")
    if not src_path or not os.path.isfile(src_path):
        return None, None, None, 1.0, 0, 0, f"[错误] 找不到图片：{src_path}", [], 0, 0, int(tile_size), int(tile_size)

    pil_img = Image.open(src_path).convert("RGB")
    w, h = pil_img.size
    scale = min(1.0, 1200.0 / float(max(w, h)))
    pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    prev_np = np.array(pil_img.resize((pw, ph), Image.Resampling.LANCZOS)) if scale < 1.0 else np.array(pil_img)

    ts = int(tile_size)
    cx0 = max(0, (w - ts) // 2)
    cy0 = max(0, (h - ts) // 2)
    cx1 = min(w, cx0 + ts)
    cy1 = min(h, cy0 + ts)
    info = f"已载入原图：{w}×{h} px（预览缩放比 {scale:.3f}）。在图上点 1 下，自动以该点为中心框出 {ts}×{ts} 样本块。"
    return prev_np, prev_np, src_path, scale, w, h, info, [], cx0, cy0, cx1, cy1


def on_crop_preview_select(prev_base, scale, orig_w, orig_h, click_pts, tile_size, evt: gr.SelectData):
    if prev_base is None or evt is None:
        return gr.update(), click_pts, gr.update(), gr.update(), gr.update(), gr.update(), "请先点击「载入原图用于裁切」。"

    px, py = int(evt.index[0]), int(evt.index[1])
    ox = int(np.clip(round(px / max(1e-6, scale)), 0, orig_w))
    oy = int(np.clip(round(py / max(1e-6, scale)), 0, orig_h))

    ts = int(tile_size)
    half = ts // 2

    x0 = max(0, ox - half)
    y0 = max(0, oy - half)
    if x0 + ts > orig_w:
        x0 = max(0, orig_w - ts)
    if y0 + ts > orig_h:
        y0 = max(0, orig_h - ts)
    x1 = min(orig_w, x0 + ts)
    y1 = min(orig_h, y0 + ts)

    vis = prev_base.copy()
    rx0, ry0 = int(round(x0 * scale)), int(round(y0 * scale))
    rx1, ry1 = int(round(x1 * scale)), int(round(y1 * scale))
    cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (255, 0, 0), 2)
    cv2.circle(vis, (int(round(ox * scale)), int(round(oy * scale))), 5, (0, 255, 0), -1)

    info = f"已自动对齐分块尺寸（{ts}×{ts}）：X=[{x0}, {x1}]，Y=[{y0}, {y1}]，实际裁切：{x1 - x0}×{y1 - y0} px（无损）。"
    return vis, [(ox, oy)], x0, y0, x1, y1, info


def save_lossless_crop(src_path, crop_out_dir, x0, y0, x1, y1):
    src = (src_path or "").strip().strip('"').strip("'")
    if not src or not os.path.isfile(src):
        return "[错误] 请先选择并载入原图。", gr.update()

    out_dir = (crop_out_dir or "").strip().strip('"').strip("'") or os.path.dirname(src)
    os.makedirs(out_dir, exist_ok=True)

    ix0, ix1 = sorted([int(x0), int(x1)])
    iy0, iy1 = sorted([int(y0), int(y1)])
    pil_img = Image.open(src).convert("RGB")
    w, h = pil_img.size
    ix0, ix1 = max(0, min(w, ix0)), max(0, min(w, ix1))
    iy0, iy1 = max(0, min(h, iy0)), max(0, min(h, iy1))
    if (ix1 - ix0) < 16 or (iy1 - iy0) < 16:
        return "[错误] 裁切区域太小（请至少大于 16×16 像素）。", gr.update()

    cropped = pil_img.crop((ix0, iy0, ix1, iy1))
    stem = os.path.splitext(os.path.basename(src))[0]
    save_path = os.path.join(out_dir, f"{stem}_crop_{ix0}_{iy0}_{ix1 - ix0}x{iy1 - iy0}.png")
    cropped.save(save_path, format="PNG")
    return f"已无损保存测试块（{ix1 - ix0}×{iy1 - iy0} px）：{save_path}", save_path


# ===================== 基础几何工具 =====================
def load_bounds(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return float(d["xmin"]), float(d["ymin"]), float(d["xmax"]), float(d["ymax"])


def polyline_length(coords, closed=False):
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    total = float(np.sum(np.linalg.norm(pts[1:] - pts[:-1], axis=1)))
    if closed and len(pts) > 2:
        total += float(np.linalg.norm(pts[0] - pts[-1]))
    return total


def simplify_coords_keep_endpoints(coords, tol_px, closed=False):
    pts = np.asarray(coords, dtype=np.float32)
    if tol_px <= 0 or len(pts) <= 2:
        return [(float(p[0]), float(p[1])) for p in pts]
    cnt = pts.reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(cnt, float(tol_px), bool(closed)).reshape(-1, 2)
    out = [(float(p[0]), float(p[1])) for p in approx]
    if not closed and len(out) >= 2:
        out[0] = (float(pts[0][0]), float(pts[0][1]))
        out[-1] = (float(pts[-1][0]), float(pts[-1][1]))
    return out


# ===================== 第 1 阶段：纯 GPU 原始切片拼图（不做补缝与接缝合并） =====================
def build_tile_raw_label_map(masks, tile_rgb, min_area_px, skip_white=True):
    h, w = tile_rgb.shape[:2]
    label_map = np.zeros((h, w), dtype=np.int32)

    if skip_white:
        is_white = (tile_rgb[:, :, 0] >= 248) & (tile_rgb[:, :, 1] >= 248) & (tile_rgb[:, :, 2] >= 248)
    else:
        is_white = np.zeros((h, w), dtype=bool)

    sorted_masks = sorted(masks, key=lambda m: int(m["area"]), reverse=True)
    cur_id = 1
    for m in sorted_masks:
        seg = m["segmentation"]
        if skip_white:
            seg = seg & (~is_white)
        if int(np.count_nonzero(seg)) < min_area_px:
            continue
        label_map[seg] = cur_id
        cur_id += 1

    return label_map


# ===================== 第 2 阶段：纯 CPU（先内后外） =====================
def fill_enclosed_and_slender_holes(label_map, max_hole_area_px=5000, aspect_ratio_thresh=0.25):
    if max_hole_area_px <= 0 and aspect_ratio_thresh <= 0:
        return label_map

    out = label_map.copy()
    h, w = out.shape
    zero_mask = (out == 0).astype(np.uint8)
    if not np.any(zero_mask):
        return out

    num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(zero_mask, connectivity=4)
    kernel = np.ones((3, 3), np.uint8)

    for cid in range(1, num_labels):
        x, y, cw, ch, area = stats[cid]
        touches_border = (x == 0 or y == 0 or (x + cw) >= w or (y + ch) >= h)

        should_fill = False
        if not touches_border:
            if area <= max_hole_area_px:
                should_fill = True
        elif aspect_ratio_thresh > 0:
            sub_mask = (cc_labels[y : y + ch, x : x + cw] == cid).astype(np.uint8)
            pts = cv2.findNonZero(sub_mask)
            if pts is not None and len(pts) >= 5:
                (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
                long_s = max(rw, rh)
                short_s = min(rw, rh)
                if long_s > 1e-3 and (short_s / long_s) <= aspect_ratio_thresh:
                    should_fill = True

        if not should_fill:
            continue

        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(w, x + cw + 1), min(h, y + ch + 1)
        sub_cc = cc_labels[y0:y1, x0:x1]
        sub_out = out[y0:y1, x0:x1]

        hole_mask = (sub_cc == cid).astype(np.uint8)
        dilated = cv2.dilate(hole_mask, kernel, iterations=1)
        border = (dilated > 0) & (hole_mask == 0)
        neighbors = sub_out[border]
        neighbors = neighbors[neighbors > 0]
        if len(neighbors) == 0:
            continue

        vals, cnts = np.unique(neighbors, return_counts=True)
        best_nid = int(vals[np.argmax(cnts)])
        sub_out[sub_cc == cid] = best_nid

    return out


def merge_small_regions_by_area(label_map, merge_area_px=2000, area_weight=0.5):
    """仅根据「贴边占比(固定权重1.0) + area_weight * 面积分」吞并小碎块，已移除 color_weight"""
    if merge_area_px <= 0:
        return label_map

    out = label_map.copy()
    unique_ids, counts = np.unique(out, return_counts=True)
    area_map = {int(uid): int(c) for uid, c in zip(unique_ids, counts) if uid > 0}
    if not area_map:
        return out

    small_ids = sorted([uid for uid, a in area_map.items() if a < merge_area_px], key=lambda u: area_map[u])
    kernel = np.ones((3, 3), np.uint8)

    for sid in small_ids:
        mask = (out == sid).astype(np.uint8)
        if not np.any(mask):
            continue
        dilated = cv2.dilate(mask, kernel, iterations=1)
        border = (dilated > 0) & (mask == 0)
        neighbor_ids, neighbor_counts = np.unique(out[border], return_counts=True)

        candidates = []
        total_contact = 0
        for nid, cnt in zip(neighbor_ids, neighbor_counts):
            nid = int(nid)
            if nid <= 0 or nid == sid:
                continue
            candidates.append((nid, int(cnt)))
            total_contact += int(cnt)

        if not candidates or total_contact == 0:
            continue

        best_nid = None
        best_score = -1e9
        max_log_area = max(np.log1p(area_map.get(nid, 1)) for nid, _ in candidates) + 1e-6

        for nid, cnt in candidates:
            contact_score = cnt / float(total_contact)
            area_score = float(np.log1p(area_map.get(nid, 1)) / max_log_area)
            score = contact_score + float(area_weight) * area_score
            if score > best_score:
                best_score = score
                best_nid = nid

        if best_nid is not None:
            area_map[best_nid] += area_map[sid]
            out[out == sid] = best_nid

    return out


def merge_similar_ids_at_seams(label_map, img_rgb, xs, ys, color_thresh=28.0):
    if (len(xs) <= 1 and len(ys) <= 1) or color_thresh <= 0:
        return label_map

    h, w = label_map.shape
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    parent = {}

    def find(a):
        while parent.get(a, a) != a:
            parent[a] = parent.get(parent[a], parent[a])
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for x in xs[1:]:
        if 0 < x < w:
            left_ids = label_map[:, x - 1]
            right_ids = label_map[:, x]
            valid = (left_ids > 0) & (right_ids > 0) & (left_ids != right_ids)
            if np.any(valid):
                diffs = np.linalg.norm(lab[valid, x - 1] - lab[valid, x], axis=1)
                for la, rb, d in zip(left_ids[valid], right_ids[valid], diffs):
                    if d <= color_thresh:
                        union(int(la), int(rb))

    for y in ys[1:]:
        if 0 < y < h:
            top_ids = label_map[y - 1, :]
            bot_ids = label_map[y, :]
            valid = (top_ids > 0) & (bot_ids > 0) & (top_ids != bot_ids)
            if np.any(valid):
                diffs = np.linalg.norm(lab[y - 1, valid] - lab[y, valid], axis=1)
                for ta, bb, d in zip(top_ids[valid], bot_ids[valid], diffs):
                    if d <= color_thresh:
                        union(int(ta), int(bb))

    if not parent:
        return label_map

    max_id = int(label_map.max())
    lut = np.arange(max_id + 1, dtype=np.int32)
    for k in list(parent.keys()):
        if k <= max_id:
            lut[k] = find(k)
    return lut[label_map]


def fill_gaps_nearest(label_map, is_white, img_rgb, max_gap_px=15, color_thresh=28.0):
    if max_gap_px <= 0:
        return label_map

    filled = label_map.copy()
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    unique_ids = [int(i) for i in np.unique(filled) if i > 0]
    if not unique_ids:
        return filled

    mean_lab = {uid: lab[filled == uid].mean(axis=0) for uid in unique_ids}
    kernel = np.ones((3, 3), np.uint8)

    for _ in range(int(max_gap_px)):
        cur_gap = (filled == 0) & (~is_white)
        if not np.any(cur_gap):
            break

        dilated = cv2.dilate(filled.astype(np.float32), kernel).astype(np.int32)
        candidate_mask = cur_gap & (dilated > 0)
        if not np.any(candidate_mask):
            break

        ys, xs = np.where(candidate_mask)
        changed = False
        for y, x in zip(ys, xs):
            cand_id = int(dilated[y, x])
            diff = float(np.linalg.norm(lab[y, x] - mean_lab[cand_id]))
            if diff <= color_thresh:
                filled[y, x] = cand_id
                changed = True

        if not changed:
            break

    return filled


# ===================== 第 3 阶段：唯一共享单线拓扑提边（纯直线） =====================
def extract_shared_topological_edges(label_map):
    h, w = label_map.shape
    padded = np.pad(label_map, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    adj = defaultdict(list)

    diff_v = padded[1 : h + 1, : w + 1] != padded[1 : h + 1, 1 : w + 2]
    ys_v, xs_v = np.where(diff_v)
    for y, x in zip(ys_v, xs_v):
        u = (int(x), int(y))
        v = (int(x), int(y + 1))
        adj[u].append(v)
        adj[v].append(u)

    diff_h = padded[: h + 1, 1 : w + 1] != padded[1 : h + 2, 1 : w + 1]
    ys_h, xs_h = np.where(diff_h)
    for y, x in zip(ys_h, xs_h):
        u = (int(x), int(y))
        v = (int(x + 1), int(y))
        adj[u].append(v)
        adj[v].append(u)

    if not adj:
        return []

    visited = set()

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    edges = []
    junctions = [pt for pt, nbrs in adj.items() if len(nbrs) != 2]
    for start in junctions:
        for nxt in adj[start]:
            ek = edge_key(start, nxt)
            if ek in visited:
                continue
            visited.add(ek)
            chain = [start, nxt]
            cur = nxt
            prev = start
            while len(adj[cur]) == 2:
                n0, n1 = adj[cur]
                step = n1 if n0 == prev else n0
                sek = edge_key(cur, step)
                if sek in visited:
                    break
                visited.add(sek)
                chain.append(step)
                prev, cur = cur, step
            edges.append({"coords": [(float(px), float(py)) for px, py in chain], "closed": False})

    for start, nbrs in adj.items():
        if len(nbrs) != 2:
            continue
        for nxt in nbrs:
            ek = edge_key(start, nxt)
            if ek in visited:
                continue
            visited.add(ek)
            chain = [start, nxt]
            cur = nxt
            prev = start
            while True:
                n0, n1 = adj[cur]
                step = n1 if n0 == prev else n0
                if step == start:
                    visited.add(edge_key(cur, step))
                    break
                sek = edge_key(cur, step)
                if sek in visited:
                    break
                visited.add(sek)
                chain.append(step)
                prev, cur = cur, step
            edges.append({"coords": [(float(px), float(py)) for px, py in chain], "closed": True})

    return edges


def draw_edges_on_canvas(canvas, edge_items, scale=1.0, thickness=2, show_nodes=False):
    for item in edge_items:
        coords = item["coords"]
        closed = item["closed"]
        is_short = item["is_short"]
        color = (255, 220, 0) if is_short else (255, 0, 0)
        if len(coords) < 2:
            continue
        pts = np.asarray([(x * scale, y * scale) for x, y in coords], dtype=np.int32)
        cv2.polylines(canvas, [pts], bool(closed), color, thickness)
        if show_nodes:
            for x, y in pts:
                cv2.circle(canvas, (int(x), int(y)), max(2, thickness), (0, 255, 0), -1)


# ===================== 实时预览 & 局部 3× 放大同步渲染 =====================
def build_color_mask(lm_small):
    h, w = lm_small.shape
    color_img = np.full((h, w, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(42)
    for uid in np.unique(lm_small):
        if uid == 0:
            continue
        color_img[lm_small == uid] = rng.integers(50, 230, size=3, dtype=np.uint8)
    return color_img


def prepare_preview_cache(img_rgb, label_map):
    h, w = img_rgb.shape[:2]
    preview_scale = min(1.0, MAX_PREVIEW_SIDE / float(max(w, h)))
    pw, ph = max(1, int(round(w * preview_scale))), max(1, int(round(h * preview_scale)))
    base_small = cv2.resize(img_rgb, (pw, ph), interpolation=cv2.INTER_AREA) if preview_scale < 1.0 else img_rgb.copy()
    lm_small = cv2.resize(label_map.astype(np.float32), (pw, ph), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    color_small = build_color_mask(lm_small)
    return base_small, color_small, preview_scale


def crop_zoom_from_canvas(canvas, center):
    if canvas is None or center is None:
        return None
    h, w = canvas.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    half = max(128, min(w, h) // 6)
    x0, y0 = max(0, cx - half), max(0, cy - half)
    x1, y1 = min(w, cx + half), min(h, cy + half)
    crop = canvas[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_NEAREST)


def refresh_preview(
    base_small, color_small, preview_scale, edge_items,
    fill_opacity, show_lines, line_thickness, show_nodes, zoom_center,
):
    if base_small is None:
        return None, None, None
    alpha = float(np.clip(fill_opacity, 0.0, 1.0))
    if color_small is not None and alpha > 0.0:
        canvas = color_small.copy() if alpha >= 0.999 else cv2.addWeighted(color_small, alpha, base_small, 1.0 - alpha, 0)
    else:
        canvas = base_small.copy()

    if show_lines and edge_items:
        draw_edges_on_canvas(canvas, edge_items, scale=float(preview_scale or 1.0),
                             thickness=int(line_thickness), show_nodes=bool(show_nodes))
    zoom = crop_zoom_from_canvas(canvas, zoom_center)
    return canvas, canvas, zoom


# ===================== 预设保存 / 加载 =====================
def save_preset_to_folder(
    preset_folder,
    tile_size, points_per_side, pred_iou_thresh, stability_score_thresh, box_nms_thresh, min_area_px,
    merge_area_px, area_weight, aspect_ratio_thresh, color_thresh, max_gap_px,
    short_edge_px, simplify_px,
    fill_opacity, show_lines, line_thickness, show_nodes,
):
    folder = (preset_folder or "").strip().strip('"').strip("'") or BASE_DIR
    os.makedirs(folder, exist_ok=True)
    save_path = os.path.join(folder, "preset.json")
    data = {
        "tile_size": str(tile_size),
        "points_per_side": int(points_per_side),
        "pred_iou_thresh": float(pred_iou_thresh),
        "stability_score_thresh": float(stability_score_thresh),
        "box_nms_thresh": float(box_nms_thresh),
        "min_area_px": int(min_area_px),
        "merge_area_px": int(merge_area_px),
        "area_weight": float(area_weight),
        "aspect_ratio_thresh": float(aspect_ratio_thresh),
        "color_thresh": float(color_thresh),
        "max_gap_px": int(max_gap_px),
        "short_edge_px": float(short_edge_px),
        "simplify_px": float(simplify_px),
        "fill_opacity": float(fill_opacity),
        "show_lines": bool(show_lines),
        "line_thickness": int(line_thickness),
        "show_nodes": bool(show_nodes),
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return f"已保存预设：{save_path}"


def load_preset_from_file(preset_file):
    path = (preset_file or "").strip().strip('"').strip("'")
    if not path or not os.path.isfile(path):
        return (gr.update(),) * 17 + (f"未找到预设文件：{path}",)
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return (
        str(d.get("tile_size", "2048")),
        d.get("points_per_side", 32),
        d.get("pred_iou_thresh", 0.82),
        d.get("stability_score_thresh", 0.90),
        d.get("box_nms_thresh", 0.70),
        d.get("min_area_px", 1000),
        d.get("merge_area_px", 2000),
        d.get("area_weight", 0.5),
        d.get("aspect_ratio_thresh", 0.25),
        d.get("color_thresh", 28.0),
        d.get("max_gap_px", 15),
        d.get("short_edge_px", 12.0),
        d.get("simplify_px", 1.0),
        d.get("fill_opacity", 0.55),
        d.get("show_lines", True),
        d.get("line_thickness", 2),
        d.get("show_nodes", False),
        f"已加载预设：{path}",
    )


# ===================== 三阶段执行与撤销函数 =====================
def run_stage1(
    uploaded_img, local_img_path, bounds_json_path,
    tile_size, points_per_side, pred_iou_thresh, stability_score_thresh, box_nms_thresh, min_area_px,
    fill_opacity, zoom_center,
    cur_raw_map, cur_img_rgb, cur_shape, cur_xs, cur_ys, cur_src_path, cur_b_path, cur_info,
    progress=gr.Progress(track_tqdm=False),
):
    src_path = (local_img_path or "").strip().strip('"').strip("'")
    if src_path:
        if not os.path.isfile(src_path):
            return (gr.update(),) * 3 + (f"[错误] 找不到本地图片：{src_path}",) + (gr.update(),) * 12
        img_rgb = np.array(Image.open(src_path).convert("RGB"))
        resolved_src_path = src_path
    elif uploaded_img is not None:
        img_rgb = np.array(uploaded_img)
        resolved_src_path = ""
    else:
        return (gr.update(),) * 3 + ("请先上传小图，或点击「选择图片」点选本地图片。",) + (gr.update(),) * 12

    # 备份上一版快照到 E:\SAM_Ortho\temp\undo\
    if cur_raw_map is not None and cur_img_rgb is not None:
        save_stage1_undo(
            cur_raw_map, cur_img_rgb, cur_shape, cur_xs, cur_ys, cur_src_path, cur_b_path, cur_info,
            {
                "tile_size": str(tile_size),
                "points_per_side": int(points_per_side),
                "pred_iou_thresh": float(pred_iou_thresh),
                "stability_score_thresh": float(stability_score_thresh),
                "box_nms_thresh": float(box_nms_thresh),
                "min_area_px": int(min_area_px),
            },
        )

    t0 = time.time()
    h, w = img_rgb.shape[:2]
    ts = int(tile_size)

    mask_generator = SAM2AutomaticMaskGenerator(
        model=SAM_MODEL,
        points_per_side=int(points_per_side),
        pred_iou_thresh=float(pred_iou_thresh),
        stability_score_thresh=float(stability_score_thresh),
        box_nms_thresh=float(box_nms_thresh),
        min_mask_region_area=int(min_area_px),
    )

    xs = list(range(0, w, ts))
    ys = list(range(0, h, ts))
    total_tiles = len(xs) * len(ys)
    full_label_map = np.zeros((h, w), dtype=np.int32)
    global_id_offset = 0
    done = 0
    skipped = 0

    for y0 in ys:
        for x0 in xs:
            done += 1
            progress(done / max(1, total_tiles), desc=f"第 1 阶段：处理第 {done}/{total_tiles} 块 | 跳过空白 {skipped} 块")
            x1 = min(w, x0 + ts)
            y1 = min(h, y0 + ts)
            crop = img_rgb[y0:y1, x0:x1]

            is_white = (crop[:, :, 0] >= 248) & (crop[:, :, 1] >= 248) & (crop[:, :, 2] >= 248)
            if (1.0 - np.count_nonzero(is_white) / is_white.size) < 0.01:
                skipped += 1
                continue

            with torch.inference_mode(), torch.autocast(
                DEVICE, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32
            ):
                tile_masks = mask_generator.generate(crop)

            local_map = build_tile_raw_label_map(tile_masks, crop, int(min_area_px), skip_white=True)
            nonzero = local_map > 0
            if np.any(nonzero):
                local_map[nonzero] += global_id_offset
                global_id_offset = int(local_map.max())
                full_label_map[y0:y1, x0:x1] = local_map

    base_small, color_small, preview_scale = prepare_preview_cache(img_rgb, full_label_map)
    canvas, _, zoom = refresh_preview(
        base_small, color_small, preview_scale, None, fill_opacity, False, 2, False, zoom_center
    )

    num_regions = len([i for i in np.unique(full_label_map) if i > 0])
    b_path = (bounds_json_path or "").strip().strip('"').strip("'")
    elapsed = time.time() - t0
    info = f"[第 1 阶段完成] 耗时: {elapsed:.2f}s | 图像: {w}×{h}px | 切片: {total_tiles} 块(跳过 {skipped}) | 原始色块: {num_regions}"
    return (
        canvas, canvas, zoom, info,
        full_label_map, full_label_map, img_rgb, (h, w),
        xs, ys, resolved_src_path, b_path, None,
        base_small, color_small, preview_scale,
    )


def undo_stage1(fill_opacity, zoom_center):
    map_path = os.path.join(UNDO_DIR, "s1_raw_label_map.npy")
    img_path = os.path.join(UNDO_DIR, "s1_img_rgb.npy")
    meta_path = os.path.join(UNDO_DIR, "s1_meta.json")
    if not (os.path.isfile(map_path) and os.path.isfile(img_path) and os.path.isfile(meta_path)):
        return (gr.update(),) * 3 + ("没有可撤销的第 1 阶段缓存快照。",) + (gr.update(),) * 18

    raw_map = np.load(map_path)
    img_rgb = np.load(img_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    base_small, color_small, preview_scale = prepare_preview_cache(img_rgb, raw_map)
    canvas, _, zoom = refresh_preview(
        base_small, color_small, preview_scale, None, fill_opacity, False, 2, False, zoom_center
    )
    p = meta.get("params", {})
    info = f"[已撤销第 1 阶段] 恢复自缓存 | {meta.get('info', '')}"
    return (
        canvas, canvas, zoom, info,
        raw_map, raw_map, img_rgb, tuple(meta["img_shape"]) if meta.get("img_shape") else img_rgb.shape[:2],
        meta.get("xs", []), meta.get("ys", []), meta.get("src_path", ""), meta.get("b_path", ""), None,
        base_small, color_small, preview_scale,
        p.get("tile_size", gr.update()),
        p.get("points_per_side", gr.update()),
        p.get("pred_iou_thresh", gr.update()),
        p.get("stability_score_thresh", gr.update()),
        p.get("box_nms_thresh", gr.update()),
        p.get("min_area_px", gr.update()),
    )


def run_stage2(
    raw_label_map, img_rgb, tile_xs, tile_ys,
    merge_area_px, area_weight, aspect_ratio_thresh, color_thresh, max_gap_px,
    fill_opacity, zoom_center,
    cur_merged_map, cur_info,
):
    if raw_label_map is None or img_rgb is None:
        return (gr.update(),) * 3 + ("请先运行「第 1 阶段：识别色块」。",) + (gr.update(),) * 4

    # 备份上一版快照到 E:\SAM_Ortho\temp\undo\
    if cur_merged_map is not None:
        save_stage2_undo(
            cur_merged_map, cur_info,
            {
                "merge_area_px": int(merge_area_px),
                "area_weight": float(area_weight),
                "aspect_ratio_thresh": float(aspect_ratio_thresh),
                "color_thresh": float(color_thresh),
                "max_gap_px": int(max_gap_px),
            },
        )

    t0 = time.time()
    # 1. 先清内部：内部死洞填充 + 仅贴边/面积权重吞并小碎块
    work_map = fill_enclosed_and_slender_holes(
        raw_label_map,
        max_hole_area_px=int(merge_area_px),
        aspect_ratio_thresh=0.0,
    )
    work_map = merge_small_regions_by_area(
        work_map,
        merge_area_px=int(merge_area_px),
        area_weight=float(area_weight),
    )
    # 2. 再吃碰边细长空洞带
    if float(aspect_ratio_thresh) > 0:
        work_map = fill_enclosed_and_slender_holes(
            work_map,
            max_hole_area_px=0,
            aspect_ratio_thresh=float(aspect_ratio_thresh),
        )
    # 3. 最后全图视角：先接缝同色合并，再统一补缝
    if tile_xs and tile_ys and (len(tile_xs) > 1 or len(tile_ys) > 1):
        work_map = merge_similar_ids_at_seams(
            work_map, img_rgb, tile_xs, tile_ys, color_thresh=float(color_thresh)
        )
    if int(max_gap_px) > 0:
        is_white = (img_rgb[:, :, 0] >= 248) & (img_rgb[:, :, 1] >= 248) & (img_rgb[:, :, 2] >= 248)
        work_map = fill_gaps_nearest(
            work_map, is_white, img_rgb, max_gap_px=int(max_gap_px), color_thresh=float(color_thresh)
        )

    base_small, color_small, preview_scale = prepare_preview_cache(img_rgb, work_map)
    canvas, _, zoom = refresh_preview(
        base_small, color_small, preview_scale, None, fill_opacity, False, 2, False, zoom_center
    )

    elapsed = time.time() - t0
    num_regions = len([i for i in np.unique(work_map) if i > 0])
    info = f"[第 2 阶段完成] 耗时: {elapsed:.2f}s | 剩余色块: {num_regions} 个"
    return canvas, canvas, zoom, info, work_map, base_small, color_small, preview_scale


def undo_stage2(img_rgb, fill_opacity, zoom_center):
    map_path = os.path.join(UNDO_DIR, "s2_merged_label_map.npy")
    meta_path = os.path.join(UNDO_DIR, "s2_meta.json")
    if img_rgb is None or not (os.path.isfile(map_path) and os.path.isfile(meta_path)):
        return (gr.update(),) * 3 + ("没有可撤销的第 2 阶段缓存快照。",) + (gr.update(),) * 9

    merged_map = np.load(map_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    base_small, color_small, preview_scale = prepare_preview_cache(img_rgb, merged_map)
    canvas, _, zoom = refresh_preview(
        base_small, color_small, preview_scale, None, fill_opacity, False, 2, False, zoom_center
    )
    p = meta.get("params", {})
    info = f"[已撤销第 2 阶段] 恢复自缓存 | {meta.get('info', '')}"
    return (
        canvas, canvas, zoom, info, merged_map, base_small, color_small, preview_scale,
        p.get("merge_area_px", gr.update()),
        p.get("area_weight", gr.update()),
        p.get("aspect_ratio_thresh", gr.update()),
        p.get("color_thresh", gr.update()),
        p.get("max_gap_px", gr.update()),
    )


def run_stage3(
    merged_label_map, base_small, color_small, preview_scale,
    short_edge_px, simplify_px,
    fill_opacity, show_lines, line_thickness, show_nodes, zoom_center,
    cur_edge_items, cur_info,
):
    if merged_label_map is None:
        return (gr.update(),) * 3 + ("请先运行「第 2 阶段：色块后处理」。",) + (gr.update(),)

    if cur_edge_items is not None:
        save_stage3_undo(
            cur_edge_items, cur_info,
            {"short_edge_px": float(short_edge_px), "simplify_px": float(simplify_px)},
        )

    t0 = time.time()
    raw_edges = extract_shared_topological_edges(merged_label_map)

    edge_items = []
    main_count = 0
    short_count = 0
    closed_count = 0

    for item in raw_edges:
        coords = item["coords"]
        closed = item["closed"]
        length = polyline_length(coords, closed=closed)
        is_short = (not closed) and (length < float(short_edge_px))

        if simplify_px > 0:
            coords = simplify_coords_keep_endpoints(coords, float(simplify_px), closed=closed)

        edge_items.append({"coords": coords, "closed": closed, "is_short": is_short})
        if is_short:
            short_count += 1
        else:
            main_count += 1
        if closed:
            closed_count += 1

    canvas, _, zoom = refresh_preview(
        base_small, color_small, preview_scale, edge_items,
        fill_opacity, show_lines, line_thickness, show_nodes, zoom_center,
    )

    elapsed = time.time() - t0
    info = (
        f"[第 3 阶段完成] 耗时: {elapsed:.2f}s | 主干线(红): {main_count} 条(闭合环 {closed_count}) | "
        f"短边(黄): {short_count} 条（纯直线）"
    )
    return canvas, canvas, zoom, info, edge_items


def undo_stage3(base_small, color_small, preview_scale, fill_opacity, show_lines, line_thickness, show_nodes, zoom_center):
    meta_path = os.path.join(UNDO_DIR, "s3_meta.json")
    if base_small is None or not os.path.isfile(meta_path):
        return (gr.update(),) * 3 + ("没有可撤销的第 3 阶段缓存快照。",) + (gr.update(),) * 3

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    edge_items = meta.get("edge_items", [])
    canvas, _, zoom = refresh_preview(
        base_small, color_small, preview_scale, edge_items,
        fill_opacity, show_lines, line_thickness, show_nodes, zoom_center,
    )
    p = meta.get("params", {})
    info = f"[已撤销第 3 阶段] 恢复自缓存 | {meta.get('info', '')}"
    return (
        canvas, canvas, zoom, info, edge_items,
        p.get("short_edge_px", gr.update()),
        p.get("simplify_px", gr.update()),
    )


def on_main_preview_select(preview_img, evt: gr.SelectData):
    if preview_img is None or evt is None:
        return None, None
    center = (int(evt.index[0]), int(evt.index[1]))
    return crop_zoom_from_canvas(preview_img, center), center


def save_dxf_to_folder(edge_items, img_shape, resolved_src_path, bounds_json_path, dxf_out_dir):
    if not edge_items or img_shape is None:
        return "请先运行「第 3 阶段：提取共享单线」后再保存 DXF。"

    h, w = img_shape[:2]
    custom_dir = (dxf_out_dir or "").strip().strip('"').strip("'")
    if custom_dir:
        out_dir = custom_dir
        stem = os.path.splitext(os.path.basename(resolved_src_path))[0] if resolved_src_path else f"sam_result_{int(time.time())}"
        dxf_path = os.path.join(out_dir, f"{stem}_sam.dxf")
    elif resolved_src_path and os.path.isfile(resolved_src_path):
        out_dir = os.path.dirname(resolved_src_path)
        stem = os.path.splitext(os.path.basename(resolved_src_path))[0]
        dxf_path = os.path.join(out_dir, f"{stem}_sam.dxf")
    else:
        out_dir = FALLBACK_OUT_DIR
        dxf_path = os.path.join(out_dir, f"sam_result_{int(time.time())}.dxf")

    os.makedirs(out_dir, exist_ok=True)

    use_world = False
    b_path = (bounds_json_path or "").strip().strip('"').strip("'")
    if b_path and os.path.isfile(b_path):
        xmin, ymin, xmax, ymax = load_bounds(b_path)
        sx = (xmax - xmin) / float(w)
        sy = (ymax - ymin) / float(h)
        use_world = True

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.layers.new(name="SAM_MAIN", dxfattribs={"color": 1})
    doc.layers.new(name="SAM_SHORT_CHECK", dxfattribs={"color": 2})

    for item in edge_items:
        coords = item["coords"]
        if len(coords) < 2:
            continue
        layer = "SAM_SHORT_CHECK" if item["is_short"] else "SAM_MAIN"
        if use_world:
            cad_pts = [(xmin + x * sx, ymax - y * sy) for (x, y) in coords]
        else:
            cad_pts = [(x, float(h - y)) for (x, y) in coords]
        msp.add_lwpolyline(cad_pts, close=bool(item["closed"]), dxfattribs={"layer": layer})

    doc.saveas(dxf_path)
    mode_txt = "Rhino 世界坐标（米）" if use_world else "像素坐标"
    return f"已保存双图层纯直线 DXF（{mode_txt}）：{dxf_path}"


# ===================== Gradio 界面 =====================
with gr.Blocks(title="SAM 2.1 三阶段控制台 v12") as demo:
    gr.Markdown("## SAM 2.1 三阶段控制台（v12）")

    state_raw_label_map = gr.State(None)
    state_merged_label_map = gr.State(None)
    state_img_rgb = gr.State(None)
    state_shape = gr.State(None)
    state_tile_xs = gr.State([])
    state_tile_ys = gr.State([])
    state_edges = gr.State(None)
    state_preview = gr.State(None)
    state_src_path = gr.State("")
    state_bounds_path = gr.State("")
    state_base_small = gr.State(None)
    state_color_small = gr.State(None)
    state_preview_scale = gr.State(1.0)
    state_zoom_center = gr.State(None)

    state_crop_base = gr.State(None)
    state_crop_src = gr.State("")
    state_crop_scale = gr.State(1.0)
    state_crop_w = gr.State(0)
    state_crop_h = gr.State(0)
    state_crop_pts = gr.State([])

    with gr.Row():
        # ---------- 左侧独立滚动参数区 ----------
        with gr.Column(scale=1, elem_classes=["left-scroll-pane"]):
            with gr.Accordion("第 0 阶段：原图无损裁切测试块", open=False):
                with gr.Row():
                    crop_src_path = gr.Textbox(label="原图路径", placeholder="点右侧按钮选择大图", scale=3)
                    crop_pick_src_btn = gr.Button("选择原图", scale=1)
                crop_load_btn = gr.Button("载入原图用于裁切", variant="primary", size="sm")
                with gr.Row():
                    crop_out_dir = gr.Textbox(label="裁切输出文件夹（留空存原图目录）", value="", scale=3)
                    crop_pick_out_btn = gr.Button("选文件夹", scale=1)
                crop_preview = gr.Image(type="numpy", label="点 1 下自动按分块尺寸框出样本块")
                with gr.Row():
                    crop_x0 = gr.Number(label="X0（左）", value=0, precision=0)
                    crop_y0 = gr.Number(label="Y0（上）", value=0, precision=0)
                    crop_x1 = gr.Number(label="X1（右）", value=2048, precision=0)
                    crop_y1 = gr.Number(label="Y1（下）", value=2048, precision=0)
                crop_save_btn = gr.Button("保存无损裁切块", variant="secondary", size="sm")
                crop_status = gr.Textbox(label="裁切状态", lines=2)

            in_img = gr.Image(type="numpy", label="上传小图（拖拽测试参数）", height=150)
            with gr.Row():
                local_img_path = gr.Textbox(label="本地图片路径", placeholder="点右侧按钮选择", scale=3, min_width=0)
                pick_img_btn = gr.Button("选择图片", scale=1, min_width=70)
            with gr.Row():
                bounds_json_path = gr.Textbox(label="坐标文件（选填）", placeholder="frame_bounds.json", scale=3, min_width=0)
                pick_bounds_btn = gr.Button("选择坐标", scale=1, min_width=70)

            with gr.Accordion("参数预设管理", open=False):
                with gr.Row():
                    preset_folder = gr.Textbox(label="预设保存文件夹", value=BASE_DIR, scale=3)
                    pick_folder_btn = gr.Button("选文件夹", scale=1)
                save_preset_btn = gr.Button("保存当前参数到该文件夹 (preset.json)", size="sm")
                with gr.Row():
                    preset_load_path = gr.Textbox(label="加载已有预设文件", placeholder="选择 preset.json", scale=3)
                    pick_preset_btn = gr.Button("选文件", scale=1)
                load_preset_btn = gr.Button("加载选中预设", size="sm")
                preset_status = gr.Textbox(label="预设状态", lines=1)

            with gr.Accordion("第 1 阶段：识别色块（纯 GPU）", open=True):
                tile_size = gr.Radio(
                    choices=["1024", "2048", "4096"],
                    value="2048",
                    label="大图分块尺寸（px）",
                    info="单块推理视野边长（px），第 0 阶段裁切自动对齐此尺寸。",
                )
                points_per_side = gr.Slider(
                    16, 64, value=32, step=4,
                    label="网格密度 points_per_side（点/边）",
                    info="单边撒点数（总数=数值²）：16=最快较粗；64=最细耗时陡增。",
                )
                pred_iou_thresh = gr.Slider(
                    0.50, 0.95, value=0.82, step=0.02,
                    label="完整度阈值 pred_iou_thresh（比例 0~1）",
                    info="模型自评 IoU 置信度：0.50=宽松多保留；0.95=极严只留完整块。",
                )
                stability_score_thresh = gr.Slider(
                    0.60, 0.98, value=0.90, step=0.02,
                    label="边界清晰度 stability_score_thresh（比例 0~1）",
                    info="掩码边界稳定性：0.60=容忍模糊边；0.98=仅留锐利清晰边。",
                )
                box_nms_thresh = gr.Slider(
                    0.10, 0.95, value=0.70, step=0.05,
                    label="重叠框去重阈值 box_nms_thresh（IoU 0~1）",
                    info="重叠度高于此值则去重：0.10=去重极狠；0.95=基本不去重（默认 0.70）。",
                )
                min_area_px = gr.Slider(
                    100, 15000, value=1000, step=100,
                    label="最小保留面积（px²）",
                    info="过滤面积阈值（px²）：100=保留小点；15000=仅留大块。",
                )
                with gr.Row():
                    stage1_btn = gr.Button("第 1 步：识别并锁定色块", variant="primary", scale=3)
                    stage1_undo_btn = gr.Button("撤销上一步", variant="secondary", scale=1)

            with gr.Accordion("第 2 阶段：色块后处理（纯 CPU，先内后外）", open=True):
                merge_area_px = gr.Slider(
                    0, 20000, value=2000, step=100,
                    label="内部填洞与碎块吞并面积（px²）",
                    info="0=不填洞不吞并；20000=吞掉面积小于 20000 px² 的内部死洞与小碎块。",
                )
                area_weight = gr.Slider(
                    0.0, 3.0, value=0.5, step=0.1,
                    label="吞并权重：大面积偏好（系数）",
                    info="0.0=纯按贴边占比吞并；3.0=强烈偏向并入相邻最大色块。",
                )
                aspect_ratio_thresh = gr.Slider(
                    0.0, 1.0, value=0.25, step=0.05,
                    label="边缘细长空洞长宽比（短÷长）",
                    info="0.00=不处理碰边白块；0.25=仅吞≤1:4细条；1.00=正方形也吞。",
                )
                color_thresh = gr.Slider(
                    5.0, 80.0, value=28.0, step=1.0,
                    label="补缝与接缝颜色容差（Lab ΔE）",
                    info="5=几乎同色才融；28=同材质阴影可融；80=差异极大也强融。",
                )
                max_gap_px = gr.Slider(
                    0, 60, value=15, step=1,
                    label="基础补缝宽度（px）",
                    info="0 px=不补缝；60 px=最大扩张填平 60 像素宽的未识别细缝。",
                )
                with gr.Row():
                    stage2_btn = gr.Button("第 2 步：填洞并合并补缝", variant="primary", scale=3)
                    stage2_undo_btn = gr.Button("撤销上一步", variant="secondary", scale=1)

            with gr.Accordion("第 3 阶段：提取共享单线（纯 CPU，纯直线）", open=True):
                short_edge_px = gr.Slider(
                    0.0, 50.0, value=12.0, step=1.0,
                    label="短毛刺边排查阈值（px）",
                    info="0 px=全入主图层(红)；大于 0 时短于该长度的非闭合边标黄入检查层。",
                )
                simplify_px = gr.Slider(
                    0.0, 5.0, value=1.0, step=0.1,
                    label="去掉像素小毛刺（px）",
                    info="首尾连线最大垂直偏差：0.0 px=保留全部像素拐点；5.0 px=大幅抹平锯齿。",
                )
                with gr.Row():
                    stage3_btn = gr.Button("第 3 步：提取共享单线", variant="primary", scale=3)
                    stage3_undo_btn = gr.Button("撤销上一步", variant="secondary", scale=1)

        # ---------- 右侧独立滚动预览区 + 吸顶两行工具栏 ----------
        with gr.Column(scale=2, elem_classes=["right-scroll-pane"]):
            with gr.Column(elem_classes=["sticky-toolbar"]):
                with gr.Row():
                    fill_opacity = gr.Slider(
                        0.0, 1.0, value=0.55, step=0.05,
                        label="填充色块透明度（0=纯原图，1=纯色块）",
                        scale=3,
                    )
                    show_lines = gr.Checkbox(value=True, label="显示矢量线（红/黄）", scale=1)
                    show_nodes = gr.Checkbox(value=False, label="显示节点（绿点）", scale=1)
                    line_thickness = gr.Slider(1, 5, value=2, step=1, label="线宽", scale=1)
                out_info = gr.Textbox(label="运行统计", lines=1, max_lines=2)

            out_img = gr.Image(type="numpy", label="识别结果预览（点图任意处定位下方 3× 放大）")
            zoom_img = gr.Image(type="numpy", label="局部 3× 放大检查")

            gr.Markdown("### 保存双图层纯直线 DXF（SAM_MAIN 红色 / SAM_SHORT_CHECK 黄色）")
            with gr.Row():
                dxf_out_dir = gr.Textbox(
                    label="DXF 保存位置（留空默认存入原图文件夹）",
                    placeholder="点击右侧按钮选择文件夹",
                    value="",
                    scale=3,
                )
                pick_dxf_dir_btn = gr.Button("选文件夹", scale=1)
            save_dxf_btn = gr.Button("保存 DXF 到指定位置", variant="secondary")
            save_status = gr.Textbox(label="保存状态", lines=1)

    # 第 0 阶段事件
    crop_pick_src_btn.click(fn=pick_image_file, inputs=[], outputs=[crop_src_path])
    crop_pick_out_btn.click(fn=lambda: pick_folder("选择无损裁切输出文件夹"), inputs=[], outputs=[crop_out_dir])
    crop_load_btn.click(
        fn=load_crop_preview,
        inputs=[crop_src_path, tile_size],
        outputs=[
            crop_preview, state_crop_base, state_crop_src, state_crop_scale,
            state_crop_w, state_crop_h, crop_status, state_crop_pts,
            crop_x0, crop_y0, crop_x1, crop_y1,
        ],
    )
    crop_preview.select(
        fn=on_crop_preview_select,
        inputs=[state_crop_base, state_crop_scale, state_crop_w, state_crop_h, state_crop_pts, tile_size],
        outputs=[crop_preview, state_crop_pts, crop_x0, crop_y0, crop_x1, crop_y1, crop_status],
    )
    crop_save_btn.click(
        fn=save_lossless_crop,
        inputs=[state_crop_src, crop_out_dir, crop_x0, crop_y0, crop_x1, crop_y1],
        outputs=[crop_status, local_img_path],
    )

    # 弹窗点选事件
    pick_img_btn.click(fn=pick_image_file, inputs=[], outputs=[local_img_path])
    pick_bounds_btn.click(fn=pick_json_file, inputs=[], outputs=[bounds_json_path])
    pick_folder_btn.click(fn=lambda: pick_folder("选择预设保存文件夹"), inputs=[], outputs=[preset_folder])
    pick_preset_btn.click(fn=lambda: pick_json_file("选择 preset.json 预设文件"), inputs=[], outputs=[preset_load_path])

    all_params = [
        tile_size, points_per_side, pred_iou_thresh, stability_score_thresh, box_nms_thresh, min_area_px,
        merge_area_px, area_weight, aspect_ratio_thresh, color_thresh, max_gap_px,
        short_edge_px, simplify_px,
        fill_opacity, show_lines, line_thickness, show_nodes,
    ]
    save_preset_btn.click(fn=save_preset_to_folder, inputs=[preset_folder] + all_params, outputs=[preset_status])
    load_preset_btn.click(fn=load_preset_from_file, inputs=[preset_load_path], outputs=all_params + [preset_status])

    # 三阶段执行与撤销事件
    stage1_btn.click(
        fn=run_stage1,
        inputs=[
            in_img, local_img_path, bounds_json_path,
            tile_size, points_per_side, pred_iou_thresh, stability_score_thresh, box_nms_thresh, min_area_px,
            fill_opacity, state_zoom_center,
            state_raw_label_map, state_img_rgb, state_shape, state_tile_xs, state_tile_ys,
            state_src_path, state_bounds_path, out_info,
        ],
        outputs=[
            out_img, state_preview, zoom_img, out_info,
            state_raw_label_map, state_merged_label_map, state_img_rgb, state_shape,
            state_tile_xs, state_tile_ys, state_src_path, state_bounds_path, state_edges,
            state_base_small, state_color_small, state_preview_scale,
        ],
    )
    stage1_undo_btn.click(
        fn=undo_stage1,
        inputs=[fill_opacity, state_zoom_center],
        outputs=[
            out_img, state_preview, zoom_img, out_info,
            state_raw_label_map, state_merged_label_map, state_img_rgb, state_shape,
            state_tile_xs, state_tile_ys, state_src_path, state_bounds_path, state_edges,
            state_base_small, state_color_small, state_preview_scale,
            tile_size, points_per_side, pred_iou_thresh, stability_score_thresh, box_nms_thresh, min_area_px,
        ],
    )

    stage2_btn.click(
        fn=run_stage2,
        inputs=[
            state_raw_label_map, state_img_rgb, state_tile_xs, state_tile_ys,
            merge_area_px, area_weight, aspect_ratio_thresh, color_thresh, max_gap_px,
            fill_opacity, state_zoom_center,
            state_merged_label_map, out_info,
        ],
        outputs=[
            out_img, state_preview, zoom_img, out_info,
            state_merged_label_map, state_base_small, state_color_small, state_preview_scale,
        ],
    )
    stage2_undo_btn.click(
        fn=undo_stage2,
        inputs=[state_img_rgb, fill_opacity, state_zoom_center],
        outputs=[
            out_img, state_preview, zoom_img, out_info,
            state_merged_label_map, state_base_small, state_color_small, state_preview_scale,
            merge_area_px, area_weight, aspect_ratio_thresh, color_thresh, max_gap_px,
        ],
    )

    stage3_btn.click(
        fn=run_stage3,
        inputs=[
            state_merged_label_map, state_base_small, state_color_small, state_preview_scale,
            short_edge_px, simplify_px,
            fill_opacity, show_lines, line_thickness, show_nodes, state_zoom_center,
            state_edges, out_info,
        ],
        outputs=[out_img, state_preview, zoom_img, out_info, state_edges],
    )
    stage3_undo_btn.click(
        fn=undo_stage3,
        inputs=[
            state_base_small, state_color_small, state_preview_scale,
            fill_opacity, show_lines, line_thickness, show_nodes, state_zoom_center,
        ],
        outputs=[
            out_img, state_preview, zoom_img, out_info, state_edges,
            short_edge_px, simplify_px,
        ],
    )

    for ctrl in [fill_opacity, show_lines, line_thickness, show_nodes]:
        ctrl.change(
            fn=refresh_preview,
            inputs=[
                state_base_small, state_color_small, state_preview_scale,
                state_edges, fill_opacity, show_lines, line_thickness, show_nodes, state_zoom_center,
            ],
            outputs=[out_img, state_preview, zoom_img],
        )

    out_img.select(fn=on_main_preview_select, inputs=[state_preview], outputs=[zoom_img, state_zoom_center])

    pick_dxf_dir_btn.click(fn=lambda: pick_folder("选择 DXF 保存文件夹"), inputs=[], outputs=[dxf_out_dir])
    save_dxf_btn.click(
        fn=save_dxf_to_folder,
        inputs=[state_edges, state_shape, state_src_path, state_bounds_path, dxf_out_dir],
        outputs=[save_status],
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True, css=CUSTOM_CSS)