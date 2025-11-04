# -*- coding: utf-8 -*-


import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# -----------------------
# 税率表（参考题目与常用年/月速算表）
 #年度综合所得税率表
F1_brackets = [
    (0, 36000, 0.03, 0),
    (36000, 144000, 0.10, 2520),
    (144000, 300000, 0.20, 16920),
    (300000, 420000, 0.25, 31920),
    (420000, 660000, 0.30, 52920),
    (660000, 960000, 0.35, 85920),
    (960000, np.inf, 0.45, 181920)
]
#月度预扣税率表
monthly_F1_brackets = [
    (0, 3000, 0.03, 0),
    (3000, 12000, 0.10, 210),
    (12000, 25000, 0.20, 1410),
    (25000, 35000, 0.25, 2660),
    (35000, 55000, 0.30, 4410),
    (55000, 80000, 0.35, 7160),
    (80000, np.inf, 0.45, 15160)
]
 #经营所得税率表
F3_brackets = [
    (0, 30000, 0.05, 0),
    (30000, 90000, 0.10, 1500),
    (90000, 300000, 0.20, 10500),
    (300000, 500000, 0.30, 40500),
    (500000, np.inf, 0.35, 65500)
]

# 临界点：年度税表和月度表（用于检测"坑点"）
F1_annual_boundaries = [36000, 144000, 300000, 420000, 660000, 960000]
monthly_boundaries = [3000, 12000, 25000, 35000, 55000, 80000]

# 边际税率高风险阈值（百分比）
MARGIN_HIGHLIGHT_THRESHOLD = 40.0  # 自动高亮 >40% 区间

# -----------------------
# 基本税额计算（S = Stax）

def F1_tax(Stax):
    """ 综合所得按年度速算表计算：F1(Stax) """
    Stax = max(0.0, float(Stax))
    for lower, upper, rate, quick in F1_brackets:
        if Stax <= upper:
            # 记得速算扣除数是按年度表来的
            return max(0.0, Stax * rate - quick)
    # 理论上不会到这里，但保险起见返回最高档
    lower, upper, rate, quick = F1_brackets[-1]
    return max(0.0, Stax * rate - quick)

def F3_tax(Stax):
    """ 经营所得按经营所得速算表计算：F3(Stax) """
    Stax = max(0.0, float(Stax))
    for lower, upper, rate, quick in F3_brackets:
        if Stax <= upper:
            return max(0.0, Stax * rate - quick)
    lower, upper, rate, quick = F3_brackets[-1]
    return max(0.0, Stax * rate - quick)

def F4_tax(Stax):
    """ 利息/股息/红利 等按比例税率 20% """
    Stax = max(0.0, float(Stax))
    return max(0.0, Stax * 0.20)

def bonus_single_tax(Sbonus):
    """
    年终奖单独计税：月均 = Sbonus / 12 -> 按月度表取税率与速算扣除数
    返回年终奖需缴税额（元）
    """
    Sbonus = max(0.0, float(Sbonus))
    if Sbonus == 0:
        return 0.0
    avg = Sbonus / 12.0
    for lower, upper, rate, quick in monthly_F1_brackets:
        if avg <= upper:
            return max(0.0, Sbonus * rate - quick)
    lower, upper, rate, quick = monthly_F1_brackets[-1]
    return max(0.0, Sbonus * rate - quick)

# -----------------------
# 辅助：边际税率计算与坑点检测

def compute_marginal_rate(Stax_list, tax_list):
    """
    返回税额对收入的数值导数（单位：税额/元），外部可乘100得到百分比
    使用 np.gradient 求差分（对均匀步长效果好）
    """
    x = np.array(Stax_list, dtype=float)
    y = np.array(tax_list, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        grad = np.gradient(y, x)
    return grad

def detect_pits(abs_threshold=1000.0, rel_threshold=0.20):
    """
    找"坑点"（跳档导致在 ±1 元范围内税额大幅变化）。
    返回 dict: {"annual": [...], "bonus": [...]}
    每个元素包含 x, t_minus, t_at, t_plus, abs_diff, rel_diff, delta_plus1
    """
    res = {"annual": [], "bonus": []}
    eps = 1.0
    # 年度表临界点检测
    for b in F1_annual_boundaries:
        x_m = max(0.0, b - eps)
        x = b
        x_p = b + eps
        t_m = F1_tax(x_m)
        t_at = F1_tax(x)
        t_p = F1_tax(x_p)
        abs_diff = abs(t_p - t_m)
        rel_diff = abs_diff / max(1.0, (t_at if t_at > 0 else t_m + 1e-6))
        delta_plus1 = F1_tax(x + 1.0) - F1_tax(x)
        if abs_diff >= abs_threshold or rel_diff >= rel_threshold or delta_plus1 >= abs_threshold:
            res["annual"].append({
                "x": x, "t_minus": t_m, "t_at": t_at, "t_plus": t_p,
                "abs_diff": abs_diff, "rel_diff": rel_diff, "delta_plus1": delta_plus1
            })
    # 年终奖（月度临界点 * 12）检测
    for mb in monthly_boundaries:
        b = mb * 12.0
        x_m = max(0.0, b - eps)
        x = b
        x_p = b + eps
        t_m = bonus_single_tax(x_m)
        t_at = bonus_single_tax(x)
        t_p = bonus_single_tax(x_p)
        abs_diff = abs(t_p - t_m)
        rel_diff = abs_diff / max(1.0, (t_at if t_at > 0 else t_m + 1e-6))
        delta_plus1 = bonus_single_tax(x + 1.0) - bonus_single_tax(x)
        if abs_diff >= abs_threshold or rel_diff >= rel_threshold or delta_plus1 >= abs_threshold:
            res["bonus"].append({
                "x": x, "t_minus": t_m, "t_at": t_at, "t_plus": t_p,
                "abs_diff": abs_diff, "rel_diff": rel_diff, "delta_plus1": delta_plus1
            })
    return res

# -----------------------
# 智能标签放置：避免重叠/越界

def place_labels_for_points(fig, ax, points, texts, marker_disp=8, pad_pixels=6, fontsize=9):
    """
    在 ax 上为 points 放置 texts，尽量避免与其它标签或边界重叠。
    points: list of (x_data, y_data) -> 注意：要和图上数据单位一致（本程序中为"万元"单位）
    texts: list of str
    返回：text artists 列表
    说明：方法基于 display (像素) 坐标去判断重叠，更稳健。
    """
    # 先强制 draw 一次以获得 renderer（必要）
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed_bboxes = []
    out_texts = []

    # 候选偏移（像素） — 右、右上、上、左上、左、左下、下、右下
    cand_offsets = [
        (pad_pixels, 0), (pad_pixels, pad_pixels), (0, pad_pixels),
        (-pad_pixels, pad_pixels), (-pad_pixels, 0), (-pad_pixels, -pad_pixels),
        (0, -pad_pixels), (pad_pixels, -pad_pixels)
    ]
    ax_bbox = ax.get_window_extent(renderer=renderer)

    for (xdata, ydata), txt in zip(points, texts):
        disp = ax.transData.transform((xdata, ydata))  # data -> display (px)
        placed = False

        # 多尺度尝试，帮助在密集区域找到可放置位置
        for scale in (1.0, 1.6, 2.6):
            for dx_px, dy_px in cand_offsets:
                tx = disp[0] + dx_px * scale
                ty = disp[1] + dy_px * scale

                # 临时文本用于测量 bbox（display coords）
                tmp = ax.text(0, 0, txt, fontsize=fontsize, transform=mtrans.IdentityTransform(),
                              ha='left', va='bottom')
                tmp.set_position((tx, ty))
                fig.canvas.draw()
                tbbox = tmp.get_window_extent(renderer=renderer)
                tmp.remove()

                # 越界检查（要求 bbox 完全在轴内，允许 1px 容差）
                if tbbox.x0 < ax_bbox.x0 - 1 or tbbox.x1 > ax_bbox.x1 + 1 or tbbox.y0 < ax_bbox.y0 - 1 or tbbox.y1 > ax_bbox.y1 + 1:
                    continue

                # 避让 marker 区域
                marker_bbox = mtrans.Bbox.from_bounds(disp[0] - marker_disp, disp[1] - marker_disp,
                                                      marker_disp * 2, marker_disp * 2)
                if tbbox.overlaps(marker_bbox):
                    continue

                # 检查与已放文本重叠
                conflict = False
                for ob in placed_bboxes:
                    if tbbox.overlaps(ob):
                        conflict = True
                        break
                if conflict:
                    continue

                # 成功：将 display 坐标转换回 data 坐标绘制实际文本
                inv = ax.transData.inverted()
                x_data_pos, y_data_pos = inv.transform((tx, ty))
                text_artist = ax.text(x_data_pos, y_data_pos, txt, fontsize=fontsize, ha='left', va='bottom',
                                      bbox=dict(facecolor='white', edgecolor='none', pad=0.2, alpha=0.9))
                fig.canvas.draw()
                real_bbox = text_artist.get_window_extent(renderer=renderer)
                placed_bboxes.append(real_bbox)
                out_texts.append(text_artist)
                placed = True
                break
            if placed:
                break

        if not placed:
            # 兜底：紧靠点右下放置，避免异常中断
            tx = disp[0] + pad_pixels
            ty = disp[1] - pad_pixels
            inv = ax.transData.inverted()
            x_data_pos, y_data_pos = inv.transform((tx, ty))
            text_artist = ax.text(x_data_pos, y_data_pos, txt, fontsize=fontsize, ha='left', va='bottom',
                                  bbox=dict(facecolor='white', edgecolor='none', pad=0.2, alpha=0.9))
            fig.canvas.draw()
            placed_bboxes.append(text_artist.get_window_extent(renderer=renderer))
            out_texts.append(text_artist)

    return out_texts

# -----------------------
# GUI 主程序

class TaxAnalyzerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("个人所得税分析工具（S = Stax）")
        self.geometry("1280x920")
        # 设置 matplotlib 中文字体显示（学生常用做法）
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        self._build_ui()
        self.current_results = {}
        # 保存最近绘制的 fig 用于导出/保存
        self.fig_curves = None
        self.fig_bonus = None
        self.fig_mr = None

    def _build_ui(self):
        top = tk.Frame(self)
        top.pack(fill='x', padx=10, pady=8)
        title = tk.Label(top, text="个人所得税分析工具", font=("Arial", 18, "bold"))
        title.pack(side='left')

        ctrl = tk.Frame(self)
        ctrl.pack(fill='x', padx=10, pady=6)
        tk.Label(ctrl, text="全年总收入（应纳税所得额 S = Stax，元）:", font=("Arial", 11)).pack(side='left')
        self.entry_income = tk.Entry(ctrl, width=16, font=("Arial", 11))
        self.entry_income.insert(0, "")
        self.entry_income.pack(side='left', padx=6)
        self.full_var = tk.BooleanVar(value=False)
        tk.Checkbutton(ctrl, text="启用最高模式（ 1,500,000元）", variable=self.full_var, font=("Arial", 11)).pack(side='left', padx=8)

        tk.Button(ctrl, text="计算分析", command=self.run_analysis, font=("Arial", 11)).pack(side='left', padx=8)
        tk.Button(ctrl, text="导出 CSV（含边际税率）", command=self.export_csv, font=("Arial", 11)).pack(side='left', padx=6)
        tk.Button(ctrl, text="保存图像（PNG）", command=self.save_figures, font=("Arial", 11)).pack(side='left', padx=6)

        self.nb = ttk.Notebook(self)
        self.nb.pack(expand=1, fill='both', padx=10, pady=8)

        self.tab_curves = ttk.Frame(self.nb)
        self.tab_bonus = ttk.Frame(self.nb)
        self.tab_mr = ttk.Frame(self.nb)
        self.tab_table = ttk.Frame(self.nb)
        self.tab_text = ttk.Frame(self.nb)

        self.nb.add(self.tab_curves, text="税种曲线（含跳档/坑点）")
        self.nb.add(self.tab_bonus, text="年终奖策略")
        self.nb.add(self.tab_mr, text="边际税率（综合所得）")
        self.nb.add(self.tab_table, text="税额表格")
        self.nb.add(self.tab_text, text="动态分析")

    def _clear(self, tab):
        for w in tab.winfo_children():
            w.destroy()

    def run_analysis(self):
        """ 主流程：读取输入 -> 计算 -> 绘图 -> 生成文本 """
        try:
            user_income = float(self.entry_income.get())
            if user_income < 0:
                raise ValueError
        except Exception:
            messagebox.showerror("输入错误", "请输入合法的全年收入数字（>=0）")
            return

        # 步长与横轴范围（严格按照你的要求：非全局模式就是 [0, 输入值]；全局模式固定 1,500,000）
        step = 1000.0
        full_mode = bool(self.full_var.get())
        if full_mode:
            max_income = 1500000.0
        else:
            max_income = float(user_income)

        # 生成 S 列表（单位：元）
        S_list = np.arange(0.0, max_income + step, step, dtype=float)

        # 计算各税种对应税额（元）
        F1_list = np.array([F1_tax(s) for s in S_list])
        F3_list = np.array([F3_tax(s) for s in S_list])
        F4_list = np.array([F4_tax(s) for s in S_list])

        # 边际税率（税额/元 -> 乘100为%）
        marginal = compute_marginal_rate(S_list, F1_list)
        marginal_pct = np.nan_to_num(marginal * 100.0, nan=0.0)

        # 检测坑点（年度与年终奖）
        pits = detect_pits()

        # ----------------- 税额曲线图（综合/经营/利息） -----------------
        self._clear(self.tab_curves)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(S_list / 10000.0, F1_list / 10000.0, label="综合所得（F1）", color='tab:blue', linewidth=2)
        ax.plot(S_list / 10000.0, F3_list / 10000.0, label="经营所得（F3）", color='tab:green', linewidth=2, linestyle='--')
        ax.plot(S_list / 10000.0, F4_list / 10000.0, label="利息/股息（F4）", color='tab:purple', linewidth=2, linestyle=':')
        ax.set_xlim(0, max_income / 10000.0 * 1.02 if max_income > 0 else 1.0)
        ax.set_xlabel("应纳税所得额（万元）", fontsize=12)
        ax.set_ylabel("应纳税额（万元）", fontsize=12)
        ax.set_title("税额曲线对比（S = Stax）", fontsize=14)
        ax.grid(True, linestyle='--', alpha=0.4)

        # 收集年终奖跳档点并绘制三角形（尖朝下）
        bonus_points = []
        bonus_texts = []
        for p in pits.get("bonus", []):
            x = p["x"]
            y = bonus_single_tax(x)
            # 只显示在当前横轴范围内的点（单位元 -> 万元）
            if 0 <= x <= max_income:
                ax.scatter([x / 10000.0], [y / 10000.0], marker='v', color='darkorange', s=120, zorder=5)
                bonus_points.append((x / 10000.0, y / 10000.0))
                bonus_texts.append(f"{int(x):,} 元")

        # 年度表的跳档点（尖朝上，红色），不显示数值
        for p in pits.get("annual", []):
            x = p["x"]
            y = F1_tax(x)
            if 0 <= x <= max_income:
                ax.scatter([x / 10000.0], [y / 10000.0], marker='^', color='red', s=120, zorder=5)

        # 自动高亮边际税率大于阈值的连续区间
        high_mask = marginal_pct > MARGIN_HIGHLIGHT_THRESHOLD
        if np.any(high_mask):
            diffs = np.diff(np.concatenate([[0], high_mask.astype(int), [0]]))
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            for s_idx, e_idx in zip(starts, ends):
                x_start = S_list[s_idx] / 10000.0
                x_end = S_list[e_idx - 1] / 10000.0
                ax.axvspan(x_start, x_end, color='red', alpha=0.12, label="_nolegend_")
            # 在 legend 中加标示（只一次）
            ax.plot([], [], color='red', alpha=0.7, linewidth=6, label=f"边际税率 > {int(MARGIN_HIGHLIGHT_THRESHOLD)}% 区间")

        # 用户输入位置竖线
        ax.axvline(user_income / 10000.0, color='gray', linestyle='-.', linewidth=1)
        ax.plot([], [], color='gray', linestyle='-.', label="当前输入位置")
        ax.legend(fontsize=10, loc='upper left')

        # 智能放置年终奖标签（标签放在三角形旁，避免重叠或越界）
        if bonus_points:
            place_labels_for_points(fig, ax, bonus_points, bonus_texts, marker_disp=8, pad_pixels=6, fontsize=9)

        canvas_curves = FigureCanvasTkAgg(fig, master=self.tab_curves)
        canvas_curves.draw()
        canvas_curves.get_tk_widget().pack(expand=1, fill='both')
        self.fig_curves = fig
        plt.close(fig)  # 避免在非交互模式下重复显示

        # ----------------- 年终奖策略枚举图 -----------------
        self._clear(self.tab_bonus)
        analysis_income = user_income if not full_mode else max_income
        Sbonus_list = np.arange(0.0, analysis_income + step, step, dtype=float)
        total_single = []
        total_merge = []
        merge_const = F1_tax(analysis_income)  # 并入计税（常数）
        for bonus in Sbonus_list:
            salary = analysis_income - bonus
            # 因为口径 S=Stax，工资部分按 F1_tax(salary) 计算（保持一致）
            tax_salary = F1_tax(salary)
            tax_bonus_single = bonus_single_tax(bonus)
            total_single.append(tax_salary + tax_bonus_single)
            total_merge.append(merge_const)
        total_single = np.array(total_single)
        total_merge = np.array(total_merge)

        # 找最优与最差
        best_idx_single = int(np.argmin(total_single))
        best_single_bonus = int(Sbonus_list[best_idx_single])
        best_single_tax = float(total_single[best_idx_single])
        if best_single_tax < merge_const - 1e-6:
            recommended_method = "单独计税（枚举最优）"
            recommended_bonus = best_single_bonus
            recommended_tax = best_single_tax
        else:
            recommended_method = "并入计税（合并全年）"
            recommended_bonus = 0
            recommended_tax = merge_const

        combined_max = np.maximum(total_single, total_merge)
        worst_idx = int(np.argmax(combined_max))
        worst_bonus = int(Sbonus_list[worst_idx])
        worst_tax = float(combined_max[worst_idx])

        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(Sbonus_list / 10000.0, total_single / 10000.0, label="单独计税总税额", linewidth=2)
        ax2.plot(Sbonus_list / 10000.0, total_merge / 10000.0, label="并入计税（常数）", linestyle='--', color='orange', linewidth=2)
        ax2.set_xlabel("年终奖金额（万元）", fontsize=12)
        ax2.set_ylabel("总税额（万元）", fontsize=12)
        ax2.set_title("年终奖计税方式枚举（工资 + 年终奖拆分）", fontsize=14)
        ax2.grid(True, linestyle='--', alpha=0.4)

        # 标注最优/最差点，放置注释时避免跑出图外
        x_min2, x_max2 = ax2.get_xlim()
        y_min2, y_max2 = ax2.get_ylim()
        x_span = max(1e-6, x_max2 - x_min2)
        y_span = max(1e-6, y_max2 - y_min2)
        dx_frac = 0.02 * x_span
        dy_frac = 0.03 * y_span

        px_best = best_single_bonus / 10000.0
        py_best = best_single_tax / 10000.0
        text_x_best = px_best + dx_frac
        ha_best = 'left'
        if text_x_best + 0.06 * x_span > x_max2:
            text_x_best = px_best - dx_frac
            ha_best = 'right'
        text_y_best = py_best + dy_frac
        if text_y_best + 0.06 * y_span > y_max2:
            text_y_best = py_best - dy_frac
        ax2.scatter([px_best], [py_best], color='green', s=80, zorder=5)
        ax2.text(text_x_best, text_y_best, f"最优 {best_single_bonus:,} 元", color='green', fontsize=9, ha=ha_best, va='bottom')

        px_worst = worst_bonus / 10000.0
        py_worst = worst_tax / 10000.0
        text_x_worst = px_worst + dx_frac
        ha_worst = 'left'
        if text_x_worst + 0.06 * x_span > x_max2:
            text_x_worst = px_worst - dx_frac
            ha_worst = 'right'
        text_y_worst = py_worst + dy_frac
        if text_y_worst + 0.06 * y_span > y_max2:
            text_y_worst = py_worst - dy_frac
        ax2.scatter([px_worst], [py_worst], color='red', s=80, zorder=5)
        ax2.text(text_x_worst, text_y_worst, f"最差 {worst_bonus:,} 元", color='red', fontsize=9, ha=ha_worst, va='bottom')

        ax2.legend(fontsize=10)
        canvas_bonus = FigureCanvasTkAgg(fig2, master=self.tab_bonus)
        canvas_bonus.draw()
        canvas_bonus.get_tk_widget().pack(expand=1, fill='both')
        self.fig_bonus = fig2
        plt.close(fig2)

        # ----------------- 边际税率图（并高亮风险区间） -----------------
        self._clear(self.tab_mr)
        fig_mr, axmr = plt.subplots(figsize=(8, 5))
        axmr.plot(S_list / 10000.0, marginal_pct, color='purple', linewidth=2)
        axmr.set_xlabel("应纳税所得额（万元）", fontsize=12)
        axmr.set_ylabel("边际税额（%，近似）", fontsize=12)
        axmr.set_title("综合所得边际税率曲线（近似）", fontsize=14)
        axmr.grid(True, linestyle='--', alpha=0.4)

        high_mask = marginal_pct > MARGIN_HIGHLIGHT_THRESHOLD
        if np.any(high_mask):
            # reuse starts/ends from earlier detection in curves plotting
            diffs = np.diff(np.concatenate([[0], high_mask.astype(int), [0]]))
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            for s_idx, e_idx in zip(starts, ends):
                xs = S_list[s_idx] / 10000.0
                xe = S_list[e_idx - 1] / 10000.0
                axmr.axvspan(xs, xe, color='red', alpha=0.12, label="_nolegend_")
            axmr.plot([], [], color='red', alpha=0.7, linewidth=6, label=f"边际税率 > {int(MARGIN_HIGHLIGHT_THRESHOLD)}%")

        # 在边际图上标出年度跳档点的百分比值（更直观）
        for p in pits.get("annual", []):
            x = p["x"]
            if 0 <= x <= max_income:
                mr_val = float(np.interp(x, S_list, marginal_pct))
                axmr.scatter([x / 10000.0], [mr_val], color='red', s=70)
                # 注：这里加了少量偏移避免标签与点重叠
                axmr.text(x / 10000.0 + 0.15, mr_val + 0.2, f"{mr_val:.2f}%", color='red', fontsize=9)

        axmr.legend(fontsize=9)
        canvas_mr = FigureCanvasTkAgg(fig_mr, master=self.tab_mr)
        canvas_mr.draw()
        canvas_mr.get_tk_widget().pack(expand=1, fill='both')
        self.fig_mr = fig_mr
        plt.close(fig_mr)

        # ----------------- 表格与保存结果 -----------------
        self._clear(self.tab_table)
        df = pd.DataFrame({
            "应纳税收入(S)": S_list.astype(int),
            "综合所得_F1(元)": np.round(F1_list, 2),
            "经营所得_F3(元)": np.round(F3_list, 2),
            "利息股息_F4(元)": np.round(F4_list, 2),
            "边际税率(%)": np.round(marginal_pct, 6)
        })
        bonus_df = pd.DataFrame({
            "年终奖(元)": Sbonus_list.astype(int),
            "单独计税总税(元)": np.round(total_single, 2),
            "并入计税总税(元)": np.round(total_merge, 2)
        })

        self.current_results = {
            "curves_df": df,
            "bonus_df": bonus_df,
            "pits": pits,
            "summary": {
                "user_income": user_income,
                "max_income": max_income,
                "analysis_income": analysis_income,
                "recommended_method": recommended_method,
                "recommended_bonus": recommended_bonus,
                "recommended_tax": recommended_tax,
                "merge_tax_const": merge_const,
                "best_single_bonus": best_single_bonus,
                "best_single_tax": best_single_tax,
                "worst_bonus": worst_bonus,
                "worst_tax": worst_tax
            }
        }

        # 将表格输出到 Treeview（只显示前 500 行以保证界面响应）
        cols = list(df.columns)
        tree = ttk.Treeview(self.tab_table, columns=cols, show='headings', height=20)
        vsb = ttk.Scrollbar(self.tab_table, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side='right', fill='y')
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=140, anchor='center')
        n_display = min(len(df), 500)
        for i in range(n_display):
            tree.insert("", "end", values=list(df.iloc[i]))
        tree.pack(expand=1, fill='both')

        # ----------------- 动态分析文本（放入 tab_text） -----------------
        self._clear(self.tab_text)
        txt = tk.Text(self.tab_text, wrap=tk.WORD, font=("Arial", 13))
        txt.insert(tk.END, self._generate_analysis_text())
        txt.config(state=tk.DISABLED)
        txt.pack(expand=1, fill='both', padx=8, pady=8)

    def _generate_analysis_text(self):
        """ 基于计算结果动态生成分析文字（便于答题时直接复制粘贴） """
        res = self.current_results
        if not res:
            return "请先运行计算分析。"
        summary = res["summary"]
        pits = res["pits"]
        lines = []
        lines.append("【总体说明】")
        lines.append("口径：S = Stax（你输入的数值即为应纳税所得额）。")
        lines.append(f"当前基准总收入：{int(summary['user_income']):,} 元（分析年终奖枚举区间上限：{int(summary['analysis_income']):,} 元；若启用全图模式则上限为 {int(summary['max_income']):,} 元）。")
        lines.append("")
        lines.append("【推荐结论（数值依据）】")
        lines.append(f"系统推荐：{summary['recommended_method']}。")
        if summary['recommended_method'].startswith("单独"):
            lines.append(f"· 推荐年终奖金额（枚举得到）为：{int(summary['best_single_bonus']):,} 元，使总税约为 {int(summary['best_single_tax']):,} 元。")
        else:
            lines.append(f"· 并入计税（合并全年）税额示例：{int(summary['merge_tax_const']):,} 元。")
        lines.append(f"· 全局最差（最高税）出现在年终奖 {summary['worst_bonus']:,} 元，税额约 {int(summary['worst_tax']):,} 元。")
        lines.append("")

        lines.append("【年终奖临界点（在输入区间内）】")
        analysis_income = summary['analysis_income']
        bonus_pits = sorted(pits.get("bonus", []), key=lambda x: x['x'])
        in_range = [p for p in bonus_pits if p['x'] <= analysis_income]
        if in_range:
            for p in in_range:
                lines.append(f"· 年终奖临界点：年终奖 {int(p['x']):,} 元（相当于月均 {int(p['x']/12):,} 元/月），±1 元处税额变化约 {int(p['abs_diff']):,} 元；单边 +1 元 的增税 ≈ {int(p['delta_plus1']):,} 元。")
        else:
            lines.append("· 在当前枚举区间内未检测到显著的年终奖临界点（按阈值筛选）。")
        lines.append("")

        lines.append("【区间外最近临界点风险提示】")
        xs = [p['x'] for p in bonus_pits]
        if len(xs) == 0:
            lines.append("无可用的年终奖临界点数据。")
        else:
            below = [x for x in xs if x <= analysis_income]
            above = [x for x in xs if x > analysis_income]
            if above:
                na = min(above)
                pna = next((p for p in bonus_pits if p['x'] == na), None)
                lines.append(f"· 最近的区间外临界点（高）：年终奖 {int(na):,} 元（相当于月均 {int(na/12):,} 元/月），±1 元税额变化约 {int(pna['abs_diff']):,} 元。")
            else:
                lines.append("· 没有比当前枚举上限更高的临界点。")
            if below and max(below) < analysis_income:
                nb = max(below)
                pnb = next((p for p in bonus_pits if p['x'] == nb), None)
                if nb not in [p['x'] for p in in_range]:
                    lines.append(f"· 最近的区间外临界点（低）：年终奖 {int(nb):,} 元（相当于月均 {int(nb/12):,} 元/月），±1 元税额变化约 {int(pnb['abs_diff']):,} 元。")
        lines.append("")

        lines.append("【边际税率高风险提示】")
        lines.append(f"系统已自动高亮边际税率 > {int(MARGIN_HIGHLIGHT_THRESHOLD)}% 的区间，建议避免在这些区间内集中发放奖金或一次性收入。")
        lines.append("")
        lines.append("【合规与风险提示】")
        lines.append(" - 任何隐瞒收入、虚开发票、转移收入等行为均属违法，风险高且后果严重。")
        lines.append("建议：使用官方工具核对并在次年汇算时比较两种计税方法；必要时咨询有资质的税务师。")
        lines.append("")
        lines.append("【导出说明】")
        lines.append("已支持导出当前图表数据与年终奖拆分数据（CSV，含边际税率%），并可保存图像（PNG）。")
        return "\n".join(lines)

    def export_csv(self):
        """ 导出 CSV（曲线数据、年终奖枚举、坑点） """
        if not self.current_results:
            messagebox.showwarning("无数据", "请先运行计算分析再导出。")
            return
        folder = filedialog.askdirectory(title="选择导出目录")
        if not folder:
            return
        base = os.path.join(folder, "tax_analysis_export")
        try:
            self.current_results["curves_df"].to_csv(base + "_curves.csv", index=False, encoding='utf-8-sig')
            self.current_results["bonus_df"].to_csv(base + "_bonus.csv", index=False, encoding='utf-8-sig')
            pits = self.current_results.get("pits", {})
            pit_rows = []
            for ttype in ("annual", "bonus"):
                for p in pits.get(ttype, []):
                    pit_rows.append({
                        "type": ttype,
                        "x": int(p["x"]),
                        "t_minus": p["t_minus"],
                        "t_at": p["t_at"],
                        "t_plus": p["t_plus"],
                        "abs_diff": p["abs_diff"],
                        "rel_diff": p["rel_diff"],
                        "delta_plus1": p["delta_plus1"]
                    })
            if pit_rows:
                pd.DataFrame(pit_rows).to_csv(base + "_pits.csv", index=False, encoding='utf-8-sig')
            messagebox.showinfo("导出成功", f"已导出:\n{base}_curves.csv\n{base}_bonus.csv\n{base}_pits.csv（如存在坑点）")
        except Exception as e:
            messagebox.showerror("导出失败", f"导出 CSV 失败：{e}")

    def save_figures(self):
        """ 将最近绘制的三张图保存为 PNG（dpi=120） """
        if self.fig_curves is None and self.fig_bonus is None and self.fig_mr is None:
            messagebox.showwarning("无图像", "请先运行计算分析再保存图像。")
            return
        folder = filedialog.askdirectory(title="选择保存目录")
        if not folder:
            return
        try:
            dpi = 120
            saved = []
            if self.fig_curves is not None:
                p = os.path.join(folder, "tax_curves.png")
                self.fig_curves.savefig(p, dpi=dpi, bbox_inches='tight')
                saved.append(p)
            if self.fig_bonus is not None:
                p = os.path.join(folder, "tax_bonus_strategy.png")
                self.fig_bonus.savefig(p, dpi=dpi, bbox_inches='tight')
                saved.append(p)
            if self.fig_mr is not None:
                p = os.path.join(folder, "tax_marginal.png")
                self.fig_mr.savefig(p, dpi=dpi, bbox_inches='tight')
                saved.append(p)
            messagebox.showinfo("保存成功", "已保存图像：\n" + "\n".join(saved))
        except Exception as e:
            messagebox.showerror("保存失败", f"保存图像失败：{e}")

if __name__ == "__main__":
    # 程序入口：图形界面
    app = TaxAnalyzerApp()
    app.mainloop()