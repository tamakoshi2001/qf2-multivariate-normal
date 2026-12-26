#!/usr/bin/env python3
"""
第2回レポートの図1〜図4に、読者が注目すべき箇所を示す矢印と注記を加えて描き直す。

- 図1は step1_cholesky_verification.py と同じ乱数シード（202602）・同じ最初の乱数列で点群を再生成する。
- 図2〜図4は step_replot_report_figures.py と同じく、保存済みの実測値
  （output_py/step2_summary.json, step2_practical_summary.json, step2_mh_acf.json）を読み、測り直さない。
- 出力: output_py/*_annot.pdf / .png（既存の図は上書きしない）
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import step1_cholesky_verification as s1

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "output_py"
TEXT = "#334155"


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}_annot.{ext}")
    plt.close(fig)
    print(f"saved {stem}_annot")


def note(ax, x, y, s, ha="left", va="center", color=TEXT, size=7.8, **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, zorder=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.88), **kw)


def arrow(ax, s, xy, xytext, color=TEXT, size=7.8, ha="left", va="center", style="->", **kw):
    ax.annotate(s, xy=xy, xytext=xytext, fontsize=size, color=color, ha=ha, va=va, zorder=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.88)
                if s else None,
                arrowprops=dict(arrowstyle=style, color=color, lw=1.0, shrinkA=2, shrinkB=2), **kw)


# ----------------------------------------------------------------------------
# 図1: コレスキー変換
# ----------------------------------------------------------------------------
def fig1() -> None:
    rng = np.random.default_rng(202602)
    mu = np.zeros(3)
    sigmas = np.array([0.10, 0.02, 0.05])
    D = np.diag(sigmas)
    rho_slide = np.array([[1.0, 0.5, -0.2], [0.5, 1.0, 0.3], [-0.2, 0.3, 1.0]])
    rho_code = np.array([[1.0, 0.5, -0.2], [0.5, 1.0, 0.7], [-0.2, 0.7, 1.0]])
    Sigma_slide = D @ rho_slide @ D
    Sigma_code = D @ rho_code @ D
    L_code = np.linalg.cholesky(Sigma_code)
    Z = rng.standard_normal((10_000, 3))
    X = mu + Z @ L_code.T
    cor = np.corrcoef(X, rowvar=False)
    assert abs(cor[0, 1] - 0.498) < 5e-4 and abs(cor[0, 2] + 0.192) < 5e-4 and abs(cor[1, 2] - 0.708) < 5e-4, cor

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.4))
    sub = slice(0, 1500)

    ax = axes[0, 0]
    ax.scatter(Z[sub, 0], Z[sub, 1], s=7, alpha=0.30, color="#4C78A8", label="乱数点 $(z_1, z_2)$")
    s1.add_cov_ellipse(ax, np.zeros(2), np.eye(2), conf=0.50, color="#1B365D", lw=1.3, ls="--", label="50% 等確率円")
    s1.add_cov_ellipse(ax, np.zeros(2), np.eye(2), conf=0.95, color="#D95F02", lw=1.6, label="95% 等確率円")
    ax.annotate("", xy=(2.0, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#E41A1C"))
    ax.annotate("", xy=(0.0, 2.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2CA02C"))
    ax.text(2.08, -0.15, "$2\\mathbf{e}_1$", color="#E41A1C", fontweight="bold")
    ax.text(0.10, 2.08, "$2\\mathbf{e}_2$", color="#2CA02C", fontweight="bold")
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-3.6, 3.6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$z_1 \\sim \\mathcal{N}(0, 1)$")
    ax.set_ylabel("$z_2 \\sim \\mathcal{N}(0, 1)$")
    ax.set_title("(a) 変換前：独立標準正規空間 $\\mathbf{z} \\sim \\mathcal{N}(\\mathbf{0}, I)$")
    ax.legend(loc="lower right", frameon=True)
    note(ax, -3.5, 3.25, "互いに独立：雲は円形で傾きがない", ha="left", va="center")

    ax = axes[0, 1]
    ax.scatter(X[sub, 0], X[sub, 1], s=7, alpha=0.30, color="#4C78A8", label="変換後 $(x_1, x_2)$")
    s1.add_cov_ellipse(ax, np.zeros(2), Sigma_code[:2, :2], conf=0.50, color="#1B365D", lw=1.3, ls="--", label="50% 等確率楕円")
    s1.add_cov_ellipse(ax, np.zeros(2), Sigma_code[:2, :2], conf=0.95, color="#D95F02", lw=1.6, label="95% 等確率楕円")
    v1, v2 = 2.0 * L_code[:2, 0], 2.0 * L_code[:2, 1]
    ax.annotate("", xy=v1, xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#E41A1C"))
    ax.annotate("", xy=v2, xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2CA02C"))
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.80)
    ax.text(v1[0] * 0.50, v1[1] - 0.013, "$2L\\mathbf{e}_1$ (共通ショック)", color="#E41A1C", fontsize=8.3,
            fontweight="bold", bbox=box)
    ax.text(v2[0] + 0.008, v2[1] * 0.86, "$2L\\mathbf{e}_2$ (固有直交成分)", color="#2CA02C", fontsize=8.3,
            fontweight="bold", bbox=box)
    ax.set_xlim(-0.34, 0.34)
    ax.set_ylim(-0.068, 0.068)
    ax.set_xlabel("Asset 1 リターン $x_1$ ($\\sigma_1=0.10$)")
    ax.set_ylabel("Asset 2 リターン $x_2$ ($\\sigma_2=0.02$)")
    ax.set_title("(b) 変換後：Asset 1 vs Asset 2 ($\\rho_{12}=0.50,\\ \\hat{\\rho}_{12}=$" + f"{cor[0,1]:.3f})")
    ax.legend(loc="lower right", frameon=True)
    note(ax, -0.33, 0.058, "$L$ が円を引き伸ばして傾け、右上がりの楕円になる\n"
                          "$x_1$ は $z_1$ のみ、$x_2$ は $z_1$（共通）と $z_2$（固有）の和", ha="left", va="center", size=7.4)

    ax = axes[1, 0]
    ax.scatter(X[sub, 0], X[sub, 2], s=7, alpha=0.30, color="#59A14F")
    s1.add_cov_ellipse(ax, np.zeros(2), Sigma_code[np.ix_([0, 2], [0, 2])], conf=0.95, color="#D95F02", lw=1.6,
                       label="理論 95% 楕円")
    ax.set_xlim(-0.34, 0.34)
    ax.set_ylim(-0.17, 0.17)
    ax.set_xlabel("Asset 1 リターン $x_1$ ($\\sigma_1=0.10$)")
    ax.set_ylabel("Asset 3 リターン $x_3$ ($\\sigma_3=0.05$)")
    ax.set_title(f"(c) Asset 1 vs Asset 3 ($\\rho_{{13}}=-0.20,\\ \\hat{{\\rho}}_{{13}}={cor[0,2]:.3f}$)")
    ax.legend(loc="upper right", frameon=True)
    note(ax, -0.33, 0.158, "弱い負相関：楕円はわずかに右下がり", ha="left", va="center")

    ax = axes[1, 1]
    ax.scatter(X[sub, 1], X[sub, 2], s=7, alpha=0.30, color="#B07AA1", label="MVN_random.r 乱数 ($\\rho_{23}=0.7$)")
    s1.add_cov_ellipse(ax, np.zeros(2), Sigma_code[1:, 1:], conf=0.95, color="#D95F02", lw=1.7,
                       label="95% 楕円 ($\\rho_{23}=0.7$, 配布R)")
    s1.add_cov_ellipse(ax, np.zeros(2), Sigma_slide[1:, 1:], conf=0.95, color="#1F77B4", lw=1.5, ls="--",
                       label="95% 楕円 ($\\rho_{23}=0.3$, スライド)")
    ax.set_xlim(-0.068, 0.068)
    ax.set_ylim(-0.17, 0.17)
    ax.set_xlabel("Asset 2 リターン $x_2$ ($\\sigma_2=0.02$)")
    ax.set_ylabel("Asset 3 リターン $x_3$ ($\\sigma_3=0.05$)")
    ax.set_title(f"(d) Asset 2 vs Asset 3 ($\\rho_{{23}}=0.70,\\ \\hat{{\\rho}}_{{23}}={cor[1,2]:.3f}$)")
    ax.legend(loc="lower right", frameon=True)
    note(ax, -0.066, 0.155, "配布R（実線）の楕円はスライド（破線）より細長い\n"
                           "＝$\\rho_{23}=0.7$ は正定値の上限 0.7485 に近い", ha="left", va="center", size=7.4)
    fig.tight_layout()
    save(fig, "fig1_cholesky_mechanism")


# ----------------------------------------------------------------------------
# 図2: 計算時間 / 自己相関
# ----------------------------------------------------------------------------
def fig2(s2: dict, acf: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    ax = axes[0]
    markers = {"Cholesky": "o-", "EVD (eigh)": "s-", "SVD": "^-"}
    colors = {"Cholesky": "#1F77B4", "EVD (eigh)": "#D95F02", "SVD": "#E41A1C"}
    for k in ["Cholesky", "EVD (eigh)", "SVD"]:
        ax.loglog(s2["dims"], s2["timings_ms"][k], markers[k], color=colors[k], lw=1.8, label=k)
    ax.set_xlabel("資産数（次元）$N$")
    ax.set_ylabel("実行時間 [ms]（分解＋5,000乱数生成）")
    ax.set_title("(a) 行列分解手法ごとの計算時間比較")
    ax.legend(loc="upper left", frameon=True)
    dims = s2["dims"]
    i = dims.index(800)
    t_c, t_e = s2["timings_ms"]["Cholesky"][i], s2["timings_ms"]["EVD (eigh)"][i]
    ax.annotate("", xy=(800, t_e), xytext=(800, t_c), arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1.0))
    ratios = [s2["timings_ms"]["EVD (eigh)"][j] / s2["timings_ms"]["Cholesky"][j] for j in range(len(dims)) if dims[j] >= 500]
    print("EVD/Cholesky ratio (N>=500):", [round(r, 2) for r in ratios])
    arrow(ax, "どの $N$ でも Cholesky が最速\n（$N \\geq 500$ で EVD・SVD の約4〜5倍）", (800, np.sqrt(t_c * t_e)),
          (130, 0.12), size=7.2)

    ax = axes[1]
    lags = np.array(acf["lags"])
    ax.plot(lags, acf["direct"], "o-", color="#1F77B4", lw=1.6, markersize=4, label="直接法（コレスキー等）")
    for (lbl, vals), col in zip(acf["mh"].items(), ["#2CA02C", "#D95F02", "#E41A1C"]):
        ax.plot(lags, vals, "s--", color=col, lw=1.6, markersize=3.5, label=f"MH法: {lbl}")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_ylim(-0.05, 1.34)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("ラグ $k$")
    ax.set_ylabel("標本自己相関 $\\mathrm{ACF}(k)$（Asset 3）")
    ax.set_title("(b) 直接法とMCMC（MH法）の系列相関")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    arrow(ax, "直接法：ラグ1以降ほぼ 0（各点が独立）", (1, acf["direct"][1]), (2.0, 0.075), color="#1F77B4", size=7.0)
    mh = list(acf["mh"].values())
    ax.annotate("", xy=(12, mh[2][12]), xytext=(12, mh[0][12]), arrowprops=dict(arrowstyle="->", color=TEXT, lw=1.1))
    acc = list(s2["mh_acceptance_rates"].values())
    note(ax, 12.6, 0.655, "$\\rho_{23}$ が大きいほど自己相関が残る\n"
                         f"（受容率 {acc[0]*100:.1f}% → {acc[1]*100:.1f}% → {acc[2]*100:.1f}%）", size=6.9)
    fig.tight_layout()
    save(fig, "fig3_methods_comparison_v2")


# ----------------------------------------------------------------------------
# 図3: ローリング・EWMA 更新コスト
# ----------------------------------------------------------------------------
def fig3(sp: dict) -> None:
    ru = sp["rolling_update"]
    d = np.array(ru["dims"])
    full, roll, ewma = (np.array(ru[k]) for k in ("t_full_chol_ms", "t_roll_rank1_ms", "t_ewma_rank1_ms"))
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.loglog(d, full, "o-", color="#E41A1C", lw=1.8, label="毎回フル再計算（標本共分散＋Cholesky）")
    ax.loglog(d, roll, "s-", color="#1F77B4", lw=1.8, label="ローリング逐次更新（Update＋Downdate）")
    ax.loglog(d, ewma, "^--", color="#2CA02C", lw=1.7, label="EWMA 逐次更新（Rank-1 Updateのみ）")
    ax.set_xlabel("資産数（次元）$N$")
    ax.set_ylabel("1期あたりの因子更新時間 [ms]")
    ax.legend(loc="lower right", frameon=True, fontsize=7.0)
    assert (roll < full).any() and (ewma < full).any(), "逐次更新がフル再計算を下回る次元がない"
    i_roll = int(np.argmax(roll < full))
    i_ewma = int(np.argmax(ewma < full))
    print("first N where rolling < full:", d[i_roll], " EWMA < full:", d[i_ewma])
    arrow(ax, f"$N={d[i_roll]:,}$ でローリング更新が\nフル再計算を逆転", (d[i_roll], roll[i_roll]),
          (140, 22.0), color="#1F77B4", size=7.2)
    arrow(ax, f"EWMA 更新は $N={d[i_ewma]}$ で逆転", (d[i_ewma], ewma[i_ewma]), (330, 0.075), color="#2CA02C", size=7.2)
    note(ax, 19, 2.2, "小さい $N$ では\nフル再計算の方が速いが、\n傾きが急（$O(N^3)$）",
         ha="left", va="center", color="#E41A1C", size=7.2)
    ax.set_ylim(0.0035, 60)
    fig.tight_layout()
    save(fig, "fig5_practical_extensions_v2")


# ----------------------------------------------------------------------------
# 図4: 正定値領域
# ----------------------------------------------------------------------------
def fig4() -> None:
    rho12, rho13 = 0.5, -0.2
    g = np.linspace(-1.0, 1.0, 1001)
    half = np.sqrt(np.maximum(0.0, (1.0 - g**2) * (1.0 - rho13**2)))
    upper, lower = g * rho13 + half, g * rho13 - half
    r23_max = rho12 * rho13 + np.sqrt((1 - rho12**2) * (1 - rho13**2))

    def detP(r23):
        return 1 - rho12**2 - rho13**2 - r23**2 + 2 * rho12 * rho13 * r23

    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.fill_between(g, lower, upper, color="#CFE8F3", alpha=0.75, label="正定値領域 $\\det P > 0$")
    ax.plot(g, upper, color="#1F77B4", lw=1.6, label="特異境界 $\\det P = 0$（半正定値）")
    ax.plot(g, lower, color="#1F77B4", lw=1.6)
    ax.axvline(rho12, color="gray", ls=":", lw=1.1)
    ax.scatter([0.5], [0.3], color="#2CA02C", s=58, zorder=5, label="スライド ($\\rho_{23}=0.30$)")
    ax.scatter([0.5], [0.7], color="#D95F02", s=58, zorder=5, label="配布R ($\\rho_{23}=0.70$)")
    ax.scatter([0.5], [0.8], color="#E41A1C", marker="X", s=72, zorder=6, label="破綻例 ($\\rho_{23}=0.80$)")
    ax.scatter([0.5], [r23_max], color="#1F77B4", s=16, zorder=6)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$\\rho_{12}$")
    ax.set_ylabel("$\\rho_{23}$")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    arrow(ax, f"十分内側\n（$\\det P={detP(0.3):.2f}$）", (0.5, 0.3), (0.12, 0.12), color="#2CA02C", size=7.0, ha="center")
    arrow(ax, f"上限 {r23_max:.4f} の直前\n（$\\det P={detP(0.7):.2f}$）", (0.5, 0.7), (0.05, 0.52), color="#D95F02",
          size=7.0, ha="center")
    arrow(ax, f"領域の外\n$\\det P={detP(0.8):.2f}$\n→ chol() 失敗", (0.5, 0.8), (0.80, 0.86), color="#E41A1C",
          size=7.0, ha="center")
    note(ax, -0.99, 0.99, "各 $\\rho$ が $[-1,1]$ 内でも\n楕円の外は\n相関行列にならない", ha="left", va="top", size=6.8)
    fig.tight_layout()
    save(fig, "fig4_covariance_conditions_v2")


def main() -> None:
    s1.configure_japanese_font()
    s2 = json.loads((OUT_DIR / "step2_summary.json").read_text(encoding="utf-8"))
    sp = json.loads((OUT_DIR / "step2_practical_summary.json").read_text(encoding="utf-8"))
    acf = json.loads((OUT_DIR / "step2_mh_acf.json").read_text(encoding="utf-8"))
    for lbl, v in s2["mh_lag1_acf"].items():
        assert abs(acf["mh"][lbl][1] - v) < 1e-12
    fig1()
    fig2(s2, acf)
    fig3(sp)
    fig4()


if __name__ == "__main__":
    main()
