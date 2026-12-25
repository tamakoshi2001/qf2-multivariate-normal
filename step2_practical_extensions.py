#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第2回課題
設問2（実務的拡張）検証スクリプト：
1. 主成分（PCA）低ランク打ち切りによる次元削減：保持主成分数 k に対する累積寄与率と共分散近似誤差
2. ローリング・ウィンドウ共分散に対するコレスキー因子の O(N^2) ランク1逐次更新（Update / Downdate）
   および EWMA 逐次更新の計算時間・数値精度検証
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "output_py"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def configure_japanese_font() -> str:
    candidates = [
        "Hiragino Sans",
        "Hiragino Maru Gothic Pro",
        "Hiragino Mincho ProN",
        "YuGothic",
        "Yu Gothic",
        "AppleGothic",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "sans-serif")
    plt.rcParams.update({
        "font.family": chosen,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 240,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9.5,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
    })
    return chosen


def chol_rank1_update(L: np.ndarray, u: np.ndarray) -> np.ndarray:
    """下三角コレスキー因子 L (L L^T = C) に対し C + u u^T の下三角因子を第1列から順に O(N^2) で逐次更新する。"""
    L_out = L.copy()
    x = u.copy()
    n = len(x)
    for k in range(n):
        L_kk = L_out[k, k]
        r = np.hypot(L_kk, x[k])
        c = r / L_kk
        s = x[k] / L_kk
        L_out[k, k] = r
        if k + 1 < n:
            L_out[k + 1:, k] = (L_out[k + 1:, k] + s * x[k + 1:]) / c
            x[k + 1:] = c * x[k + 1:] - s * L_out[k + 1:, k]
    return L_out


def chol_rank1_downdate(L: np.ndarray, v: np.ndarray) -> np.ndarray:
    """下三角コレスキー因子 L (L L^T = C) に対し C - v v^T の下三角因子を第1列から順に O(N^2) で逐次更新する。"""
    L_out = L.copy()
    x = v.copy()
    n = len(x)
    for k in range(n):
        L_kk = L_out[k, k]
        r2 = L_kk * L_kk - x[k] * x[k]
        if r2 <= 0.0:
            raise ValueError("Non-positive definite encountered in downdate.")
        r = np.sqrt(r2)
        c = r / L_kk
        s = x[k] / L_kk
        L_out[k, k] = r
        if k + 1 < n:
            L_out[k + 1:, k] = (L_out[k + 1:, k] - s * x[k + 1:]) / c
            x[k + 1:] = c * x[k + 1:] - s * L_out[k + 1:, k]
    return L_out


def rolling_chol_step(L_prev: np.ndarray, mean_prev: np.ndarray, x_new: np.ndarray, x_old: np.ndarray, W: int):
    """ウィンドウ幅 W の標本共分散のコレスキー因子を1期分 O(N^2) で厳密更新する。"""
    L_C = np.sqrt(W - 1.0) * L_prev
    delta_add = x_new - mean_prev
    mean_tmp = mean_prev + delta_add / (W + 1.0)
    u = np.sqrt(W / (W + 1.0)) * delta_add
    L_C = chol_rank1_update(L_C, u)

    delta_rem = x_old - mean_tmp
    mean_next = mean_tmp - delta_rem / float(W)
    v = np.sqrt((W + 1.0) / float(W)) * delta_rem
    L_C = chol_rank1_downdate(L_C, v)
    return L_C / np.sqrt(W - 1.0), mean_next


def main() -> None:
    configure_japanese_font()
    rng = np.random.default_rng(202602)

    # ------------------------------------------------------------------
    # 実験A: PCA低ランク近似における保持主成分数 k と累積寄与率・共分散近似誤差
    # ------------------------------------------------------------------
    N_pca = 30
    grid_idx = np.linspace(0.0, 1.0, N_pca)
    # 3つの主要共通変動（水準・傾き・曲率）＋緩やかなセクター・固有変動を持つ30資産共分散行列
    f1 = np.ones(N_pca) * 0.12
    f2 = (grid_idx - 0.5) * 0.14
    f3 = ((grid_idx - 0.5) ** 2 - 1.0 / 12.0) * 0.18
    f4 = np.sin(2.0 * np.pi * grid_idx) * 0.03
    f5 = np.cos(2.0 * np.pi * grid_idx) * 0.02
    B_curve = np.column_stack([f1, f2, f3, f4, f5])
    Sigma_pca = B_curve @ B_curve.T + np.diag(rng.uniform(0.012, 0.022, size=N_pca) ** 2)

    eigvals, eigvecs = np.linalg.eigh(Sigma_pca)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    k_axis = np.arange(1, N_pca + 1)
    cum_var_ratio = np.cumsum(eigvals) / np.sum(eigvals)

    # k主成分打ち切り時の共分散行列の相対フロベニウス誤差 ||Sigma - Sigma_k||_F / ||Sigma||_F
    # 直交不変性より ||Sigma - Q_k Lambda_k Q_k^T||_F = sqrt(sum_{j>k} lambda_j^2)
    norm_fro_total = np.sqrt(np.sum(eigvals ** 2))
    rel_fro_err = np.array([
        np.sqrt(np.sum(eigvals[k:] ** 2)) / norm_fro_total for k in k_axis
    ])

    # 実際に k=3 と k=5 で n=50,000 サンプル生成したときの標本共分散誤差も確認
    Z_k5 = rng.standard_normal((50_000, 5))
    A_k3 = eigvecs[:, :3] * np.sqrt(eigvals[:3])
    A_k5 = eigvecs[:, :5] * np.sqrt(eigvals[:5])
    X_k3 = Z_k5[:, :3] @ A_k3.T
    X_k5 = Z_k5 @ A_k5.T
    emp_err_k3 = float(np.linalg.norm(np.cov(X_k3, rowvar=False) - Sigma_pca, "fro") / norm_fro_total)
    emp_err_k5 = float(np.linalg.norm(np.cov(X_k5, rowvar=False) - Sigma_pca, "fro") / norm_fro_total)

    # ------------------------------------------------------------------
    # 実験B: ローリング共分散の逐次更新 (O(N^2) Rank-1 Update/Downdate) vs フル再計算 O(N^3)
    # ------------------------------------------------------------------
    dims_roll = [20, 50, 100, 200, 400, 700, 1000, 1500]
    t_full_chol = []
    t_ewma_rank1 = []
    t_roll_rank1 = []
    max_warm_err_N200 = 0.0
    max_cov_err_N200 = 0.0

    for N_d in dims_roll:
        W_win = max(2 * N_d, 120)
        R_hist = rng.normal(0.0, 0.02, size=(W_win + 5, N_d))
        win0 = R_hist[:W_win]
        mean0 = win0.mean(axis=0)
        S0 = np.cov(win0, rowvar=False, ddof=1)
        L0 = np.linalg.cholesky(S0)
        x_new = R_hist[W_win]
        x_old = R_hist[0]

        if N_d == 200:
            L_warm_check, _ = rolling_chol_step(L0, mean0, x_new, x_old, W_win)
            S_true1 = np.cov(R_hist[1:W_win + 1], rowvar=False, ddof=1)
            L_true1 = np.linalg.cholesky(S_true1)
            max_warm_err_N200 = float(np.max(np.abs(L_warm_check - L_true1)))
            max_cov_err_N200 = float(np.max(np.abs(L_warm_check @ L_warm_check.T - S_true1)))

        n_tr = 7 if N_d <= 200 else 3

        ts = []
        win1 = R_hist[1:W_win + 1]
        for _ in range(n_tr):
            t0 = time.perf_counter()
            S_tmp = np.cov(win1, rowvar=False, ddof=1)
            _ = np.linalg.cholesky(S_tmp)
            ts.append((time.perf_counter() - t0) * 1000.0)
        t_full_chol.append(float(np.median(ts)))

        ts = []
        for _ in range(n_tr):
            t0 = time.perf_counter()
            _ = rolling_chol_step(L0, mean0, x_new, x_old, W_win)
            ts.append((time.perf_counter() - t0) * 1000.0)
        t_roll_rank1.append(float(np.median(ts)))

        lam_ewma = 0.94
        ts = []
        for _ in range(n_tr):
            t0 = time.perf_counter()
            _ = chol_rank1_update(np.sqrt(lam_ewma) * L0, np.sqrt(1.0 - lam_ewma) * x_new)
            ts.append((time.perf_counter() - t0) * 1000.0)
        t_ewma_rank1.append(float(np.median(ts)))

    # ------------------------------------------------------------------
    # 図5 (レポート上は図3): (a) PCA低ランク打ち切りによる累積寄与率と近似誤差 / (b) ローリング更新時間
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    ax1 = axes[0]
    k_show = 15
    l1 = ax1.plot(k_axis[:k_show], cum_var_ratio[:k_show] * 100.0, "o-", color="#1F77B4", lw=1.8,
                  markersize=4.5, label="累積寄与率 $\\sum_{j=1}^k \\lambda_j / \\mathrm{tr}(\\Sigma)$ [%]")
    ax1.set_xlabel("採用する主成分数 $k$（全資産数 $N=30$）")
    ax1.set_ylabel("累積寄与率 [%]", color="#1F77B4")
    ax1.tick_params(axis="y", labelcolor="#1F77B4")
    ax1.set_ylim(75.0, 101.0)
    ax1.set_xticks(np.arange(1, k_show + 1, 2))

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    l2 = ax1_r.plot(k_axis[:k_show], rel_fro_err[:k_show] * 100.0, "s--", color="#D95F02", lw=1.8,
                    markersize=4.5, label="共分散近似誤差 $\\|\\Sigma - \\Sigma_k\\|_F / \\|\\Sigma\\|_F$ [%]")
    ax1_r.set_ylabel("共分散近似誤差 [%]", color="#D95F02")
    ax1_r.tick_params(axis="y", labelcolor="#D95F02")
    ax1_r.set_ylim(0.0, 32.0)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True, fontsize=7.8)
    ax1.set_title("(a) PCA低ランク打ち切りによる次元圧縮効果")

    ax2 = axes[1]
    ax2.loglog(dims_roll, t_full_chol, "o-", color="#E41A1C", lw=1.8, label="毎回フル再計算（標本共分散＋Cholesky）")
    ax2.loglog(dims_roll, t_roll_rank1, "s-", color="#1F77B4", lw=1.8, label="ローリング逐次更新（Update＋Downdate）")
    ax2.loglog(dims_roll, t_ewma_rank1, "^--", color="#2CA02C", lw=1.7, label="EWMA 逐次更新（Rank-1 Updateのみ）")
    ax2.set_xlabel("資産数（次元）$N$")
    ax2.set_ylabel("1期あたりの因子更新時間 [ms]")
    ax2.set_title("(b) 時変共分散の1期更新コスト比較")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_practical_extensions.pdf")
    fig.savefig(OUT_DIR / "fig5_practical_extensions.png")
    plt.close(fig)

    summary = {
        "pca_trunc": {
            "N": N_pca,
            "cum_var_k1_to_5": [float(x) for x in cum_var_ratio[:5]],
            "rel_fro_err_k1_to_5": [float(x) for x in rel_fro_err[:5]],
            "emp_err_k3_n50000": emp_err_k3,
            "emp_err_k5_n50000": emp_err_k5,
        },
        "rolling_update": {
            "dims": dims_roll,
            "t_full_chol_ms": t_full_chol,
            "t_roll_rank1_ms": t_roll_rank1,
            "t_ewma_rank1_ms": t_ewma_rank1,
            "max_warm_err_N200": max_warm_err_N200,
            "max_cov_err_N200": max_cov_err_N200,
        },
    }
    (OUT_DIR / "step2_practical_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
