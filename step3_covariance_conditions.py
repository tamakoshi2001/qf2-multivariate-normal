#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第2回課題
設問3検証スクリプト：共分散行列の構造に求められる条件・破綻メカニズム・正則化手法の検証

1. 3変量相関行列の正定値領域（Elliptope断面）と MVN_random.r の位置づけ
2. rho_23 変化に対する行列式 det(P)・最小固有値・コレスキー因子 L_33 の挙動
3. 実務における破綻ケース検証:
   (i) ストレス相関書き換え (rho_23 = 0.80) と Higham 交互射影 / 固有値クリッピング修復
   (ii) 欠損値下のペアワイズ相関による負固有値の発生
   (iii) 小標本高次元 (N = 50 > T = 30) のランク落ちと縮小推定 (Shrinkage) による正定値回復
"""

from __future__ import annotations

import json
import os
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
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.0,
    })
    return chosen


def nearest_correlation_higham(A: np.ndarray, eps_eig: float = 1e-4, max_iter: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Higham (2002) の交互射影アルゴリズム で、最小固有値を eps_eig 以上に保った最近傍の相関行列を求める。"""
    Y = A.copy()
    dS = np.zeros_like(A)
    for _ in range(max_iter):
        R = Y - dS
        w, Q = np.linalg.eigh((R + R.T) * 0.5)
        X = (Q * np.maximum(w, eps_eig)) @ Q.T
        dS = X - R
        Y = X.copy()
        np.fill_diagonal(Y, 1.0)
        if np.linalg.norm(Y - X, ord="fro") < tol:
            break
    # 最終的に対角1かつ厳密正定値を保証
    w, Q = np.linalg.eigh((Y + Y.T) * 0.5)
    if np.min(w) < eps_eig:
        Y = (Q * np.maximum(w, eps_eig)) @ Q.T
        d_inv = 1.0 / np.sqrt(np.diag(Y))
        Y = np.diag(d_inv) @ Y @ np.diag(d_inv)
    return Y


def pairwise_corr_with_missing(X_masked: np.ndarray) -> np.ndarray:
    """欠損を含む行列からペアごとの共通観測のみで標本相関行列を構成する。"""
    N = X_masked.shape[1]
    P_pw = np.eye(N)
    for i in range(N):
        for j in range(i + 1, N):
            valid = ~np.isnan(X_masked[:, i]) & ~np.isnan(X_masked[:, j])
            c = np.corrcoef(X_masked[valid, i], X_masked[valid, j])[0, 1]
            P_pw[i, j] = P_pw[j, i] = c
    return P_pw


def main() -> None:
    configure_japanese_font()
    rng = np.random.default_rng(202602)

    sigmas = np.array([0.10, 0.02, 0.05])
    D = np.diag(sigmas)
    rho12_fix = 0.5
    rho13_fix = -0.2

    r23_min = rho12_fix * rho13_fix - np.sqrt((1.0 - rho12_fix**2) * (1.0 - rho13_fix**2))
    r23_max = rho12_fix * rho13_fix + np.sqrt((1.0 - rho12_fix**2) * (1.0 - rho13_fix**2))

    # 破綻行列 (rho23 = 0.80) と Higham 最近傍正定値相関修復
    Rho_bad = np.array([
        [1.0, 0.5, -0.2],
        [0.5, 1.0, 0.8],
        [-0.2, 0.8, 1.0],
    ])
    Rho_repaired = nearest_correlation_higham(Rho_bad, eps_eig=1e-3)

    # 欠損ペアワイズ相関による非半正定値発生シミュレーション（上場時期の違い・欠損を想定）
    T_miss, N_miss = 24, 10
    L_true_miss = np.linalg.cholesky(0.80 * np.ones((N_miss, N_miss)) + 0.20 * np.eye(N_miss))
    X_full = rng.standard_normal((T_miss, N_miss)) @ L_true_miss.T
    mask = rng.random((T_miss, N_miss)) < 0.40
    X_masked = X_full.copy()
    X_masked[mask] = np.nan
    P_pairwise = pairwise_corr_with_missing(X_masked)
    min_eig_pairwise = float(np.min(np.linalg.eigvalsh(P_pairwise)))

    # 小標本高次元 (N = 50, T = 30) におけるランク落ちと縮小推定 (Shrinkage)
    N_hd, T_hd = 50, 30
    K_hd = 3
    B_hd = rng.normal(0.15, 0.25, size=(N_hd, K_hd))
    Sigma_true_hd = B_hd @ B_hd.T + np.diag(rng.uniform(0.02, 0.06, size=N_hd))
    L_hd = np.linalg.cholesky(Sigma_true_hd)
    Y_hd = rng.standard_normal((T_hd, N_hd)) @ L_hd.T
    S_sample_hd = np.cov(Y_hd, rowvar=False, ddof=1)

    # 定数分散ターゲットへの縮小推定: S_shr = (1 - alpha) S_sample + alpha * mu_tr * I
    mu_tr = np.trace(S_sample_hd) / N_hd
    alpha_shr = 0.20
    S_shrink_hd = (1.0 - alpha_shr) * S_sample_hd + alpha_shr * mu_tr * np.eye(N_hd)

    eig_true_hd = np.sort(np.linalg.eigvalsh(Sigma_true_hd))[::-1]
    eig_samp_hd = np.sort(np.linalg.eigvalsh(S_sample_hd))[::-1]
    eig_shrk_hd = np.sort(np.linalg.eigvalsh(S_shrink_hd))[::-1]

    # ------------------------------------------------------------------
    # 図4: (a) 正定値許容領域 / (b) rho_23 と固有値・L_33（主軸2パネル構成）
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3))

    # (a) rho_13 = -0.2 固定断面における (rho_12, rho_23) の正定値楕円領域
    ax = axes[0]
    grid_12 = np.linspace(-1.0, 1.0, 1001)
    upper_23 = grid_12 * rho13_fix + np.sqrt(np.maximum(0.0, (1.0 - grid_12**2) * (1.0 - rho13_fix**2)))
    lower_23 = grid_12 * rho13_fix - np.sqrt(np.maximum(0.0, (1.0 - grid_12**2) * (1.0 - rho13_fix**2)))

    ax.fill_between(grid_12, lower_23, upper_23, color="#CFE8F3", alpha=0.75, label="正定値領域 $\\det P > 0$")
    ax.plot(grid_12, upper_23, color="#1F77B4", lw=1.6, label="特異境界 $\\det P = 0$（半正定値）")
    ax.plot(grid_12, lower_23, color="#1F77B4", lw=1.6)
    ax.axvline(rho12_fix, color="gray", ls=":", lw=1.1)

    ax.scatter([0.5], [0.3], color="#2CA02C", s=58, zorder=5, label="スライド ($\\rho_{23}=0.30$)")
    ax.scatter([0.5], [0.7], color="#D95F02", s=58, zorder=5, label="配布R ($\\rho_{23}=0.70$)")
    ax.scatter([0.5], [0.8], color="#E41A1C", marker="X", s=72, zorder=6, label="破綻例 ($\\rho_{23}=0.80$)")

    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$\\rho_{12}$")
    ax.set_ylabel("$\\rho_{23}$")
    ax.set_title("(a) 相関行列の正定値領域 ($\\rho_{13}=-0.2$ 固定)")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    # (b) rho_12=0.5, rho_13=-0.2 下で rho_23 を動かしたときの det(P), lambda_min(P), L_33/sigma_3
    ax = axes[1]
    r23_grid = np.sort(np.unique(np.concatenate([np.linspace(-1.0, 1.0, 601), [r23_min, r23_max]])))
    det_vals = 1.0 - rho12_fix**2 - rho13_fix**2 - r23_grid**2 + 2.0 * rho12_fix * rho13_fix * r23_grid
    lmin_vals = np.array([
        np.min(np.linalg.eigvalsh([[1.0, rho12_fix, rho13_fix],
                                   [rho12_fix, 1.0, r],
                                   [rho13_fix, r, 1.0]]))
        for r in r23_grid
    ])
    l33_norm = np.where(det_vals >= -1e-14, np.sqrt(np.maximum(det_vals, 0.0) / (1.0 - rho12_fix**2)), np.nan)

    ax.plot(r23_grid, det_vals, color="#1F77B4", lw=1.8, label="行列式 $\\det P$")
    ax.plot(r23_grid, lmin_vals, color="#D95F02", lw=1.7, ls="--", label="最小固有値 $\\lambda_{\\min}(P)$")
    ax.plot(r23_grid, l33_norm, color="#2CA02C", lw=1.8, label="正規化コレスキー対角 $L_{33}/\\sigma_3$")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.axvspan(r23_max, 1.0, color="#FADBD8", alpha=0.45, label="非正定値域（分解不能）")
    ax.axvspan(-1.0, r23_min, color="#FADBD8", alpha=0.45)
    ax.axvline(0.70, color="#D95F02", ls=":", lw=1.2)
    ax.text(0.68, 0.62, "配布R\n0.70", color="#B04100", fontsize=8.2, ha="right")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.45, 1.05)
    ax.set_xlabel("$\\rho_{23}$（$\\rho_{12}=0.5,\\ \\rho_{13}=-0.2$ 固定）")
    ax.set_ylabel("指標値")
    ax.set_title("(b) $\\rho_{23}$ に対する正定値指標と $L_{33}$ の消失")
    ax.legend(loc="lower center", frameon=True, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_covariance_conditions.pdf")
    fig.savefig(OUT_DIR / "fig4_covariance_conditions.png")
    plt.close(fig)

    summary = {
        "valid_rho23_interval": [float(r23_min), float(r23_max)],
        "rho_bad_eigs": np.linalg.eigvalsh(Rho_bad).tolist(),
        "rho_repaired": Rho_repaired.tolist(),
        "rho_repaired_eigs": np.linalg.eigvalsh(Rho_repaired).tolist(),
        "frob_dist_repaired": float(np.linalg.norm(Rho_repaired - Rho_bad, ord="fro")),
        "missing_pairwise_min_eig": min_eig_pairwise,
        "high_dim_N50_T30": {
            "num_zero_eigs_sample": int(np.sum(eig_samp_hd < 1e-12)),
            "min_eig_sample": float(np.min(eig_samp_hd)),
            "min_eig_shrink": float(np.min(eig_shrk_hd)),
            "cond_true": float(eig_true_hd[0] / eig_true_hd[-1]),
            "cond_shrink": float(eig_shrk_hd[0] / eig_shrk_hd[-1]),
        },
    }
    (OUT_DIR / "step3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
