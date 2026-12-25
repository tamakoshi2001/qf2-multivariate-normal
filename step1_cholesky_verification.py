#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第2回課題
設問1検証スクリプト：コレスキー分解による多変量正規乱数生成の理論検証と可視化

1. スライドp.3 (rho_23 = 0.3) と配布コード MVN_random.r (rho_23 = 0.7) のコレスキー因子比較
2. 解析的3変量コレスキー分解公式と数値計算の一致確認
3. 球面標準正規分布 N(0, I) から楕円多変量正規分布 N(mu, Sigma) への線形変換の幾何的可視化
4. モンテカルロ標本数 n に対する O(n^{-1/2}) 収束検証およびマハラノビス距離二乗の χ^2_3 適合度検証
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
from matplotlib.patches import Ellipse
import numpy as np
from scipy import stats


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
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })
    return chosen


def analytical_cholesky_3d(sigmas: np.ndarray, rho12: float, rho13: float, rho23: float) -> np.ndarray:
    """3変量共分散行列の下三角コレスキー因子 L を解析公式から計算する。"""
    s1, s2, s3 = sigmas
    det_rho_12 = 1.0 - rho12 ** 2
    det_rho = 1.0 - rho12 ** 2 - rho13 ** 2 - rho23 ** 2 + 2.0 * rho12 * rho13 * rho23
    L_rho = np.array([
        [1.0, 0.0, 0.0],
        [rho12, np.sqrt(det_rho_12), 0.0],
        [rho13, (rho23 - rho12 * rho13) / np.sqrt(det_rho_12), np.sqrt(det_rho / det_rho_12)],
    ])
    return np.diag(sigmas) @ L_rho


def add_cov_ellipse(ax: plt.Axes, mean: np.ndarray, cov2d: np.ndarray, conf: float = 0.95, **kwargs) -> None:
    """2変量正規分布の等確率楕円を描画する。"""
    chi2_val = stats.chi2.ppf(conf, df=2)
    vals, vecs = np.linalg.eigh(cov2d)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2.0 * np.sqrt(chi2_val * vals)
    ell = Ellipse(xy=mean, width=width, height=height, angle=theta, fill=False, **kwargs)
    ax.add_patch(ell)


def main() -> None:
    configure_japanese_font()
    rng = np.random.default_rng(202602)

    mu = np.zeros(3)
    sigmas = np.array([0.10, 0.02, 0.05])
    D = np.diag(sigmas)

    rho_slide = np.array([
        [1.0, 0.5, -0.2],
        [0.5, 1.0, 0.3],
        [-0.2, 0.3, 1.0],
    ])
    rho_code = np.array([
        [1.0, 0.5, -0.2],
        [0.5, 1.0, 0.7],
        [-0.2, 0.7, 1.0],
    ])

    Sigma_slide = D @ rho_slide @ D
    Sigma_code = D @ rho_code @ D

    L_slide = np.linalg.cholesky(Sigma_slide)
    L_code = np.linalg.cholesky(Sigma_code)
    L_code_analytic = analytical_cholesky_3d(sigmas, 0.5, -0.2, 0.7)
    L_slide_analytic = analytical_cholesky_3d(sigmas, 0.5, -0.2, 0.3)

    assert np.allclose(L_code, L_code_analytic, atol=1e-15)
    assert np.allclose(L_slide, L_slide_analytic, atol=1e-15)

    # n = 10,000 サンプル生成 (MVN_random.r と同条件)
    n_demo = 10_000
    Z_demo = rng.standard_normal((n_demo, 3))
    X_code = mu + Z_demo @ L_code.T

    cov_hat = np.cov(X_code, rowvar=False, ddof=1)
    cor_hat = np.corrcoef(X_code, rowvar=False)

    # マハラノビス距離二乗 d_M^2 = (x - mu)^T Sigma^{-1} (x - mu)
    Sigma_code_inv = np.linalg.inv(Sigma_code)
    d2_code = np.einsum("ni,ij,nj->n", X_code - mu, Sigma_code_inv, X_code - mu)
    ks_stat, ks_pval = stats.kstest(d2_code, "chi2", args=(3,))

    # ------------------------------------------------------------------
    # 図1: コレスキー変換の幾何学的構造と3資産ペアプロット
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.4))

    # (a) 標準正規乱数空間 (z1, z2)
    ax = axes[0, 0]
    idx_sub = slice(0, 1500)
    ax.scatter(Z_demo[idx_sub, 0], Z_demo[idx_sub, 1], s=7, alpha=0.30, color="#4C78A8", label="乱数点 $(z_1, z_2)$")
    add_cov_ellipse(ax, np.zeros(2), np.eye(2), conf=0.50, color="#1B365D", lw=1.3, ls="--", label="50% 等確率円")
    add_cov_ellipse(ax, np.zeros(2), np.eye(2), conf=0.95, color="#D95F02", lw=1.6, label="95% 等確率円")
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

    # (b) コレスキー変換後の (x1, x2) 空間（基底ベクトルの写像を表示）
    ax = axes[0, 1]
    ax.scatter(X_code[idx_sub, 0], X_code[idx_sub, 1], s=7, alpha=0.30, color="#4C78A8", label="変換後 $(x_1, x_2)$")
    add_cov_ellipse(ax, np.zeros(2), Sigma_code[:2, :2], conf=0.50, color="#1B365D", lw=1.3, ls="--", label="50% 等確率楕円")
    add_cov_ellipse(ax, np.zeros(2), Sigma_code[:2, :2], conf=0.95, color="#D95F02", lw=1.6, label="95% 等確率楕円")
    v1 = 2.0 * L_code[:2, 0]  # 2 * (sigma1, sigma2 * rho12)
    v2 = 2.0 * L_code[:2, 1]  # 2 * (0, sigma2 * sqrt(1 - rho12^2))
    ax.annotate("", xy=v1, xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#E41A1C"))
    ax.annotate("", xy=v2, xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2CA02C"))
    txt_box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.80)
    ax.text(v1[0] * 0.50, v1[1] - 0.013, "$2L\\mathbf{e}_1$ (共通ショック)", color="#E41A1C",
            fontsize=8.3, fontweight="bold", bbox=txt_box)
    ax.text(v2[0] + 0.008, v2[1] * 0.86, "$2L\\mathbf{e}_2$ (固有直交成分)", color="#2CA02C",
            fontsize=8.3, fontweight="bold", bbox=txt_box)
    ax.set_xlim(-0.34, 0.34)
    ax.set_ylim(-0.068, 0.068)
    ax.set_xlabel("Asset 1 リターン $x_1$ ($\\sigma_1=0.10$)")
    ax.set_ylabel("Asset 2 リターン $x_2$ ($\\sigma_2=0.02$)")
    ax.set_title("(b) 変換後：Asset 1 vs Asset 2 ($\\rho_{12}=0.50,\\ \\hat{\\rho}_{12}=$" + f"{cor_hat[0,1]:.3f})")
    ax.legend(loc="lower right", frameon=True)

    # (c) Asset 1 vs Asset 3
    ax = axes[1, 0]
    ax.scatter(X_code[idx_sub, 0], X_code[idx_sub, 2], s=7, alpha=0.30, color="#59A14F")
    add_cov_ellipse(ax, np.zeros(2), Sigma_code[np.ix_([0, 2], [0, 2])], conf=0.95, color="#D95F02", lw=1.6, label="理論 95% 楕円")
    ax.set_xlim(-0.34, 0.34)
    ax.set_ylim(-0.17, 0.17)
    ax.set_xlabel("Asset 1 リターン $x_1$ ($\\sigma_1=0.10$)")
    ax.set_ylabel("Asset 3 リターン $x_3$ ($\\sigma_3=0.05$)")
    ax.set_title(f"(c) Asset 1 vs Asset 3 ($\\rho_{{13}}=-0.20,\\ \\hat{{\\rho}}_{{13}}={cor_hat[0,2]:.3f}$)")
    ax.legend(loc="upper right", frameon=True)

    # (d) Asset 2 vs Asset 3 (MVN_random.r の rho_23=0.7 とスライドの rho_23=0.3 の楕円比較)
    ax = axes[1, 1]
    ax.scatter(X_code[idx_sub, 1], X_code[idx_sub, 2], s=7, alpha=0.30, color="#B07AA1", label="MVN_random.r 乱数 ($\\rho_{23}=0.7$)")
    add_cov_ellipse(ax, np.zeros(2), Sigma_code[1:, 1:], conf=0.95, color="#D95F02", lw=1.7, label="95% 楕円 ($\\rho_{23}=0.7$, 配布R)")
    add_cov_ellipse(ax, np.zeros(2), Sigma_slide[1:, 1:], conf=0.95, color="#1F77B4", lw=1.5, ls="--", label="95% 楕円 ($\\rho_{23}=0.3$, スライド)")
    ax.set_xlim(-0.068, 0.068)
    ax.set_ylim(-0.17, 0.17)
    ax.set_xlabel("Asset 2 リターン $x_2$ ($\\sigma_2=0.02$)")
    ax.set_ylabel("Asset 3 リターン $x_3$ ($\\sigma_3=0.05$)")
    ax.set_title(f"(d) Asset 2 vs Asset 3 ($\\rho_{{23}}=0.70,\\ \\hat{{\\rho}}_{{23}}={cor_hat[1,2]:.3f}$)")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_cholesky_mechanism.pdf")
    fig.savefig(OUT_DIR / "fig1_cholesky_mechanism.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 図2: モンテカルロ収束率 O(n^{-1/2}) と マハラノビス距離二乗の χ^2_3 適合
    # ------------------------------------------------------------------
    n_grid = np.array([100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000])
    n_rep = 80
    frob_rel_err = np.zeros((n_rep, len(n_grid)))
    corr_max_err = np.zeros((n_rep, len(n_grid)))
    norm_Sigma = np.linalg.norm(Sigma_code, ord="fro")

    for j, n_cur in enumerate(n_grid):
        for r in range(n_rep):
            Z_cur = rng.standard_normal((n_cur, 3))
            X_cur = Z_cur @ L_code.T
            S_hat = np.cov(X_cur, rowvar=False, ddof=1)
            R_hat = np.corrcoef(X_cur, rowvar=False)
            frob_rel_err[r, j] = np.linalg.norm(S_hat - Sigma_code, ord="fro") / norm_Sigma
            corr_max_err[r, j] = np.max(np.abs(R_hat - rho_code))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))

    # (a) 収束率プロット
    ax = axes[0]
    med_frob = np.median(frob_rel_err, axis=0)
    p10_frob, p90_frob = np.percentile(frob_rel_err, [10, 90], axis=0)
    med_corr = np.median(corr_max_err, axis=0)
    p10_corr, p90_corr = np.percentile(corr_max_err, [10, 90], axis=0)

    ax.loglog(n_grid, med_frob, "o-", color="#1F77B4", lw=1.8, label="相対共分散誤差 $\\|\\hat{\\Sigma}_n-\\Sigma\\|_F/\\|\\Sigma\\|_F$")
    ax.fill_between(n_grid, p10_frob, p90_frob, color="#1F77B4", alpha=0.18)
    ax.loglog(n_grid, med_corr, "s-", color="#D95F02", lw=1.8, label="最大相関誤差 $\\max_{i,j}|\\hat{\\rho}_{ij}-\\rho_{ij}|$")
    ax.fill_between(n_grid, p10_corr, p90_corr, color="#D95F02", alpha=0.18)

    ref_line = med_frob[0] * np.sqrt(n_grid[0] / n_grid)
    ax.loglog(n_grid, ref_line, "k--", lw=1.2, label="理論傾き $O(n^{-1/2})$")
    ax.axvline(10_000, color="gray", ls=":", lw=1.1, label="配布R設定 ($n=10^4$)")
    ax.set_xlabel("試行回数（サンプル数）$n$")
    ax.set_ylabel("推定誤差（中央値および10–90%区間）")
    ax.set_title("(a) 標本共分散・標本相関の収束速度検証（80試行）")
    ax.legend(loc="upper right", frameon=True)

    # (b) マハラノビス距離二乗の χ^2_3 Q-Q プロット
    ax = axes[1]
    probs = (np.arange(1, n_demo + 1) - 0.5) / n_demo
    theo_q = stats.chi2.ppf(probs, df=3)
    emp_q = np.sort(d2_code)
    ax.scatter(theo_q, emp_q, s=6, alpha=0.45, color="#2CA02C", label=f"乱数標本 ($n={n_demo:,}$)")
    max_q = max(theo_q[-1], emp_q[-1]) * 1.03
    ax.plot([0, max_q], [0, max_q], "r--", lw=1.5, label="理論一致線 $y=x$ ($\\chi^2_3$)")
    ax.set_xlim(0, max_q)
    ax.set_ylim(0, max_q)
    ax.set_xlabel("理論分位点 $\\chi^2_3$")
    ax.set_ylabel("標本マハラノビス距離二乗 $(\\mathbf{x}-\\boldsymbol{\\mu})^{\\mathsf{T}}\\Sigma^{-1}(\\mathbf{x}-\\boldsymbol{\\mu})$")
    ax.set_title(f"(b) 同時正規性の検証：マハラノビス距離 Q-Q (KS $p={ks_pval:.3f}$)")
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_mc_convergence_and_normality.pdf")
    fig.savefig(OUT_DIR / "fig2_mc_convergence_and_normality.png")
    plt.close(fig)

    summary = {
        "slide_p3": {
            "det_rho": float(np.linalg.det(rho_slide)),
            "Sigma": Sigma_slide.tolist(),
            "L": L_slide.tolist(),
            "L_rho": (np.linalg.inv(D) @ L_slide).tolist(),
        },
        "code_r": {
            "det_rho": float(np.linalg.det(rho_code)),
            "Sigma": Sigma_code.tolist(),
            "L": L_code.tolist(),
            "L_rho": (np.linalg.inv(D) @ L_code).tolist(),
            "n_demo": n_demo,
            "sample_cov": cov_hat.tolist(),
            "sample_cor": cor_hat.tolist(),
            "frob_rel_err_n10000_median": float(med_frob[n_grid == 10_000][0]),
            "corr_max_err_n10000_median": float(med_corr[n_grid == 10_000][0]),
            "mahalanobis_ks_stat": float(ks_stat),
            "mahalanobis_ks_pval": float(ks_pval),
        },
    }
    (OUT_DIR / "step1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
