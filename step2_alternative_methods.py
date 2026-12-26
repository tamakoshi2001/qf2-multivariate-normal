#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第2回課題
設問2検証スクリプト：多変量正規乱数の代替生成手法の比較検証と可視化

比較対象:
1. コレスキー分解 (Cholesky: Sigma = L L^T)
2. 固有値分解 / 主成分法 (EVD: Sigma = Q Lambda Q^T, A = Q Lambda^{1/2})
3. 対称平方根行列 (Symmetric Square Root: A = Q Lambda^{1/2} Q^T)
4. 特異値分解 (SVD: Sigma = U S V^T, A = U S^{1/2})
5. 条件付き正規分布の連鎖 (Sequential Conditional Sampling)
6. ファクターモデル構造による直接生成 (Sigma = B Omega_F B^T + Delta)
7. メトロポリス・ヘイスティングス法 (Random-Walk MH: q(u'|u) = N(u, I) + 受容確率) の自己相関特性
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
from matplotlib.patches import Ellipse
import numpy as np
from scipy import linalg, stats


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
        "legend.fontsize": 8.2,
    })
    return chosen


def add_cov_ellipse(ax: plt.Axes, mean: np.ndarray, cov2d: np.ndarray, conf: float = 0.95, **kwargs) -> None:
    chi2_val = stats.chi2.ppf(conf, df=2)
    vals, vecs = np.linalg.eigh(cov2d)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2.0 * np.sqrt(chi2_val * vals)
    ell = Ellipse(xy=mean, width=width, height=height, angle=theta, fill=False, **kwargs)
    ax.add_patch(ell)


def sequential_conditional_mvn(rng: np.random.Generator, mu: np.ndarray, Sigma: np.ndarray, n: int) -> np.ndarray:
    """条件付き分布 p(x_1) p(x_2|x_1) ... p(x_N|x_{1:N-1}) に基づく逐次サンプリング。

    式どおりに毎回連立方程式を解くため計算量は O(N^4)。レポートの表1の N^3/3 は、
    コレスキー因子 L を1回求めて再利用する場合の値である。
    """
    N = len(mu)
    X = np.zeros((n, N))
    X[:, 0] = rng.normal(mu[0], np.sqrt(Sigma[0, 0]), size=n)
    for k in range(1, N):
        S_11 = Sigma[:k, :k]
        S_k1 = Sigma[k, :k]
        reg_coef = np.linalg.solve(S_11, S_k1)  # Sigma_{1:k-1}^{-1} Sigma_{1:k-1, k}
        cond_var = Sigma[k, k] - S_k1 @ reg_coef
        cond_mean = mu[k] + (X[:, :k] - mu[:k]) @ reg_coef
        X[:, k] = cond_mean + np.sqrt(max(cond_var, 0.0)) * rng.standard_normal(n)
    return X


def metropolis_mvn(
    rng: np.random.Generator,
    mu: np.ndarray,
    Sigma: np.ndarray,
    n_steps: int,
    burn_in: int = 1000,
) -> tuple[np.ndarray, float]:
    """
    前ステップ u を平均・単位行列を共分散とする提案分布 q(u'|u) = N_N(u, I_N)
    （すなわち u' = u + z, z ~ N_N(0, I_N)）を用いたメトロポリス・ヘイスティングス法。
    相関行列 P = D^{-1} Sigma D^{-1} を持つ標準化変数 u ~ N_N(0, P) を生成し、x = mu + D u で変換する。
    対称性 q(u'|u) = q(u|u') より受容確率は:
      alpha(u, u') = min(1, pi(u') / pi(u)) = min(1, exp(-0.5 u'^T P^{-1} u' + 0.5 u^T P^{-1} u))
    """
    N = len(mu)
    sigmas = np.sqrt(np.diag(Sigma))
    inv_sigmas = 1.0 / sigmas
    P = (Sigma * inv_sigmas[:, None]) * inv_sigmas[None, :]
    P_inv = np.linalg.inv(P)

    u = np.zeros(N)
    quad_curr = float(u @ P_inv @ u)

    total = n_steps + burn_in
    chain_u = np.zeros((total, N))
    n_accept = 0

    for t in range(total):
        u_prop = u + rng.standard_normal(N)  # q(u'|u) = N_N(u, I_N)
        quad_prop = float(u_prop @ P_inv @ u_prop)
        log_alpha = -0.5 * (quad_prop - quad_curr)
        if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
            u = u_prop
            quad_curr = quad_prop
            if t >= burn_in:
                n_accept += 1
        chain_u[t] = u

    acc_rate = n_accept / float(n_steps)
    samples_x = mu + chain_u[burn_in:] * sigmas
    return samples_x, acc_rate


def autocorr(x: np.ndarray, max_lag: int = 25) -> np.ndarray:
    x_c = x - np.mean(x)
    var = np.dot(x_c, x_c)
    acf = np.ones(max_lag + 1)
    for lag in range(1, max_lag + 1):
        acf[lag] = np.dot(x_c[:-lag], x_c[lag:]) / var
    return acf


def main() -> None:
    configure_japanese_font()
    rng = np.random.default_rng(202602)

    mu = np.zeros(3)
    sigmas = np.array([0.10, 0.02, 0.05])
    Rho_code = np.array([
        [1.0, 0.5, -0.2],
        [0.5, 1.0, 0.7],
        [-0.2, 0.7, 1.0],
    ])
    Sigma = np.diag(sigmas) @ Rho_code @ np.diag(sigmas)

    # 各種平方根因子 A (A A^T = Sigma)
    A_chol = np.linalg.cholesky(Sigma)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    A_evd = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0)))
    A_sym = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T
    U_svd, s_svd, _ = np.linalg.svd(Sigma)
    A_svd = U_svd @ np.diag(np.sqrt(np.maximum(s_svd, 0.0)))

    # 精度検証 (n = 50,000)
    n_test = 50_000
    Z_test = rng.standard_normal((n_test, 3))
    mh_samples, mh_acc_main = metropolis_mvn(rng, mu, Sigma, n_test, burn_in=2000)
    methods_samples = {
        "Cholesky": Z_test @ A_chol.T,
        "EVD (PCA)": Z_test @ A_evd.T,
        "SymSqrt": Z_test @ A_sym.T,
        "SVD": Z_test @ A_svd.T,
        "Sequential": sequential_conditional_mvn(rng, mu, Sigma, n_test),
        "MCMC (MH)": mh_samples,
    }

    accuracy_table = {}
    norm_S = np.linalg.norm(Sigma, ord="fro")
    for name, X_s in methods_samples.items():
        S_hat = np.cov(X_s, rowvar=False, ddof=1)
        R_hat = np.corrcoef(X_s, rowvar=False)
        accuracy_table[name] = {
            "rel_cov_err": float(np.linalg.norm(S_hat - Sigma, ord="fro") / norm_S),
            "max_cor_err": float(np.max(np.abs(R_hat - Rho_code))),
        }

    # ------------------------------------------------------------------
    # 計算時間スケーリング比較 (N = 20 .. 1200, K=5 ファクターモデル構造を含む)
    # ------------------------------------------------------------------
    dims = [20, 50, 100, 250, 500, 800, 1200]
    K_fac = 5
    n_sim_bench = 5_000
    timings = {k: [] for k in ["Cholesky", "EVD (eigh)", "SVD", "Factor (K=5)"]}

    for N_dim in dims:
        B = rng.normal(0.0, 0.3, size=(N_dim, K_fac))
        Omega_F = np.eye(K_fac) * 0.04
        delta_var = rng.uniform(0.01, 0.05, size=N_dim)
        Sigma_N = B @ Omega_F @ B.T + np.diag(delta_var)

        n_trials = 5 if N_dim <= 500 else 3

        # Cholesky (分解 + 乱数行列積)
        t_list = []
        for _ in range(n_trials):
            Z_b = rng.standard_normal((n_sim_bench, N_dim))
            t0 = time.perf_counter()
            L_b = linalg.cholesky(Sigma_N, lower=True, check_finite=False)
            _ = Z_b @ L_b.T
            t_list.append((time.perf_counter() - t0) * 1000.0)
        timings["Cholesky"].append(float(np.median(t_list)))

        # EVD
        t_list = []
        for _ in range(n_trials):
            Z_b = rng.standard_normal((n_sim_bench, N_dim))
            t0 = time.perf_counter()
            w_b, Q_b = linalg.eigh(Sigma_N, check_finite=False)
            A_b = Q_b * np.sqrt(np.maximum(w_b, 0.0))
            _ = Z_b @ A_b.T
            t_list.append((time.perf_counter() - t0) * 1000.0)
        timings["EVD (eigh)"].append(float(np.median(t_list)))

        # SVD
        t_list = []
        for _ in range(n_trials):
            Z_b = rng.standard_normal((n_sim_bench, N_dim))
            t0 = time.perf_counter()
            U_b, s_b, _ = linalg.svd(Sigma_N, check_finite=False)
            A_b = U_b * np.sqrt(np.maximum(s_b, 0.0))
            _ = Z_b @ A_b.T
            t_list.append((time.perf_counter() - t0) * 1000.0)
        timings["SVD"].append(float(np.median(t_list)))

        # Factor direct generation: X = Z_F L_F^T B^T + eps * sqrt(delta)
        t_list = []
        for _ in range(n_trials):
            Z_f = rng.standard_normal((n_sim_bench, K_fac))
            eps_b = rng.standard_normal((n_sim_bench, N_dim))
            t0 = time.perf_counter()
            L_f = linalg.cholesky(Omega_F, lower=True, check_finite=False)
            _ = (Z_f @ L_f.T) @ B.T + eps_b * np.sqrt(delta_var)
            t_list.append((time.perf_counter() - t0) * 1000.0)
        timings["Factor (K=5)"].append(float(np.median(t_list)))

    # ------------------------------------------------------------------
    # メトロポリス・ヘイスティングス法 (MH法) の自己相関・受容率比較 (rho_23 = 0.3 vs 0.7 vs 0.745)
    # ------------------------------------------------------------------
    acf_cases = {}
    acc_rates = {}
    for label, r23 in [("スライド ($\\rho_{23}=0.30$)", 0.30),
                       ("配布R ($\\rho_{23}=0.70$)", 0.70),
                       ("強相関境界近傍 ($\\rho_{23}=0.745$)", 0.745)]:
        R_tmp = np.array([[1.0, 0.5, -0.2], [0.5, 1.0, r23], [-0.2, r23, 1.0]])
        S_tmp = np.diag(sigmas) @ R_tmp @ np.diag(sigmas)
        ch_tmp, acc_tmp = metropolis_mvn(rng, mu, S_tmp, n_steps=25_000, burn_in=2000)
        acf_cases[label] = autocorr(ch_tmp[:, 2], max_lag=25)
        acc_rates[label] = acc_tmp

    acf_direct = autocorr(methods_samples["Cholesky"][:25_000, 2], max_lag=25)

    # ------------------------------------------------------------------
    # 図3: (a) 平方根行列 A の幾何学的違い (2変量断面) / (b) 計算量比較 / (c) MCMC自己相関
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # (a) 2資産断面 Sigma_2d = [[0.01, 0.0035], [0.0035, 0.0025]] (視覚的に軸の差が明瞭な等スケールに近い相関例: s1=0.10, s2=0.08, rho=0.75)
    ax = axes[0]
    S2 = np.array([[0.10**2, 0.10 * 0.08 * 0.75], [0.10 * 0.08 * 0.75, 0.08**2]])
    L2 = np.linalg.cholesky(S2)
    w2, Q2 = np.linalg.eigh(S2)
    ord2 = w2.argsort()[::-1]
    w2, Q2 = w2[ord2], Q2[:, ord2]
    # 符号を第1象限側に揃える
    if Q2[0, 0] < 0:
        Q2[:, 0] *= -1
    if Q2[1, 1] < 0:
        Q2[:, 1] *= -1
    E2 = Q2 @ np.diag(np.sqrt(w2))
    Sym2 = Q2 @ np.diag(np.sqrt(w2)) @ Q2.T

    add_cov_ellipse(ax, np.zeros(2), S2, conf=0.95, color="#333333", lw=1.6, ls="-", label="共通の95%等確率楕円")
    scale_c = np.sqrt(stats.chi2.ppf(0.95, df=2))
    for mat, col, ls_arrow, lbl in [
        (L2, "#1F77B4", "-", "コレスキー $L$"),
        (E2, "#D95F02", "--", "固有値分解 $Q\\Lambda^{1/2}$"),
        (Sym2, "#2CA02C", ":", "対称平方根 $\\Sigma^{1/2}$"),
    ]:
        for k_ax in range(2):
            vec = scale_c * mat[:, k_ax]
            ax.plot([0, vec[0]], [0, vec[1]], color=col, ls=ls_arrow, lw=2.0,
                    label=lbl if k_ax == 0 else None)
            ax.scatter([vec[0]], [vec[1]], color=col, s=28, zorder=5)

    ax.set_xlim(-0.27, 0.27)
    ax.set_ylim(-0.22, 0.22)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Asset A リターン ($\sigma_A=0.10$)")
    ax.set_ylabel(r"Asset B リターン ($\sigma_B=0.08$)")
    ax.set_title("(a) 異なる分解因子 $A$ が写す基底軸\n（$\\rho=0.75$、分布楕円はすべて同一）")
    ax.legend(loc="lower right", frameon=True)

    # (b) 資産数 N に対する実行時間スケーリング（一般の共分散行列分解3手法）
    ax = axes[1]
    markers = {"Cholesky": "o-", "EVD (eigh)": "s-", "SVD": "^-"}
    colors = {"Cholesky": "#1F77B4", "EVD (eigh)": "#D95F02", "SVD": "#E41A1C"}
    for k_name in ["Cholesky", "EVD (eigh)", "SVD"]:
        ax.loglog(dims, timings[k_name], markers[k_name], color=colors[k_name], lw=1.8, label=k_name)
    ax.set_xlabel("資産数（次元）$N$")
    ax.set_ylabel(f"実行時間 [ms]（分解＋{n_sim_bench:,}乱数生成）")
    ax.set_title("(b) 行列分解手法ごとの計算時間比較")
    ax.legend(loc="upper left", frameon=True)

    # (c) MCMC (MH法) の自己相関関数 (ACF)
    ax = axes[2]
    lags = np.arange(26)
    ax.plot(lags, acf_direct, "o-", color="#1F77B4", lw=1.6, markersize=4, label="直接法（コレスキー等）")
    palette_acf = ["#2CA02C", "#D95F02", "#E41A1C"]
    for (lbl, acf_vals), col in zip(acf_cases.items(), palette_acf):
        ax.plot(lags, acf_vals, "s--", color=col, lw=1.6, markersize=3.5, label=f"MH法: {lbl}")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_ylim(-0.05, 1.34)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("ラグ $k$")
    ax.set_ylabel("標本自己相関 $\\mathrm{ACF}(k)$（Asset 3）")
    ax.set_title("(c) 直接法とMCMC（MH法）の系列相関")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_methods_comparison.pdf")
    fig.savefig(OUT_DIR / "fig3_methods_comparison.png")
    plt.close(fig)

    summary = {
        "accuracy_n50000": accuracy_table,
        "mh_acceptance_rate_main": mh_acc_main,
        "mh_acceptance_rates": acc_rates,
        "dims": dims,
        "timings_ms": timings,
        "mh_lag1_acf": {k: float(v[1]) for k, v in acf_cases.items()},
    }
    (OUT_DIR / "step2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
