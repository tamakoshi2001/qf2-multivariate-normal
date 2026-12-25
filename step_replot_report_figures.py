#!/usr/bin/env python3
"""
レポート用の図2・図3・図4を、本文で残すパネルだけで再描画する。

- 図2（fig3_methods_comparison_v2）: (a) 行列分解手法の計算時間, (b) 直接法とMCMCの自己相関
- 図3（fig5_practical_extensions_v2）: ローリング・EWMA共分散の1期更新コスト
- 図4（fig4_covariance_conditions_v2）: rho_13 = -0.2 断面の正定値領域

計算時間は本文の数値と一致させるため、各検証スクリプトが保存した実測値
（output_py/step2_summary.json, output_py/step2_practical_summary.json）をそのまま使い、測り直さない。
MCMCの自己相関は保存されていないため、step2_alternative_methods.main() を同じ乱数シードで
一時ディレクトリへ出力させて再実行し、autocorr() の計算結果を記録して取り出す
（既存の出力ファイルは上書きしない）。取り出した値は output_py/step2_mh_acf.json に保存し、
2回目以降はそれを読む。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import step2_alternative_methods as alt

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "output_py"
ACF_JSON = OUT_DIR / "step2_mh_acf.json"


def load_or_compute_acf() -> dict:
    if ACF_JSON.exists():
        return json.loads(ACF_JSON.read_text(encoding="utf-8"))

    recorded: list[np.ndarray] = []
    original_autocorr = alt.autocorr

    def recording_autocorr(x, max_lag=25):
        r = original_autocorr(x, max_lag=max_lag)
        recorded.append(np.asarray(r))
        return r

    original_out = alt.OUT_DIR
    with tempfile.TemporaryDirectory() as tmp:
        alt.OUT_DIR = Path(tmp)
        alt.autocorr = recording_autocorr
        try:
            alt.main()
        finally:
            alt.OUT_DIR = original_out
            alt.autocorr = original_autocorr
        rerun_summary = json.loads((Path(tmp) / "step2_summary.json").read_text(encoding="utf-8"))

    # main() 内の呼び出し順: MH 3ケース → 直接法
    labels = list(rerun_summary["mh_lag1_acf"].keys())
    assert len(recorded) == len(labels) + 1, len(recorded)
    data = {
        "lags": list(range(len(recorded[-1]))),
        "direct": recorded[-1].tolist(),
        "mh": {lbl: recorded[i].tolist() for i, lbl in enumerate(labels)},
    }
    ACF_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def main() -> None:
    alt.configure_japanese_font()
    s2 = json.loads((OUT_DIR / "step2_summary.json").read_text(encoding="utf-8"))
    sp = json.loads((OUT_DIR / "step2_practical_summary.json").read_text(encoding="utf-8"))
    acf = load_or_compute_acf()

    # 本文に引用したラグ1自己相関と一致することを確認
    for lbl, v in s2["mh_lag1_acf"].items():
        assert abs(acf["mh"][lbl][1] - v) < 1e-12, (lbl, acf["mh"][lbl][1], v)

    # ---------------- 図2: 計算時間 / 自己相関 ----------------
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
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_methods_comparison_v2.pdf")
    fig.savefig(OUT_DIR / "fig3_methods_comparison_v2.png")
    plt.close(fig)

    # ---------------- 図3: ローリング・EWMA 更新コスト ----------------
    ru = sp["rolling_update"]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.loglog(ru["dims"], ru["t_full_chol_ms"], "o-", color="#E41A1C", lw=1.8, label="毎回フル再計算（標本共分散＋Cholesky）")
    ax.loglog(ru["dims"], ru["t_roll_rank1_ms"], "s-", color="#1F77B4", lw=1.8, label="ローリング逐次更新（Update＋Downdate）")
    ax.loglog(ru["dims"], ru["t_ewma_rank1_ms"], "^--", color="#2CA02C", lw=1.7, label="EWMA 逐次更新（Rank-1 Updateのみ）")
    ax.set_xlabel("資産数（次元）$N$")
    ax.set_ylabel("1期あたりの因子更新時間 [ms]")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_practical_extensions_v2.pdf")
    fig.savefig(OUT_DIR / "fig5_practical_extensions_v2.png")
    plt.close(fig)

    # ---------------- 図4: 正定値領域 ----------------
    rho12_fix, rho13_fix = 0.5, -0.2
    g = np.linspace(-1.0, 1.0, 1001)
    half = np.sqrt(np.maximum(0.0, (1.0 - g**2) * (1.0 - rho13_fix**2)))
    upper, lower = g * rho13_fix + half, g * rho13_fix - half
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.fill_between(g, lower, upper, color="#CFE8F3", alpha=0.75, label="正定値領域 $\\det P > 0$")
    ax.plot(g, upper, color="#1F77B4", lw=1.6, label="特異境界 $\\det P = 0$（半正定値）")
    ax.plot(g, lower, color="#1F77B4", lw=1.6)
    ax.axvline(rho12_fix, color="gray", ls=":", lw=1.1)
    ax.scatter([0.5], [0.3], color="#2CA02C", s=58, zorder=5, label="スライド ($\\rho_{23}=0.30$)")
    ax.scatter([0.5], [0.7], color="#D95F02", s=58, zorder=5, label="配布R ($\\rho_{23}=0.70$)")
    ax.scatter([0.5], [0.8], color="#E41A1C", marker="X", s=72, zorder=6, label="破綻例 ($\\rho_{23}=0.80$)")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$\\rho_{12}$")
    ax.set_ylabel("$\\rho_{23}$")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_covariance_conditions_v2.pdf")
    fig.savefig(OUT_DIR / "fig4_covariance_conditions_v2.png")
    plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
