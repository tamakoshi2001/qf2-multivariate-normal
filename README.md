# 多変量正規乱数の生成と共分散行列の条件

東京大学「数量ファイナンス特論Ⅰ（証券投資：理論と実践）」第2回課題の実装コードです。
コレスキー分解による多変量正規乱数の生成、ほかの生成手法との比較、共分散行列に求められる条件を数値で確かめます。

## 実行方法

Python 3.10以上が必要です。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

次の順に実行します。

```bash
python step1_cholesky_verification.py
python step2_alternative_methods.py
python step2_practical_extensions.py
python step3_covariance_conditions.py
python step_replot_report_figures.py
python step_annotate_report_figures.py
```

最後の `step_annotate_report_figures.py` が、レポートに載せた4つの図（`output_py/*_annot.pdf`）を出力します。
計算時間は実行する環境で変わるため、図2(a)と図3はレポートの数値と一致しません。レポートで使った測定値は `output_py/*.json` に保存してあります。`step2_*.py` を実行すると上書きされます。

## ファイル

| ファイル | 内容 |
|---|---|
| `step1_cholesky_verification.py` | コレスキー因子の公式と数値計算の一致、標本平均・共分散の収束、マハラノビス距離の分布 |
| `step2_alternative_methods.py` | コレスキー分解、固有値分解、対称平方根、特異値分解、条件付き正規分布の連鎖、ファクターモデル、メトロポリス・ヘイスティングス法の比較 |
| `step2_practical_extensions.py` | 主成分による次元削減と、ローリング・EWMA共分散でのコレスキー因子の逐次更新 |
| `step3_covariance_conditions.py` | 相関行列が正定値になる範囲、負の固有値が生じる例と修復方法 |
| `step_replot_report_figures.py` | メトロポリス・ヘイスティングス法の自己相関を `step2_mh_acf.json` に保存 |
| `step_annotate_report_figures.py` | レポートの図1〜図4 |
| `step1_verify_r.R`、`step2_verify_r.R`、`step3_verify_r.R` | 同じ計算をRで確かめるスクリプト |
| `output_py/` | 数値結果（JSON）とレポートの図 |
