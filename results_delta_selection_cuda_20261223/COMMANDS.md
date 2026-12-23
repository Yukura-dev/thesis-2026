# Δ選定パネル CUDA再実行 記録 (2026-12-23)

## 目的
論文4.2節のΔ（frame_gap）選定の成功数について、MPS時代の記載値とCUDA再集計値の食い違い（B1）を解消するため、選定パネルをCUDA環境で同一条件・同一シードで新規再実行した。

## 環境
- 研究室PC DESKTOP-6D4859Q / WSL2 Ubuntu-24.04
- GPU: NVIDIA GeForce RTX 5060 Ti (16GB)
- Python: ~/thesis-cuda/.venv, PyTorch 2.12.1+cu130, device=cuda
- 作業コピー: ~/delta_rerun_20261223 （~/thesis-cuda のコードコピー。結果ジャーナルは空から開始し、既存 results/runs.jsonl には一切触れていない。旧 step-diagnostic からの再利用行も発生していない）

## 条件（gap_study.py の selection_configs と同一）
- frame_gap Δ ∈ {1, 2, 4, 8}, radius r ∈ {2, 5, 8}, seeds {0,1,2,3,4} → 60 fit
- loss=l2, lr=0.003, steps=3000
- 成功 = MLPプローブの速度 R² > 0.8（summarize_gaps.py の集計定義）

## 実行コマンド
    cd ~/delta_rerun_20261223
    ~/thesis-cuda/.venv/bin/python gap_study.py --selection --device cuda --dry-run   # 60 outstanding を確認
    nohup ~/thesis-cuda/.venv/bin/python gap_study.py --selection --device cuda > run_20261223.log 2>&1 &
    ~/thesis-cuda/.venv/bin/python summarize_gaps.py --device cuda

## 所要
- 本実行 elapsed 1611.7 秒（約27分、60 fit）

## 結果（MLP・速度の成功数、r=5 / r=8）
- Δ=1: 0/5 / 0/5
- Δ=2: 1/5 / 3/5
- Δ=4: 3/5 / 5/5
- Δ=8: 0/5 / 0/5

## 比較
- 論文（MPS選定時）: Δ=2 は両半径 2/5、Δ=4 は両半径 5/5
- 従来のCUDA再集計: Δ=2・r=8 3/5、Δ=4・r=5 3/5（他は Δ=2・r=5 2/5、Δ=4・r=8 5/5）
- 今回: Δ=2・r=8 3/5 と Δ=4・r=5 3/5 は従来CUDA集計と一致。Δ=2・r=5 は 1/5 で、MPS記載・従来CUDA集計（ともに2/5）と1件異なる。
- 成功数合計（r=5+r=8）は Δ=4 が最大（8/10）で、採用Δ=4 は変わらない。
- ただし gap_study.selected_gap の厳密基準（r∈{5,8} の全10スコア > 0.8）では、今回・従来CUDAとも Δ=4 は満たさず selected gap: None となった（この基準を満たすのはMPS記載値のみ）。

## ファイル
- gap_selection_seeds.csv / gap_selection_summary.csv: 集計結果
- runs_gap_selection.jsonl: 60 fit の生ジャーナル抜粋
- run_20261223.log: 実行ログ
- scripts/: 実行に使った gap_study.py, summarize_gaps.py のコピー
