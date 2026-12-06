# 預測學習（Predictive Learning）

國立臺灣師範大學「預測學習」課程的作業與專題，教材為 V. Cherkassky, *Predictive Learning*（2013）。

| 項目 | 主題 | 內容 |
|---|---|---|
| [HW1](HW1/) | Risk Minimization and Model Selection | 跨年 KNN 分類、迴歸模型選擇、五折交叉驗證 |
| [HW2](HW2/) | VC-theory and its Applications | 三角多項式迴歸的模型選擇比較；FIGRX 基金擇時交易分類器 |
| [HW3](HW3/) | Optimization, Neural Networks and SOM | SOM 分群歐洲語言；log-likelihood 損失的 backpropagation 推導；RBF 與 MLP 網路比較 |
| [midterm_project](midterm_project/) | 首爾共享單車租借量預測 | 期中研究規劃與資料 |
| [final_project](final_project/) | 首爾共享單車租借量預測（期末） | 天氣資訊價值、模型複雜度與季節漂移的實驗 |

## 專案架構

```text
.
├─ README.md
├─ .gitignore
├─ course/                      # 課程大綱與講義 PDF
├─ HW1/
│  ├─ README.md                # 作業說明與結果速覽
│  ├─ Instructions/            # 作業題目 Homework1.pdf
│  ├─ report/                  # 英文報告（.tex 與 PDF）
│  ├─ report.md                # 中文報告（由 main.py 產生）
│  ├─ main.py                  # 四題實驗的執行入口
│  ├─ requirements.txt
│  ├─ data/  src/  results/  tests/
├─ HW2/
│  ├─ README.md                # 作業說明與結果速覽
│  ├─ Instructions/            # 作業題目 HW2.pdf、課本章節、資料前處理說明
│  ├─ requirements.txt
│  ├─ data/                    # GSPC、FIGRX、EURUSD 2004–2005 收盤價，及 2003/12/31 補充資料
│  ├─ src/data_loader.py       # 讀取並對齊三份價格資料
│  ├─ practice/
│  │  ├─ p1_mine.py            # Problem 1：模型選擇實驗與箱型圖
│  │  ├─ p2_mine.py            # Problem 2：分類器、決策邊界圖、交易模擬
│  │  └─ *.png                 # 報告使用的圖
│  └─ report/
│     ├─ main.tex              # 報告主檔（XeLaTeX）
│     ├─ problem1.tex, problem2.tex
│     └─ main.pdf              # 英文報告
├─ HW3/
│  ├─ README.md                # 作業說明與結果速覽
│  ├─ Instructions/            # 作業題目 HW3.pdf、課本節錄（語言分群、Example 6.1、6.3）
│  ├─ requirements.txt
│  ├─ data/                    # euro_lang.csv（17 種語言編碼）、sine2_train.csv（Problem 3 訓練資料）
│  ├─ practice/
│  │  ├─ p1_mine.py            # Problem 1：距離表、batch SOM、地圖
│  │  ├─ p3_mine.py            # Problem 3：RBF 與 MLP 網路
│  │  ├─ p*_checks.py          # 三題的數值驗證
│  │  ├─ *_output.txt          # 各腳本的輸出紀錄
│  │  └─ *.png                 # 報告使用的圖
│  └─ report/
│     ├─ main.tex              # 報告主檔（XeLaTeX）
│     ├─ problem1.tex, problem2.tex, problem3.tex, appendix.tex
│     └─ main.pdf              # 英文報告
├─ midterm_project/
│  ├─ README.md                # 研究規劃
│  └─ csv_data/                # SeoulBike.csv（UCI 原始資料，期末也用這份）
└─ final_project/
   ├─ 期末實驗計畫書：首爾共享單車租借量預測.pdf
   ├─ PREREGISTRATION.md       # 測試集執行前凍結的設定、假說與判定規則
   ├─ RESULTS.md               # 實驗結果（由 e3_results_md 自動產生）
   ├─ data/master.csv          # lag、天氣、日曆特徵與 split 標記
   ├─ src/                     # 資料管線、特徵白名單、模型與訓練視窗、繪圖樣式
   ├─ experiments/
   │  ├─ e0_describe.py        # 資料描述（圖 1、2）
   │  ├─ e1_validate.py        # 6 月驗證集選參、X2、X3（圖 3、4）
   │  ├─ e2_test.py            # 測試集：X1、X4、X5、X6（圖 5、6）
   │  ├─ e9_checks.py          # 給隊友核對的獨立檢查
   │  └─ e3_results_md.py      # 產生 RESULTS.md
   ├─ results/                 # 各步驟的輸出紀錄、表格 CSV、測試集預測
   └─ figures/                 # 圖 1–6
```

## HW1：Risk Minimization and Model Selection

[作業說明](HW1/README.md)介紹四題的重點，[中文報告](HW1/report.md)記錄實驗方法、數值與限制，[英文報告](HW1/report/Homework1_Report_EN.pdf)為正式版本。

## HW2：VC-theory and its Applications

[作業說明](HW2/README.md)整理兩題的結果與資料處理方式，[英文報告](HW2/report/main.pdf)為正式版本。

- **Problem 1：模型選擇。**依課本比較模型選擇方法的實驗流程，以三角多項式迴歸比較 fpe、gcv、VC 懲罰與留一法交叉驗證。資料為純雜訊與 sine-squared 兩組，樣本數 n = 30 與 100，各重複 300 次，以課本的箱型圖格式呈現選出的 DoF 與預測風險。
- **Problem 2：國際基金擇時交易。**以當日 S&P 500 與歐元匯率的漲跌預測 FIGRX 隔日漲跌。用 2004 年資料訓練線性最小平方與二次決策邊界兩種分類器，在 2005 年模擬交易，並與 Buy-and-Hold 比較 GAIN 與 EXPOSURE，最後以 VC 理論討論結果。

## HW3：Optimization, Neural Networks and SOM

[作業說明](HW3/README.md)整理三題的方法、結果與方法依據，[英文報告](HW3/report/main.pdf)為正式版本。

- **Problem 1：SOM 分群歐洲語言。**每種語言以 10 個身體部位單字的前 3 個字母編成 270 維 0/1 向量，照課本流程用 4×4 batch SOM 分群。斯拉夫、羅曼、日耳曼、芬蘭語支四群各佔地圖一角；換 20 個亂數種子，四群全部連成一塊的有 19 次。
- **Problem 2：backpropagation 推導。**輸出改為 sigmoid、損失改為交叉熵後，輸出層誤差訊號約分為 $\hat y - y$，反向傳遞的式子和迴歸網路相同；另附多類別延伸，並以數值微分驗證。
- **Problem 3：RBF 與 MLP 網路。**重做課本 Example 6.3，隱藏單元 2 到 25。RBF 在 5–10 個單元最好，之後 overfit；MLP 到 25 個單元仍不 overfit。以 20 組獨立訓練資料確認結果。

## 期末專題：首爾共享單車租借量預測

延伸[期中研究規劃](midterm_project/README.md)，回應老師提出的季節問題。任務是在 2018 年 7–11 月的每個營運小時（3,425 次），用當下已知的資料預測全市下一小時的租借量。訓練集是 2017-12-08 至 2018-05-31（冬、春），驗證集是 6 月，測試集是 7–11 月。[實驗計畫書](final_project/期末實驗計畫書：首爾共享單車租借量預測.pdf)定義研究問題；[預先登記](final_project/PREREGISTRATION.md)記錄測試前凍結的超參數、假說與判定規則；[實驗結果](final_project/RESULTS.md)整理所有數字與圖。

- **天氣資訊（RQ1）：**比較不用天氣（E1）、用前一小時天氣（E2）、事後知道目標小時天氣（E3）。結果加入天氣反而讓只用冬春訓練的模型變差，傷害集中在 7、8 月。
- **模型複雜度（RQ2）：**比較 Ridge、KNN、Random Forest 與三個 naive 基準，並畫 Ridge 正則化、KNN 鄰居數、決策樹深度的誤差曲線。Random Forest 最準，MAE 約為「直接用前一小時」的一半。
- **季節漂移（RQ3）：**比較三種訓練方式。凍結：只用冬春資料訓練一次；擴張：每月加入新資料重訓；滑動：每月重訓但固定訓練筆數，用來把「資料變新」和「資料變多」分開。每月重訓讓三個模型都變準。
- **誤差來源（RQ4）：**特徵消融與分時段、日別、月份、降水、高溫的切片分析。歷史租借量是最重要的資訊。

## 執行方式

建議使用 **Python 3.11**，在儲存庫根目錄建立虛擬環境。以下為 Windows PowerShell 指令：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r HW1\requirements.txt
```

已安裝 [uv](https://docs.astral.sh/uv/) 時，也可以改用：

```powershell
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -r HW1\requirements.txt
```

HW1、HW2、HW3 與期末專題的套件版本相同，裝一次即可。macOS 或 Linux 的執行檔路徑改為 `.venv/bin/python`。

**HW1**（在儲存庫根目錄）：

```powershell
.\.venv\Scripts\python.exe HW1\main.py
.\.venv\Scripts\python.exe -m pytest HW1\tests -q
```

`HW1/main.py` 會重建[結果表格](HW1/results/tables/)、[圖表](HW1/results/figures/)與[中文報告](HW1/report.md)。

**HW2**（在 `HW2` 資料夾內）：

```powershell
cd HW2
..\.venv\Scripts\python.exe practice\p1_mine.py
..\.venv\Scripts\python.exe -m practice.p2_mine
```

第一個指令產生 Problem 1 的兩張箱型圖；第二個指令印出分類器係數、準確率與交易結果，並產生決策邊界圖。圖檔存放在 `HW2/practice/`。

**HW3**（在 `HW3` 資料夾內）：

```powershell
cd HW3
..\.venv\Scripts\python.exe practice\p1_mine.py
..\.venv\Scripts\python.exe -m practice.p3_mine
```

第一個指令印出語言距離表與 SOM 地圖，並產生 `p1_som_map.png`；第二個指令訓練 RBF 與 MLP 網路，印出結果表，並產生兩張擬合圖（約 2 分鐘）。驗證程式 `p1_checks`、`p2_checks`、`p3_checks` 的說明見 [HW3 作業說明](HW3/README.md)。

**期末專題**（在 `final_project` 資料夾內，全部約 9 分鐘）：

```powershell
cd final_project
..\.venv\Scripts\python.exe -m src.data
..\.venv\Scripts\python.exe -m experiments.e0_describe
..\.venv\Scripts\python.exe -m experiments.e1_validate
..\.venv\Scripts\python.exe -m experiments.e2_test
..\.venv\Scripts\python.exe -m experiments.e9_checks
..\.venv\Scripts\python.exe -m experiments.e4_exploratory
..\.venv\Scripts\python.exe -m experiments.e5_monthly_reselect
..\.venv\Scripts\python.exe -m experiments.e3_results_md
```

依序是：建立 `data/master.csv` 並核對筆數、資料描述、驗證集選參、測試集實驗、獨立檢查、兩個探索性補充分析（看過測試結果後才做，約 6 分鐘）、產生 `RESULTS.md`。重跑 `e1_validate` 會覆寫凍結設定 `results/frozen_config.json` 的時間戳；只想重畫圖 3、4 時，加上 `--figures-only`。

**HW2、HW3 報告**以 XeLaTeX 編譯（例如 MiKTeX 或 TeX Live），以 HW2 為例：

```powershell
cd HW2\report
xelatex main.tex
xelatex main.tex
```

編譯兩次才能正確產生圖表編號。HW3 的報告在 `HW3\report`，編譯方式相同。

## 注意事項

- [course/](course/) 存放課程大綱與講義；各作業的題目 PDF 放在各自的 `Instructions/`，報告放在 `report/`。
- HW3 的 `HW3/data/sine2_train.csv` 由 `p3_mine` 以固定亂數種子產生，RBF 與 MLP 使用同一份資料。
- 原始資料與實驗輸出保留在版本庫，方便直接閱讀與比對結果。
- 期末專題的測試集只依預先登記的設定跑一次；`RESULTS.md` 由程式產生，請勿手改，數字有疑問時從 `results/` 的輸出紀錄查。
- HW2 的 `HW2/data/extra_2003-12-31.csv` 是 2003 年最後一個交易日的三個收盤價（Yahoo Finance、UBC Pacific Exchange Rate Service），用來計算 2004 年第一筆樣本的漲跌。
- `.venv/`、`__pycache__/`、`.pytest_cache/` 與 LaTeX 編譯暫存檔由 [.gitignore](.gitignore) 排除。
- 套件版本或執行環境不同時，浮點數輸出可能略有差異；報告數值對應目前的資料與設定。
