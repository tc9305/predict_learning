# 預測學習作業三：Optimization, Neural Networks and SOM

本作業包含三題：以 SOM 將 17 種歐洲語言分群（Problem 1），推導 MLP 分類器在 log-likelihood 損失下的 backpropagation 更新規則（Problem 2），以及重做課本 Example 6.3，比較 RBF 與 MLP 網路的迴歸結果（Problem 3）。完整分析見[英文報告](report/main.pdf)，題目見 [HW3.pdf](Instructions/HW3.pdf)。

## 題目與結果速覽

### Problem 1：SOM 分群歐洲語言（3 分）

每種語言以 10 個身體部位單字（skin、head、ear、eye、nose、mouth、tooth、tongue、neck、heart）表示。每個字取前 3 個字母、不計順序，編成 27 維 0/1 向量（空白＋a–z）；10 個字串接成 270 維。資料為 Moodle 提供的 [euro_lang.csv](data/euro_lang.csv)，共 17 種語言，比課本少了 Flemish。

照課本的語言分群流程，使用 batch SOM：4×4 地圖、歐氏距離、高斯鄰域寬度由 1 指數遞減到 0.15、70 次迭代。

![SOM map](practice/p1_som_map.png)

- 斯拉夫、羅曼、日耳曼、芬蘭語支四群各佔地圖一角；English 單獨一格，位於北歐語言旁；7 格沒有語言。
- 換 20 個初始中心的亂數種子：斯拉夫、羅曼、芬蘭語支 20/20 次連成一塊，日耳曼 19/20 次；Hungarian 與 Finnish/Estonian 相鄰 16/20 次。
- 在 270 維輸入空間裡，Hungarian 的最近鄰是 Polish 與 Croatian（差 44 個字母），不是 Finnish/Estonian。地圖把它放在芬蘭語支旁，代表二維地圖會扭曲遠距離關係。

### Problem 2：log-likelihood 損失的 backpropagation（3 分）

輸出單元改為 sigmoid $\hat y = s(b)$，損失為交叉熵 $L = -[y \ln \hat y + (1-y)\ln(1-\hat y)]$。推導結果：

$$\delta_0 = \hat y - y, \qquad \delta_{1j} = \delta_0\, g'(a_j)\, w_j$$

$$w_j(k+1) = w_j(k) - \gamma_k\, \delta_0(k)\, z_j(k), \qquad v_{ij}(k+1) = v_{ij}(k) - \gamma_k\, \delta_{1j}(k)\, x_i(k)$$

sigmoid 的導數 $\hat y(1-\hat y)$ 剛好約掉，反向傳遞的式子和迴歸網路（線性輸出＋平方損失）完全相同。報告另外附上 $J$ 類別（softmax 輸出）的延伸：隱藏層誤差改為 $\delta_{1j} = g'(a_j)\sum_q \delta_{0q} w_{jq}$。所有公式都和數值微分比對過，最大誤差 $2.49 \times 10^{-10}$。

### Problem 3：RBF 與 MLP 網路（4 分）

資料同課本 Example 6.1：$x \sim U[0,1]$，$y = \sin^2(2\pi x) + N(0, 0.1^2)$，$n = 30$。隱藏單元 $m = 2, 5, 10, 15, 20, 25$。風險為模型與無雜訊真實函數的均方差。

- **RBF**：中心用 GLA（k-means）放在 $x$ 值上，寬度 $\alpha_j = \gamma r_j$（$r_j$ 為到最近另一個中心的距離，$1 \le \gamma \le 3$），$\gamma$ 以留一法交叉驗證選擇，權重用最小平方。
- **MLP**：sigmoid 隱藏層＋線性輸出，逐筆 backpropagation 加動量 0.9，學習率由 0.05 遞減到 0.001，30000 個 epoch，10 組隨機初始權重中取訓練 MSE 最小者。

| 預測風險 | m = 2 | m = 5 | m = 10 | m = 15 | m = 20 | m = 25 |
| --- | --- | --- | --- | --- | --- | --- |
| RBF（主資料） | 0.1236 | 0.0101 | **0.0071** | 0.0108 | 0.1205 | 0.4172 |
| MLP（主資料） | 0.0899 | 0.0083 | **0.0082** | 0.0088 | 0.0090 | 0.0086 |
| RBF（20 組資料中位數） | 0.1270 | **0.0052** | 0.0085 | 0.0167 | 0.1076 | 0.3697 |
| MLP（20 組資料中位數） | 0.0829 | 0.0063 | 0.0064 | **0.0058** | 0.0061 | 0.0064 |

![Risk vs m](practice/p3_risk_vs_m.png)

兩種網路在 $m = 2$ 都 underfit，$m = 5$–$10$ 都接近真實函數。RBF 從 $m = 15$ 起 overfit：中心擠在一起時寬度縮到 0.0002，基底變成只罩住一個點的尖刺。MLP 到 $m = 25$（76 個參數）仍不 overfit，與課本的觀察一致；小初始權重、遞減的學習率與有限的訓練次數都在限制它的複雜度。

## 執行方式

在儲存庫根目錄建立虛擬環境並安裝 [requirements.txt](requirements.txt) 的套件（步驟見[根目錄 README](../README.md)），再從 `HW3` 資料夾執行：

```powershell
cd HW3
..\.venv\Scripts\python.exe practice\p1_mine.py
..\.venv\Scripts\python.exe -m practice.p1_checks
..\.venv\Scripts\python.exe -m practice.p2_checks
..\.venv\Scripts\python.exe -m practice.p3_mine
..\.venv\Scripts\python.exe -m practice.p3_checks
```

- `practice\p1_mine.py`：印出每種語言的最近鄰與距離，訓練 seed 0 的 SOM 並印出地圖，產生 `p1_som_map.png`。
- `practice.p1_checks`：以 seed 0–19 重新訓練 SOM，印出每次的空格數、各語系是否連成一塊，以及不同分法的數量。
- `practice.p2_checks`：Problem 2 的數值驗證，包括輸出層誤差訊號、交叉熵與平方損失的比較，以及二類別與三類別網路的完整梯度和數值微分比對。
- `practice.p3_mine`：產生（或讀取）訓練資料 `data/sine2_train.csv`，訓練兩種網路，印出結果表，並產生 `p3_rbf_fits.png`、`p3_mlp_fits.png`（約 2 分鐘）。
- `practice.p3_checks`：20 組獨立訓練資料的風險分布，以及主資料上換 10 個隨機起點的風險範圍。所有風險存成 `p3_risks_20sets.csv`，並產生 `p3_risk_vs_m.png`（約 10 分鐘，使用 5 個 process 平行運算）。

各腳本的輸出存在同名的 `*_output.txt`，報告裡的每個數字都可以從這些檔案找到。報告附錄列出各項驗證的設定。

報告以 XeLaTeX 編譯，需編譯兩次以產生圖表編號：

```powershell
cd report
xelatex main.tex
xelatex main.tex
```

## 方法依據

| 設定 | 來源 |
| --- | --- |
| 字母編碼、4×4 地圖、鄰域 1 → 0.15、70 次迭代 | 課本語言分群一節（[Section_6_7.pdf](Instructions/Section_6_7.pdf)） |
| batch SOM 投影與核平滑、高斯鄰域、指數遞減、地圖座標 | 講義 `course/lecture_set06.pdf` |
| 交叉熵損失、分類用 sigmoid 輸出 | 講義 `course/lecture_set08.pdf`、`course/lecture_set07.pdf` |
| MLP 結構、backpropagation 符號、動量、初始化與輸入縮放 | 講義 `course/lecture_set07.pdf` |
| 資料、RBF 以非監督學習放中心並以內部交叉驗證選寬度 | 課本 [Example_6_1.pdf](Instructions/Example_6_1.pdf)、[Example_6_3.pdf](Instructions/Example_6_3.pdf) |
| RBF 寬度 $\alpha_j = \gamma r_j$、$1 \le \gamma \le 3$、高斯基底 | 講義 `course/lecture_set07.pdf`、`course/lecture_set05.pdf` |

題目與課本沒有規定的細節（SOM 初始中心、RBF 的 $\gamma$ 格點、MLP 的學習率與 epoch 數）都寫在報告裡，並用多個亂數種子或多組資料檢查結果是否穩定。

## 檔案導覽

| 位置 | 用途 |
| --- | --- |
| [HW3.pdf](Instructions/HW3.pdf) | 作業題目 |
| [Section_6_7.pdf](Instructions/Section_6_7.pdf)、[Example_6_1.pdf](Instructions/Example_6_1.pdf)、[Example_6_3.pdf](Instructions/Example_6_3.pdf) | 課本節錄：語言分群、MLP 與 RBF 範例 |
| [data/euro_lang.csv](data/euro_lang.csv) | 17 種語言的 270 維編碼（270 列 × 17 欄） |
| [data/sine2_train.csv](data/sine2_train.csv) | Problem 3 的 30 筆訓練資料（seed 0） |
| [practice/p1_mine.py](practice/p1_mine.py)、[p1_mine_output.txt](practice/p1_mine_output.txt) | Problem 1 程式與輸出 |
| [practice/p1_checks.py](practice/p1_checks.py)、[p1_checks_output.txt](practice/p1_checks_output.txt) | SOM 穩定性驗證與輸出 |
| [practice/p2_checks.py](practice/p2_checks.py)、[p2_checks_output.txt](practice/p2_checks_output.txt) | Problem 2 梯度驗證與輸出 |
| [practice/p3_mine.py](practice/p3_mine.py)、[p3_mine_output.txt](practice/p3_mine_output.txt) | Problem 3 程式與輸出 |
| [practice/p3_checks.py](practice/p3_checks.py)、[p3_checks_output.txt](practice/p3_checks_output.txt)、[p3_risks_20sets.csv](practice/p3_risks_20sets.csv) | 20 組資料與隨機起點驗證、全部風險數值 |
| [practice/](practice/) | 報告使用的四張圖 |
| [report/](report/) | 報告原始檔（`main.tex`、`problem1.tex`、`problem2.tex`、`problem3.tex`、`appendix.tex`）與 [main.pdf](report/main.pdf) |
| [requirements.txt](requirements.txt) | 固定版本的 Python 套件 |
