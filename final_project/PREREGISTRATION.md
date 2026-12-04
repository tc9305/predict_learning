# 預先登記：測試集執行前凍結的設定（2026-12-04）

本檔在第一次執行 `experiments/e2_test.py`（測試集）之前寫定。測試程式會記錄本檔與 `results/frozen_config.json` 的 SHA-256 和執行時間；看過測試結果後新增的分析，一律標為「探索性」。

## 1. 已鎖定的設定

- 資料：`midterm_project/csv_data/SeoulBike.csv`（SHA-256 `373339b7…9c60`），筆數 8,760 / 8,297 / 4,152 / 720 / 3,425。
- 特徵：E1 = H + T + C（9 維）、E2 = E1 + 前一小時天氣（14 維）、E3 = E1 + 目標小時天氣（14 維）。白名單見 `src/features.py`。
- 超參數：`results/frozen_config.json`（由 `experiments/e1_validate.py` 只用 6 月驗證集 MAE 選出；沒有用到網格邊界延伸）。凍結、擴張、滑動三種訓練方式共用。

| | E1 | E2 | E3 |
|---|---|---|---|
| Ridge | α = 100 | α = 100 | α = 100 |
| KNN | k = 3 | k = 9 | k = 5 |
| RF | depth None, leaf 1 | depth 16, leaf 1 | depth None, leaf 1 |

- 驗證集上最好的 E2 模型：RF；最好的 naive：lag_1。X5 用這兩個。
- RF 用 seed 42、43、44，報平均 ± 標準差；Ridge、KNN 跑一次。所有預測取 max(0, ŷ)。

## 2. 三種訓練方式（X6）

| 方式 | 預測月份 m 時的訓練資料 | 訓練筆數 |
|---|---|---|
| 凍結 frozen | 2017-12-08 至 2018-05-31 | 4,152 |
| 擴張 expanding（計畫書的「每月重訓」） | 2017-12-08 至 m 的前一個月底 | 4,872 → 7,649（隨月份增加） |
| 滑動 sliding（新增） | m 開始前最近的 4,152 筆合格資料 | 固定 4,152 |

每次重訓都重新 fit scaler。7 月的擴張與滑動重訓會用到 6 月（驗證集）的資料；之後各月會用到前面測試月份的真實租借量，但只在那個月結束之後才用，符合逐月滾動預測。

差值定義（正值代表後者較準）：

```text
Drift_total   = MAE(frozen)  − MAE(expanding)
Drift_recency = MAE(frozen)  − MAE(sliding)     筆數相同，只有資料變新
Drift_size    = MAE(sliding) − MAE(expanding)   結束日相同，多了較舊的資料
Drift_total   = Drift_recency + Drift_size
Gain_weather  = MAE(E1) − MAE(E2)
Gap_oracle    = MAE(E2) − MAE(E3)
```

滑動視窗只能把「訓練筆數」和「資料新舊」分開，無法把季節和使用者成長趨勢分開。

## 3. 假說與判定方式

| 假說 | 內容 | 判定（測試集 MAE，7 天區塊 bootstrap 95% 區間） |
|---|---|---|
| H1 | E2 比 E1 準，但差距不大 | 凍結模型的 Gain_weather > 0，且小於 E1 MAE 的 10% |
| H2a | 凍結時 RF 受季節轉換的影響比 Ridge 大 | E2 的相對漂移 Drift_total / MAE(frozen)：RF > Ridge |
| H2b | 每月重訓能縮小誤差 | 各模型 E2 的 Drift_total > 0 |
| H3 | 凍結模型的天氣增益小於每月重訓的增益 | 各模型的 Gain_weather(frozen) < Gain_weather(expanding) |
| H4（新增） | 漂移主要來自資料變新，而不是資料變多 | E2 的 Drift_recency > 0，且 \|Drift_recency\| > \|Drift_size\| |

註：驗證集（6 月）上三個模型都是 E1 的 MAE 低於 E2，這是在寫本檔之前就看到的開發期結果；H1 沿用計畫書原文，不因此修改。

## 4. 要產出的表與圖

- T1 主結果：3 模型 × E1/E2/E3 × 凍結/擴張/滑動的測試 MAE、RMSE、有號誤差、相對 MAE、對 lag_1 naive 的比值，加 3 個 naive。
- T2 差值表：每個模型的 Gain_weather、Gap_oracle（三種訓練方式各一）、Drift_total / recency / size（E1、E2、E3 各一），附 bootstrap 區間。
- T3 消融表：Ridge、RF 在 E2 上拿掉 H/T/C/W、加回 Seasons，超參數沿用 Full E2，凍結訓練；報 ΔMAE 與區間。
- T4 切片表（最佳 E2 模型 RF 的凍結與擴張，加 lag_1 naive）：每個切片的 n、平均租借量、MAE、相對 MAE、有號誤差。
- 每月表：3 模型 × E1/E2/E3 × 3 種方式 × 7–11 月的 MAE 與相對 MAE。
- 0–23 時各自 MAE（RF E2 凍結、擴張與 lag_1）。
- 降水切片的 E1/E2/E3 對照（RF，凍結與擴張）。
- 圖 5：X6 每月相對 MAE，三個模型各一格，每格畫凍結、擴張、滑動與 lag_1 naive。
- 圖 6：2018-07-01 至 07-07 實際 vs 預測（RF E2 凍結與擴張，seed 42）。

## 5. 切片定義（X5）

| 切片 | 定義 |
|---|---|
| 時段 | 夜間 0–5 時、早尖峰 7–9 時、晚尖峰 17–19 時、其他 |
| 日別 | Holiday；非 Holiday 的週一至週五 = 平日；非 Holiday 的週六日 = 週末 |
| 月份 | 7、8、9、10、11 月 |
| 降水 | 目標小時 Rainfall > 0 或 Snowfall > 0，對照無降水 |
| 高溫 | 目標小時氣溫 > 訓練期最高溫 29.4°C |

降水與高溫切片用目標小時天氣，只當事後評分標籤，不進 E2 輸入。

## 6. 不確定性

- 7 天區塊 bootstrap：測試期 153 天依日曆切成 22 個不重疊區塊（最後一塊 6 天），有放回重抽 22 塊，1,000 次，seed 0；兩模型抽相同日期，重算 MAE 差，取 2.5% 與 97.5% 分位。另以 1 天區塊做敏感度比較。
- RF 的逐筆絕對誤差先對 3 個 seed 取平均再 bootstrap，使點估計等於 3 個 seed 的平均 MAE。
- 這個區間描述的是「同一段測試期內日期抽樣」的變異，不是對其他年份或城市的保證。
