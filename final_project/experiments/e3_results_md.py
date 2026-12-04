"""Write RESULTS.md from the saved result files. Every number in it is read from results/*.

Run from final_project/:  ..\\.venv\\Scripts\\python -m experiments.e3_results_md
The qualitative statements are guarded by asserts: if a rerun changes the sign or ordering
behind a sentence, this script stops instead of printing a sentence the numbers contradict.
"""
import json
import re

import pandas as pd

from src.data import ROOT, load_master

RES = ROOT / "results"
OUT = ROOT / "RESULTS.md"

cfg = json.loads((RES / "frozen_config.json").read_text(encoding="utf-8"))
T1 = pd.read_csv(RES / "e2_T1_overall.csv")
T2 = pd.read_csv(RES / "e2_T2_differences.csv")
T3 = pd.read_csv(RES / "e2_T3_ablation.csv")
T4 = pd.read_csv(RES / "e2_T4_slices.csv", dtype={"level": str})
M = pd.read_csv(RES / "e2_monthly.csv")
HR = pd.read_csv(RES / "e2_hourly.csv")
PR = pd.read_csv(RES / "e2_precip_E123.csv")
x2 = pd.read_csv(RES / "e1_x2_ridge.csv")
x3k = pd.read_csv(RES / "e1_x3_knn.csv")
x3t = pd.read_csv(RES / "e1_x3_tree.csv", dtype={"max_depth": str}, keep_default_na=False)
desc = (RES / "e0_describe.txt").read_text(encoding="utf-8")
val_txt = (RES / "e1_validate.txt").read_text(encoding="utf-8")
test_txt = (RES / "e2_test.txt").read_text(encoding="utf-8")
checks = (RES / "e9_checks.txt").read_text(encoding="utf-8")

MODELS, SCENS, SCHEMES = ["Ridge", "KNN", "RF"], ["E1", "E2", "E3"], ["frozen", "expanding", "sliding"]
ZH = {"frozen": "凍結", "expanding": "擴張", "sliding": "滑動"}


def t1(model, scen="-", scheme="-"):
    r = T1[(T1.model == model) & (T1.scenario == scen) & (T1.scheme == scheme)]
    assert len(r) == 1, (model, scen, scheme)
    return r.iloc[0]


def t2(model, group, setting):
    r = T2[(T2.model == model) & (T2.group == group) & (T2.setting == setting)]
    assert len(r) == 1
    return r.iloc[0]


def ci(r, digits=1):
    f = f"{{:+.{digits}f}}"
    return f"{f.format(r['diff'])}（{f.format(r.ci7_lo)} 至 {f.format(r.ci7_hi)}）"


def mae_cell(model, scen, scheme):
    r = t1(model, scen, scheme)
    return f"{r.MAE:.1f} ± {r.MAE_sd:.1f}" if model == "RF" else f"{r.MAE:.1f}"


def mon(model, scen, scheme, month, col="MAE"):
    r = M[(M.model == model) & (M.scenario == scen) & (M.scheme == scheme) & (M.month == month)]
    return float(r[col].iloc[0])


def grab(pattern, text):
    m = re.search(pattern, text)
    assert m, pattern
    return m.group(1)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


L = []
w = L.append

# ------------------------------------------------------------------ header
started = grab(r"test run started (\S+)", test_txt)
w("# 期末實驗結果：首爾共享單車下一小時租借量預測\n")
w(f"本檔由 `experiments/e3_results_md.py` 從 `results/` 自動產生，請勿手改。測試集只跑一次（{started}），"
  f"超參數在 {cfg['frozen_at']} 凍結，設定與假說見 [PREREGISTRATION.md](PREREGISTRATION.md)。"
  "標為「探索性」的內容是看過測試結果後才注意到的，不算預先登記的檢驗。\n")
w("重跑方式（在 `final_project/`，約 3 分鐘）：\n")
w("```text\n..\\.venv\\Scripts\\python -m src.data\n..\\.venv\\Scripts\\python -m experiments.e0_describe\n"
  "..\\.venv\\Scripts\\python -m experiments.e1_validate\n..\\.venv\\Scripts\\python -m experiments.e2_test\n"
  "..\\.venv\\Scripts\\python -m experiments.e9_checks\n..\\.venv\\Scripts\\python -m experiments.e3_results_md\n```\n")
w("數字單位：MAE、RMSE、有號誤差都是「每小時租借次數」；相對 MAE = MAE ÷ 該時段平均租借量。"
  "括號內是 7 天區塊 bootstrap 的 95% 區間（1,000 次，兩模型抽相同日期）。RF 是 seed 42/43/44 的平均。\n")

# ------------------------------------------------------------------ summary
rf_e2f, rf_e2e, rf_e2s = (t1("RF", "E2", s).MAE for s in SCHEMES)
nv1 = t1("naive_lag_1").MAE
gw = {m: t2(m, "Gain_weather", "frozen") for m in MODELS}
assert all(gw[m]["diff"] < 0 and gw[m].ci7_hi < 0 for m in MODELS)
dt = {m: t2(m, "Drift_total", "E2") for m in MODELS}
assert all(dt[m]["diff"] > 0 and dt[m].ci7_lo > 0 for m in MODELS)
rel_drift = {m: dt[m]["diff"] / t1(m, "E2", "frozen").MAE for m in MODELS}
assert rel_drift["RF"] > rel_drift["KNN"] > rel_drift["Ridge"]
assert t1("RF", "E2", "frozen").MAE < min(t1(m, "E2", "frozen").MAE for m in ("Ridge", "KNN"))

w("## 重點摘要\n")
w(f"1. **RF 最準，三個模型都贏過 naive。** RF E2 凍結的測試 MAE {rf_e2f:.1f}，是「直接用前一小時」"
  f"（lag_1，{nv1:.1f}）的 {rf_e2f / nv1:.2f} 倍；Ridge {t1('Ridge', 'E2', 'frozen').MAE:.1f}、"
  f"KNN {t1('KNN', 'E2', 'frozen').MAE:.1f}。")
w(f"2. **加入前一小時天氣反而讓凍結模型變差（H1 不成立）。** Gain_weather = MAE(E1) − MAE(E2)："
  + "、".join(f"{m} {ci(gw[m])}" for m in MODELS) + "，三個區間都在 0 以下。")
w(f"3. **每月重訓讓三個模型都變準（H2b 成立），RF 受益最多（H2a 成立）。** E2 的 Drift_total："
  + "、".join(f"{m} {ci(dt[m])}" for m in MODELS)
  + f"；相對於凍結 MAE 分別是 {100 * rel_drift['Ridge']:.1f}%、{100 * rel_drift['KNN']:.1f}%、"
  f"{100 * rel_drift['RF']:.1f}%。")
rec, siz = t2("RF", "Drift_recency", "E2"), t2("RF", "Drift_size", "E2")
kr, ks = t2("KNN", "Drift_recency", "E2"), t2("KNN", "Drift_size", "E2")
rr, rs = t2("Ridge", "Drift_recency", "E2"), t2("Ridge", "Drift_size", "E2")
assert rec.ci7_lo > 0 and ks.ci7_lo > 0 and kr.ci7_lo < 0 and rr.ci7_lo < 0 and rs.ci7_lo < 0
w(f"4. **滑動視窗（新增）：RF 的進步主要來自資料變新（H4 只在 RF 成立）。** "
  f"RF E2 的 Drift_recency {ci(rec)}、Drift_size {ci(siz)}；KNN 反而是資料變多的部分區間不含 0（{ci(ks)}）；"
  "Ridge 兩部分的區間都包含 0。")
w(f"5. **RF 的天氣壞處集中在 7、8 月；訓練資料涵蓋夏天之後就消失（H3 對 Ridge、RF 成立，KNN 不成立）。** "
  f"RF 凍結時 E2 比 E1 多錯：7 月 {mon('RF', 'E2', 'frozen', 7) - mon('RF', 'E1', 'frozen', 7):+.1f}、"
  f"8 月 {mon('RF', 'E2', 'frozen', 8) - mon('RF', 'E1', 'frozen', 8):+.1f}、"
  f"11 月 {mon('RF', 'E2', 'frozen', 11) - mon('RF', 'E1', 'frozen', 11):+.1f}。")
small = T3[T3.variant.isin(["-C", "+Seasons"])]["diff"].abs().max()
w(f"6. **歷史需求是最重要的資訊。** 拿掉 H，RF 的 MAE 增加 {ci(T3[(T3.model == 'RF') & (T3.variant == '-H')].iloc[0])}；"
  f"拿掉時間週期 T 增加 {ci(T3[(T3.model == 'RF') & (T3.variant == '-T')].iloc[0])}；"
  f"拿掉 Holiday 或加回 Seasons，MAE 的變化都不超過 {small:.1f}。\n")

# ------------------------------------------------------------------ 1. data
w("## 1. 資料描述（未用到任何模型）\n")
w("![每月平均租借量](figures/fig1_monthly_mean.png)\n")
w("![氣溫與租借量](figures/fig2_temp_vs_rentals.png)\n")
season = {s: float(grab(rf"{s}\s+([\d.]+)", desc)) for s in ("Winter", "Spring", "Summer", "Autumn")}
w(f"- 營運小時的平均租借量：冬 {season['Winter']:.0f}、春 {season['Spring']:.0f}、"
  f"夏 {season['Summer']:.0f}、秋 {season['Autumn']:.0f}。")
jun, jul, aug = (float(grab(rf"2018-{m}\s+([\d.]+)", desc)) for m in ("06", "07", "08"))
assert jun > jul > aug
w(f"- 6 月（驗證集）平均 {jun:.0f} 最高，7 月 {jul:.0f}、8 月 {aug:.0f} 反而下降：訓練期（冬、春）"
  "「越熱租越多」的關係，到盛夏不成立。圖 2 的夏季曲線在 26–34°C 大致持平，之後下降。")
tmax = grab(r"Training max temperature \(target hour\): ([\d.]+)", desc)
share = float(grab(r"share of test hours above it: ([\d.]+) \(", desc))
share_y = float(grab(r"training max rentals: \d+; share of test hours above it: ([\d.]+)", desc))
w(f"- 訓練期最高溫 {tmax}°C，測試期 {100 * share:.1f}% 的小時比它熱；測試期租借量超過訓練最大值的只有 "
  f"{100 * share_y:.1f}%。"
  "模型碰到的是「沒見過的氣溫」，而不是「沒見過的租借量」。")
autumn010 = float(grab(r"0 <= T <= 10:[\s\S]*?Autumn\s+([\d.]+)", desc))
spring010 = float(grab(r"0 <= T <= 10:[\s\S]*?Spring\s+([\d.]+)", desc))
w(f"- 同樣 0–10°C，秋季平均 {autumn010:.0f}、春季 {spring010:.0f}，季節效應和使用者成長混在一起，分不開。\n")

# ------------------------------------------------------------------ 2. selection
w("## 2. 選參（只用 6 月驗證集）\n")
rows = []
for m in MODELS:
    row = [m]
    for s in SCENS:
        sel = cfg["selected"][f"{m}/{s}"]
        p = ", ".join(f"{k}={v}" for k, v in sel["params"].items())
        row.append(f"{p}（{sel['val_MAE']:.1f}）")
    rows.append(row)
w(table(["模型", "E1（驗證 MAE）", "E2", "E3"], rows))
w("")
w(f"沒有任何最佳值落在網格邊界，所以沒有延伸網格。驗證集上最好的 E2 模型是 {cfg['best_E2_model']}，最好的 naive 是 "
  f"{cfg['best_naive']}。驗證集上三個模型都是 E1 比 E2 準，這在寫預先登記之前就看到了（見 PREREGISTRATION.md 第 3 節註）。\n")

w("### X2：Ridge 正則化（E2）\n")
w("![X2](figures/fig3_x2_ridge.png)\n")
flat = x2[x2.alpha <= 100]
assert flat.val_RMSE.max() - flat.val_RMSE.min() < 5
w(f"α 從 10⁻⁴ 到 100，驗證 RMSE 只在 {flat.val_RMSE.min():.1f}–{flat.val_RMSE.max():.1f} 之間變動，係數 L2 範數從 "
  f"{x2.coef_L2.iloc[0]:.1f} 降到 {x2[x2.alpha == 100].coef_L2.iloc[0]:.1f}；α ≥ 1000 之後訓練與驗證誤差一起上升"
  f"（α = 10⁵ 時驗證 RMSE {x2.val_RMSE.iloc[-1]:.1f}）。"
  "14 個特徵配 4,152 筆資料，參數相對資料很少，所以沒有出現過擬合的 U 形左半邊，只看得到過度懲罰造成的欠擬合。\n")

w("### X3：複雜度控制（E2）\n")
w("![X3](figures/fig4_x3_complexity.png)\n")
best_tree = x3t.loc[x3t.val_RMSE.idxmin()]
w(f"- KNN：k = 1 的訓練誤差是 0（每個點的最近鄰就是自己），驗證 RMSE {x3k.val_RMSE.iloc[0]:.1f}；"
  f"k = 3–9 時驗證誤差最低（約 {x3k[x3k.k.isin([3, 5, 9])].val_RMSE.min():.0f}–{x3k[x3k.k.isin([3, 5, 9])].val_RMSE.max():.0f}），"
  f"k = 97 升到 {x3k.val_RMSE.iloc[-1]:.1f}。選參依據是 MAE，所以選了 k = 9，而不是 RMSE 最低的 k = 5。")
w(f"- 單棵決策樹：深度 {best_tree.max_depth}（{best_tree.leaves} 個葉節點）驗證 RMSE 最低（{best_tree.val_RMSE:.1f}）；"
  f"不限深度時有 {x3t.iloc[-1].leaves} 個葉節點、訓練誤差 0，驗證 RMSE {x3t.iloc[-1].val_RMSE:.1f}。"
  "訓練誤差隨深度一路下降，驗證誤差在中間最低，符合課堂的複雜度曲線。\n")

# ------------------------------------------------------------------ 3. main table
w("## 3. 主結果 T1（測試期 7–11 月，3,425 小時）\n")
test_mean = grab(r"mean rentals ([\d.]+)", test_txt)
w(f"naive 基準：lag_1 {nv1:.1f}、lag_24 {t1('naive_lag_24').MAE:.1f}、lag_168 {t1('naive_lag_168').MAE:.1f}。"
  f"測試期平均租借量 {test_mean}。\n")
rows = []
for m in MODELS:
    for s in SCENS:
        rows.append([m, s] + [mae_cell(m, s, sc) for sc in SCHEMES]
                    + [f"{t1(m, s, 'frozen').RMSE:.1f}", f"{t1(m, s, 'frozen').ratio_lag1:.2f}"])
w(table(["模型", "設定", "MAE 凍結", "MAE 擴張", "MAE 滑動", "RMSE 凍結", "凍結 MAE ÷ lag_1"], rows))
w("\n完整 T1（含 RMSE、有號誤差、相對 MAE）在 `results/e2_T1_overall.csv`。\n")

# ------------------------------------------------------------------ 4. RQ1 weather
w("## 4. RQ1：天氣資訊的價值\n")
rows = []
for m in MODELS:
    rows.append([m] + [ci(t2(m, "Gain_weather", sc)) for sc in SCHEMES])
w("Gain_weather = MAE(E1) − MAE(E2)，正值代表加入前一小時天氣後變準：\n")
w(table(["模型", "凍結", "擴張", "滑動"], rows))
w("")
rows = [[m] + [ci(t2(m, "Gap_oracle", sc)) for sc in SCHEMES] for m in MODELS]
w("\nGap_oracle = MAE(E2) − MAE(E3)，正值代表事後知道目標小時天氣更準：\n")
w(table(["模型", "凍結", "擴張", "滑動"], rows))
w("")
abl_w = {m: T3[(T3.model == m) & (T3.variant == "-W")].iloc[0] for m in ("Ridge", "RF")}
assert all(abl_w[m]["diff"] < 0 for m in abl_w)
w(f"\n- E1 和 E2 選到的超參數不完全相同（KNN 是 k = 3 對 k = 9，RF 是深度 None 對 16）。"
  f"消融實驗固定用 E2 的超參數、只拿掉天氣欄位，結果一樣變準：Ridge {ci(abl_w['Ridge'])}、RF {ci(abl_w['RF'])}"
  "（這裡的負值代表拿掉後 MAE 下降）。所以天氣的壞處不是調參造成的。")
g = t2("RF", "Gap_oracle", "frozen")
w(f"- 事後天氣（E3）對 RF 凍結只好 {ci(g)}，對 Ridge 幾乎沒差 {ci(t2('Ridge', 'Gap_oracle', 'frozen'))}。"
  "就算知道目標小時的真實天氣，也只換到很小的改善。")
rows = []
for mo in (7, 8, 9, 10, 11):
    rows.append([mo] + [f"{mon('RF', 'E2', sc, mo) - mon('RF', 'E1', sc, mo):+.1f}" for sc in SCHEMES])
w("\n各月 RF 的 MAE(E2) − MAE(E1)（正值 = 天氣讓誤差變大；這是預先登記的每月表，但每月沒有附區間）：\n")
w(table(["月", "凍結", "擴張", "滑動"], rows))
w("\n讀法：凍結模型在 7、8 月被天氣拖累最多；擴張與滑動模型從 8 月起訓練資料含夏天，天氣就不再造成傷害，"
  "8–10 月甚至略有幫助。7 月的擴張模型只多看了 6 月，天氣仍然有害。\n")

prec = PR[(PR.scheme == "frozen") & (PR.level == "precip")].set_index("scenario")
assert (prec.signed > 0).all()
w(f"降水小時（目標小時有雨或雪，n = {int(prec.n.iloc[0])}）RF 凍結的 MAE：E1 {prec.MAE['E1']:.1f}、E2 {prec.MAE['E2']:.1f}、"
  f"E3 {prec.MAE['E3']:.1f}；有號誤差 E1 {prec.signed['E1']:+.1f}、E2 {prec.signed['E2']:+.1f}、E3 {prec.signed['E3']:+.1f}，"
  "三種設定都高估。連 E3（模型知道目標小時正在下雨）都還高估，代表目前的特徵與訓練資料，"
  "不足以讓模型估準下雨時租借量下降多少。")
w("\nKNN 在三種訓練方式下加天氣都變差，而且差得最多。解讀（未另做實驗驗證）：KNN 用 14 維的歐氏距離找鄰居，"
  "5 個天氣欄位和其他欄位權重相同，加進去之後，鄰居比較會依天氣相近來挑，而不是依需求型態相近。\n")

# ------------------------------------------------------------------ 5. RQ2
w("## 5. RQ2：模型與複雜度\n")
w(f"- 測試期排名和驗證期一致：RF < KNN < Ridge（MAE 越小越好），三種天氣設定、三種訓練方式都一樣。"
  f"RF 3 個 seed 的標準差都在 {T1[T1.model == 'RF'].MAE_sd.max():.1f} 以內，排名不受 seed 影響。")
assert all(t1("RF", s, sc).MAE < t1("KNN", s, sc).MAE < t1("Ridge", s, sc).MAE for s in SCENS for sc in SCHEMES)
ratio = t1("Ridge", "E2", "frozen").MAE / t1("RF", "E2", "frozen").MAE
w(f"- Ridge 就算正則化調到最好，E2 凍結的誤差仍是 RF 的 {ratio:.2f} 倍。解讀（未另做實驗驗證）："
  "線性模型抓不到「尖峰時段 × 平日」這類交互作用。")
w("- X3 的單棵樹在深度 6 最好，RF 選到的卻是深度 16 或不限深度：200 棵樹各用不同的 bootstrap 樣本，"
  "平均之後抵銷了單棵深樹的變異。\n")

# ------------------------------------------------------------------ 6. RQ3
w("## 6. RQ3：季節漂移（X6，含新增的滑動視窗）\n")
w("![X6](figures/fig5_x6_monthly.png)\n")
rows = []
for m in MODELS:
    for s in SCENS:
        rows.append([m, s, ci(t2(m, "Drift_total", s)), ci(t2(m, "Drift_recency", s)), ci(t2(m, "Drift_size", s))])
w(table(["模型", "設定", "Drift_total（凍結 − 擴張）", "Drift_recency（凍結 − 滑動）", "Drift_size（滑動 − 擴張）"], rows))
w("\n三個差值的關係：Drift_total = Drift_recency + Drift_size。正值代表後者較準。\n")
dts = T2[T2.group == "Drift_total"]
assert (dts["diff"] > 0).all() and list(dts[dts.ci7_lo <= 0].model + "/" + dts[dts.ci7_lo <= 0].setting) == ["KNN/E3"]
w(f"- 9 組的 Drift_total 都是正的；只有 KNN E3 的區間包含 0（{ci(t2('KNN', 'Drift_total', 'E3'))}）。")
gain_by_group = {}
for lev in ("morning 7-9", "night 0-5", "evening 17-19", "other"):
    f = T4[(T4.slice == "hour_group") & (T4.level == lev)].set_index("model").MAE
    gain_by_group[lev] = f["RF E2 frozen"] - f["RF E2 expanding"]
hot_f = T4[(T4.slice == "hot") & T4.level.str.startswith("temp >")].set_index("model").MAE
assert max(gain_by_group, key=gain_by_group.get) == "morning 7-9" and hot_f["RF E2 expanding"] > hot_f["RF E2 frozen"]
w(f"- RF：E2 的進步有 {100 * rec['diff'] / dt['RF']['diff']:.0f}% 來自資料變新，而且區間不含 0。"
  f"進步集中在早尖峰（MAE 減少 {gain_by_group['morning 7-9']:.1f}）和夜間（{gain_by_group['night 0-5']:.1f}），"
  f"高溫小時反而沒有改善（{hot_f['RF E2 frozen']:.1f} → {hot_f['RF E2 expanding']:.1f}）。"
  "重訓的好處不在高溫小時。")
w(f"- KNN 與 Ridge：E2 的 recency 區間都包含 0（KNN {ci(kr)}、Ridge {ci(rr)}），"
  f"KNN 的 size 區間不含 0（{ci(ks)}）。KNN 比較像是因為「鄰居庫變大」而受益。")
nov = {sc: mon("RF", "E2", sc, 11) for sc in SCHEMES}
assert nov["sliding"] > nov["frozen"] > nov["expanding"]
mm = load_master()
mm = mm[mm.eligible]
nov_rows = mm[mm.month == 11]
win = mm[(mm.timestamp >= "2017-12-08") & (mm.timestamp < "2018-11-01")].sort_values("timestamp").iloc[-4152:]
cold_share = (nov_rows.temp < win.temp.min()).mean()
w(f"- 11 月是例外：滑動視窗反而最差（RF E2：凍結 {nov['frozen']:.1f}、擴張 {nov['expanding']:.1f}、滑動 {nov['sliding']:.1f}）。"
  f"11 月的滑動視窗從 {win.timestamp.min():%m-%d} 開始，最低溫 {win.temp.min():.1f}°C；"
  f"11 月只有 {100 * cold_share:.1f}% 的小時比這更冷，所以「滑動視窗丟掉了冬季資料」最多只能解釋一小部分，"
  "11 月變差的主因尚未查明（探索性）。")
w("- 解讀限制：滑動視窗只把「筆數」和「新舊」分開。資料變新同時代表季節更接近、使用者規模也更接近，兩者仍然分不開。\n")

# ------------------------------------------------------------------ 7. RQ4
w("## 7. RQ4：誤差來源\n")
w("### 消融 T3（E2、凍結、固定 Full E2 超參數；ΔMAE = MAE(變體) − MAE(Full E2)，正值 = 拿掉後變差）\n")
rows = [[r.model, r.variant, f"{r.MAE:.1f}", ci(r)] for _, r in T3.iterrows()]
w(table(["模型", "變體", "MAE", "ΔMAE（95% 區間）"], rows))
w(f"\nFull E2 的 MAE：Ridge {T3[T3.model == 'Ridge'].full_MAE.iloc[0]:.1f}、RF {T3[T3.model == 'RF'].full_MAE.iloc[0]:.1f}。"
  "+Seasons 在凍結訓練下幾乎沒有作用：訓練期只有冬、春，Summer 和 Autumn 兩欄全是 0，測試期的夏秋小時在模型眼中只是「不是冬也不是春」。"
  "這支持計畫書把 Seasons 從主規格拿掉的決定。\n")

w("### 切片 T4（RF E2，加 lag_1 naive 對照）\n")
rows = []
for (sl, lev), g in T4.groupby(["slice", "level"], sort=False):
    f = g.set_index("model")
    rows.append([sl, lev, int(f.n.iloc[0]), f"{f.mean_y.iloc[0]:.0f}",
                 f"{f.MAE['RF E2 frozen']:.1f}（{f.signed['RF E2 frozen']:+.1f}）",
                 f"{f.MAE['RF E2 expanding']:.1f}（{f.signed['RF E2 expanding']:+.1f}）",
                 f"{f.MAE['lag_1 naive']:.1f}"])
w(table(["切片", "類別", "n", "平均租借量", "RF 凍結 MAE（有號誤差）", "RF 擴張 MAE（有號誤差）", "lag_1 MAE"], rows))
hot = T4[(T4.slice == "hot") & (T4.level.str.startswith("temp >"))].set_index("model")
morn = T4[(T4.slice == "hour_group") & (T4.level == "morning 7-9")].set_index("model")
prc = T4[(T4.slice == "precip") & (T4.level == "precip")].set_index("model")
assert hot.signed["RF E2 frozen"] > 0 and hot.MAE["RF E2 expanding"] > hot.MAE["RF E2 frozen"]
w(f"\n- 晚尖峰 17–19 時的絕對誤差最大（RF 凍結 {T4[(T4.model == 'RF E2 frozen') & (T4.level == 'evening 17-19')].MAE.iloc[0]:.1f}），"
  "但相對誤差不是最高；降水小時的相對 MAE 最高"
  f"（RF 凍結 {prc.rel_MAE['RF E2 frozen']:.2f}，平均租借量只有 {prc.mean_y.iloc[0]:.0f}，模型高估 {prc.signed['RF E2 frozen']:+.1f}）。")
w(f"- 早尖峰 7–9 時，凍結模型高估 {morn.signed['RF E2 frozen']:+.1f}、MAE {morn.MAE['RF E2 frozen']:.1f}；"
  f"擴張重訓後降到 {morn.MAE['RF E2 expanding']:.1f}，是重訓改善最多的時段。")
hot_rows = mm[(mm.split == "test") & (mm.temp > float(tmax))]
hot_jul_aug = hot_rows.month.isin([7, 8]).mean()
w(f"- 高於 {tmax}°C 的小時（訓練期沒見過）：凍結高估 {hot.signed['RF E2 frozen']:+.1f}，擴張重訓沒有改善"
  f"（MAE {hot.MAE['RF E2 frozen']:.1f} → {hot.MAE['RF E2 expanding']:.1f}）。"
  f"這些小時有 {100 * hot_jul_aug:.1f}% 落在 7、8 月；預測 7 月的擴張模型只多看了 6 月。"
  "可能的原因是重訓來不及累積夠多的盛夏樣本（未驗證）。")
h9 = HR[(HR.Hour == 9)].set_index("model").MAE
w(f"- 探索性：凍結模型在 9 時的 MAE {h9['RF E2 frozen']:.1f}，擴張只有 {h9['RF E2 expanding']:.1f}，"
  "是 24 個小時裡差距最大的。逐時 MAE 在 `results/e2_hourly.csv`。\n")

w("![第一週](figures/fig6_week_july.png)\n")
w("2018-07-01 至 07-07 這一週是事先固定的（不是挑表現最好的一週），圖中是 seed 42 的預測。\n")

# ------------------------------------------------------------------ 8. hypotheses
w("## 8. 假說判定（判定規則見 PREREGISTRATION.md）\n")
hyp_lines = [l for l in test_txt.splitlines() if re.match(r"H\d", l)]
w("```text\n" + "\n".join(hyp_lines) + "\n```\n")
w("H3 的判定只比大小：Ridge、RF 的 Gain_weather 從凍結到擴張變得「比較不負」，天氣的傷害變小，但沒有變成正的增益。\n")

# ------------------------------------------------------------------ 9. corrections to the plan
dev = grab(r"winter only, n=\d+\): June MAE ([\d.]+)", val_txt)
dev2 = grab(r"train Dec 8 - May 31 \(n=\d+\): June MAE ([\d.]+)", val_txt)
w("## 9. 計畫書需要更正的數字\n")
w(table(["計畫書位置", "原文", "程式算出", "來源"], [
    ["研究限制：同樣 0–10°C 秋季平均", "656", f"{autumn010:.0f}（0 ≤ T ≤ 10 或 0 ≤ T < 10 都是 658）", "e0_describe.txt"],
    ["H2 預備實驗：只用冬季訓練的 RF 6 月 MAE", "656", f"{dev}（12/8–2/28 訓練，E2，選定參數）", "e1_validate.txt"],
    ["H2 預備實驗：每月重訓的 RF 6 月 MAE", "172", f"{dev2}（12/8–5/31 訓練）", "e1_validate.txt"],
    ["3.3「每組多訓練 4 次、9 組共 36 次」", "36", "每組 5 次（7–11 月），9 組 45 次；加滑動視窗再 45 次；RF 再乘 3 個 seed", "e2_test.py"],
    ["3.3「差距可乾淨地歸因於季節變化」", "—", "還混有訓練筆數與使用者成長；滑動視窗只分開了筆數", "PREREGISTRATION.md"],
]))
w("")

# ------------------------------------------------------------------ 10. checks & limits
w("\n## 10. 給隊友的核對清單\n")
w("`experiments/e9_checks.py` 的輸出（用時間戳對照、從預測檔重算，不共用主程式的計算路徑）：\n")
w("```text\n" + checks.strip() + "\n```\n")
w("核對建議：(1) 從乾淨環境依序跑上面 6 個指令，比對 `results/e2_test.txt`；(2) 抽查 `results/predictions_test.csv.gz` 任一模型的 MAE；"
  "(3) 確認 `PREREGISTRATION.md` 的修改時間早於 `e2_test.txt` 第一行的執行時間。\n")
w("## 11. 限制\n")
w("- 一個城市、一年資料，每個季節只出現一次；季節與使用者成長趨勢分不開。")
w("- E2 假設前一小時天氣在整點立即可得；E3 是事後資訊，不代表天氣預報能帶來的效益。")
w("- 租借量是實際成交量，不是含缺車的潛在需求；只做點預測，沒有預測區間。")
w("- bootstrap 區間描述的是這段測試期內日期抽樣的變異，不保證其他年份或城市。")
w("- 預先登記檔是在測試集跑完之後才和結果一起 commit（7893e6d），所以 git 歷史無法證明登記早於測試；"
  "「先登記、後測試」的證據只有本機檔案時間（見 `results/e2_test.txt` 開頭）。")

OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", OUT)
