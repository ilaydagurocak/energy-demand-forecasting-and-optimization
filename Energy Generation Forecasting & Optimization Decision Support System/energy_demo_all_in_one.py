
import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyomo.environ import (ConcreteModel, ConstraintList, NonNegativeReals,
                           Objective, SolverFactory, Var, minimize, value)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = "data/raw/continuous_dataset.csv"
OUTPUT_DIR = "outputs"


FORECAST_HORIZON_HOURS = 24

# Time-based split ayarları:
# Burada son 60 günü "test", ondan önceki 30 günü "valid" gibi ayırıyorum.
TEST_DAYS = 60
VALID_DAYS = 30

RANDOM_STATE = 42



def ensure_dir(path: str):
    """Ben burada çıktı klasörüm yoksa oluşturdum."""
    os.makedirs(path, exist_ok=True)


def rmse(y_true, y_pred) -> float:
    """Klasik RMSE hesabı."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred) -> float:
    """MAPE: bazı sıfır durumları için küçük bir epsilon koydum."""
    eps = 1e-9
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)


def plot_save(fig, filename: str):
    """Ben burada fig'i outputs altına kaydettim."""
    ensure_dir(OUTPUT_DIR)
    out_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Grafik kaydedildi: {out_path}")



def load_and_prepare_data(path: str) -> pd.DataFrame:
    """
    Burada CSV'yi okudum, datetime parse ettim ve sadece lazım olan kolonları aldım.
    Kaggle datasetinde nat_demand hedefim, datetime da zaman eksenim.
    """
    df = pd.read_csv(path)

    if "datetime" not in df.columns:
        raise ValueError("CSV içinde 'datetime' kolonu yok gibi görünüyor.")
    if "nat_demand" not in df.columns:
        raise ValueError("CSV içinde 'nat_demand' kolonu yok gibi görünüyor.")

    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime")

    # Hedefi daha anlaşılır bir isimle kullanmak için rename yaptım
    df = df.rename(columns={"nat_demand": "demand_mw"})

    # Eksik değer varsa (nadiren olabilir) ben burada interpolate yaptım
    df["demand_mw"] = df["demand_mw"].astype(float).interpolate()

    # Saatlik frekansta mı kontrol edelim diye bir resample check:
    # (çok sert değilim, sadece düzenli görünmesi için set_index edip tekrar çıkarıyorum)
    df = df.set_index("datetime").asfreq("H")
    df["demand_mw"] = df["demand_mw"].interpolate()
    df = df.reset_index()

    return df



def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Burada zamansal feature'lar ekledim.
    Enerji tüketiminde saat/gün/ay/hafta etkisi çok belirgin olduğu için bunlar önemli.
    Ayrıca cyclic encoding (sin/cos) ekleyip 'saat' gibi döngüsel değişkenleri modele daha iyi anlattım.
    """
    out = df.copy()

    out["hour"] = out["datetime"].dt.hour
    out["dayofweek"] = out["datetime"].dt.dayofweek
    out["month"] = out["datetime"].dt.month
    out["dayofyear"] = out["datetime"].dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    # Döngüsel encoding: hour
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)

    # Döngüsel encoding: dayofweek
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)

    # Döngüsel encoding: dayofyear (mevsimsellik)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365)

    return out


def add_lag_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Burada lag ve rolling feature'lar ekledim.
    Elektrik tüketiminde özellikle:
      - 1 saat önce
      - 24 saat önce (günlük sezonsallık)
      - 168 saat önce (haftalık sezonsallık)
    çok iyi sinyal verir.

    Rolling mean de (son 24 saat ortalaması gibi) modele "trend" hissi verir.
    """
    out = df.copy()

    # Lag'ler
    out["lag_1"] = out["demand_mw"].shift(1)
    out["lag_24"] = out["demand_mw"].shift(24)
    out["lag_168"] = out["demand_mw"].shift(168)

    # Rolling (geçmişe bakacak şekilde)
    out["roll_mean_24"] = out["demand_mw"].shift(1).rolling(24).mean()
    out["roll_std_24"] = out["demand_mw"].shift(1).rolling(24).std()

    out["roll_mean_168"] = out["demand_mw"].shift(1).rolling(168).mean()

    # Eksikler oluşacak (ilk 168 saat). Ben bunları atacağım.
    out = out.dropna().reset_index(drop=True)
    return out


def build_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Ben burada feature adımlarını tek fonksiyonda birleştirdim."""
    df = add_time_features(df_raw)
    df = add_lag_rolling_features(df)
    return df



def time_based_split(df_feat: pd.DataFrame):
    """
    Burada data leakage olmaması için zamana göre böldüm.
    Son TEST_DAYS gün test, ondan önce VALID_DAYS gün valid.
    Kalanı train.
    """
    df = df_feat.copy().sort_values("datetime").reset_index(drop=True)

    max_dt = df["datetime"].max()
    test_start = max_dt - pd.Timedelta(days=TEST_DAYS)
    valid_start = test_start - pd.Timedelta(days=VALID_DAYS)

    train_df = df[df["datetime"] < valid_start].copy()
    valid_df = df[(df["datetime"] >= valid_start) & (df["datetime"] < test_start)].copy()
    test_df  = df[df["datetime"] >= test_start].copy()

    return train_df, valid_df, test_df



def get_feature_cols(df: pd.DataFrame):
    """Burada hedef ve datetime hariç tüm feature kolonlarını aldım."""
    exclude = {"datetime", "demand_mw"}
    return [c for c in df.columns if c not in exclude]


def train_random_forest(train_df: pd.DataFrame):
    """
    Ben burada basit ama güçlü bir model seçtim: RandomForestRegressor.
    (Production'da LightGBM/XGBoost da eklenebilir ama demo için RF yeterince etkileyici.)
    """
    feature_cols = get_feature_cols(train_df)
    X_train = train_df[feature_cols].values
    y_train = train_df["demand_mw"].values

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_depth=None,
        min_samples_leaf=2,
    )
    model.fit(X_train, y_train)
    return model, feature_cols


def evaluate(model, df_part: pd.DataFrame, feature_cols, label: str):
    """Metrikleri güzelce basıyorum."""
    X = df_part[feature_cols].values
    y_true = df_part["demand_mw"].values
    y_pred = model.predict(X)

    mae_v = float(mean_absolute_error(y_true, y_pred))
    rmse_v = rmse(y_true, y_pred)
    mape_v = mape(y_true, y_pred)

    print(f"\n=== {label} METRİKLERİ ===")
    print(f"MAE : {mae_v:.3f}")
    print(f"RMSE: {rmse_v:.3f}")
    print(f"MAPE: {mape_v:.2f}%")

    out = df_part[["datetime", "demand_mw"]].copy()
    out["pred"] = y_pred
    return out, {"mae": mae_v, "rmse": rmse_v, "mape": mape_v}


def plot_actual_vs_pred(df_eval: pd.DataFrame, title: str, filename: str):
    """Gerçek vs tahmin grafiği."""
    fig = plt.figure()
    plt.plot(df_eval["datetime"], df_eval["demand_mw"], label="Gerçek")
    plt.plot(df_eval["datetime"], df_eval["pred"], label="Tahmin")
    plt.title(title)
    plt.xlabel("Zaman")
    plt.ylabel("Talep (MW)")
    plt.legend()
    plt.xticks(rotation=30)
    plot_save(fig, filename)


def plot_feature_importance(model, feature_cols, filename: str):
    """RandomForest feature importance görselleştirdim."""
    if not hasattr(model, "feature_importances_"):
        print("[WARN] Modelde feature_importances_ yok.")
        return

    imp = model.feature_importances_
    order = np.argsort(imp)[::-1][:20]  # top 20
    top_cols = [feature_cols[i] for i in order]
    top_imp = imp[order]

    fig = plt.figure()
    plt.bar(range(len(top_cols)), top_imp)
    plt.xticks(range(len(top_cols)), top_cols, rotation=45, ha="right")
    plt.title("Top 20 Feature Importance (RandomForest)")
    plt.ylabel("Importance")
    plot_save(fig, filename)


def recursive_forecast_next_24h(df_feat_all: pd.DataFrame, model, feature_cols, horizon=24):
    """
    Burada kritik bir şey yaptım:
    Lag/rolling feature kullandığım için, geleceği tek seferde 'direkt' tahmin etmek zor.
    O yüzden recursive gidiyorum:
      - 1. saati tahmin et
      - sonra o tahmini geçmişe ekleyip 2. saati tahmin et
      - böyle böyle 24 saat ileri git

    Bu yaklaşım enerji gibi zaman serilerinde gayet standart bir pratik.
    """
    history = df_feat_all.copy().sort_values("datetime").reset_index(drop=True)

    # Son gözlem zamanını alıyorum
    last_dt = history["datetime"].iloc[-1]

    preds = []
    future_dts = []

    # Recursive döngü
    for step in range(1, horizon + 1):
        next_dt = last_dt + pd.Timedelta(hours=step)
        future_dts.append(next_dt)

        # Yeni satırı hazırlıyorum: datetime var, demand bilinmiyor (tahmin edeceğiz)
        temp = pd.DataFrame({"datetime": [next_dt], "demand_mw": [np.nan]})

        # Şimdi geçmiş + bu yeni satırı birleştiriyorum
        extended_raw = pd.concat([history[["datetime", "demand_mw"]], temp], ignore_index=True)

        # Feature'ları yeniden üretiyorum:
        # Not: build_features dropna yaptığı için en sonda hesaplanabilir hale geliyor.
        extended_feat = build_features(extended_raw)
        
    for col in feature_cols:
        if col not in extended_feat.columns:
            extended_feat[col] = 0.0    
        
        

        # extended_feat'in en son satırı gelecek saate ait feature seti olacak
        x_next = extended_feat.iloc[[-1]][feature_cols].values
        y_next = float(model.predict(x_next)[0])
        preds.append(y_next)

        # Tahmini geçmişe ekliyorum ki bir sonraki adımda lag/rolling çalışsın
        history = pd.concat(
            [history, pd.DataFrame({"datetime": [next_dt], "demand_mw": [y_next]})],
            ignore_index=True
        )

        # Yeni geçmişte feature kolonları yok (sadece datetime+demand), ama bu sorun değil;
        # her adımda build_features ile yeniden üretiyoruz.

    forecast_df = pd.DataFrame({
        "datetime": future_dts,
        "demand_forecast_mw": preds
    })
    return forecast_df



def choose_solver():
    """
    Ben burada solver seçimini otomatik yapmaya çalıştım.
    Önce CBC denerim, yoksa GLPK denerim.
    """
    for s in ["cbc", "glpk"]:
        try:
            sf = SolverFactory(s)
            if sf.available():
                return s
        except Exception:
            pass
    return None


def optimize_generation(demand_forecast: np.ndarray, plant_params: dict, solver_name: str):
    """
    Basit LP kuruyorum:
      min toplam maliyet
      talep karşılanacak
      kapasite aşılmayacak
    """
    plants = list(plant_params.keys())
    T = range(len(demand_forecast))

    m = ConcreteModel()
    m.P = Var(plants, T, within=NonNegativeReals)

    # Amaç fonksiyonu: toplam maliyet
    m.obj = Objective(
        expr=sum(plant_params[p]["cost"] * m.P[p, t] for p in plants for t in T),
        sense=minimize
    )

    # Talep kısıtı
    m.demand = ConstraintList()
    for t in T:
        m.demand.add(sum(m.P[p, t] for p in plants) >= float(demand_forecast[t]))

    # Kapasite kısıtları
    m.cap = ConstraintList()
    for p in plants:
        cap = plant_params[p]["capacity"]
        for t in T:
            m.cap.add(m.P[p, t] <= cap)

    # Solve
    sf = SolverFactory(solver_name)
    sf.solve(m)

    return m


def extract_plan(model_opt, plant_params: dict, start_dt: pd.Timestamp) -> pd.DataFrame:
    """Optimizasyon çözümünü tabloya döküyorum."""
    plants = list(plant_params.keys())
    horizon = len({t for (_, t) in model_opt.P.keys()})
    rows = []
    for t in range(horizon):
        dt = start_dt + pd.Timedelta(hours=t)
        row = {"datetime": dt}
        for p in plants:
            row[p] = float(value(model_opt.P[p, t]))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_total_cost(plan_df: pd.DataFrame, plant_params: dict) -> float:
    """Toplam maliyeti hesapladım."""
    total = 0.0
    for p, params in plant_params.items():
        total += float((plan_df[p] * params["cost"]).sum())
    return float(total)


def plot_generation_plan(plan_df: pd.DataFrame, filename: str):
    """
    Üretim planını stacked area gibi göstermek istedim.
    Matplotlib'de doğrudan stackplot kullanıyorum.
    """
    fig = plt.figure()
    x = plan_df["datetime"]

    plant_cols = [c for c in plan_df.columns if c != "datetime"]
    ys = [plan_df[c].values for c in plant_cols]

    plt.stackplot(x, ys, labels=plant_cols)
    plt.title("Optimal Üretim Planı (Stacked)")
    plt.xlabel("Zaman")
    plt.ylabel("Üretim (MW)")
    plt.legend(loc="upper right")
    plt.xticks(rotation=30)
    plot_save(fig, filename)


def scenario_analysis(forecast_df: pd.DataFrame, plant_params: dict, solver_name: str):
    """
    Burada küçük bir stress test yaptım:
    - Talep %10 düşerse
    - Talep baz senaryo
    - Talep %10 artarsa
    üretim planı ve maliyet nasıl değişiyor?
    """
    multipliers = [0.9, 1.0, 1.1]
    results = []

    start_dt = forecast_df["datetime"].iloc[0]

    for mul in multipliers:
        demand_scn = forecast_df["demand_forecast_mw"].values * mul

        opt = optimize_generation(demand_scn, plant_params, solver_name)
        plan = extract_plan(opt, plant_params, start_dt=start_dt)
        cost_val = compute_total_cost(plan, plant_params)

        plan_file = os.path.join(OUTPUT_DIR, f"generation_plan_multiplier_{mul:.1f}.csv")
        plan.to_csv(plan_file, index=False)

        results.append({"scenario_multiplier": mul, "total_cost": cost_val})

    return pd.DataFrame(results)


def plot_scenario_costs(df_costs: pd.DataFrame, filename: str):
    fig = plt.figure()
    plt.plot(df_costs["scenario_multiplier"], df_costs["total_cost"], marker="o")
    plt.title("Senaryo Analizi: Talep Çarpanı vs Toplam Maliyet")
    plt.xlabel("Talep Çarpanı")
    plt.ylabel("Toplam Maliyet")
    plot_save(fig, filename)



def main():
    ensure_dir(OUTPUT_DIR)

    print("\n[1/9] Veriyi yüklüyorum...")
    df_raw = load_and_prepare_data(DATA_PATH)
    print(f"[OK] Satır sayısı: {len(df_raw):,} | Tarih aralığı: {df_raw['datetime'].min()} -> {df_raw['datetime'].max()}")

    # Basit EDA grafiği
    print("\n[2/9] Hızlıca bir talep grafiği çiziyorum (EDA)...")
    fig = plt.figure()
    plt.plot(df_raw["datetime"], df_raw["demand_mw"])
    plt.title("Ham Veri: Talep Zaman Serisi")
    plt.xlabel("Zaman")
    plt.ylabel("Talep (MW)")
    plt.xticks(rotation=30)
    plot_save(fig, "eda_raw_demand_series.png")

    print("\n[3/9] Feature engineering yapıyorum (zaman + lag + rolling)...")
    df_feat = build_features(df_raw)
    print(f"[OK] Feature sonrası satır sayısı: {len(df_feat):,} | Kolon sayısı: {len(df_feat.columns)}")

    print("\n[4/9] Train/Valid/Test ayırıyorum (time-based)...")
    train_df, valid_df, test_df = time_based_split(df_feat)
    print(f"[OK] Train: {len(train_df):,} | Valid: {len(valid_df):,} | Test: {len(test_df):,}")

    print("\n[5/9] Modeli eğitiyorum (RandomForest)...")
    model, feature_cols = train_random_forest(train_df)
    print(f"[OK] Feature sayısı: {len(feature_cols)}")

    print("\n[6/9] Valid ve Test performansını ölçüyorum...")
    valid_eval, valid_metrics = evaluate(model, valid_df, feature_cols, "VALID")
    test_eval, test_metrics = evaluate(model, test_df, feature_cols, "TEST")

    # Grafikleri kaydediyorum
    plot_actual_vs_pred(valid_eval, "VALID: Gerçek vs Tahmin", "valid_actual_vs_pred.png")
    plot_actual_vs_pred(test_eval, "TEST: Gerçek vs Tahmin", "test_actual_vs_pred.png")
    plot_feature_importance(model, feature_cols, "feature_importance_top20.png")

    # Tahmin sonuçlarını csv olarak kaydet
    valid_eval.to_csv(os.path.join(OUTPUT_DIR, "valid_predictions.csv"), index=False)
    test_eval.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    print("[OK] Valid/Test tahmin csv'leri outputs/ içine kaydedildi.")

    print("\n[7/9] Gelecek 24 saat için recursive forecast üretiyorum...")
    forecast_df = recursive_forecast_next_24h(df_feat, model, feature_cols, horizon=FORECAST_HORIZON_HOURS)
    forecast_df.to_csv(os.path.join(OUTPUT_DIR, "next_24h_forecast.csv"), index=False)
    print("[OK] 24 saat tahmin çıktısı kaydedildi: outputs/next_24h_forecast.csv")

    # Forecast grafiği: son 7 gün + next 24h üstüne
    print("\n[8/9] Forecast grafiği çiziyorum (son 7 gün + next24)...")
    last_7d_start = df_raw["datetime"].max() - pd.Timedelta(days=7)
    hist_7d = df_raw[df_raw["datetime"] >= last_7d_start][["datetime", "demand_mw"]].copy()

    fig = plt.figure()
    plt.plot(hist_7d["datetime"], hist_7d["demand_mw"], label="Geçmiş (7 gün)")
    plt.plot(forecast_df["datetime"], forecast_df["demand_forecast_mw"], label="Tahmin (24 saat)")
    plt.title("Talep: Son 7 Gün + Gelecek 24 Saat Tahmini")
    plt.xlabel("Zaman")
    plt.ylabel("Talep (MW)")
    plt.legend()
    plt.xticks(rotation=30)
    plot_save(fig, "history_7d_plus_next24_forecast.png")

    # Optimizasyon
    print("\n[9/9] Optimizasyon modelini çalıştırıyorum (üretim planlama)...")

    solver_name = choose_solver()
    if solver_name is None:
        raise RuntimeError(
            "Pyomo solver bulunamadı. CBC veya GLPK kurmanız gerekiyor.\n"
            "- Mac: brew install cbc\n"
            "- Windows: CBC/GLPK kurup PATH'e ekleyin."
        )
    print(f"[OK] Kullanılacak solver: {solver_name}")

    # Santral parametreleri (demo)
    # Burada ben mantıksal bir cost mertebesi koydum:
    # Wind en ucuz, Hydro orta, Thermal pahalı.
    plant_params = {
        "Wind":   {"cost": 5,  "capacity": 500},
        "Hydro":  {"cost": 15, "capacity": 700},
        "Thermal":{"cost": 60, "capacity": 1200},
    }

    demand_arr = forecast_df["demand_forecast_mw"].values

    opt = optimize_generation(demand_arr, plant_params, solver_name)
    plan_df = extract_plan(opt, plant_params, start_dt=forecast_df["datetime"].iloc[0])

    plan_path = os.path.join(OUTPUT_DIR, "generation_plan_base.csv")
    plan_df.to_csv(plan_path, index=False)

    total_cost = compute_total_cost(plan_df, plant_params)

    print("[OK] Baz senaryo üretim planı kaydedildi: outputs/generation_plan_base.csv")
    print(f"[OK] Baz senaryo toplam maliyet: {total_cost:,.2f}")

    plot_generation_plan(plan_df, "generation_plan_stacked.png")

    # Senaryo analizi
    print("\n[EXTRA] Senaryo analizi yapıyorum (%-10, baz, %+10 talep)...")
    df_costs = scenario_analysis(forecast_df, plant_params, solver_name)
    df_costs.to_csv(os.path.join(OUTPUT_DIR, "scenario_costs.csv"), index=False)
    plot_scenario_costs(df_costs, "scenario_costs.png")
    print("[OK] Senaryo analizi bitti. outputs/scenario_costs.csv ve scenario_costs.png üretildi.")

    # Ufak özet
    print("\n================= ÖZET =================")
    print("Valid metrics:", valid_metrics)
    print("Test  metrics:", test_metrics)
    print(f"Next24 forecast saved -> outputs/next_24h_forecast.csv")
    print(f"Generation plan saved  -> outputs/generation_plan_base.csv")
    print("Grafikler             -> outputs/*.png")
    print("=======================================")


if __name__ == "__main__":
    main()
