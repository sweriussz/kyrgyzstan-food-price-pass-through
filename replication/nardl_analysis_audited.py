# %% [markdown]
# # NARDL-анализ асимметричного переноса курса USD/KGS в продовольственную инфляцию (v2)
#
# Скрипт под файл `data_clean_monthly_final.csv`. Зависимости: numpy, pandas, scipy, matplotlib
# (statsmodels НЕ нужен; если он установлен — в конце запускается необязательная сверка).
#
# Что делает:
#   1. Загрузка и проверка данных (индексы vs накопленные m/m, пропуски, сплайс ставки).
#   2. Построение переменных: логарифмы, асимметричная декомпозиция курса (Shin–Yu–Greenwood-Nimmo, 2014).
#   3. Детерминистика: центрированные сезонные дамми + событийные (pulse) дамми.
#   4. Тесты единичного корня: ADF, KPSS, Zivot–Andrews -> порядок интеграции, проверка отсутствия I(2).
#   5. NARDL в форме UECM, оцененный МНК: подбор лагов по BIC с фильтром на автокорреляцию остатков.
#   6. Bounds-тест Песарана–Шина–Смита (F и t), долгосрочные мультипликаторы (-theta/rho, delta-метод, HAC),
#      тесты Вальда на долго- и краткосрочную асимметрию, динамические мультипликаторы с доверительными
#      интервалами (Монте-Карло по HAC-ковариации).
#   7. Диагностика: Бройш–Годфри, ARCH-LM, Бройш–Паган (Кёнкер), Харке–Бера, RESET, CUSUM/CUSUMSQ
#      (рекурсивные остатки, границы Брауна–Дурбина–Эванса), выбросы -> кандидаты в дамми, VIF.
#   8. Набор спецификаций (SPECS): food / nonfood / all, относительная цена food/nonfood (прямой тест H2),
#      симметричный ARDL-бенчмарк и ~18 проверок устойчивости (сезонность, дамми, шок 2022, подвыборки,
#      лаги, HAC, контроли). Любую спецификацию можно добавить в SPECS одной строкой.
#   9. Краткосрочная модель в разностях (работает и без соинтеграции) — основной инструмент, если bounds-тест
#      не подтверждает долгосрочную связь.
#
# ВАЖНО О ЗНАКАХ И КОНВЕНЦИЯХ (в старом скрипте именно здесь были ошибки):
#   * USD/KGS = сомов за 1 доллар. Рост курса = ОБЕСЦЕНЕНИЕ сома.
#   * Конвенция SYG: x_pos = накопленная сумма положительных приращений ln(курса) (обесценение, >= 0, не убывает),
#                    x_neg = накопленная сумма отрицательных приращений (укрепление, <= 0, не возрастает).
#     Коэффициенты при x_pos и x_neg — эластичности цены по курсу при росте/падении курса соответственно.
#     Симметрия <=> beta_pos = beta_neg (обычный линейный тест). Ожидаемые знаки обоих: "+".
#     "Ракеты и перья" (цены вниз липкие): beta_neg < beta_pos.
#   * Долгосрочный мультипликатор = -theta/rho (rho<0 — скорость коррекции). Знак НЕ переворачивается.
#
# Запуск:  python nardl_analysis_audited.py   (CSV рядом со скриптом либо поправьте CONFIG["DATA_PATH"])

# %%
# ============================================================================
# БЛОК 0. ИМПОРТЫ
# ============================================================================
import os
import sys
import warnings
import itertools

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
plt.rcParams["font.family"] = "DejaVu Sans"

# %%
# ============================================================================
# БЛОК 1. КОНФИГУРАЦИЯ (здесь меняется всё нужное)
# ============================================================================
CONFIG = {
    "DATA_PATH": "data_clean_monthly_final.csv",
    "OUTPUT_DIR": "nardl_audited_output",          # сюда пишутся таблицы CSV, графики PNG и report.txt
    "SHOW_PLOTS": False,                   # True -> plt.show() (для Jupyter); False -> только сохранять
    "PLOT_ALL_SPECS": False,               # False -> графики только для основных спецификаций (MAIN_SPECS)
    "SIGNIFICANCE": 0.05,

    # --- детерминистика ---
    "SEASONAL_DUMMIES": True,              # 11 центрированных месячных дамми в ECM (пищевые цены сильно сезонны)
    # Событийные дамми (pulse = 1 в указанных месяцах, включительно). В UECM (уравнение для Δy) разовый
    # импульс означает разовый сдвиг УРОВНЯ цен. Формат: имя -> (начало, конец) 'YYYY-MM'.
    # Дамми без единицы в рабочей выборке (напр. 2010 в выборке с 2016) отбрасываются автоматически.
    "EVENT_DUMMIES": {
        "d_2010_unrest": ("2010-04", "2010-06"),   # Апрельская революция и июньские события 2010
        "d_2014_ruble": ("2014-12", "2015-01"),    # обвал рубля, тарифные скачки января 2015
        "d_2020_covid": ("2020-03", "2020-05"),    # COVID: паника, ограничения
        "d_2022_war": ("2022-03", "2022-04"),      # валютный шок марта–апреля 2022
    },

    # --- декомпозиция курса ---
    "ASYM_THRESHOLD": 0.0,                 # |Δln(курс)| <= порога считается "нет изменения" (SYG: 0)

    # --- единичные корни ---
    "UR_IC": "aic",                        # выбор лагов ADF
    "UR_SEASONAL": True,                   # добавлять сезонные дамми в ADF/ZA-регрессии
    "RUN_ZA": True,                        # тест Завота–Эндрюса (структурный сдвиг)
    "ZA_TRIM": 0.15,

    # --- NARDL / UECM ---
    "MAX_P": 4,                            # лаги Δy: p = 1..MAX_P (p-1 лагов разностей)
    "MAX_Q_ASYM": 4,                       # число членов Δx_pos/Δx_neg: 1..MAX_Q_ASYM (1 = только contemporaneous)
    "MIN_Q_LIN": 0,                        # минимум членов ΔZ контролей в ECM
    "MAX_Q_LIN": 3,                        # максимум членов ΔZ контролей
    # краткосрочная модель в разностях (без уровней; описательная модель):
    "RUN_SHORT_RUN": True,
    "MAX_Q_ASYM_SR": 6,                    # перенос курса идёт несколько месяцев -> окно шире
    "MIN_Q_LIN_SR": 1,                     # контроли (ΔFAO, ΔRUB, Δпереводы) входят минимум одновременно
    "MAX_Q_LIN_SR": 3,
    "LAG_IC": "bic",
    "REQUIRE_NO_AUTOCORR": True,           # из моделей по возрастанию IC берём первую, прошедшую тест BG
    "BG_LAGS_SELECT": 6,
    "BG_LAGS_REPORT": 12,
    "HAC_MAXLAGS": None,                   # None -> правило Ньюи–Уэста: floor(4*(n/100)^(2/9))

    # --- динамические мультипликаторы ---
    "MULT_HORIZON": 36,
    "MC_DRAWS": 3000,
    "MC_SEED": 20260101,
    "CI_LEVEL": 0.90,

    # --- какие спецификации запускать (ключи SPECS) ---
    "RUN_SPECS": None,                     # None -> все
    "MAIN_SPECS": ["food", "nonfood", "all", "rel"],
}

# Переменные, которые входят в УРОВНЯХ (проценты). Все остальные входят в логарифмах.
LEVEL_COLS = {"mp_rate", "policy_rate"}

BASE_SPEC = {
    "label": "",
    "dep": "cpi_food_idx",                 # цепной индекс цен (база дек. 2009 = 100), берётся в ln
    "asym": ["usdkgs_avg"],                # переменные, раскладываемые на pos/neg
    "linear": ["rubkgs_avg", "remit_net_musd", "fao_food"],   # линейные контроли (в долгосрочном соотношении)
    "events": True,                        # включать событийные дамми
    "seasonal": True,                      # включать сезонные дамми
    "sample_start": None,
    "sample_end": None,
    "asym_threshold": None,                # None -> CONFIG["ASYM_THRESHOLD"]
    "event_dummies": None,                 # None -> CONFIG["EVENT_DUMMIES"]; dict того же формата — переопределить
    "sa": False,                           # True: сезонно скорректировать ln(dep) и ln(переводы) вместо сезонных дамми
    "fixed_lags": None,                    # (p, q_asym, q_lin) — зафиксировать лаги вместо подбора
    "hac_lags": None,                      # None -> CONFIG["HAC_MAXLAGS"] / правило Ньюи–Уэста
    "symmetric": False,                    # True: симметричный ARDL-бенчмарк (первый из linear — курс, без декомпозиции)
}

_EV = CONFIG["EVENT_DUMMIES"]
_EV_NO_WAR = {k: v for k, v in _EV.items() if k != "d_2022_war"}

SPECS = {
    # --- основные: гипотеза H1 про food vs non-food ---
    "food": {"label": "Продовольственный ИПЦ (основная)"},
    "nonfood": {"label": "Непродовольственный ИПЦ", "dep": "cpi_nonfood_idx"},
    "all": {"label": "Общий ИПЦ", "dep": "cpi_all_idx"},
    # относительная цена ln(food) − ln(nonfood): прямой тест H2 (перенос в food сильнее, чем в nonfood?)
    "rel": {"label": "Относительная цена food/nonfood (прямой тест H2)", "dep": "rel_food_nonfood"},
    # --- симметричный бенчмарк (линейный ARDL, без декомпозиции курса) ---
    "food_symmetric": {"label": "Симметричный ARDL (бенчмарк)", "symmetric": True, "asym": [],
                       "linear": ["usdkgs_avg", "rubkgs_avg", "remit_net_musd", "fao_food"]},
    # --- устойчивость (по продовольственному ИПЦ) ---
    "food_no_events": {"label": "Без событийных дамми", "events": False},
    "food_sa": {"label": "Сезонная корректировка вместо дамми", "sa": True, "seasonal": False},
    "food_usd_eop": {"label": "Курс на конец периода", "asym": ["usdkgs_eop"]},
    "food_thr_0.2pct": {"label": "Порог 0.2% в декомпозиции курса", "asym_threshold": 0.002},
    "food_fao_cereals": {"label": "FAO зерновые вместо FAO food",
                         "linear": ["rubkgs_avg", "remit_net_musd", "fao_cereals"]},
    "food_remit_inflow": {"label": "Валовые переводы",
                          "linear": ["rubkgs_avg", "remit_inflow_musd", "fao_food"]},
    "food_remit_russia": {"label": "Переводы из России",
                          "linear": ["rubkgs_avg", "remit_russia_musd", "fao_food"]},
    "food_no_rub": {"label": "Без RUB/KGS (коллинеарность с USD/KGS)",
                    "linear": ["remit_net_musd", "fao_food"]},
    "food_brent_mprate": {"label": "+ Brent и ставка НБКР",
                          "linear": ["rubkgs_avg", "remit_net_musd", "fao_food", "brent", "mp_rate"]},
    "food_kzt": {"label": "+ KZT/KGS (выборка с 2012)",
                 "linear": ["rubkgs_avg", "remit_net_musd", "fao_food", "kztkgs_avg"],
                 "sample_start": "2012-01"},
    # --- устойчивость к шоку 2022 и подвыборкам ---
    "food_pre_war": {"label": "До войны (по 2021-12)", "sample_end": "2021-12"},
    "food_war_mar_only": {"label": "Шок 2022: одна дамми на март",
                          "event_dummies": {**_EV_NO_WAR, "d_2022_03": ("2022-03", "2022-03")}},
    "food_war_months": {"label": "Шок 2022: отдельные дамми на каждый месяц 2022-02…06",
                        "event_dummies": {**_EV_NO_WAR, **{f"d_2022_{m:02d}": (f"2022-{m:02d}", f"2022-{m:02d}")
                                                           for m in range(2, 7)}}},
    "food_2016_2025": {"label": "Выборка 2016–2025 (как в тексте гипотезы)",
                       "sample_start": "2016-01", "sample_end": "2025-12"},
    "food_from_2016": {"label": "Выборка с 2016-01 по конец", "sample_start": "2016-01"},
    "food_pre_peg": {"label": "До фиксации курса (по 2024-12)", "sample_end": "2024-12"},
    # --- устойчивость к динамике и ковариации ---
    "food_rich_dynamics": {"label": "Богатая динамика (p=2, q_asym=4, q_lin=3)", "fixed_lags": (2, 4, 3)},
    "food_hac8": {"label": "HAC maxlags=8", "hac_lags": 8},
}

# %%
# ============================================================================
# БЛОК 2. ВСПОМОГАТЕЛЬНОЕ: логирование, форматирование, МНК, HAC, Вальд
# ============================================================================


class Tee:
    """Дублирует stdout в файл report.txt."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def hdr(title, char="="):
    print("\n" + char * 100 + f"\n{title}\n" + char * 100)


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def newey_west_lags(n):
    """Newey & West (1994): floor(4*(n/100)^(2/9))."""
    return max(1, int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


def ols_basic(y, X):
    """Быстрый МНК с классической ковариацией (для тестов единичного корня и рекурсий)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    n, k = X.shape
    rss = float(resid @ resid)
    s2 = rss / max(n - k, 1)
    se = np.sqrt(np.clip(np.diag(XtX_inv) * s2, 0, None))
    return beta, resid, rss, se, XtX_inv


class OLS:
    """МНК с HAC (Newey–West, ядро Бартлетта, поправка n/(n-k)) и классической ковариацией."""

    def __init__(self, y, X, hac_lags=None):
        self.index = X.index
        self.names = list(X.columns)
        Xv = X.values.astype(float)
        yv = np.asarray(y, float)
        n, k = Xv.shape
        if np.linalg.matrix_rank(Xv) < k:
            raise ValueError("Матрица регрессоров вырождена (мультиколлинеарность / нулевые столбцы).")
        self.y, self.X = yv, Xv
        self.nobs, self.k = n, k
        self.XtX_inv = np.linalg.inv(Xv.T @ Xv)
        self.beta = self.XtX_inv @ (Xv.T @ yv)
        self.fitted = Xv @ self.beta
        self.resid = yv - self.fitted
        self.rss = float(self.resid @ self.resid)
        self.df_resid = n - k
        self.sigma2 = self.rss / self.df_resid
        self.cov_classic = self.sigma2 * self.XtX_inv
        self.hac_lags = hac_lags if hac_lags is not None else newey_west_lags(n)
        self.cov_hac = self._hac(self.hac_lags)
        self.bse_classic = np.sqrt(np.diag(self.cov_classic))
        self.bse = np.sqrt(np.diag(self.cov_hac))
        self.tvalues = self.beta / self.bse
        self.pvalues = 2 * (1 - stats.norm.cdf(np.abs(self.tvalues)))   # HAC -> z-распределение
        tss = float(((yv - yv.mean()) ** 2).sum())
        self.r2 = 1 - self.rss / tss
        self.adj_r2 = 1 - (1 - self.r2) * (n - 1) / self.df_resid
        self.loglik = -0.5 * n * (np.log(2 * np.pi) + np.log(self.rss / n) + 1)
        self.aic = -2 * self.loglik + 2 * k
        self.bic = -2 * self.loglik + np.log(n) * k
        self.leverage = np.einsum("ij,jk,ik->i", Xv, self.XtX_inv, Xv)

    def _hac(self, L):
        u = self.X * self.resid[:, None]
        S = u.T @ u
        for l in range(1, L + 1):
            w = 1.0 - l / (L + 1.0)
            G = u[l:].T @ u[:-l]
            S += w * (G + G.T)
        n, k = self.X.shape
        return (n / (n - k)) * self.XtX_inv @ S @ self.XtX_inv

    def idx(self, name):
        return self.names.index(name)

    def wald(self, R, r=None, robust=True):
        """Линейный тест R beta = r. Возвращает dict: W, chi2-p, F, F-p, df."""
        R = np.atleast_2d(np.asarray(R, float))
        r = np.zeros(R.shape[0]) if r is None else np.asarray(r, float)
        V = self.cov_hac if robust else self.cov_classic
        d = R @ self.beta - r
        W = float(d @ np.linalg.solve(R @ V @ R.T, d))
        q = R.shape[0]
        F = W / q
        return {"W": W, "p_chi2": 1 - stats.chi2.cdf(W, q), "F": F,
                "p_F": 1 - stats.f.cdf(F, q, self.df_resid), "df": q}

    def table(self):
        return pd.DataFrame({"coef": self.beta, "se_HAC": self.bse, "z": self.tvalues,
                             "p": self.pvalues, "se_classic": self.bse_classic}, index=self.names)


def wald_from_terms(res, plus, minus):
    """H0: sum(coef[plus]) = sum(coef[minus])."""
    R = np.zeros(res.k)
    for n_ in plus:
        R[res.idx(n_)] += 1
    for n_ in minus:
        R[res.idx(n_)] -= 1
    return res.wald(R)


# %%
# ============================================================================
# БЛОК 3. ЗАГРУЗКА И ПРОВЕРКА ДАННЫХ
# ============================================================================
def load_data(cfg):
    path = cfg["DATA_PATH"]
    if not os.path.exists(path):                       # запасной вариант: CSV лежит рядом со скриптом
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(path)) \
            if "__file__" in globals() else path
        if os.path.exists(alt):
            path = alt
        else:
            raise FileNotFoundError(f"Не найден файл данных: {cfg['DATA_PATH']} (поправьте CONFIG['DATA_PATH'])")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    df.index = df.index.to_period("M").to_timestamp()           # начало месяца (MS)
    if df.index.duplicated().any():
        raise ValueError("Дубликаты дат в данных.")
    full = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    miss = full.difference(df.index)
    if len(miss):
        print(f"[ПРЕДУПРЕЖДЕНИЕ] пропущены месяцы: {list(miss.strftime('%Y-%m'))} -> вставлены NaN")
        df = df.reindex(full)
    df.index.freq = "MS"

    # --- сплайс ставки: учётная ставка НБКР с 2014-03, до этого — недельная доходность (колонка 2010–2014) ---
    if "policy_rate" in df and "nbkr_weekly_yield_2010_2014" in df:
        overlap = df["policy_rate"].notna() & df["nbkr_weekly_yield_2010_2014"].notna()
        if overlap.any():
            print("[ПРЕДУПРЕЖДЕНИЕ] policy_rate и доходность 2010–2014 пересекаются — приоритет у policy_rate.")
        df["mp_rate"] = df["policy_rate"].fillna(df["nbkr_weekly_yield_2010_2014"])

    return df


def validate_data(df):
    hdr("ПРОВЕРКА ДАННЫХ", "-")
    print(f"Период: {df.index.min():%Y-%m} … {df.index.max():%Y-%m}, наблюдений: {len(df)}")
    na = df.isna().sum()
    na = na[na > 0]
    print("Пропуски (всего по колонке):", na.to_dict() if len(na) else "нет")
    for col in df.columns:
        s = df[col]
        if s.notna().any():
            interior = s.loc[s.first_valid_index():s.last_valid_index()].isna().sum()
            if interior:
                print(f"[ПРЕДУПРЕЖДЕНИЕ] {col}: {interior} пропусков ВНУТРИ ряда")
    # цепные индексы vs накопленные m/m
    for k in ["all", "food", "nonfood"]:
        mm, idx = f"cpi_{k}_mm", f"cpi_{k}_idx"
        if mm in df and idx in df:
            diff = ((df[mm] / 100).cumprod() * 100 - df[idx]).abs().max()
            flag = "OK" if diff < 0.05 else "ПРОВЕРЬТЕ"
            print(f"cpi_{k}: max|идекс − cumprod(m/m)| = {diff:.4f}  [{flag}]")
    for c in ["usdkgs_avg", "rubkgs_avg", "remit_net_musd", "fao_food", "brent"]:
        if c in df:
            r = np.log(df[c]).diff().abs()
            print(f"{c}: макс. |Δln| = {r.max():.3f} ({r.idxmax():%Y-%m}); значения <=0: {(df[c] <= 0).sum()}")
    ex = np.log(df["usdkgs_avg"]).diff().dropna()
    print(f"USD/KGS: рост {int((ex > 0).sum())} мес., падение {int((ex < 0).sum())} мес., "
          f"|Δ|<0.05%: {int((ex.abs() < 5e-4).sum())} мес. (почти фиксированный курс в 2025–26 -> см. spec food_thr_0.2pct)")


# %%
# ============================================================================
# БЛОК 4. ПЕРЕМЕННЫЕ: логарифмы, асимметричная декомпозиция, детерминистика
# ============================================================================
REL = "rel_food_nonfood"       # производная переменная: ln(ИПЦ food) − ln(ИПЦ nonfood)


def feature_name(col):
    if col == REL:
        return "ln_rel"
    return col if col in LEVEL_COLS else f"ln_{col}"


def seasonal_adjust_log(s):
    """Сезонная корректировка ln-ряда классической аддитивной декомпозицией (тренд = центр. скользящее 2×12,
    сезонные факторы фиксированы по календарным месяцам, центрированы к нулю). Без statsmodels."""
    s = s.dropna()
    w = np.r_[0.5, np.ones(11), 0.5] / 12.0
    trend = pd.Series(np.full(len(s), np.nan), index=s.index)
    trend.iloc[6:-6] = np.convolve(s.values, w, mode="valid")
    factor = (s - trend).groupby(s.index.month).mean()
    factor = factor - factor.mean()
    return s - s.index.month.map(factor).values


def feature_series(raw, col):
    if col == REL:
        return np.log(raw["cpi_food_idx"]) - np.log(raw["cpi_nonfood_idx"])
    if col not in raw:
        raise KeyError(f"Колонка '{col}' отсутствует в данных.")
    return raw[col].copy() if col in LEVEL_COLS else np.log(raw[col])


def partial_sums(series, thr=0.0):
    """SYG (2014): x_pos = cumsum(max(Δx,0)) >= 0; x_neg = cumsum(min(Δx,0)) <= 0. Δx с |Δx|<=thr обнуляется."""
    if not np.isfinite(series).all():
        raise ValueError("Пропуск или бесконечность в разлагаемом курсе")
    d = series.diff().fillna(0.0)
    pos = d.where(d > thr, 0.0)
    neg = d.where(d < -thr, 0.0)
    return pos.cumsum(), neg.cumsum()


def resolve_spec(name, cfg):
    spec = dict(BASE_SPEC)
    spec.update(SPECS[name])
    spec["name"] = name
    if spec["asym_threshold"] is None:
        spec["asym_threshold"] = cfg["ASYM_THRESHOLD"]
    return spec


def build_levels(raw, spec):
    """Датафрейм уровней: dep, [x_pos, x_neg]*, линейные контроли. Обрезается по краям без NaN."""
    cols = {}
    dep = feature_name(spec["dep"])
    cols[dep] = feature_series(raw, spec["dep"])
    if spec["sa"]:
        cols[dep] = seasonal_adjust_log(cols[dep]).reindex(cols[dep].index)
    asym_pairs = []
    for a in spec["asym"]:
        base = feature_name(a)
        pos, neg = partial_sums(feature_series(raw, a), spec["asym_threshold"])
        cols[base + "_pos"], cols[base + "_neg"] = pos, neg
        asym_pairs.append((base + "_pos", base + "_neg"))
    lin = []
    for l in spec["linear"]:
        ser = feature_series(raw, l)
        if spec["sa"] and l.startswith("remit_"):
            ser = seasonal_adjust_log(ser).reindex(ser.index)
        cols[feature_name(l)] = ser
        lin.append(feature_name(l))
    L = pd.DataFrame(cols)
    if spec["sample_start"]:
        L = L.loc[spec["sample_start"]:]
    if spec["sample_end"]:
        L = L.loc[:spec["sample_end"]]
    ok = L.notna().all(axis=1)
    if not ok.any():
        raise ValueError("Нет полных наблюдений в выбранной выборке.")
    L = L.loc[ok.idxmax(): ok[::-1].idxmax()]
    if L.isna().any().any():
        raise ValueError(f"Пропуски внутри выборки: {L.isna().sum()[L.isna().sum() > 0].to_dict()}")
    meta = {"dep": dep, "asym_pairs": asym_pairs, "linear": lin,
            "asym_cols": [c for p in asym_pairs for c in p]}
    return L, meta


def seasonal_dummies(index):
    """Центрированные месячные дамми (сумма за год = 0): 1[month=m] − 1/12, m=1..11."""
    return pd.DataFrame({f"s_{m:02d}": (index.month == m).astype(float) - 1.0 / 12 for m in range(1, 12)},
                        index=index)


def event_dummies(index, events):
    out = {}
    for name, (a, b) in events.items():
        start, end = pd.Timestamp(a + "-01"), pd.Timestamp(b + "-01")
        out[name] = ((index >= start) & (index <= end)).astype(float)
    return pd.DataFrame(out, index=index)


def build_fixed(index, spec, cfg):
    parts = []
    if spec["seasonal"] and cfg["SEASONAL_DUMMIES"]:
        parts.append(seasonal_dummies(index))
    ev = spec["event_dummies"] if spec["event_dummies"] is not None else cfg["EVENT_DUMMIES"]
    if spec["events"] and ev:
        parts.append(event_dummies(index, ev))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=index)


# %%
# ============================================================================
# БЛОК 5. ТЕСТЫ ЕДИНИЧНОГО КОРНЯ: ADF, KPSS, Zivot–Andrews
# ============================================================================
# Критические значения MacKinnon (2010), поправка на размер выборки: tau_inf + b1/T + b2/T^2 + b3/T^3
_ADF_CV = {
    "c": {0.01: (-3.43035, -6.5393, -16.786, -79.433), 0.05: (-2.86154, -2.8903, -4.234, -40.040),
          0.10: (-2.56677, -1.5384, -2.809, 0.0)},
    "ct": {0.01: (-3.95877, -9.0531, -28.428, -134.155), 0.05: (-3.41049, -4.3904, -9.036, -45.374),
           0.10: (-3.12705, -2.5856, -3.925, -22.380)},
}
_KPSS_CV = {"c": {0.10: 0.347, 0.05: 0.463, 0.01: 0.739}, "ct": {0.10: 0.119, 0.05: 0.146, 0.01: 0.216}}
# Zivot & Andrews (1992): A — сдвиг уровня, B — сдвиг тренда, C — оба
_ZA_CV = {"c": {0.01: -5.34, 0.05: -4.80, 0.10: -4.58}, "t": {0.01: -4.93, 0.05: -4.42, 0.10: -4.11},
          "both": {0.01: -5.57, 0.05: -5.08, 0.10: -4.82}}


def adf_cv(regression, nobs):
    return {a: sum(c / nobs ** i for i, c in enumerate(coefs)) for a, coefs in _ADF_CV[regression].items()}


def _adf_core(y, k, regression, extra, s):
    n = len(y)
    t = np.arange(s, n)
    dy = y[t] - y[t - 1]
    cols = [np.ones(len(t))]
    if regression == "ct":
        cols.append(t.astype(float))
    cols.append(y[t - 1])
    for i in range(1, k + 1):
        cols.append(y[t - i] - y[t - i - 1])
    X = np.column_stack(cols)
    if extra is not None:
        X = np.column_stack([X, extra[t]])
    beta, resid, rss, se, _ = ols_basic(dy, X)
    g = 1 + (regression == "ct")
    return beta[g] / se[g], rss, len(t), X.shape[1]


def adf_test(y, regression="c", maxlag=None, ic="aic", extra=None, both_ic=False):
    """ADF. both_ic=True: дополнительно считает вариант с другим IC и помечает чувствительность к выбору лагов."""
    if both_ic:
        a = adf_test(y, regression, maxlag, "aic", extra)
        b = adf_test(y, regression, maxlag, "bic", extra)
        out = dict(a if ic == "aic" else b)
        out["stat_aic"], out["stat_bic"] = a["stat"], b["stat"]
        out["lags_aic"], out["lags_bic"] = a["lags"], b["lags"]
        out["reject5_any"] = bool(a["reject5"] or b["reject5"])
        out["reject5"] = bool(a["reject5"] and b["reject5"])
        out["lag_sensitive"] = a["reject5"] != b["reject5"]
        return out
    y = np.asarray(y, float)
    n = len(y)
    maxlag = maxlag if maxlag is not None else int(np.ceil(12 * (n / 100.0) ** 0.25))
    best = None
    for k in range(0, maxlag + 1):
        _, rss, m, npar = _adf_core(y, k, regression, extra, maxlag + 1)
        crit = m * np.log(rss / m) + (2 if ic == "aic" else np.log(m)) * npar
        if best is None or crit < best[0]:
            best = (crit, k)
    k = best[1]
    stat, _, m, _ = _adf_core(y, k, regression, extra, k + 1)
    cv = adf_cv(regression, m)
    return {"stat": stat, "lags": k, "nobs": m, "cv": cv, "reject5": bool(stat < cv[0.05]),
            "reject5_any": bool(stat < cv[0.05]), "lag_sensitive": False}


def kpss_test(y, regression="c", lags=None):
    y = np.asarray(y, float)
    n = len(y)
    X = np.ones((n, 1)) if regression == "c" else np.column_stack([np.ones(n), np.arange(n)])
    _, e, _, _, _ = ols_basic(y, X)
    S = np.cumsum(e)
    L = lags if lags is not None else int(8 * (n / 100.0) ** 0.25)
    s2 = e @ e / n
    for l in range(1, L + 1):
        s2 += 2 * (1 - l / (L + 1.0)) * (e[l:] @ e[:-l]) / n
    stat = float((S @ S) / (n ** 2 * s2))
    cv = _KPSS_CV[regression]
    return {"stat": stat, "lags": L, "cv": cv, "reject5": stat > cv[0.05]}


def zivot_andrews(y, model="c", trim=0.15, maxlag=None, ic="aic", extra=None):
    """ZA (1992): минимум ADF-t по возможным датам сдвига. Лаги фиксируются из ADF с трендом."""
    y = np.asarray(y, float)
    n = len(y)
    k = adf_test(y, "ct", maxlag, ic, extra)["lags"]
    best = (np.inf, None)
    for tb in range(max(int(trim * n), k + 2), int((1 - trim) * n)):
        t = np.arange(k + 1, n)
        dy = y[t] - y[t - 1]
        cols = [np.ones(len(t)), t.astype(float), y[t - 1]]
        if model in ("c", "both"):
            cols.append((t > tb).astype(float))
        if model in ("t", "both"):
            cols.append(np.where(t > tb, t - tb, 0).astype(float))
        for i in range(1, k + 1):
            cols.append(y[t - i] - y[t - i - 1])
        X = np.column_stack(cols)
        if extra is not None:
            X = np.column_stack([X, extra[t]])
        beta, _, _, se, _ = ols_basic(dy, X)
        tstat = beta[2] / se[2]
        if tstat < best[0]:
            best = (tstat, tb)
    return {"stat": best[0], "break_pos": best[1], "lags": k, "cv": _ZA_CV[model],
            "reject5": best[0] < _ZA_CV[model][0.05]}


def classify_integration(r):
    """Решение об I(d) по набору тестов (явные правила, без «магии»)."""
    adf_c, adf_ct, kp_c, kp_ct = r["adf_c"], r["adf_ct"], r["kpss_c"], r["kpss_ct"]
    d_adf, d_kp = r["d_adf_c"], r["d_kpss_c"]
    # ADF считается «отвергающим» только если отвергает И при AIC, И при BIC (устойчивость к выбору лагов)
    sens = any(r[k].get("lag_sensitive") for k in ("adf_c", "adf_ct"))
    tag = "; ВНИМАНИЕ: вывод ADF зависит от выбора лагов (AIC vs BIC) -> порядок интеграции НЕОДНОЗНАЧЕН, " \
          "bounds-тест допускает смесь I(0)/I(1), но трактуйте осторожно" if sens else ""
    if d_adf.get("lag_sensitive"):
        return "I(?)", "ADF первой разности чувствителен к лагам. Требуется проверка."
    if sens and (adf_c["reject5_any"] or adf_ct["reject5_any"]) and d_adf["reject5"]:
        return "I(1)/I(0)?", "ADF то отвергает, то нет в зависимости от лагов" + tag
    if adf_c["reject5"] and not kp_c["reject5"]:
        return "I(0)", "ADF отвергает единичный корень, KPSS не отвергает стационарность"
    if adf_ct["reject5"] and not kp_ct["reject5"]:
        return "I(0)+тренд", "стационарен вокруг тренда (ADF-ct и KPSS-ct согласны)"
    if d_adf["reject5"] and not d_kp["reject5"]:
        note = "уровень нестационарен, первая разность стационарна (ADF и KPSS согласны)"
        if adf_c["reject5"] or adf_ct["reject5"]:
            note += "; ВНИМАНИЕ: в уровне ADF частично отвергает -> пограничный случай"
        return "I(1)", note
    if d_adf["reject5"]:
        return "I(1)?", "ADF по разности отвергает, но KPSS по разности противоречит — вероятнее I(1)"
    return "I(2)?!", "разность тоже нестационарна по ADF — ПРОВЕРЬТЕ ряд, bounds-тест неприменим при I(2)"


def run_unit_roots(levels_by_name, cfg):
    hdr("ТЕСТЫ ЕДИНИЧНОГО КОРНЯ (ADF, KPSS; решающее правило — 5%)")
    rows, za_rows, verdicts = [], [], {}
    for name, s in levels_by_name.items():
        y = s.dropna().values.astype(float)
        extra = None
        if cfg["UR_SEASONAL"]:
            extra = seasonal_dummies(s.dropna().index).values
        dy = np.diff(y)
        extra_d = extra[1:] if extra is not None else None
        r = {
            "adf_c": adf_test(y, "c", ic=cfg["UR_IC"], extra=extra, both_ic=True),
            "adf_ct": adf_test(y, "ct", ic=cfg["UR_IC"], extra=extra, both_ic=True),
            "kpss_c": kpss_test(y, "c"),
            "kpss_ct": kpss_test(y, "ct"),
            "d_adf_c": adf_test(dy, "c", ic=cfg["UR_IC"], extra=extra_d, both_ic=True),
            "d_kpss_c": kpss_test(dy, "c"),
        }
        verdict, why = classify_integration(r)
        verdicts[name] = (verdict, why)
        rows.append({
            "variable": name, "n": len(y),
            "ADF_c aic/bic": f"{r['adf_c']['stat_aic']:.2f}/{r['adf_c']['stat_bic']:.2f} ({r['adf_c']['cv'][0.05]:.2f})",
            "ADF_ct aic/bic": f"{r['adf_ct']['stat_aic']:.2f}/{r['adf_ct']['stat_bic']:.2f} ({r['adf_ct']['cv'][0.05]:.2f})",
            "KPSS_c": f"{r['kpss_c']['stat']:.2f} ({r['kpss_c']['cv'][0.05]:.3f})",
            "KPSS_ct": f"{r['kpss_ct']['stat']:.2f} ({r['kpss_ct']['cv'][0.05]:.3f})",
            "ΔADF_c aic/bic": f"{r['d_adf_c']['stat_aic']:.2f}/{r['d_adf_c']['stat_bic']:.2f} ({r['d_adf_c']['cv'][0.05]:.2f})",
            "ΔKPSS_c": f"{r['d_kpss_c']['stat']:.2f} ({r['d_kpss_c']['cv'][0.05]:.3f})",
            "вывод": verdict,
        })
        if cfg["RUN_ZA"]:
            for model, lab in [("c", "сдвиг уровня"), ("both", "уровень+тренд")]:
                for form, series in [("уровень", y), ("Δ", dy)]:
                    ex = extra if form == "уровень" else extra_d
                    z = zivot_andrews(series, model, cfg["ZA_TRIM"], ic=cfg["UR_IC"], extra=ex)
                    idx = s.dropna().index
                    bpos = z["break_pos"] + (0 if form == "уровень" else 1)
                    za_rows.append({
                        "variable": name, "форма": form, "модель ZA": lab, "stat": round(z["stat"], 2),
                        "cv5%": z["cv"][0.05], "дата сдвига": f"{idx[min(bpos, len(idx) - 1)]:%Y-%m}",
                        "отвергает H0 (ед. корень)": bool(z["reject5"])})
    tab = pd.DataFrame(rows).set_index("variable")
    print("В скобках — 5%-ное критическое значение; ADF показан при выборе лагов по AIC / BIC и считается отвергающим "
          "только если отвергает в обоих вариантах. ADF: H0 = единичный корень (отвергаем, если stat < cv). "
          "KPSS: H0 = стационарность (отвергаем, если stat > cv).")
    print(tab.to_string())
    print("\nРешения по порядку интеграции:")
    for k, (v, why) in verdicts.items():
        print(f"  {k:24s} {v:11s} {why}")
    amb = [k for k, (v, _) in verdicts.items() if "?" in v and not v.startswith("I(2)")]
    if amb:
        print(f"\n[!] Неоднозначный порядок интеграции у: {amb}. Это не ломает bounds-тест (допускает I(0)/I(1)), "
              "но выводы по этим переменным надёжнее подтверждать устойчивостью спецификаций.")
    bad = [k for k, (v, _) in verdicts.items() if v.startswith("I(2)")]
    if bad:
        print(f"\n[!!!] I(2) подозрение: {bad}. Условие bounds-теста нарушено — пересмотрите эти ряды.")
    else:
        print("\n[OK] I(2)-рядов не обнаружено: условие применимости bounds-теста (I(0)/I(1)) выполнено.")
    za = pd.DataFrame(za_rows)
    if cfg["RUN_ZA"] and len(za):
        print("\nZivot–Andrews (один эндогенный структурный сдвиг; H0 = единичный корень):")
        print(za.to_string(index=False))
        print("Если по уровню ZA отвергает H0 только при сдвиге — ряд может быть I(0) со сдвигом; "
              "сверяйте с ADF/KPSS и экономикой (2014–15, 2020, 2022).")
    return tab, za, verdicts


# %%
# ============================================================================
# БЛОК 6. NARDL В ФОРМЕ UECM: дизайн-матрица, выбор лагов, оценка
# ============================================================================
# Уравнение (Δ — первая разность, x_pos/x_neg — частичные суммы, Z — линейные контроли):
#   Δy_t = c + ρ y_{t-1} + Σ θ_j X_{j,t-1} + Σ_{i=1}^{p-1} φ_i Δy_{t-i}
#          + Σ_j Σ_{l=0}^{q_j-1} π_{j,l} ΔX_{j,t-l} + дамми (сезонные, событийные) + e_t
def build_design(L, meta, fixed, p, qa, ql, start_pos, with_levels=True):
    """with_levels=False -> модель в разностях (без ρ и уровней): краткосрочный асимметричный перенос."""
    dep = meta["dep"]
    D = L.diff()
    cols = {"const": pd.Series(1.0, index=L.index)}
    info = {"rho": f"{dep}.L1" if with_levels else None, "levels": [], "dy_lags": [], "dx_terms": {},
            "fixed": list(fixed.columns)}
    xs_asym = meta["asym_cols"]
    xs_lin = meta["linear"]
    if with_levels:
        cols[info["rho"]] = L[dep].shift(1)
        for x in xs_asym + xs_lin:
            cols[f"{x}.L1"] = L[x].shift(1)
            info["levels"].append(x)
    for i in range(1, p):
        nm = f"D.{dep}.L{i}"
        cols[nm] = D[dep].shift(i)
        info["dy_lags"].append(nm)
    for x, q in [(x, qa) for x in xs_asym] + [(x, ql) for x in xs_lin]:
        info["dx_terms"][x] = []
        for l in range(q):
            nm = f"D.{x}.L{l}"
            cols[nm] = D[x].shift(l)
            info["dx_terms"][x].append(nm)
    X = pd.DataFrame(cols)
    for c in fixed.columns:
        X[c] = fixed[c]
    y = D[dep].rename(f"D.{dep}")
    X, y = X.iloc[start_pos:], y.iloc[start_pos:]
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[ok], y.loc[ok]
    # дамми без вариации в рабочей выборке (напр. событие вне выборки) выбрасываем
    dropped = [c for c in fixed.columns if c in X and X[c].abs().sum() == 0]
    if dropped:
        X = X.drop(columns=dropped)
        info["fixed"] = [c for c in info["fixed"] if c not in dropped]
    info["dropped_dummies"] = dropped
    return y, X, info


def ar_roots_stable(res, info, p):
    """Корни характеристического полинома AR-части (уровни y) внутри единичного круга?"""
    phi = [res.beta[res.idx(n)] for n in info["dy_lags"]]
    if info["rho"] is None:                       # модель в разностях: AR(p-1) для Δy
        if not phi:
            return 0.0
        return float(np.max(np.abs(np.roots([1.0] + [-c for c in phi]))))
    rho = res.beta[res.idx(info["rho"])]
    if p == 1:
        a = [1 + rho]
    else:
        a = [1 + rho + phi[0]] + [phi[i] - phi[i - 1] for i in range(1, p - 1)] + [-phi[p - 2]]
    roots = np.roots([1.0] + [-c for c in a])
    return float(np.max(np.abs(roots))) if len(roots) else 0.0


def breusch_godfrey(res, nlags):
    e = res.resid
    n = len(e)
    lag_cols = [np.concatenate([np.zeros(l), e[:-l]]) for l in range(1, nlags + 1)]
    Xa = np.column_stack([res.X] + lag_cols)
    _, ea, rss, _, _ = ols_basic(e, Xa)
    r2 = 1 - rss / float(((e - e.mean()) ** 2).sum())
    lm = n * r2
    return lm, 1 - stats.chi2.cdf(lm, nlags)


def select_lags(L, meta, fixed, cfg, with_levels=True):
    hdr("ВЫБОР ЛАГОВ (общая выборка для всех кандидатов)" + ("" if with_levels else " — модель в разностях"), "-")
    sfx = "" if with_levels else "_SR"
    P, QA, QL = cfg["MAX_P"], cfg["MAX_Q_ASYM" + sfx], cfg["MAX_Q_LIN" + sfx]
    QL_MIN = cfg["MIN_Q_LIN" + sfx]
    has_lin = len(meta["linear"]) > 0
    start_pos = max(P - 1, QA - 1, QL - 1 if has_lin else 0) + 1
    rows = []
    qa_range = range(1, QA + 1) if meta["asym_cols"] else [1]
    for p, qa, ql in itertools.product(range(1, P + 1), qa_range, range(QL_MIN if has_lin else 0, (QL if has_lin else 0) + 1)):
        try:
            y, X, info = build_design(L, meta, fixed, p, qa, ql, start_pos, with_levels)
            r = OLS(y, X)
        except (ValueError, np.linalg.LinAlgError) as err:
            print("Пропуск кандидата", p, qa, ql, err)
            continue
        bg_lm, bg_p = breusch_godfrey(r, cfg["BG_LAGS_SELECT"])
        rows.append({"p": p, "q_asym": qa, "q_lin": ql, "k": r.k, "n": r.nobs,
                     "IC": r.bic if cfg["LAG_IC"] == "bic" else r.aic, "BG_p": bg_p,
                     "stable": ar_roots_stable(r, info, p) < 1})
    if not rows:
        raise RuntimeError("Пустая сетка после оценки")
    grid = pd.DataFrame(rows).sort_values("IC").reset_index(drop=True)
    if grid.empty:
        raise RuntimeError("Не удалось оценить ни одной спецификации лагов.")
    cand = grid[grid["stable"]]
    pick = None
    if cfg["REQUIRE_NO_AUTOCORR"]:
        ok = cand[cand["BG_p"] > cfg["SIGNIFICANCE"]]
        if len(ok):
            pick = ok.iloc[0]
    note = ""
    if pick is None:
        pick = cand.iloc[0] if len(cand) else grid.iloc[0]
        if cfg["REQUIRE_NO_AUTOCORR"]:
            note = (f"НИ ОДНА модель не прошла BG(p>{cfg['SIGNIFICANCE']}) — взята лучшая по {cfg['LAG_IC'].upper()}; "
                    "автокорреляция остаётся (HAC-ошибки частично компенсируют).")
    print(f"Критерий: {cfg['LAG_IC'].upper()}, фильтр BG({cfg['BG_LAGS_SELECT']}) > {cfg['SIGNIFICANCE']}: "
          f"{'вкл.' if cfg['REQUIRE_NO_AUTOCORR'] else 'выкл.'}; сетка: {len(grid)} моделей")
    print("Топ-6 по IC:")
    print(grid.head(6).round(4).to_string(index=False))
    print(f"Выбрано: p={int(pick.p)}, q_asym={int(pick.q_asym)}, q_lin={int(pick.q_lin)} "
          f"(BIC={pick.IC:.2f}, BG_p={pick.BG_p:.3f})")
    if note:
        print("[!]", note)
    return int(pick.p), int(pick.q_asym), int(pick.q_lin), grid


# %%
# ============================================================================
# БЛОК 7. BOUNDS-ТЕСТ, ДОЛГОСРОЧНЫЕ МУЛЬТИПЛИКАТОРЫ, АСИММЕТРИЯ
# ============================================================================
# Pesaran, Shin & Smith (2001), Table CI(iii) (F; неограниченная константа, без тренда) и CII(iii) (t),
# асимптотические. k — число долгосрочных регрессоров (x_pos и x_neg считаются отдельно).
_PSS_F = {  # k: {уровень: (I(0) нижняя, I(1) верхняя)}
    1: {0.10: (4.04, 4.78), 0.05: (4.94, 5.73), 0.01: (6.84, 7.84)},
    2: {0.10: (3.17, 4.14), 0.05: (3.79, 4.85), 0.01: (5.15, 6.36)},
    3: {0.10: (2.72, 3.77), 0.05: (3.23, 4.35), 0.01: (4.29, 5.61)},
    4: {0.10: (2.45, 3.52), 0.05: (2.86, 4.01), 0.01: (3.74, 5.06)},
    5: {0.10: (2.26, 3.35), 0.05: (2.62, 3.79), 0.01: (3.41, 4.68)},
    6: {0.10: (2.12, 3.23), 0.05: (2.45, 3.61), 0.01: (3.15, 4.43)},
    7: {0.10: (2.03, 3.13), 0.05: (2.32, 3.50), 0.01: (2.96, 4.26)},
    8: {0.10: (1.95, 3.06), 0.05: (2.22, 3.39), 0.01: (2.79, 4.10)},
    9: {0.10: (1.88, 2.99), 0.05: (2.14, 3.30), 0.01: (2.65, 3.97)},
    10: {0.10: (1.83, 2.94), 0.05: (2.06, 3.24), 0.01: (2.54, 3.86)},
}
_PSS_T = {
    1: {0.10: (-2.57, -2.91), 0.05: (-2.86, -3.22), 0.01: (-3.43, -3.82)},
    2: {0.10: (-2.57, -3.21), 0.05: (-2.86, -3.53), 0.01: (-3.43, -4.10)},
    3: {0.10: (-2.57, -3.46), 0.05: (-2.86, -3.78), 0.01: (-3.43, -4.37)},
    4: {0.10: (-2.57, -3.66), 0.05: (-2.86, -3.99), 0.01: (-3.43, -4.60)},
    5: {0.10: (-2.57, -3.86), 0.05: (-2.86, -4.19), 0.01: (-3.43, -4.79)},
    6: {0.10: (-2.57, -4.04), 0.05: (-2.86, -4.38), 0.01: (-3.43, -4.99)},
}


def bounds_test(L, meta, fixed, p, qa, ql, res, info):
    """F-тест H0: ρ=θ=0 (классическая ковариация, как требуют PSS) + t-тест на ρ + HAC-версия F."""
    names_zero = [info["rho"]] + [f"{x}.L1" for x in info["levels"]]
    keep = [c for c in res.names if c not in names_zero]
    Xr = pd.DataFrame(res.X, columns=res.names)[keep]
    rss_r = ols_basic(res.y, Xr.values)[2]
    q = len(names_zero)
    F = ((rss_r - res.rss) / q) / (res.rss / res.df_resid)
    ir = res.idx(info["rho"])
    t_rho = res.beta[ir] / res.bse_classic[ir]
    R = np.zeros((q, res.k))
    for i, nm in enumerate(names_zero):
        R[i, res.idx(nm)] = 1
    F_hac = res.wald(R)["F"]
    k = len(info["levels"])
    out = {"k": k, "F": F, "F_hac": F_hac, "t_rho": t_rho, "q": q}
    tabF = _PSS_F.get(k)
    # 5% row for k=7, PSS Case III. Other t significance levels are not used.
    tabT = {0.05: (-2.86, -4.57)} if k == 7 else _PSS_T.get(k)
    out["F_bounds"] = tabF
    out["t_bounds"] = tabT
    verdict = "n/a (k вне таблицы)"
    if tabF:
        lo, hi = tabF[0.05]
        verdict = ("F выше верхней границы 5%" if F > hi else
                   "F ниже нижней границы 5%" if F < lo else
                   "НЕОПРЕДЕЛЁННО (F между границами 5%)")
        lv = [lv for lv in (0.01, 0.05, 0.10) if F > tabF[lv][1]]
        out["F_level"] = f"{min(lv):.0%}" if lv else "—"
    out["verdict"] = verdict
    t_ok = None
    if tabT:
        lo, hi = tabT[0.05]
        out["t_verdict"] = ("t ниже верхней (I(1)) границы 5% -> поддерживает соинтеграцию" if t_rho < hi else
                            "t выше нижней границы 5% -> НЕ поддерживает" if t_rho > lo else
                            "t между границами 5% -> неопределённо")
        t_ok = bool(t_rho < hi)
    else:
        out["t_verdict"] = "n/a"
    F_ok = bool(tabF) and bool(F > tabF[0.05][1])
    F_no = bool(tabF) and bool(F < tabF[0.05][0])
    out["confirmed"] = bool(F_ok and t_ok is True)
    if not tabF or not np.isfinite(F) or (F_ok and (t_ok is None or not np.isfinite(t_rho))):
        out["code"] = "н/д"
        out["final"] = "Недостаточно данных для решения"
    elif F_ok and t_ok is False:
        out["code"] = "вырожденный (ρ≈0)"
        out["final"] = "F выше границы, t(ρ) не подтверждает. Долгосрочные оценки ненадёжны."
    elif out["confirmed"]:
        out["code"] = "ЕСТЬ"
        out["final"] = "Пройдены два порога, требуется проверка на вырождение (F выше верхней границы 5%, t(ρ) ниже верхней границы)"
    elif F_no:
        out["code"] = "нет"
        out["final"] = "H0 об отсутствии связи в уровнях не отвергается (F ниже нижней границы 5%)"
    else:
        out["code"] = "неопределённо"
        out["final"] = "НЕОПРЕДЕЛЁННО (F между границами 5%) -> долгосрочные оценки не интерпретировать"
    return out


def long_run_table(res, info, p):
    """L_j = −θ_j/ρ; SE — delta-метод по HAC-ковариации. ρ<0 -> положительное θ даёт положительный L."""
    ir = res.idx(info["rho"])
    rho = res.beta[ir]
    rows = []
    for x in info["levels"]:
        ix = res.idx(f"{x}.L1")
        th = res.beta[ix]
        L_ = -th / rho
        g = np.zeros(res.k)
        g[ix] = -1.0 / rho
        g[ir] = th / rho ** 2
        se = float(np.sqrt(g @ res.cov_hac @ g))
        z = L_ / se
        rows.append({"variable": x, "long_run": L_, "se_HAC": se, "z": z,
                     "p": 2 * (1 - stats.norm.cdf(abs(z))), "theta": th})
    return pd.DataFrame(rows).set_index("variable")


def asymmetry_tests(res, info, meta):
    out = []
    for pos, neg in meta["asym_pairs"]:
        if info["rho"] is not None:
            lr = wald_from_terms(res, [f"{pos}.L1"], [f"{neg}.L1"])    # θ+ = θ−  <=>  L+ = L− (общий ρ)
        else:
            lr = {"F": np.nan, "p_F": np.nan}
        sr_sum = wald_from_terms(res, info["dx_terms"][pos], info["dx_terms"][neg])
        sr_0 = wald_from_terms(res, [info["dx_terms"][pos][0]], [info["dx_terms"][neg][0]])
        out.append({"pair": f"{pos} vs {neg}", "LR_F": lr["F"], "LR_p": lr["p_F"],
                    "SR_sum_F": sr_sum["F"], "SR_sum_p": sr_sum["p_F"],
                    "SR_impact_F": sr_0["F"], "SR_impact_p": sr_0["p_F"],
                    "SR_sum_pos": sum(res.beta[res.idx(n)] for n in info["dx_terms"][pos]),
                    "SR_sum_neg": sum(res.beta[res.idx(n)] for n in info["dx_terms"][neg]),
                    "SR_impact_pos": res.beta[res.idx(info["dx_terms"][pos][0])],
                    "SR_impact_neg": res.beta[res.idx(info["dx_terms"][neg][0])]})
    return pd.DataFrame(out).set_index("pair")


# %%
# ============================================================================
# БЛОК 8. ДИНАМИЧЕСКИЕ МУЛЬТИПЛИКАТОРЫ (симуляция ECM) + Монте-Карло доверительные интервалы
# ============================================================================
def simulate_response(B, names, info, shock_var, H):
    """Отклик ln(y) на единичный сдвиг частичной суммы shock_var. B: (N, k) наборы коэффициентов.
    Возвращает массив (N, H+1) накопленных откликов уровня y (эластичность)."""
    idx = {n: i for i, n in enumerate(names)}
    N = B.shape[0]
    rho = B[:, idx[info["rho"]]] if info["rho"] else np.zeros(N)
    y = np.zeros((N, H + 1))
    dy = np.zeros((N, H + 1))
    for t in range(H + 1):
        ylag = y[:, t - 1] if t > 0 else np.zeros(N)
        val = rho * ylag
        for v in info["levels"]:
            if v == shock_var and t > 0:
                val = val + B[:, idx[f"{v}.L1"]] * 1.0           # X_{t-1}=1 после шока в t=0
        for i, nm in enumerate(info["dy_lags"], start=1):
            if t - i >= 0:
                val = val + B[:, idx[nm]] * dy[:, t - i]
        for v, terms in info["dx_terms"].items():
            if v != shock_var:
                continue
            for l, nm in enumerate(terms):
                if t - l == 0:                                     # ΔX = 1 только в t=0
                    val = val + B[:, idx[nm]]
        dy[:, t] = val
        y[:, t] = ylag + val
    return y


def dynamic_multipliers(res, info, meta, cfg):
    H = cfg["MULT_HORIZON"]
    out = {}
    rng = np.random.default_rng(cfg["MC_SEED"])
    draws = rng.multivariate_normal(res.beta, res.cov_hac, size=cfg["MC_DRAWS"])
    a = (1 - cfg["CI_LEVEL"]) / 2
    for pos, neg in meta["asym_pairs"]:
        point_p = simulate_response(res.beta[None, :], res.names, info, pos, H)[0]
        point_n = simulate_response(res.beta[None, :], res.names, info, neg, H)[0]
        dp = simulate_response(draws, res.names, info, pos, H)
        dn = simulate_response(draws, res.names, info, neg, H)
        df = pd.DataFrame({
            "h": np.arange(H + 1),
            "m_pos": point_p, "m_pos_lo": np.quantile(dp, a, axis=0), "m_pos_hi": np.quantile(dp, 1 - a, axis=0),
            "m_neg": point_n, "m_neg_lo": np.quantile(dn, a, axis=0), "m_neg_hi": np.quantile(dn, 1 - a, axis=0),
            "asym": point_p - point_n,
            "asym_lo": np.quantile(dp - dn, a, axis=0), "asym_hi": np.quantile(dp - dn, 1 - a, axis=0),
        })
        out[(pos, neg)] = df
    return out


# %%
# ============================================================================
# БЛОК 9. ДИАГНОСТИКА МОДЕЛИ
# ============================================================================
def arch_lm(e, nlags):
    e2 = e ** 2
    Y = e2[nlags:]
    X = np.column_stack([np.ones(len(Y))] + [e2[nlags - l:-l] for l in range(1, nlags + 1)])
    _, _, rss, _, _ = ols_basic(Y, X)
    r2 = 1 - rss / float(((Y - Y.mean()) ** 2).sum())
    lm = len(Y) * r2
    return lm, 1 - stats.chi2.cdf(lm, nlags)


def breusch_pagan_koenker(res):
    e2 = res.resid ** 2
    _, _, rss, _, _ = ols_basic(e2, res.X)
    r2 = 1 - rss / float(((e2 - e2.mean()) ** 2).sum())
    lm = res.nobs * r2
    df = np.linalg.matrix_rank(res.X) - 1
    return lm, 1 - stats.chi2.cdf(lm, df)


def jarque_bera(e):
    n = len(e)
    s = stats.skew(e)
    k = stats.kurtosis(e, fisher=False)
    jb = n / 6.0 * (s ** 2 + (k - 3) ** 2 / 4.0)
    return jb, 1 - stats.chi2.cdf(jb, 2), s, k


def reset_test(res, powers=(2, 3)):
    Xa = np.column_stack([res.X] + [res.fitted ** p for p in powers])
    _, _, rss_u, _, _ = ols_basic(res.y, Xa)
    q = len(powers)
    F = ((res.rss - rss_u) / q) / (rss_u / (res.nobs - Xa.shape[1]))
    return F, 1 - stats.f.cdf(F, q, res.nobs - Xa.shape[1])


def recursive_residuals(y, X):
    """Рекурсивные остатки w_t (Brown–Durbin–Evans). pinv корректно обрабатывает дамми, ещё не включившиеся."""
    n, k = X.shape
    w = np.full(n, np.nan)
    for t in range(k, n):
        Xt = X[:t]
        A = np.linalg.pinv(Xt.T @ Xt)
        b = A @ (Xt.T @ y[:t])
        f = 1.0 + X[t] @ A @ X[t]
        w[t] = (y[t] - X[t] @ b) / np.sqrt(f)
    return w


def cusum_tests(res, alpha=0.05):
    n, k = res.nobs, res.k
    if np.linalg.matrix_rank(res.X[:k]) < k:
        print("CUSUM/CUSUMSQ ориентировочные: неполный начальный ранг, используется pinv.")
    w = recursive_residuals(res.y, res.X)
    w_ = w[k:]
    m = n - k
    if not np.isfinite(w_).all() or not (w_ @ w_ > 0):
        raise ValueError("CUSUM недоступен, проверьте рекурсивные остатки")
    sigma = np.sqrt((w_ @ w_) / m)
    cus = np.cumsum(w_) / sigma
    a = {0.10: 0.850, 0.05: 0.948, 0.01: 1.143}[alpha]
    r = np.arange(1, m + 1)
    bound = a * np.sqrt(m) * (1 + 2 * r / m)
    sq = np.cumsum(w_ ** 2) / (w_ @ w_)
    c0 = stats.kstwo.isf(alpha, max(int(m / 2 - 1), 2))
    center = r / m
    return {"w": w, "dates": res.index[k:], "cusum": cus, "cusum_bound": bound,
            "cusumsq": sq, "cusumsq_center": center, "c0": c0,
            "cusum_out": bool(np.any(np.abs(cus) > bound)),
            "cusumsq_out": bool(np.any(np.abs(sq - center) > c0)),
            "cusumsq_out_dates": list(res.index[k:][np.abs(sq - center) > c0])}


def vif_table(L, cols):
    C = np.corrcoef(L[cols].values.T)
    return pd.Series(np.diag(np.linalg.inv(C)), index=cols, name="VIF")


def diagnostics(res, cfg, info):
    out = {}
    out["BG"] = breusch_godfrey(res, cfg["BG_LAGS_REPORT"])
    out["BG_sel"] = breusch_godfrey(res, cfg["BG_LAGS_SELECT"])
    out["ARCH"] = arch_lm(res.resid, 6)
    out["BP"] = breusch_pagan_koenker(res)
    out["JB"] = jarque_bera(res.resid)
    out["RESET"] = reset_test(res)
    out["cusum"] = cusum_tests(res)
    sd = res.resid / np.sqrt(res.sigma2 * (1 - res.leverage))
    big = pd.Series(sd, index=res.index)
    out["outliers"] = big[np.abs(big) > 3.0].round(2)
    return out


def print_diagnostics(d, cfg):
    a = cfg["SIGNIFICANCE"]

    def flag(p):
        if pd.isna(p) or not np.isfinite(p): return "н/д"
        return "ОК" if p > a else "НАРУШЕНИЕ"
    print(f"  Бройш–Годфри ({cfg['BG_LAGS_REPORT']} лагов): LM={d['BG'][0]:.2f}, p={d['BG'][1]:.3f} [{flag(d['BG'][1])}]"
          f"   |  ({cfg['BG_LAGS_SELECT']} лагов): p={d['BG_sel'][1]:.3f}")
    print(f"  ARCH-LM (6):             LM={d['ARCH'][0]:.2f}, p={d['ARCH'][1]:.3f} [{flag(d['ARCH'][1])}]")
    print(f"  Бройш–Паган (Кёнкер):    LM={d['BP'][0]:.2f}, p={d['BP'][1]:.3f} [{flag(d['BP'][1])}]")
    jb, p, s, k = d["JB"]
    print(f"  Харке–Бера:              JB={jb:.1f}, p={p:.3f}, асимметрия={s:.2f}, куртозис={k:.2f}, эксцесс={k-3:.2f} [{flag(p)}]")
    print(f"  RESET (ŷ², ŷ³):          F={d['RESET'][0]:.2f}, p={d['RESET'][1]:.3f} [{flag(d['RESET'][1])}]")
    cu = d["cusum"]
    print(f"  CUSUM:   {'ВЫХОД за границы 5%' if cu['cusum_out'] else 'в границах 5% (стабильно)'}")
    if cu["cusumsq_out"]:
        dd = cu["cusumsq_out_dates"]
        print(f"  CUSUMSQ: ВЫХОД за границы 5% ({len(dd)} мес.: {dd[0]:%Y-%m} … {dd[-1]:%Y-%m}), c0={cu['c0']:.3f}")
    else:
        print(f"  CUSUMSQ: в границах 5% (c0={cu['c0']:.3f})")
    if len(d["outliers"]):
        print("  Выбросы |стьюд. остаток|>3 (кандидаты в pulse-дамми, добавляйте ТОЛЬКО с экономическим обоснованием):")
        print("   ", ", ".join(f"{i:%Y-%m} ({v:+.1f})" for i, v in d["outliers"].items()))
    else:
        print("  Выбросов |стьюд. остаток|>3 нет.")


# %%
# ============================================================================
# БЛОК 10. ГРАФИКИ
# ============================================================================
def _finish(fig, path, cfg):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    if cfg["SHOW_PLOTS"]:
        plt.show()
    plt.close(fig)


def plot_fx_decomposition(raw, cfg, thr):
    s = np.log(raw["usdkgs_avg"])
    pos, neg = partial_sums(s, thr)
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(raw.index, raw["usdkgs_avg"], color="steelblue")
    ax[0].set_title("USD/KGS (сомов за доллар; рост = обесценение сома)")
    ax[1].plot(raw.index, pos, color="firebrick", label="x_pos — накопленное обесценение (≥0)")
    ax[1].plot(raw.index, neg, color="seagreen", label="x_neg — накопленное укрепление (≤0)")
    ax[1].legend()
    ax[1].set_title("Асимметричная декомпозиция ln(USD/KGS) (SYG, 2014)")
    _finish(fig, os.path.join(cfg["OUTPUT_DIR"], "fig_fx_decomposition.png"), cfg)


def plot_multipliers(name, label, mult, cfg, tag="ecm"):
    for (pos, neg), df in mult.items():
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        ax[0].plot(df.h, df.m_pos, color="firebrick", label="обесценение сома (+1%)")
        ax[0].fill_between(df.h, df.m_pos_lo, df.m_pos_hi, color="firebrick", alpha=0.15)
        ax[0].plot(df.h, df.m_neg, color="seagreen", label="укрепление сома (−1%), коэффициент при отрицательном изменении")
        ax[0].fill_between(df.h, df.m_neg_lo, df.m_neg_hi, color="seagreen", alpha=0.15)
        ax[0].axhline(0, color="k", lw=0.7)
        ax[0].set_title(f"{label} [{'ECM' if tag == 'ecm' else 'разности'}]\nНакопленный перенос в цены, %-пункты на 1% изменения курса")
        ax[0].set_xlabel("месяцы после шока")
        ax[0].legend()
        ax[1].plot(df.h, df.asym, color="k", label="m_pos − m_neg")
        ax[1].fill_between(df.h, df.asym_lo, df.asym_hi, color="gray", alpha=0.25,
                           label=f"{cfg['CI_LEVEL']:.0%} интервал (Монте-Карло, HAC)")
        ax[1].axhline(0, color="k", lw=0.7)
        ax[1].set_title("Асимметрия переноса: m_pos − m_neg\n(>0: обесценение поднимает цены сильнее, чем укрепление их снижает)")
        ax[1].set_xlabel("месяцы после шока")
        ax[1].legend(loc="lower left")
        ax[1].title.set_fontsize(10)
        _finish(fig, os.path.join(cfg["OUTPUT_DIR"], f"fig_multipliers_{tag}_{name}.png"), cfg)


def plot_stability(name, label, res, diag, cfg, tag="ecm"):
    cu = diag["cusum"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    ax[0].plot(cu["dates"], cu["cusum"], color="steelblue", label="CUSUM")
    ax[0].plot(cu["dates"], cu["cusum_bound"], "r--", label="5% границы")
    ax[0].plot(cu["dates"], -cu["cusum_bound"], "r--")
    ax[0].axhline(0, color="k", lw=0.7)
    ax[0].set_title(f"CUSUM — {label}")
    ax[0].legend()
    ax[1].plot(cu["dates"], cu["cusumsq"], color="darkgreen", label="CUSUMSQ")
    ax[1].plot(cu["dates"], cu["cusumsq_center"] + cu["c0"], "r--", label="5% границы (Durbin 1969, K–S)")
    ax[1].plot(cu["dates"], cu["cusumsq_center"] - cu["c0"], "r--")
    ax[1].set_title("CUSUMSQ")
    ax[1].legend()
    _finish(fig, os.path.join(cfg["OUTPUT_DIR"], f"fig_stability_{tag}_{name}.png"), cfg)


def plot_fit(name, label, res, cfg, tag="ecm"):
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(res.index, res.y, color="gray", label="Δln(y) факт")
    ax[0].plot(res.index, res.fitted, color="firebrick", lw=1, label="модель")
    ax[0].legend()
    ax[0].set_title(f"Подгонка — {label} (R²={res.r2:.2f})")
    sd = res.resid / np.sqrt(res.sigma2 * (1 - res.leverage))
    ax[1].bar(res.index, sd, width=25, color="steelblue")
    ax[1].axhline(3, color="r", ls="--")
    ax[1].axhline(-3, color="r", ls="--")
    ax[1].set_title("Стьюдентизированные остатки")
    _finish(fig, os.path.join(cfg["OUTPUT_DIR"], f"fig_fit_{tag}_{name}.png"), cfg)


# %%
# ============================================================================
# БЛОК 11. ЗАПУСК ОДНОЙ СПЕЦИФИКАЦИИ
# ============================================================================
def print_asym(asym, lr, cfg, with_lr=True):
    for pair, r in asym.iterrows():
        pos, neg = pair.split(" vs ")
        print(f"[{pair}]")
        if with_lr:
            print(f"  Долгосрок: L_pos={lr.loc[pos, 'long_run']:.3f}, L_neg={lr.loc[neg, 'long_run']:.3f}; "
                  f"H0: L_pos=L_neg  F={r.LR_F:.2f}, p={r.LR_p:.4f} -> "
                  f"{'АСИММЕТРИЯ' if r.LR_p < cfg['SIGNIFICANCE'] else 'симметрия не отвергается'}")
        print(f"  Краткосрок (сумма по лагам): Σπ_pos={r.SR_sum_pos:.3f}, Σπ_neg={r.SR_sum_neg:.3f}; "
              f"F={r.SR_sum_F:.2f}, p={r.SR_sum_p:.4f} -> "
              f"{'АСИММЕТРИЯ' if r.SR_sum_p < cfg['SIGNIFICANCE'] else 'симметрия не отвергается'}")
        print(f"  Краткосрок (импакт, лаг 0):  π0_pos={r.SR_impact_pos:.3f}, π0_neg={r.SR_impact_neg:.3f}; "
              f"F={r.SR_impact_F:.2f}, p={r.SR_impact_p:.4f}")
    print("  (Конвенция SYG: оба коэффициента = эластичность цены по курсу; симметрия <=> β_pos = β_neg. "
          "β_pos > β_neg: обесценение поднимает цены сильнее, чем укрепление их снижает.)")


def print_multipliers(mult, lr, cfg):
    for (pos, neg), df in mult.items():
        h = [1, 3, 6, 12, 24, cfg["MULT_HORIZON"]]
        print(f"  {pos}/{neg} (% к цене на 1% изменения курса; {cfg['CI_LEVEL']:.0%} MC-интервал по HAC):")
        tab = df.set_index("h").loc[h]
        print(tab[["m_pos", "m_pos_lo", "m_pos_hi", "m_neg", "m_neg_lo", "m_neg_hi", "asym", "asym_lo", "asym_hi"]]
              .round(3).to_string())
        if lr is not None:
            print(f"  Предел h→∞ из ECM: L_pos={lr.loc[pos, 'long_run']:.3f}, L_neg={lr.loc[neg, 'long_run']:.3f}")


def print_bounds(bt):
    print(f"\n--- Bounds-тест PSS (Case III, k={bt['k']}) ---")
    print(f"F = {bt['F']:.3f} (HAC-версия: {bt['F_hac']:.3f}); t(ρ) = {bt['t_rho']:.3f}")
    if bt["F_bounds"]:
        row = ", ".join(f"{lv:.0%}: [{lo:.2f}; {hi:.2f}]" for lv, (lo, hi) in bt["F_bounds"].items())
        print(f"Границы F (I(0); I(1)): {row}")
    if bt["t_bounds"]:
        row = ", ".join(f"{lv:.0%}: [{lo:.2f}; {hi:.2f}]" for lv, (lo, hi) in bt["t_bounds"].items())
        print(f"Границы t (I(0); I(1)): {row}")
    print(f"По F: {bt['verdict']}.  По t: {bt['t_verdict']}.")
    print(f">>> ИТОГ: {bt['final']}")


def choose_lags(L, meta, fixed, cfg, spec, with_levels=True):
    if spec["fixed_lags"]:
        p, qa, ql = spec["fixed_lags"]
        print(f"Лаги ЗАФИКСИРОВАНЫ спецификацией: p={p}, q_asym={qa}, q_lin={ql} (подбор отключён)")
        return p, qa, ql, pd.DataFrame()
    return select_lags(L, meta, fixed, cfg, with_levels)


def short_run_model(L, meta, fixed, cfg, name, label, spec):
    """NARDL в разностях: Δy на Δx_pos, Δx_neg, Δ(контроли), лаги Δy, сезонные и событийные дамми.
    Не требует соинтеграции; даёт краткосрочный и накопленный перенос и его асимметрию."""
    hdr(f"[{name}] КРАТКОСРОЧНАЯ АСИММЕТРИЧНАЯ МОДЕЛЬ В РАЗНОСТЯХ (без уровней)", "-")
    p, qa, ql, grid = choose_lags(L, meta, fixed, cfg, spec, with_levels=False)
    start_pos = max(p - 1, qa - 1, ql - 1 if meta["linear"] else 0) + 1
    y, X, info = build_design(L, meta, fixed, p, qa, ql, start_pos, with_levels=False)
    res = OLS(y, X, hac_lags=spec["hac_lags"] or cfg["HAC_MAXLAGS"])
    print(f"Модель: p={p}, q_asym={qa}, q_lin={ql}; n={res.nobs}, k={res.k}, {res.index[0]:%Y-%m}…{res.index[-1]:%Y-%m}; "
          f"R²={res.r2:.3f}, adj.R²={res.adj_r2:.3f}")
    coef = res.table()
    print("Коэффициенты при Δкурса± и лагах Δy (HAC):")
    print(coef.loc[[c for c in coef.index if c.startswith("D.")]].round(4).to_string())
    asym = asymmetry_tests(res, info, meta)
    print("\nТесты асимметрии (HAC):")
    print_asym(asym, None, cfg, with_lr=False)
    mult = dynamic_multipliers(res, info, meta, cfg)
    print("\nНакопленный перенос (динамические мультипликаторы модели в разностях):")
    print_multipliers(mult, None, cfg)
    diag = diagnostics(res, cfg, info)
    print("\nДиагностика модели в разностях:")
    print_diagnostics(diag, cfg)
    return {"res": res, "info": info, "asym": asym, "mult": mult, "diag": diag, "coef": coef, "grid": grid,
            "p": p, "qa": qa, "ql": ql}


def run_symmetric(name, spec, L, meta, fixed, cfg):
    """Симметричный ARDL/ECM-бенчмарк: курс входит одной линейной переменной (первая в `linear`).
    Нужен, чтобы увидеть, что даёт асимметрия по сравнению с обычным переносом."""
    fx = meta["linear"][0]
    hac = spec["hac_lags"] or cfg["HAC_MAXLAGS"]
    print(f"Симметричный бенчмарк: курс = {fx} (без разложения на pos/neg)")
    p, qa, ql, grid = choose_lags(L, meta, fixed, cfg, spec)
    y, X, info = build_design(L, meta, fixed, p, qa, ql, max(p - 1, ql - 1) + 1)
    res = OLS(y, X, hac_lags=hac)
    bt = bounds_test(L, meta, fixed, p, qa, ql, res, info)
    print(f"ECM: p={p}, q_lin={ql}, n={res.nobs}, k={res.k}, R²={res.r2:.3f}")
    print_bounds(bt)
    lr = long_run_table(res, info, p)
    rho = res.beta[res.idx(info["rho"])]
    if bt["confirmed"]:
        print("\nДолгосрочные мультипликаторы L = −θ/ρ:")
        print(lr.round(4).to_string())
    else:
        print(f"\n[!] Соинтеграция не подтверждена -> долгосрочный перенос курса ({lr.loc[fx, 'long_run']:.2f}, "
              f"z={lr.loc[fx, 'z']:.1f}) не интерпретируется.")
    # --- краткосрочная модель в разностях ---
    p2, qa2, ql2, grid2 = choose_lags(L, meta, fixed, cfg, spec, with_levels=False)
    y2, X2, info2 = build_design(L, meta, fixed, p2, qa2, ql2, max(p2 - 1, ql2 - 1) + 1, with_levels=False)
    sr = OLS(y2, X2, hac_lags=hac)
    print(f"\nМодель в разностях: p={p2}, q_lin={ql2}, n={sr.nobs}, adj.R²={sr.adj_r2:.3f}")
    print(sr.table().loc[[c for c in sr.names if c.startswith("D.")]].round(4).to_string())
    rng = np.random.default_rng(cfg["MC_SEED"])
    draws = rng.multivariate_normal(sr.beta, sr.cov_hac, size=cfg["MC_DRAWS"])
    H = cfg["MULT_HORIZON"]
    pt = simulate_response(sr.beta[None, :], sr.names, info2, fx, H)[0]
    dr = simulate_response(draws, sr.names, info2, fx, H)
    a = (1 - cfg["CI_LEVEL"]) / 2
    mdf = pd.DataFrame({"h": np.arange(H + 1), "m": pt, "lo": np.quantile(dr, a, axis=0),
                        "hi": np.quantile(dr, 1 - a, axis=0)})
    print(f"\nНакопленный перенос 1% изменения курса ({cfg['CI_LEVEL']:.0%} интервал):")
    print(mdf.set_index("h").loc[[1, 3, 6, 12, 24]].round(3).to_string())
    diag = diagnostics(sr, cfg, info2)
    print("\nДиагностика модели в разностях:")
    print_diagnostics(diag, cfg)
    out = cfg["OUTPUT_DIR"]
    res.table().to_csv(os.path.join(out, f"{name}_ecm_coefficients.csv"), encoding="utf-8-sig")
    sr.table().to_csv(os.path.join(out, f"{name}_sr_coefficients.csv"), encoding="utf-8-sig")
    mdf.to_csv(os.path.join(out, f"{name}_sr_multipliers_symmetric.csv"), index=False, encoding="utf-8-sig")
    m = mdf.set_index("h")
    impact = sr.beta[sr.idx(f"D.{fx}.L0")]
    # Keep the original reporting mask for comparability. Export computed values separately.
    ecdiag = diagnostics(res, cfg, info)
    pd.DataFrame([dict(model=tag, BG12_p=v["BG"][1], ARCH6_p=v["ARCH"][1], BP_p=v["BP"][1],
        JB_p=v["JB"][1], RESET_p=v["RESET"][1], CUSUM_out=v["cusum"]["cusum_out"],
        CUSUMSQ_out=v["cusum"]["cusumsq_out"]) for tag,v in [("UECM",ecdiag),("SR",diag)]]).to_csv(
        os.path.join(out,"symmetric_diagnostics.csv"),index=False)
    summary = {
        "spec": name, "label": spec["label"], "sample": f"{res.index[0]:%Y-%m}…{res.index[-1]:%Y-%m}", "n": res.nobs,
        "p/qa/ql": f"{p}/-/{ql}", "rho": rho, "rho_z": res.tvalues[res.idx(info["rho"])],
        "F_bounds": bt["F"], "F_crit5_I1": bt["F_bounds"][0.05][1] if bt["F_bounds"] else np.nan,
        "t_rho": bt["t_rho"], "coint": bt["code"], "coint_confirmed": bt["confirmed"],
        "L_pos": lr.loc[fx, "long_run"], "L_pos_p": lr.loc[fx, "p"], "L_neg": lr.loc[fx, "long_run"],
        "L_neg_p": lr.loc[fx, "p"], "LR_asym_p": np.nan,
        "BG12_p": ecdiag["BG"][1], "adjR2": res.adj_r2,
        "SR_p/qa/ql": f"{p2}/-/{ql2}", "SR_n": sr.nobs, "SR_impact_pos": impact, "SR_impact_neg": impact,
        "SR_cum6_pos": m.loc[6, "m"], "SR_cum6_neg": m.loc[6, "m"], "SR_cum12_pos": m.loc[12, "m"],
        "SR_cum12_neg": m.loc[12, "m"], "SR_asym_p": np.nan, "SR_asym12": 0.0,
        "SR_asym12_lo": np.nan, "SR_asym12_hi": np.nan, "SR_BG12_p": diag["BG"][1],
        "SR_CUSUMSQ_out": diag["cusum"]["cusumsq_out"], "SR_adjR2": sr.adj_r2}
    return {"spec": spec, "L": L, "meta": meta, "res": res, "info": info, "bounds": bt, "long_run": lr,
            "sr": {"res": sr, "mult": {"sym": mdf}}, "summary": summary}


def run_spec(name, raw, cfg, verbose=True):
    spec = resolve_spec(name, cfg)
    hdr(f"СПЕЦИФИКАЦИЯ «{name}»: {spec['label']}")
    L, meta = build_levels(raw, spec)
    fixed = build_fixed(L.index, spec, cfg)
    print(f"Зависимая: {meta['dep']} | асимметричные: {meta['asym_pairs']} | линейные: {meta['linear']}")
    print(f"Выборка уровней: {L.index[0]:%Y-%m} … {L.index[-1]:%Y-%m} ({len(L)} мес.), "
          f"порог декомпозиции={spec['asym_threshold']}")
    if spec["symmetric"]:
        return run_symmetric(name, spec, L, meta, fixed, cfg)
    p, qa, ql, grid = choose_lags(L, meta, fixed, cfg, spec)
    start_pos = max(p - 1, qa - 1, ql - 1 if meta["linear"] else 0) + 1
    y, X, info = build_design(L, meta, fixed, p, qa, ql, start_pos)
    if info["dropped_dummies"]:
        print(f"Отброшены дамми без вариации в выборке: {info['dropped_dummies']}")
    res = OLS(y, X, hac_lags=spec["hac_lags"] or cfg["HAC_MAXLAGS"])
    print(f"\nФинальная модель: UECM(p={p}, q_asym={qa}, q_lin={ql}); n={res.nobs}, k={res.k}, "
          f"{res.index[0]:%Y-%m}…{res.index[-1]:%Y-%m}; HAC maxlags={res.hac_lags}; R²={res.r2:.3f}, "
          f"adj.R²={res.adj_r2:.3f}; max|корень AR|={ar_roots_stable(res, info, p):.3f}")

    # --- bounds ---
    bt = bounds_test(L, meta, fixed, p, qa, ql, res, info)
    print_bounds(bt)
    confirmed = bt["confirmed"]

    coef = res.table()
    ir = res.idx(info["rho"])
    rho = res.beta[ir]
    if confirmed and p == 1 and -1 < rho < 0:
        print(f"\nСкорость коррекции ρ = {rho:.4f} (z={res.tvalues[ir]:.2f}); приблизительный полупериод = "
              f"{np.log(0.5) / np.log(1 + rho):.1f} мес.")
    else:
        print(f"\nρ = {rho:.4f} (полупериод не сообщается)")
    lr = long_run_table(res, info, p)
    asym = asymmetry_tests(res, info, meta)
    mult = {}
    if confirmed:
        print("\n--- Долгосрочные мультипликаторы L = −θ/ρ (delta-метод, HAC) ---")
        print(lr.round(4).to_string())
        print("\n--- Тесты Вальда на асимметрию (HAC, F-версия) ---")
        print_asym(asym, lr, cfg, with_lr=True)
        mult = dynamic_multipliers(res, info, meta, cfg)
        print("\n--- Динамические мультипликаторы из ECM ---")
        print_multipliers(mult, lr, cfg)
    else:
        print("\n[!] Соинтеграция не подтверждена -> долгосрочные мультипликаторы и ECM-мультипликаторы НЕ интерпретируются "
              "(в CSV сохранены только для справки). Используйте краткосрочную модель в разностях ниже.")
        print("    Справочно: ", ", ".join(f"{k}: {v:.2f} (z={z:.1f})" for k, v, z in
                                          zip(lr.index, lr.long_run, lr.z)))

    print("\n--- Полная таблица коэффициентов ECM (HAC) ---")
    show = coef.drop(index=[c for c in coef.index if c.startswith("s_")])
    print(show.round(4).to_string())
    print("  (сезонные дамми s_01…s_11 опущены в выводе; полные в CSV)")

    print("\n--- Диагностика ECM ---")
    diag = diagnostics(res, cfg, info)
    print_diagnostics(diag, cfg)
    vif = vif_table(L, meta["asym_cols"] + meta["linear"])
    print("  VIF долгосрочных регрессоров (уровни):", ", ".join(f"{k}={v:.1f}" for k, v in vif.items()),
          "| x_pos и x_neg коллинеарны по построению (VIF высок в любом NARDL); остальные >10 — проблема"
          if (vif > 10).any() else "")

    sr = short_run_model(L, meta, fixed, cfg, name, spec["label"], spec) if cfg["RUN_SHORT_RUN"] else None

    # --- сохранение ---
    out = cfg["OUTPUT_DIR"]
    coef.to_csv(os.path.join(out, f"{name}_ecm_coefficients.csv"), encoding="utf-8-sig")
    lr.to_csv(os.path.join(out, f"{name}_ecm_long_run.csv"), encoding="utf-8-sig")
    asym.to_csv(os.path.join(out, f"{name}_ecm_asymmetry.csv"), encoding="utf-8-sig")
    if len(grid):
        grid.to_csv(os.path.join(out, f"{name}_ecm_lag_grid.csv"), index=False, encoding="utf-8-sig")
    if sr:
        sr["coef"].to_csv(os.path.join(out, f"{name}_sr_coefficients.csv"), encoding="utf-8-sig")
        sr["asym"].to_csv(os.path.join(out, f"{name}_sr_asymmetry.csv"), encoding="utf-8-sig")
        for (pos, neg), df in sr["mult"].items():
            df.to_csv(os.path.join(out, f"{name}_sr_multipliers_{pos}.csv"), index=False, encoding="utf-8-sig")
    for (pos, neg), df in mult.items():
        df.to_csv(os.path.join(out, f"{name}_ecm_multipliers_{pos}.csv"), index=False, encoding="utf-8-sig")
    if cfg["PLOT_ALL_SPECS"] or name in cfg["MAIN_SPECS"]:
        if mult:
            plot_multipliers(name, spec["label"], mult, cfg, "ecm")
        plot_stability(name, spec["label"], res, diag, cfg, "ecm")
        plot_fit(name, spec["label"], res, cfg, "ecm")
        if sr:
            plot_multipliers(name, spec["label"], sr["mult"], cfg, "sr")
            plot_stability(name, spec["label"], sr["res"], sr["diag"], cfg, "sr")

    pos, neg = meta["asym_pairs"][0]
    a0 = asym.iloc[0]
    summary = {
        "spec": name, "label": spec["label"], "sample": f"{res.index[0]:%Y-%m}…{res.index[-1]:%Y-%m}", "n": res.nobs,
        "p/qa/ql": f"{p}/{qa}/{ql}", "rho": rho, "rho_z": res.tvalues[ir],
        "F_bounds": bt["F"], "F_crit5_I1": bt["F_bounds"][0.05][1] if bt["F_bounds"] else np.nan,
        "t_rho": bt["t_rho"], "coint": bt["code"], "coint_confirmed": confirmed,
        "L_pos": lr.loc[pos, "long_run"], "L_pos_p": lr.loc[pos, "p"],
        "L_neg": lr.loc[neg, "long_run"], "L_neg_p": lr.loc[neg, "p"], "LR_asym_p": a0.LR_p,
        "BG12_p": diag["BG"][1], "BP_p": diag["BP"][1], "JB_p": diag["JB"][1], "RESET_p": diag["RESET"][1],
        "CUSUM_out": diag["cusum"]["cusum_out"], "CUSUMSQ_out": diag["cusum"]["cusumsq_out"], "adjR2": res.adj_r2,
    }
    if sr:
        m = list(sr["mult"].values())[0].set_index("h")
        a1 = sr["asym"].iloc[0]
        summary.update({
            "SR_p/qa/ql": f"{sr['p']}/{sr['qa']}/{sr['ql']}", "SR_n": sr["res"].nobs,
            "SR_impact_pos": a1.SR_impact_pos, "SR_impact_neg": a1.SR_impact_neg,
            "SR_cum6_pos": m.loc[6, "m_pos"], "SR_cum6_neg": m.loc[6, "m_neg"],
            "SR_cum12_pos": m.loc[12, "m_pos"], "SR_cum12_neg": m.loc[12, "m_neg"],
            "SR_asym_p": a1.SR_sum_p, "SR_asym12": m.loc[12, "asym"],
            "SR_asym12_lo": m.loc[12, "asym_lo"], "SR_asym12_hi": m.loc[12, "asym_hi"],
            "SR_BG12_p": sr["diag"]["BG"][1], "SR_CUSUMSQ_out": sr["diag"]["cusum"]["cusumsq_out"],
            "SR_adjR2": sr["res"].adj_r2})
    return {"spec": spec, "L": L, "meta": meta, "res": res, "info": info, "bounds": bt, "long_run": lr,
            "asym": asym, "diag": diag, "mult": mult, "sr": sr, "summary": summary}


# %%
# ============================================================================
# БЛОК 12. НЕОБЯЗАТЕЛЬНАЯ СВЕРКА СО statsmodels (если установлен)
# ============================================================================
def crosscheck_statsmodels(result):
    """Сверяет собственные МНК+HAC и ADF со statsmodels. Ничего не меняет; ошибки не прерывают скрипт."""
    try:
        import statsmodels.api as sm
        from statsmodels.tsa.stattools import adfuller
    except Exception:
        print("[сверка] statsmodels не установлен — пропуск (это нормально).")
        return
    try:
        res = result["res"]
        sm_res = sm.OLS(res.y, res.X).fit(cov_type="HAC", cov_kwds={"maxlags": res.hac_lags, "use_correction": True})
        d_b = np.max(np.abs(sm_res.params - res.beta))
        d_se = np.max(np.abs(sm_res.bse - res.bse))
        print(f"[сверка] OLS+HAC vs statsmodels: max|Δβ|={d_b:.2e}, max|Δse_HAC|={d_se:.2e} "
              f"{'-> совпадает' if d_b < 1e-8 and d_se < 1e-6 else '-> РАСХОЖДЕНИЕ, сообщите разработчику'}")
        y = result["L"][result["meta"]["dep"]].values
        mine = adf_test(y, "c", ic="aic")
        sm_adf = adfuller(y, maxlag=mine["lags"], regression="c", autolag=None)
        print(f"[сверка] ADF(ln dep, c, lags={mine['lags']}): мой stat={mine['stat']:.4f}, statsmodels={sm_adf[0]:.4f}")
    except Exception as e:
        print(f"[сверка] не удалась: {e}")


# %%
# ============================================================================
# БЛОК 13. ГЛАВНЫЙ ЗАПУСК
# ============================================================================
def main(cfg=CONFIG):
    os.makedirs(cfg["OUTPUT_DIR"], exist_ok=True)
    tee = Tee(os.path.join(cfg["OUTPUT_DIR"], "report.txt"))
    sys.stdout = tee
    try:
        raw = load_data(cfg)
        validate_data(raw)
        plot_fx_decomposition(raw, cfg, cfg["ASYM_THRESHOLD"])

        names = cfg["RUN_SPECS"] or list(SPECS.keys())
        # --- единичные корни по всем переменным, участвующим в основных спецификациях ---
        ur_vars = {}
        for nm in names:
            sp = resolve_spec(nm, cfg)
            for col in [sp["dep"]] + sp["asym"] + sp["linear"]:
                f = feature_name(col)
                if f not in ur_vars:
                    ur_vars[f] = feature_series(raw, col)
        ur_tab, za_tab, verdicts = run_unit_roots(ur_vars, cfg)
        ur_tab.to_csv(os.path.join(cfg["OUTPUT_DIR"], "unit_roots.csv"), encoding="utf-8-sig")
        if len(za_tab):
            za_tab.to_csv(os.path.join(cfg["OUTPUT_DIR"], "unit_roots_zivot_andrews.csv"), index=False,
                          encoding="utf-8-sig")

        results = {}
        for nm in names:
            try:
                results[nm] = run_spec(nm, raw, cfg)
            except Exception as e:
                print(f"\n[ОШИБКА] спецификация {nm} не оценена: {type(e).__name__}: {e}")

        hdr("СВОДНАЯ ТАБЛИЦА ПО СПЕЦИФИКАЦИЯМ")
        if results:
            summ = pd.DataFrame([r["summary"] for r in results.values()]).set_index("spec")
            for col in ["CUSUM_out","CUSUMSQ_out","SR_CUSUMSQ_out"]:
                if col in summ: summ[col] = summ[col].astype("boolean")
            summ.to_csv(os.path.join(cfg["OUTPUT_DIR"], "summary_all_specs.csv"), encoding="utf-8-sig")
            cols1 = ["sample", "n", "p/qa/ql", "rho", "rho_z", "F_bounds", "F_crit5_I1", "t_rho", "coint"]
            cols2 = ["SR_p/qa/ql", "SR_n", "SR_impact_pos", "SR_impact_neg", "SR_cum6_pos", "SR_cum6_neg",
                     "SR_cum12_pos", "SR_cum12_neg", "SR_asym_p", "SR_asym12", "SR_asym12_lo", "SR_asym12_hi"]
            cols3 = ["L_pos", "L_pos_p", "L_neg", "L_neg_p", "LR_asym_p"]
            cols4 = ["BG12_p", "BP_p", "JB_p", "RESET_p", "CUSUM_out", "CUSUMSQ_out", "adjR2",
                     "SR_BG12_p", "SR_CUSUMSQ_out", "SR_adjR2"]
            print("[1] Соинтеграция (bounds-тест) — определяет, можно ли читать долгосрочные коэффициенты")
            print(summ[cols1].round(3).to_string()); print()
            print("[2] Краткосрочный/накопленный перенос (модель в разностях): impact, накопленный за 6 и 12 мес.; "
                  "asym12 = m_pos − m_neg через 12 мес. с интервалом")
            print(summ[[c for c in cols2 if c in summ]].round(3).to_string()); print()
            print("[3] Долгосрочные мультипликаторы ECM (читать ТОЛЬКО там, где соинтеграция подтверждена)")
            print(summ[cols3].round(3).to_string()); print()
            print("[4] Диагностика (p-value; *_out=True — выход за 5%-границы)")
            print(summ[[c for c in cols4 if c in summ]].round(3).to_string()); print()
            print("Как читать: *_pos — обесценение сома (рост USD/KGS), *_neg — укрепление (коэффициент при отрицательном изменении). "
                  "SR_asym_p — p-value теста симметрии суммы краткосрочных коэффициентов. "
                  "Устойчивым считайте вывод, который сохраняется в большинстве спецификаций.")
        if "food" in results:
            crosscheck_statsmodels(results["food"])
        print(f"\nГотово. Файлы: {os.path.abspath(cfg['OUTPUT_DIR'])}")
        return results
    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    RESULTS = main()
