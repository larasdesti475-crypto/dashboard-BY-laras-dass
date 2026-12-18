"""
Tugas Besar Pra-UAS - Statistics for Computer Science (MCS 103)
Evaluasi Statistik Model Machine Learning dan Explainable AI untuk Skrining Tingkat Stres
pada Generasi Z dan Milenial (data sintetik)
Laras Destiani - 20260804008

Analisis ini menguji temuan awal SLR "Machine Learning dan XAI untuk Skrining Tingkat Stres
pada Generasi Z dan Milenial" menggunakan data sintetik 2.000 responden.

Alur (dipetakan ke modul perkuliahan):
  1. Cleaning & validasi data ........................ Modul 1, 9
  2. Statistik deskriptif & EDA ...................... Modul 1
  3. Interval kepercayaan & ukuran sampel ............ Modul 3, 4
  4. Uji fitur: Mann-Whitney, Chi-square, Spearman ... Modul 4, 5, 6
  5. Regresi logistik (odds ratio) ................... Modul 6, 11
  6. Baseline aturan vs ML (CV, Friedman, Wilcoxon,
     McNemar, metrik klasifikasi) .................... Modul 5, 7
  7. Generalisasi lintas generasi .................... Modul 7, 9
  8. Explainable AI (SHAP, permutation importance) ... Modul 8
  9. Simpan data olahan (reproducibility) ............ Modul 10

Cara pakai:
  python analisis_skrining_stres.py                  # baca dari Google Sheets (CSV publish)
  python analisis_skrining_stres.py data_mentah.csv  # baca file lokal

Kebutuhan: pandas numpy scipy statsmodels scikit-learn shap matplotlib seaborn openpyxl
DATA SINTETIK (SIMULASI) - BUKAN DATA PASIEN NYATA. Hasil model bukan alat diagnosis.
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import statsmodels.api as sm
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower

warnings.filterwarnings("ignore")
SEED = 42
ALPHA = 0.05
np.random.seed(SEED)

DATA_URL = ("https://docs.google.com/spreadsheets/d/e/2PACX-1vSnymTh_iIFvnVWHHrri4trbLZrGVH0FcCsvf"
            "ZMxvOacRTJzZ7l-Jjpl5OXjYlESkbnAQqE3eds6mPp/pub?gid=1648732134&single=true&output=csv")
OUT = "output"
FIG = os.path.join(OUT, "gambar")
os.makedirs(FIG, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)
BIRU, ORANYE, HIJAU, UNGU, ABU = "#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#718096"


def simpan(fig, nama):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, nama), dpi=160)
    plt.close(fig)


# =====================================================================
# 1. LOAD & CLEANING (Modul 1, 9)
# =====================================================================
sumber = sys.argv[1] if len(sys.argv) > 1 else DATA_URL
raw = pd.read_csv(sumber)
raw.columns = raw.columns.str.strip()
NUM = ["usia", "skor_depresi_0_27", "skor_anxiety_0_21", "skor_stres_0_40",
       "durasi_tidur_jam", "dukungan_sosial_0_10"]
df = raw.copy()
for c in NUM:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
for c in df.select_dtypes("object"):
    df[c] = df[c].astype(str).str.strip()

log = [("Data mentah", len(df), "-")]
n_miss = int(df[NUM].isna().sum().sum())
df = df.dropna(subset=NUM)
log.append(("Hapus baris kosong / tidak numerik", len(df), f"{n_miss} sel kosong"))
n_dup = int(df.responden_id.duplicated().sum())
df = df.drop_duplicates("responden_id")
log.append(("Hapus ID responden ganda", len(df), f"{n_dup} ID ganda"))
rentang = {"skor_depresi_0_27": (0, 27), "skor_anxiety_0_21": (0, 21), "skor_stres_0_40": (0, 40),
           "dukungan_sosial_0_10": (0, 10), "durasi_tidur_jam": (0, 24), "usia": (18, 100)}
ok = np.logical_and.reduce([df[c].between(*r) for c, r in rentang.items()])
log.append(("Hapus nilai di luar rentang skala", int(ok.sum()), f"{int((~ok).sum())} baris"))
df = df[ok]


def kat_pss(x): return "Rendah" if x <= 13 else "Sedang" if x <= 26 else "Tinggi"


konsisten = (df.skor_stres_0_40.map(kat_pss) == df.kategori_skor_stres).mean()
df["kategori_skor_stres"] = df.skor_stres_0_40.map(kat_pss)
n_seb = len(df)
df = df[df.usia <= 45].copy()
log.append(("Filter populasi target (usia 18-45: Gen Z & Milenial)", len(df),
            f"{n_seb - len(df)} responden usia > 45 dikeluarkan"))
df["generasi"] = np.where(df.usia <= 29, "Gen Z (18-29)", "Milenial (30-45)")
df["stres_tinggi"] = (df.skor_stres_0_40 >= 27).astype(int)  # target skrining: PSS-10 >= 27
out_iqr = {}
for c in NUM:
    q1, q3 = df[c].quantile([.25, .75])
    flag = (df[c] < q1 - 1.5 * (q3 - q1)) | (df[c] > q3 + 1.5 * (q3 - q1))
    out_iqr[c] = int(flag.sum())
log_df = pd.DataFrame(log, columns=["Langkah", "n setelah langkah", "Keterangan"])
N = len(df)
y = df.stres_tinggi.values
print(log_df.to_string(index=False))
print(f"Konsistensi kategori stres: {konsisten:.1%} | outlier IQR: {out_iqr}")
print(f"Prevalensi stres tinggi: {y.mean():.3f} ({y.sum()} dari {N})")

# =====================================================================
# 2. STATISTIK DESKRIPTIF & EDA (Modul 1)
# =====================================================================
desk = df[NUM].agg(["count", "mean", "median", "std", "min", "max"]).T
desk["IQR"] = df[NUM].quantile(.75) - df[NUM].quantile(.25)
desk["skewness"] = df[NUM].skew()
desk = desk.round(3)
grup_desk = df.groupby("stres_tinggi")[NUM].agg(["mean", "median"]).round(2)

frek = []
for c in ["jenis_kelamin", "pendidikan", "generasi", "kategori_skor_stres"]:
    for k, v in df[c].value_counts().items():
        frek.append((c, k, int(v), round(v / N * 100, 1)))
frek = pd.DataFrame(frek, columns=["Variabel", "Kategori", "Frekuensi", "Persen"])

p_hat = y.mean()
e = 1.96 * np.sqrt(p_hat * (1 - p_hat) / N)
ci_prev = (p_hat, p_hat - e, p_hat + e)
df["kel_tidur"] = pd.cut(df.durasi_tidur_jam, [0, 5.99, 6.99, 24], labels=["< 6 jam", "6-7 jam", ">= 7 jam"])
df["kel_dukungan"] = pd.cut(df.dukungan_sosial_0_10, [-1, 4, 6, 10], labels=["Rendah (0-4)", "Sedang (5-6)", "Tinggi (7-10)"])
prev_tidur = df.groupby("kel_tidur", observed=True).stres_tinggi.agg(["mean", "count"])
prev_duk = df.groupby("kel_dukungan", observed=True).stres_tinggi.agg(["mean", "count"])

# =====================================================================
# 3. UKURAN SAMPEL (Modul 3, 4)
# =====================================================================
n_cochran = int(np.ceil(1.96 ** 2 * 0.25 / 0.05 ** 2))
n_grp = int(np.ceil(TTestIndPower().solve_power(effect_size=0.2, alpha=ALPHA, power=0.8)))
n1, n0 = int(y.sum()), int(N - y.sum())
power_mw = TTestIndPower().power(effect_size=0.2, nobs1=n1, ratio=n0 / n1, alpha=ALPHA)
P_PARAM = 11  # jumlah parameter model B (fitur setelah dummy)
epv_train = round(n1 * 0.8 / P_PARAM, 1)

# =====================================================================
# 4. UJI FITUR TERHADAP STRES TINGGI (Modul 4, 5, 6)
# =====================================================================
FIT_NUM = {"durasi_tidur_jam": "Durasi tidur", "dukungan_sosial_0_10": "Dukungan sosial", "usia": "Usia",
           "skor_depresi_0_27": "Skor depresi (PHQ-9)", "skor_anxiety_0_21": "Skor kecemasan (GAD-7)"}
uji_fitur = []
for c, lab in FIT_NUM.items():
    a, b = df.loc[df.stres_tinggi == 1, c], df.loc[df.stres_tinggi == 0, c]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rrb = 2 * u / (len(a) * len(b)) - 1  # rank-biserial: >0 berarti kelompok stres tinggi lebih besar
    rho, prho = stats.spearmanr(df[c], df.skor_stres_0_40)
    uji_fitur.append((lab, "Mann-Whitney U", round(a.mean(), 2), round(b.mean(), 2), f"U = {u:.0f}", p,
                      round(rrb, 3), round(rho, 3), prho))
for c, lab in [("jenis_kelamin", "Jenis kelamin"), ("pendidikan", "Pendidikan"), ("generasi", "Generasi")]:
    ct = pd.crosstab(df[c], df.stres_tinggi)
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (N * (min(ct.shape) - 1)))
    prop = (ct[1] / ct.sum(1) * 100).round(1)
    uji_fitur.append((lab, "Chi-square", "; ".join(f"{k}: {x}%" for k, x in prop.items()), "",
                      f"chi2({dof}) = {chi2:.2f}", p, round(v, 3), "", ""))
uji_fitur = pd.DataFrame(uji_fitur, columns=["Fitur", "Uji", "Mean stres tinggi / % stres tinggi",
                                             "Mean tidak tinggi", "Statistik", "p", "Effect size (r_rb / V)",
                                             "Spearman rho vs skor stres", "p Spearman"])
print(uji_fitur.to_string(index=False))

# =====================================================================
# 5. FITUR, REGRESI LOGISTIK (Modul 6, 11)
# =====================================================================
dummy = pd.get_dummies(df[["jenis_kelamin", "pendidikan"]], drop_first=False).astype(float)
dummy = dummy.drop(columns=["jenis_kelamin_Laki-laki", "pendidikan_SMA/SMK"])
X_A = pd.concat([df[["durasi_tidur_jam", "dukungan_sosial_0_10", "usia"]], dummy], axis=1)  # gaya hidup + demografi
X_B = pd.concat([X_A, df[["skor_depresi_0_27", "skor_anxiety_0_21"]]], axis=1)              # + skor klinis
NAMA = {"durasi_tidur_jam": "Durasi tidur", "dukungan_sosial_0_10": "Dukungan sosial", "usia": "Usia",
        "jenis_kelamin_Perempuan": "Perempuan", "jenis_kelamin_Tidak ingin menyebutkan": "JK tidak disebutkan",
        "pendidikan_Diploma": "Diploma", "pendidikan_S1": "S1", "pendidikan_S2 atau lebih": "S2+",
        "skor_depresi_0_27": "Skor depresi", "skor_anxiety_0_21": "Skor kecemasan"}

logit_rows, logit_fit = [], {}
for nama, X in [("Model A (gaya hidup + demografi)", X_A), ("Model B (A + skor depresi & kecemasan)", X_B)]:
    m = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    logit_fit[nama] = m
    ci = np.exp(m.conf_int())
    for v in X.columns:
        logit_rows.append((nama, NAMA[v], round(m.params[v], 4), round(np.exp(m.params[v]), 3),
                           f"[{ci.loc[v, 0]:.3f}; {ci.loc[v, 1]:.3f}]", m.pvalues[v]))
    print(nama, "pseudo R2 =", round(m.prsquared, 3), "LLR p =", m.llr_pvalue)
logit_df = pd.DataFrame(logit_rows, columns=["Model", "Prediktor", "Koefisien", "Odds ratio", "CI 95% OR", "p"])
logit_ring = pd.DataFrame([(k, round(m.prsquared, 4), round(m.llr, 2), m.llr_pvalue, int(m.df_model))
                           for k, m in logit_fit.items()],
                          columns=["Model", "McFadden pseudo R2", "LR chi2", "p (LR)", "df"])


# =====================================================================
# 6. BASELINE ATURAN vs MACHINE LEARNING (Modul 5, 7)
# =====================================================================
class AturanForwardChaining(BaseEstimator, ClassifierMixin):
    """Baseline berbasis aturan (meniru sistem pakar forward chaining).
    Aturan ditetapkan a priori dari cut-off instrumen, TIDAK dilatih dari data.
      mode='A' : IF durasi tidur < 6 jam AND dukungan sosial <= 4 THEN stres tinggi
      mode='B' : IF PHQ-9 >= 15 (sedang-berat) OR GAD-7 >= 15 (berat) THEN stres tinggi
    """
    def __init__(self, mode="B"):
        self.mode = mode

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def _skor(self, X):
        X = pd.DataFrame(X)
        if self.mode == "A":
            return ((X["durasi_tidur_jam"] < 6) & (X["dukungan_sosial_0_10"] <= 4)).astype(float).values
        return ((X["skor_depresi_0_27"] >= 15) | (X["skor_anxiety_0_21"] >= 15)).astype(float).values

    def predict(self, X):
        return self._skor(X).astype(int)

    def predict_proba(self, X):
        s = self._skor(X)
        return np.column_stack([1 - s, s])


def buat_model():
    return {
        "Majority (dummy)": DummyClassifier(strategy="most_frequent"),
        "Aturan (forward chaining)": None,  # diisi per set fitur
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced",
                                                random_state=SEED, n_jobs=-1),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=SEED)),
        "Neural Network (MLP)": make_pipeline(StandardScaler(), MLPClassifier((16,), alpha=1e-3, max_iter=2000,
                                                                             early_stopping=True, random_state=SEED)),
    }


def skor_kontinu(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:
            pass
    return model.decision_function(X)


def metrik(y_true, y_pred, s):
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Balanced acc.": balanced_accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "AUC": roc_auc_score(y_true, s)}


# hold-out 20% untuk pengujian akhir; CV dilakukan pada 80% data latih
idx_tr, idx_te = train_test_split(np.arange(N), test_size=0.2, stratify=y, random_state=SEED)
rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED)
cv_rows, cv_ring = [], []
for set_nama, X, mode in [("A", X_A, "A"), ("B", X_B, "B")]:
    Xtr, ytr = X.iloc[idx_tr], y[idx_tr]
    models = buat_model()
    models["Aturan (forward chaining)"] = AturanForwardChaining(mode)
    for f, (a, b) in enumerate(rskf.split(Xtr, ytr)):
        for nm, mdl in models.items():
            m = clone(mdl).fit(Xtr.iloc[a], ytr[a])
            r = metrik(ytr[b], m.predict(Xtr.iloc[b]), skor_kontinu(m, Xtr.iloc[b]))
            cv_rows.append({"Set fitur": set_nama, "Fold": f, "Model": nm, **r})
cv_df = pd.DataFrame(cv_rows)
cv_sum = cv_df.groupby(["Set fitur", "Model"], sort=False)[["Accuracy", "Balanced acc.", "Precision", "Recall", "F1", "AUC"]] \
    .agg(["mean", "std"]).round(3)
print(cv_sum)

# Friedman + Wilcoxon (Holm) pada F1 dan AUC lintas 30 fold (Modul 5)
stat_rows = []
for set_nama in ["A", "B"]:
    sub = cv_df[(cv_df["Set fitur"] == set_nama) & (cv_df.Model != "Majority (dummy)")]
    for met in ["F1", "AUC"]:
        wide = sub.pivot(index="Fold", columns="Model", values=met)
        fr, pfr = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
        W = fr / (len(wide) * (wide.shape[1] - 1))  # Kendall's W
        stat_rows.append((set_nama, met, "Friedman (semua model)", f"chi2({wide.shape[1]-1}) = {fr:.2f}", pfr,
                          f"Kendall W = {W:.3f}", ""))
        ref = "Logistic Regression"
        lawan = [c for c in wide.columns if c != ref]
        ps, st, dif = [], [], []
        for c in lawan:
            w, p = stats.wilcoxon(wide[ref], wide[c])
            ps.append(p); st.append(w); dif.append((wide[ref] - wide[c]).median())
        p_holm = multipletests(ps, method="holm")[1]
        for c, w, p, ph, dd in zip(lawan, st, ps, p_holm, dif):
            stat_rows.append((set_nama, met, f"Wilcoxon: LR vs {c}", f"W = {w:.1f}", ph,
                              f"median selisih = {dd:+.3f}", "p Holm"))
stat_df = pd.DataFrame(stat_rows, columns=["Set fitur", "Metrik", "Uji", "Statistik", "p", "Effect / selisih", "Catatan"])
print(stat_df.to_string(index=False))

# Evaluasi akhir pada hold-out (set B) + bootstrap CI + McNemar
Xtr, Xte, ytr, yte = X_B.iloc[idx_tr], X_B.iloc[idx_te], y[idx_tr], y[idx_te]
final = buat_model()
final["Aturan (forward chaining)"] = AturanForwardChaining("B")
fit_final, hold_rows, pred_hold = {}, [], {}
rng = np.random.default_rng(SEED)
boot_idx = [rng.integers(0, len(yte), len(yte)) for _ in range(1000)]
for nm, mdl in final.items():
    m = clone(mdl).fit(Xtr, ytr)
    fit_final[nm] = m
    yp, s = m.predict(Xte), skor_kontinu(m, Xte)
    pred_hold[nm] = (yp, s)
    r = metrik(yte, yp, s)
    bf = [f1_score(yte[i], yp[i], zero_division=0) for i in boot_idx]
    ba = [roc_auc_score(yte[i], s[i]) if len(np.unique(yte[i])) > 1 else np.nan for i in boot_idx]
    hold_rows.append({"Model": nm, **{k: round(v, 3) for k, v in r.items()},
                      "F1 CI95%": f"[{np.nanpercentile(bf, 2.5):.3f}; {np.nanpercentile(bf, 97.5):.3f}]",
                      "AUC CI95%": f"[{np.nanpercentile(ba, 2.5):.3f}; {np.nanpercentile(ba, 97.5):.3f}]"})
hold_df = pd.DataFrame(hold_rows)
print(hold_df.to_string(index=False))

mc_rows = []
benar = {k: (v[0] == yte) for k, v in pred_hold.items()}
for a, b in [("Logistic Regression", "Aturan (forward chaining)"), ("Random Forest", "Aturan (forward chaining)"),
             ("Logistic Regression", "Random Forest"), ("Logistic Regression", "Majority (dummy)")]:
    tb = pd.crosstab(benar[a], benar[b]).reindex(index=[True, False], columns=[True, False], fill_value=0)
    res = mcnemar(tb.values, exact=False, correction=True)
    mc_rows.append((f"{a} vs {b}", int(tb.loc[True, False]), int(tb.loc[False, True]),
                    round(res.statistic, 3), res.pvalue))
mc_df = pd.DataFrame(mc_rows, columns=["Perbandingan", "Hanya model 1 benar", "Hanya model 2 benar", "chi2 McNemar", "p"])
print(mc_df.to_string(index=False))

# =====================================================================
# 7. GENERALISASI LINTAS GENERASI (Modul 7, 9)
# =====================================================================
gen_rows = []
gen = df.generasi.values
for latih, uji in [("Gen Z (18-29)", "Milenial (30-45)"), ("Milenial (30-45)", "Gen Z (18-29)")]:
    for nm in ["Aturan (forward chaining)", "Logistic Regression", "Random Forest"]:
        mdl = AturanForwardChaining("B") if nm.startswith("Aturan") else clone(buat_model()[nm])
        tr, te = gen == latih, gen == uji
        # kinerja dalam-kelompok (10-fold CV di kelompok latih)
        auc_in, f1_in = [], []
        Xg, yg = X_B[tr], y[tr]
        for a, b in StratifiedKFold(10, shuffle=True, random_state=SEED).split(Xg, yg):
            mm = clone(mdl).fit(Xg.iloc[a], yg[a])
            auc_in.append(roc_auc_score(yg[b], skor_kontinu(mm, Xg.iloc[b])))
            f1_in.append(f1_score(yg[b], mm.predict(Xg.iloc[b])))
        mm = clone(mdl).fit(X_B[tr], y[tr])
        s, yp = skor_kontinu(mm, X_B[te]), mm.predict(X_B[te])
        yt = y[te]
        bs = [rng.integers(0, len(yt), len(yt)) for _ in range(1000)]
        b_auc = [roc_auc_score(yt[i], s[i]) for i in bs]
        gen_rows.append((nm, latih, uji, round(np.mean(auc_in), 3), round(roc_auc_score(yt, s), 3),
                         f"[{np.percentile(b_auc, 2.5):.3f}; {np.percentile(b_auc, 97.5):.3f}]",
                         round(np.mean(f1_in), 3), round(f1_score(yt, yp), 3)))
gen_df = pd.DataFrame(gen_rows, columns=["Model", "Dilatih pada", "Diuji pada", "AUC CV dalam kelompok",
                                         "AUC lintas kelompok", "CI95% AUC lintas", "F1 CV dalam kelompok",
                                         "F1 lintas kelompok"])
print(gen_df.to_string(index=False))

# Keadilan (fairness) sederhana: kinerja LR hold-out per jenis kelamin & generasi
fair_rows = []
yp_lr, s_lr = pred_hold["Logistic Regression"]
te_df = df.iloc[idx_te]
for kol in ["jenis_kelamin", "generasi"]:
    for g in te_df[kol].unique():
        msk = (te_df[kol] == g).values
        if msk.sum() < 30:
            continue
        fair_rows.append((kol, g, int(msk.sum()), round(recall_score(yte[msk], yp_lr[msk]), 3),
                          round(precision_score(yte[msk], yp_lr[msk], zero_division=0), 3),
                          round(roc_auc_score(yte[msk], s_lr[msk]), 3)))
fair_df = pd.DataFrame(fair_rows, columns=["Atribut", "Kelompok", "n uji", "Recall", "Precision", "AUC"])

# =====================================================================
# 8. EXPLAINABLE AI (Modul 8)
# =====================================================================
lr = fit_final["Logistic Regression"]
rf = fit_final["Random Forest"]
sc, lrm = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
expl = shap.LinearExplainer(lrm, sc.transform(Xtr))
sv = expl.shap_values(sc.transform(Xte))
shap_lr = pd.Series(np.abs(sv).mean(0), index=[NAMA[c] for c in X_B.columns])
sv_rf = shap.TreeExplainer(rf).shap_values(Xte)
sv_rf = sv_rf[:, :, 1] if np.ndim(sv_rf) == 3 else sv_rf[1]
shap_rf = pd.Series(np.abs(sv_rf).mean(0), index=[NAMA[c] for c in X_B.columns])
pi_lr = permutation_importance(lr, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=SEED)
pi_rf = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=SEED)
xai = pd.DataFrame({"Fitur": [NAMA[c] for c in X_B.columns],
                    "Mean |SHAP| LR": shap_lr.values.round(4),
                    "Mean |SHAP| RF": shap_rf.values.round(4),
                    "Permutation AUC drop LR": pi_lr.importances_mean.round(4),
                    "SD perm. LR": pi_lr.importances_std.round(4),
                    "Permutation AUC drop RF": pi_rf.importances_mean.round(4),
                    "SD perm. RF": pi_rf.importances_std.round(4)}).sort_values("Mean |SHAP| LR", ascending=False)
# konsistensi XAI vs statistik: ranking |SHAP| vs ranking |rho Spearman| fitur numerik
num_map = {"Durasi tidur": "durasi_tidur_jam", "Dukungan sosial": "dukungan_sosial_0_10", "Usia": "usia",
           "Skor depresi": "skor_depresi_0_27", "Skor kecemasan": "skor_anxiety_0_21"}
rho_abs = pd.Series({k: abs(stats.spearmanr(df[v], df.skor_stres_0_40)[0]) for k, v in num_map.items()})
konsist = []
for nm, ser in [("SHAP LR", shap_lr), ("SHAP RF", shap_rf)]:
    r, p = stats.spearmanr(ser[rho_abs.index], rho_abs)
    konsist.append((nm, round(r, 3), p))
r_mod, p_mod = stats.spearmanr(shap_lr, shap_rf)
konsist.append(("SHAP LR vs SHAP RF (10 fitur)", round(r_mod, 3), p_mod))
konsist_df = pd.DataFrame(konsist, columns=["Perbandingan ranking", "Spearman rho", "p"])
print(xai.to_string(index=False)); print(konsist_df.to_string(index=False))

# =====================================================================
# 9. VISUALISASI
# =====================================================================
# G1 distribusi skor stres & kelas target
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
sns.histplot(df.skor_stres_0_40, bins=range(42), color=HIJAU, ax=ax[0])
ax[0].axvline(26.5, color="r", ls="--", label="cut-off Tinggi (>= 27)")
ax[0].set_title("Distribusi skor stres (PSS-10)"); ax[0].set_xlabel("Skor"); ax[0].legend()
vc = df.kategori_skor_stres.value_counts(normalize=True).reindex(["Rendah", "Sedang", "Tinggi"]) * 100
ax[1].bar(vc.index, vc.values, color=[HIJAU, ORANYE, "#c53030"])
for i, v in enumerate(vc.values):
    ax[1].text(i, v + 1, f"{v:.1f}%", ha="center")
ax[1].set_title("Kategori stres (target: Tinggi vs bukan)"); ax[1].set_ylabel("%")
simpan(fig, "g1_distribusi_stres.png")

# G2 boxplot fitur per kelas
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
for a, (c, lab) in zip(ax, [("durasi_tidur_jam", "Durasi tidur (jam)"), ("dukungan_sosial_0_10", "Dukungan sosial"),
                            ("skor_depresi_0_27", "Skor depresi"), ("skor_anxiety_0_21", "Skor kecemasan")]):
    sns.boxplot(x=df.stres_tinggi.map({0: "Tidak tinggi", 1: "Tinggi"}), y=df[c], ax=a,
                palette=[BIRU, "#c53030"], order=["Tidak tinggi", "Tinggi"])
    a.set_xlabel("Stres"); a.set_title(lab); a.set_ylabel("")
simpan(fig, "g2_boxplot_fitur_per_kelas.png")

# G3 proporsi stres tinggi per kelompok
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, kol, t in [(ax[0], "kel_tidur", "Durasi tidur"), (ax[1], "kel_dukungan", "Dukungan sosial"),
                  (ax[2], "generasi", "Generasi")]:
    pr = df.groupby(kol, observed=True).stres_tinggi.mean() * 100
    a.bar(pr.index.astype(str), pr.values, color=BIRU)
    for i, v in enumerate(pr.values):
        a.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    a.set_title(f"% stres tinggi menurut {t.lower()}"); a.set_ylim(0, max(pr.values) * 1.25); a.set_ylabel("%")
simpan(fig, "g3_proporsi_stres_tinggi.png")

# G4 heatmap korelasi
lbl = ["Usia", "Depresi", "Kecemasan", "Stres", "Tidur", "Dukungan"]
fig, ax = plt.subplots(figsize=(6.6, 5.2))
sns.heatmap(df[NUM].corr("spearman").set_axis(lbl).set_axis(lbl, axis=1), annot=True, fmt=".2f",
            cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("Korelasi Spearman antarvariabel")
simpan(fig, "g4_heatmap_korelasi.png")

# G5 perbandingan model (CV)
order = ["Majority (dummy)", "Aturan (forward chaining)", "Logistic Regression", "Random Forest", "SVM (RBF)", "Neural Network (MLP)"]
short = {"Majority (dummy)": "Majority", "Aturan (forward chaining)": "Aturan", "Logistic Regression": "LR",
         "Random Forest": "RF", "SVM (RBF)": "SVM", "Neural Network (MLP)": "MLP"}
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
cvp = cv_df.copy(); cvp["Model"] = cvp.Model.map(short); cvp["Set fitur"] = "Set " + cvp["Set fitur"]
for a, met in zip(ax, ["Accuracy", "F1", "AUC"]):
    sns.boxplot(data=cvp, x="Model", y=met, hue="Set fitur", order=[short[o] for o in order], ax=a,
                palette=[ABU, BIRU], fliersize=2)
    a.set_title(f"{met} (10-fold x 3, data latih)"); a.set_xlabel(""); a.tick_params(axis="x", rotation=30)
simpan(fig, "g5_perbandingan_model_cv.png")

# G6 ROC + confusion matrix hold-out
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for nm, col in [("Logistic Regression", BIRU), ("Random Forest", HIJAU), ("SVM (RBF)", UNGU),
                ("Neural Network (MLP)", ORANYE), ("Aturan (forward chaining)", "#c53030")]:
    fpr, tpr, _ = roc_curve(yte, pred_hold[nm][1])
    ax[0].plot(fpr, tpr, color=col, label=f"{short[nm]} (AUC {roc_auc_score(yte, pred_hold[nm][1]):.2f})",
               marker="o" if nm.startswith("Aturan") else None)
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].legend(fontsize=8)
ax[0].set_title("Kurva ROC (hold-out, set B)"); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
for a, nm in zip(ax[1:], ["Aturan (forward chaining)", "Logistic Regression"]):
    cm = confusion_matrix(yte, pred_hold[nm][0])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["Pred. tidak", "Pred. tinggi"], yticklabels=["Aktual tidak", "Aktual tinggi"])
    a.set_title(f"Confusion matrix: {short[nm]}")
simpan(fig, "g6_roc_confusion_holdout.png")

# G7 generalisasi
fig, ax = plt.subplots(figsize=(8.5, 4))
gp = gen_df.copy(); gp["Skenario"] = gp["Dilatih pada"].str.split(" ").str[0] + " \u2192 " + gp["Diuji pada"].str.split(" ").str[0]
xx = np.arange(len(gp))
ax.bar(xx - 0.2, gp["AUC CV dalam kelompok"], 0.4, label="CV dalam kelompok", color=ABU)
ax.bar(xx + 0.2, gp["AUC lintas kelompok"], 0.4, label="Diuji lintas generasi", color=BIRU)
ax.set_xticks(xx); ax.set_xticklabels([f"{short[m]}\n{s}" for m, s in zip(gp.Model, gp.Skenario)], fontsize=8)
ax.set_ylim(0.5, 0.9); ax.set_ylabel("AUC"); ax.legend(); ax.set_title("Generalisasi model lintas generasi")
simpan(fig, "g7_generalisasi_generasi.png")

# G8 XAI
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
xs = xai.sort_values("Mean |SHAP| LR")
ax[0].barh(xs.Fitur, xs["Mean |SHAP| LR"], color=BIRU)
ax[0].set_title("Mean |SHAP| Logistic Regression (skala log-odds)")
yy = np.arange(len(xs))
ax[1].barh(yy + 0.2, xs["Permutation AUC drop LR"], 0.4, xerr=xs["SD perm. LR"], color=BIRU, label="LR")
ax[1].barh(yy - 0.2, xs["Permutation AUC drop RF"], 0.4, xerr=xs["SD perm. RF"], color=HIJAU, label="RF")
ax[1].set_yticks(yy); ax[1].set_yticklabels(xs.Fitur); ax[1].legend()
ax[1].set_title("Permutation importance (penurunan AUC, hold-out)")
simpan(fig, "g8_xai_importance.png")

# G9 SHAP beeswarm LR
plt.figure()
shap.summary_plot(sv, pd.DataFrame(Xte.values, columns=[NAMA[c] for c in X_B.columns]), show=False, plot_size=(8, 4.4))
plt.title("SHAP summary - Logistic Regression")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "g9_shap_summary_lr.png"), dpi=160); plt.close("all")

# =====================================================================
# 10. SIMPAN DATA OLAHAN (Modul 10)
# =====================================================================
oof = df.iloc[idx_te][["responden_id", "generasi", "jenis_kelamin", "skor_stres_0_40", "stres_tinggi"]].copy()
for nm, (yp, s) in pred_hold.items():
    oof[f"pred_{short[nm]}"] = yp
oof["prob_LR"] = pred_hold["Logistic Regression"][1].round(4)
df.drop(columns=["kel_tidur", "kel_dukungan"]).to_csv(os.path.join(OUT, "data_bersih.csv"), index=False)
oof.to_csv(os.path.join(OUT, "prediksi_holdout.csv"), index=False)
cv_df.to_csv(os.path.join(OUT, "skor_cv_per_fold.csv"), index=False)
ukuran = pd.DataFrame([
    ("Cochran (proporsi; CI 95%; MoE 5%; p = 0,5)", n_cochran, N),
    ("Power 2 kelompok (d = 0,20; alpha 0,05; power 0,80) per kelompok", n_grp, min(n1, n0)),
    ("Events per variable data latih (aturan >= 10)", 10, epv_train),
], columns=["Dasar", "Minimal", "Tersedia"])
with pd.ExcelWriter(os.path.join(OUT, "hasil_olahan_skrining_stres.xlsx"), engine="openpyxl") as xw:
    log_df.to_excel(xw, sheet_name="01_Cleaning", index=False)
    desk.to_excel(xw, sheet_name="02_Deskriptif")
    grup_desk.to_excel(xw, sheet_name="03_Per_Kelas")
    frek.to_excel(xw, sheet_name="04_Frekuensi", index=False)
    ukuran.to_excel(xw, sheet_name="05_Ukuran_Sampel", index=False)
    uji_fitur.to_excel(xw, sheet_name="06_Uji_Fitur", index=False)
    logit_ring.to_excel(xw, sheet_name="07_Regresi_Logistik", index=False)
    logit_df.to_excel(xw, sheet_name="07_Regresi_Logistik", index=False, startrow=len(logit_ring) + 3)
    cv_sum.to_excel(xw, sheet_name="08_CV_Ringkasan")
    stat_df.to_excel(xw, sheet_name="09_Uji_Perbandingan_Model", index=False)
    hold_df.to_excel(xw, sheet_name="10_Holdout", index=False)
    mc_df.to_excel(xw, sheet_name="10_Holdout", index=False, startrow=len(hold_df) + 3)
    gen_df.to_excel(xw, sheet_name="11_Generalisasi", index=False)
    fair_df.to_excel(xw, sheet_name="11_Generalisasi", index=False, startrow=len(gen_df) + 3)
    xai.to_excel(xw, sheet_name="12_XAI", index=False)
    konsist_df.to_excel(xw, sheet_name="12_XAI", index=False, startrow=len(xai) + 3)
pd.Series({"N": N, "prev": p_hat, "prev_lo": ci_prev[1], "prev_hi": ci_prev[2], "power_mw": power_mw,
           "epv": epv_train, "n_train": len(idx_tr), "n_test": len(idx_te), "konsisten": konsisten,
           **{f"prev_tidur_{k}": v for k, v in prev_tidur["mean"].items()},
           **{f"prev_duk_{k}": v for k, v in prev_duk["mean"].items()}}).to_csv(os.path.join(OUT, "angka_kunci.csv"))
print("\nSelesai. Output di folder 'output/'.")
