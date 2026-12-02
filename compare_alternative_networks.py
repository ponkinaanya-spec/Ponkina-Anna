"""Сравнение персептрона Нейросимулятора 5 с радиально-базисной сетью.

Запуск: python compare_alternative_networks.py
Входы: три Excel-файла с тем же фиксированным разделением и экспорт Nsim.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
COLS = ["X1", "X2", "X3"]
train = pd.read_excel(ROOT / "nsim_train_compat.xlsx")
valid = pd.read_excel(ROOT / "nsim_test_compat.xlsx")
test = pd.read_excel(ROOT / "nsim_final_test.xlsx")
nsim = pd.read_excel(ROOT / "nsim_final_predictions.xlsx")
assert len(train) == 800 and len(valid) == 200 and len(test) == len(nsim) == 100
assert np.array_equal(test[COLS + ["D1"]].to_numpy(), nsim[COLS + ["D1"]].to_numpy())

# Все параметры, включая масштаб, определяются без тестовых строк.
sx = StandardScaler().fit(train[COLS])
sy = StandardScaler().fit(train[["D1"]])
xt = sx.transform(train[COLS]); xv = sx.transform(valid[COLS]); xe = sx.transform(test[COLS])
yt = sy.transform(train[["D1"]]).ravel()

def indicators(y, pred):
    return {"MAE_RUB": float(mean_absolute_error(y, pred)),
            "RMSE_RUB": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred))}

best = None
for count in (12, 24, 48, 96):
    centers = KMeans(n_clusters=count, random_state=42, n_init=10).fit(xt).cluster_centers_
    dt = euclidean_distances(xt, centers, squared=True)
    dv = euclidean_distances(xv, centers, squared=True)
    for width in (0.5, 1.0, 2.0, 4.0):
        zt = np.exp(-dt / (2 * width**2))
        zv = np.exp(-dv / (2 * width**2))
        for penalty in (0.01, 0.1, 1.0, 10.0):
            output = Ridge(alpha=penalty).fit(zt, yt)
            pv = sy.inverse_transform(output.predict(zv).reshape(-1, 1)).ravel()
            score = mean_absolute_error(valid.D1, pv)
            if best is None or score < best[0]:
                best = (score, count, width, penalty, centers, output)

_, count, width, penalty, centers, output = best
ze = np.exp(-euclidean_distances(xe, centers, squared=True) / (2 * width**2))
rbf_pred = sy.inverse_transform(output.predict(ze).reshape(-1, 1)).ravel()
metrics = {"train": len(train), "validation": len(valid), "test": len(test),
           "rbf_nodes": count, "rbf_width": width, "ridge_alpha": penalty,
           "rbf_validation": indicators(valid.D1, sy.inverse_transform(output.predict(np.exp(-euclidean_distances(xv, centers, squared=True)/(2*width**2))).reshape(-1,1)).ravel()),
           "rbf_test": indicators(test.D1, rbf_pred),
           "nsim_test": indicators(test.D1, nsim.Y1)}
(ROOT / "alternative_network_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
pd.DataFrame({"year": test.X1, "mileage": test.X2, "horsepower": test.X3,
              "actual": test.D1, "Nsim_MLP": nsim.Y1, "Python_RBF": rbf_pred}).to_excel(ROOT / "alternative_network_predictions.xlsx", index=False)
print(json.dumps(metrics, ensure_ascii=False, indent=2))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
def finish(name):
    plt.tight_layout(); plt.savefig(ROOT / name, dpi=180); plt.close()

fig, ax = plt.subplots(figsize=(6, 2.4))
idx = np.arange(25)
ax.plot(idx + 1, test.D1.iloc[:25] / 1e6, "o-", label="Цена")
ax.plot(idx + 1, nsim.Y1.iloc[:25] / 1e6, "s--", label="Прогноз Nsim")
ax.set(xlabel="Номер автомобиля в тесте", ylabel="Млн руб.")
ax.legend(); finish("rbf_fig1_nsim.png")

base = metrics["rbf_test"]["MAE_RUB"]
rng = np.random.default_rng(42)
importance = []
for j in range(3):
    changes = []
    for _ in range(30):
        altered = xe.copy(); altered[:, j] = rng.permutation(altered[:, j])
        z = np.exp(-euclidean_distances(altered, centers, squared=True)/(2*width**2))
        p = sy.inverse_transform(output.predict(z).reshape(-1, 1)).ravel()
        changes.append(mean_absolute_error(test.D1, p) - base)
    importance.append(np.mean(changes)/1000)
fig, ax = plt.subplots(figsize=(6, 2.2))
ax.bar(["Год", "Пробег", "Мощность"], importance, color="#527eae")
ax.set(ylabel="Рост MAE, тыс. руб.")
finish("rbf_fig2_importance.png")

anchor = np.median(train[COLS].to_numpy(), axis=0).astype(float)
for j, (label, unit) in enumerate((("Год выпуска", "год"), ("Пробег", "км"), ("Мощность", "л. с."))):
    values = np.linspace(*np.percentile(train[COLS[j]], [5,95]), 60)
    scenarios = np.tile(anchor, (len(values), 1)); scenarios[:, j] = values
    zs = np.exp(-euclidean_distances(sx.transform(scenarios), centers, squared=True)/(2*width**2))
    predictions = sy.inverse_transform(output.predict(zs).reshape(-1, 1)).ravel()/1e6
    fig, ax = plt.subplots(figsize=(6, 2.1)); ax.plot(values, predictions, color="#527eae", linewidth=2)
    ax.set(xlabel=f"{label}, {unit}", ylabel="Прогноз, млн руб.")
    finish(f"rbf_fig{j+3}_scenario.png")

fig, ax = plt.subplots(figsize=(6, 2.2))
maes = [metrics["nsim_test"]["MAE_RUB"]/1000, metrics["rbf_test"]["MAE_RUB"]/1000]
bars = ax.bar(["Nsim: персептрон", "Python: RBF"], maes, color=["#527eae", "#62a27d"])
ax.bar_label(bars, fmt="%.0f", padding=2)
ax.set(ylabel="MAE, тыс. руб.", ylim=(0, max(maes)*1.18))
finish("rbf_fig6_compare.png")
print("importance_kRUB", importance, "anchor", anchor.tolist())
