"""Сверить результаты двух моделей, записать таблицы и построить рисунки."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NS = "Нейросимулятор 5"
TR = "Трансформер Python"


def extract_predictions(project, dataset, width):
    """Прочитать входы, цены и расчёты Y1 из таблицы проекта."""
    rows = []
    for row in project.findall(f"DataSet[@Name='{dataset}']/DataRow"):
        row_data = {array.get("Name"):[float(item.get("Value")) for item in array]
                    for array in row.findall("Array")}
        assert len(row_data["Input"]) == width
        rows.append(row_data["Input"]+[row_data["Ideal"][0],row_data["Calced"][0]])
    return pd.DataFrame(rows,columns=[f"X{i+1}" for i in range(width)]+["D1","Y1"])


def compare():
    """Сверить строки двух моделей и сформировать итоговые материалы."""
    # 1. Y1 прочитан из проекта после расчёта в Нейросимуляторе.
    meta = json.loads((ROOT/"dataset.json").read_text(encoding="utf-8"))
    project = ET.parse(ROOT/"Lada_all_listings.np4").getroot()
    assert project.find("TrainStatus").get("TotalIterations") == "1000"
    xcols = meta["xcols"]
    merged = {}
    for dataset,label in [("CheckData","test"),("CalcData","scenarios")]:
        export = extract_predictions(project,dataset,len(xcols))
        if label == "scenarios":
            export = export.drop(columns="D1")
        python = pd.read_csv(ROOT/f"transformer_{label}.csv")
        columns = xcols+["D1"] if label=="test" else xcols
        assert len(export)==len(python) and np.allclose(export[columns],python[columns],atol=.01,rtol=0)
        assert export.Y1.gt(0).all() and python.Transformer.gt(0).all()
        export.to_excel(ROOT/f"nsim_{label}_export.xlsx",index=False)
        merged[label] = python.assign(**{NS:export.Y1,TR:python.pop("Transformer")})
    test,scenarios = merged["test"],merged["scenarios"]
    kilometers = scenarios[scenarios.experiment.eq("Пробег")]
    years = scenarios[scenarios.experiment.eq("Год выпуска")]
    assert years.X2.eq(100000).all()
    truth = test.D1
    test.insert(0,"№",np.arange(1,len(test)+1))
    stats = []
    for label in (NS,TR):
        error = test[label]-truth
        test[f"Абс. ошибка: {label}"] = error.abs()
        stats.append({"Модель":label,"MAE, руб.":error.abs().mean(),
                      "RMSE, руб.":np.sqrt((error**2).mean()),
                      "R²":1-(error**2).sum()/((truth-truth.mean())**2).sum()})
    metrics = pd.DataFrame(stats).sort_values("MAE, руб.")
    metrics.to_json(ROOT/"metrics.json",orient="records",force_ascii=False,indent=2)
    by_model = test.groupby("model").agg(
        Объявления=("D1","size"),
        MAE_Нейросимулятор=(f"Абс. ошибка: {NS}","mean"),
        MAE_Трансформер=(f"Абс. ошибка: {TR}","mean"),
    ).reset_index()
    by_model.to_csv(ROOT/"metrics_by_model.csv",index=False,encoding="utf-8-sig")
    test.to_csv(ROOT/"comparison_test.csv",index=False,encoding="utf-8-sig")
    scenarios.to_csv(ROOT/"comparison_scenarios.csv",index=False,encoding="utf-8-sig")

    # 2. Сохранённые в проекте кривые ошибок и сводная книга с данными.
    training = pd.DataFrame()
    for key,label in [("TrainError","Обучение"),("TestError","Валидация")]:
        points = project.findall(f"ErrorGraphData/DataSeries[@Id='{key}']/Point")
        assert len(points)==1000
        training["Итерация"] = [int(p.get("X")) for p in points]
        training[label] = [float(p.get("Y")) for p in points]
    with pd.ExcelWriter(ROOT/"Лада_данные_для_графиков.xlsx") as writer:
        metrics.to_excel(writer,sheet_name="Метрики",index=False)
        by_model.to_excel(writer,sheet_name="Ошибки по моделям",index=False)
        test[["№","model","D1",NS,TR,f"Абс. ошибка: {NS}",f"Абс. ошибка: {TR}",*xcols]].to_excel(
            writer,sheet_name="Тест",index=False)
        kilometers[["profile","X2",NS,TR,*[x for x in xcols if x!="X2"]]].to_excel(
            writer,sheet_name="Сценарии",index=False)
        years[["profile","X1",NS,TR,*[x for x in xcols if x!="X1"]]].to_excel(
            writer,sheet_name="Год выпуска",index=False)
        training.to_excel(writer,sheet_name="Обучение",index=False)
        pd.DataFrame({"Вход":xcols,"Значение":meta["features"]}).to_excel(writer,sheet_name="Признаки",index=False)

    # 3. Python-графики для статьи с едиными шкалами на панелях.
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"figure.dpi":190})
    fig,ax = plt.subplots(figsize=(7.1,2.4))
    ax.plot(training["Итерация"],training["Обучение"],label="Обучение")
    ax.plot(training["Итерация"],training["Валидация"],label="Валидация")
    ax.set(xlabel="Итерация",ylabel="Ошибка программы",yscale="log")
    ax.grid(alpha=.22); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT/"обучение.png"); plt.close(fig)

    fig,axes = plt.subplots(1,2,sharex=True,sharey=True,figsize=(7.1,2.5))
    for ax,label,color in zip(axes,(NS,TR),("#94764A","#256299")):
        ax.scatter(truth/1e6,test[label]/1e6,s=7,alpha=.55,color=color)
        ax.plot([0,2.4],[0,2.4],"--",color="#666666",lw=1)
        ax.set(title=label,xlabel="Цена объявления, млн руб.",xlim=(0,2.4),ylim=(0,2.4))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Прогноз, млн руб.")
    fig.tight_layout(); fig.savefig(ROOT/"тест_две_модели.png"); plt.close(fig)

    fig,axes = plt.subplots(1,2,sharey=True,figsize=(7.1,2.65))
    for ax,(profile,rows) in zip(axes,kilometers.groupby("profile",sort=False)):
        ax.plot(rows.X2/1000,rows[TR]/1e6,color="#256299",label=TR)
        ax.plot(rows.X2/1000,rows[NS]/1e6,"--",color="#B45A29",label=NS)
        ax.set(title=profile,xlabel="Пробег, тыс. км",xticks=[50,100,150,200])
        ax.grid(axis="y",alpha=.22)
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Прогноз, млн руб."); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT/"пробег.png"); plt.close(fig)
    fig,axes = plt.subplots(1,2,sharey=True,figsize=(7.1,2.4))
    for ax,(profile,rows) in zip(axes,years.groupby("profile",sort=False)):
        ax.scatter(rows.X1,rows[TR]/1e6,color="#256299",marker="o",s=27,label=TR)
        ax.scatter(rows.X1,rows[NS]/1e6,color="#B45A29",marker="x",s=34,label=NS)
        ax.set(title=profile,xlabel="Год выпуска")
        ax.set_xticks(rows.X1.iloc[::2])
        ax.grid(axis="y",alpha=.22)
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Прогноз, млн руб."); axes[1].legend(fontsize=8,loc="best")
    fig.tight_layout(); fig.savefig(ROOT/"год_выпуска.png"); plt.close(fig)
    print(metrics.rename(columns={"R²":"R2"}).to_string(index=False))
    print(scenarios.iloc[[0,30,31,61]][["profile","X2",NS,TR]].to_string(index=False))
    print(years[["profile","X1",NS,TR]].to_string(index=False))


if __name__=="__main__":
    compare()
