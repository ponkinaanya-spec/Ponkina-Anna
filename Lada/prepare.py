"""Подготовить общий опыт по четырём моделям Lada и проект Нейросимулятора."""
from pathlib import Path
from random import Random
from zipfile import ZipFile
import argparse
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
MODELS = ["Granta", "Priora", "Vesta", "Kalina"]
NUMERIC = ["year", "km_age", "horse_power"]
CATEGORIES = {
    "model": MODELS,
    "body": ["седан", "лифтбек", "универсал", "хэтчбэк"],
    "transmission": ["механика", "автомат", "робот", "вариатор"],
}
KEY = NUMERIC + list(CATEGORIES) + ["engine_type"]


def encode(frame):
    """Преобразовать семь признаков в 16 числовых столбцов без использования цены."""
    features = frame[NUMERIC].copy()
    for column, categories in CATEGORIES.items():
        for value in categories:
            features[f"{column}: {value}"] = frame[column].eq(value).astype(int)
    features["engine_type: газ"] = frame.engine_type.eq("газ").astype(int)
    return features


def prepare(archive):
    """Отобрать Lada, разделить объявления и сформировать входные файлы."""
    # 1. В официальном test.csv нет цен, поэтому разбиение строится внутри train.csv.
    fields = NUMERIC + ["id", "mark", "model", "body_type", "transmission", "engine_type", "price_rub"]
    if archive.suffix.lower() == ".zip":
        with ZipFile(archive) as source, source.open("train.csv") as csv:
            lada = pd.read_csv(csv, usecols=fields)
    else:
        lada = pd.read_csv(archive, usecols=fields)
    lada = lada[lada.mark.eq("Lada (ВАЗ)") & lada.model.isin(MODELS)].copy()
    lada["body"] = lada.body_type.replace({
        "пятидверный хэтчбэк": "хэтчбэк", "трехдверный хэтчбэк": "хэтчбэк",
    })
    selected = len(lada)
    lada = lada.dropna(subset=KEY + ["price_rub"])
    incomplete = selected - len(lada)
    if not lada.id.is_unique:
        raise ValueError("Повторяющийся ID объявления требует отдельной проверки")
    lada = lada.reset_index(drop=True)
    assert set(lada.engine_type) == {"бензин", "газ"}
    for column, values in CATEGORIES.items():
        assert set(lada[column]) == set(values)
    assert (lada.price_rub > 0).all()

    # 2. Семь блоков с близким составом моделей. Одинаковые входы остаются вместе.
    groups = lada.groupby(KEY, sort=False).ngroup()
    split = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    blocks = [held for _, held in split.split(lada, lada.model, groups)]
    indices = {"train": np.sort(np.concatenate(blocks[2:])),
               "validation": np.sort(blocks[0]), "test": np.sort(blocks[1])}
    for left, right in (("train","validation"), ("train","test"), ("validation","test")):
        assert not set(groups.iloc[indices[left]]) & set(groups.iloc[indices[right]])
    folds = {name: lada.iloc[index].reset_index(drop=True) for name, index in indices.items()}

    # 3. Сценарии берутся из реальных профилей; пробег меняется по общей сетке.
    scenarios = []
    years = []
    profiles = []
    for model, body in [("Granta", "седан"), ("Vesta", "универсал")]:
        candidates = folds["train"].query(
            "model == @model and body == @body and engine_type == 'бензин' and transmission == 'механика'"
        )
        median_year = candidates.year.median()
        choice = candidates.assign(
            year_rank=(candidates.year-median_year).abs(),
            mileage_rank=(candidates.km_age-100000).abs(),
        ).sort_values(["year_rank", "mileage_rank"], kind="stable").iloc[0]
        profile = f"Lada {model}, {body}"
        profiles.append({"name": profile, "year": int(choice.year),
                         "hp": int(choice.horse_power), "mileage": int(choice.km_age)})
        scenarios.append(pd.DataFrame([choice]*31).assign(
            km_age=np.arange(50000, 200001, 5000), profile=profile, experiment="Пробег",
        ))
        comparable = candidates.km_age.between(70000,130000) & candidates.horse_power.eq(choice.horse_power)
        supported = sorted(candidates.loc[comparable,"year"].unique())
        years.append(pd.DataFrame([choice]*len(supported)).assign(
            km_age=100000, year=supported, profile=profile, experiment="Год выпуска",
        ))
        profiles[-1]["years"] = [int(year) for year in supported]
    scenario = pd.concat(scenarios+years, ignore_index=True)

    names = encode(lada).columns.tolist()
    xcols = [f"X{i}" for i in range(1, len(names)+1)]
    for name, rows in {**folds, "scenarios": scenario}.items():
        values = encode(rows).set_axis(xcols, axis=1)
        if name == "scenarios":
            values["profile"] = rows.profile
            values["experiment"] = rows.experiment
        else:
            values["D1"] = rows.price_rub
            values["model"] = rows.model
        values.to_excel(ROOT / f"{name}.xlsx", index=False)
    meta = {
        "selected": selected, "missing": incomplete,
        "counts": {name:len(rows) for name,rows in folds.items()},
        "models": {name:int(value) for name,value in lada.model.value_counts().items()},
        "profiles": profiles, "features": names, "xcols": xcols,
    }
    (ROOT/"dataset.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    make_project(ROOT/"nsim_template.np4", meta)
    print(meta["counts"],meta["models"],profiles)


def make_project(template, meta):
    """Заполнить шаблон Нейросимулятора общими выборками и сценариями."""
    # 4. Проект RPROP с одним скрытым слоем из восьми нейронов.
    project = ET.parse(template)
    root = project.getroot()
    xcols = meta["xcols"]
    root.find("NetStruct/Layer[@Name='Input']").set("Size", str(len(xcols)))
    status = root.find("TrainStatus")
    status.set("TotalIterations", "0")
    weights = status.find("Array")
    del weights[:]
    random = Random(42)
    for i in range((len(xcols)+1)*8+9):
        ET.SubElement(weights,"Data",Index=str(i),Value=format(random.uniform(-.2,.2),".17g"))
    for series in root.findall(".//ErrorGraphData/DataSeries"):
        del series[:]
    scale = root.find(".//DataProcessor[@Type='LinearScale']")
    del scale[:]
    train = pd.read_excel(ROOT/"train.xlsx")
    for col in xcols + ["D1"]:
        low, high = map(float,(train[col].min(),train[col].max()))
        assert high > low, col
        d = 2/(high-low)
        ET.SubElement(scale,"OutC" if col=="D1" else "InC", C=format(1+low*d,".17g"),D=format(d,".17g"))
    for name, label in [("TrainData","train"),("TestData","validation"),
                        ("CheckData","test"),("CalcData","scenarios")]:
        cols = xcols if label=="scenarios" else xcols+["D1"]
        rows = pd.read_excel(ROOT/f"{label}.xlsx")[cols]
        set_project_rows(root,name,rows,len(xcols))
    ET.indent(project)
    project.write(ROOT/"Lada_inputs.np4",encoding="utf-8",xml_declaration=True)


def set_project_rows(root,name,rows,width):
    """Записать входы и, при наличии, цены в таблицу проекта."""
    dataset = root.find(f"DataSet[@Name='{name}']")
    del dataset[:]
    for values in rows.itertuples(index=False,name=None):
        row = ET.SubElement(dataset,"DataRow")
        for key, fields in [("Input",values[:width]),("Ideal",values[width:] or (0,)),
                            ("Calced",(0,)),("Error",(0,))]:
            array = ET.SubElement(row,"Array",Name=key)
            for i,value in enumerate(fields):
                ET.SubElement(array,"Data",Index=str(i),Value=format(value,".16g"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path,nargs="?",default=ROOT/"lada_source.csv")
    prepare(parser.parse_args().archive)
