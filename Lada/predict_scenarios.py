"""Подать новые сценарии в обе сохранённые модели без переобучения."""
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import torch

from prepare import set_project_rows
from transformer import Transformer

ROOT = Path(__file__).resolve().parent


def main():
    """Рассчитать новые сценарии без повторного обучения."""
    checkpoint = torch.load(ROOT/"transformer.pt",map_location="cpu",weights_only=True)
    columns = checkpoint["columns"]
    cases = pd.read_excel(ROOT/"scenarios.xlsx")
    values = cases[columns].to_numpy(dtype=float)

    net = Transformer(len(columns))
    net.load_state_dict(checkpoint["weights"])
    net.eval()
    with torch.no_grad():
        normalized = (values-checkpoint["mean"])/checkpoint["std"]
        pred = torch.exp(net(torch.tensor(normalized,dtype=torch.float32)))*1e6
    cases.assign(Transformer=pred.numpy()).to_csv(ROOT/"transformer_scenarios.csv",index=False)

    # Меняется только таблица «Прогноз»; обученные веса остаются в проекте.
    project = ET.parse(ROOT/"Lada_all_listings.np4")
    set_project_rows(project.getroot(),"CalcData",cases[columns],len(columns))
    ET.indent(project)
    project.write(ROOT/"Lada_scenarios_inputs.np4",encoding="utf-8",xml_declaration=True)


if __name__ == "__main__":
    main()
