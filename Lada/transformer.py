"""Обучение табличного трансформера и экспорт цен из Python."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent


class Transformer(nn.Module):
    """Табличная сеть с одним блоком внимания и выходом для оценки цены."""
    def __init__(self, feature_count):
        super().__init__()
        self.scale = nn.Parameter(torch.randn(feature_count, 16)*.2)
        self.offset = nn.Parameter(torch.randn(feature_count, 16)*.2)
        self.attention = nn.TransformerEncoderLayer(16, 2, 32, dropout=.1,
                                                    batch_first=True, norm_first=True)
        self.output = nn.Linear(feature_count*16, 1)

    def forward(self, inputs):
        """Преобразовать признаки в векторы и получить логарифм цены."""
        tokens = inputs.unsqueeze(-1)*self.scale+self.offset
        return self.output(self.attention(tokens).flatten(1)).squeeze(1)


def main():
    """Обучить сеть, выбрать эпоху и сохранить прогнозы и веса."""
    torch.manual_seed(42)
    torch.set_num_threads(3)
    meta = json.loads((ROOT/"dataset.json").read_text(encoding="utf-8"))
    columns = meta["xcols"]
    folds = {name:pd.read_excel(ROOT/f"{name}.xlsx") for name in
             ("train","validation","test","scenarios")}
    # 1. Масштабирование по обучению, преобразование цены в логарифм.
    average = folds["train"][columns].mean()
    scale = folds["train"][columns].std(ddof=0)
    inputs = {name:torch.tensor(((rows[columns]-average)/scale).to_numpy(),dtype=torch.float32)
              for name,rows in folds.items()}
    actual = torch.tensor(folds["validation"].D1.to_numpy(),dtype=torch.float32)
    y = torch.tensor(np.log(folds["train"].D1.to_numpy()/1e6),dtype=torch.float32)

    # 2. Сравнение эпох по средней абсолютной ошибке на валидации.
    net = Transformer(len(columns))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    loss = nn.SmoothL1Loss(beta=.2)
    best_error = float("inf")
    history = []
    for epoch in range(1,121):
        net.train()
        for batch in torch.randperm(len(y)).split(128):
            optimizer.zero_grad()
            error = loss(net(inputs["train"][batch]),y[batch])
            error.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            score = float((torch.exp(net(inputs["validation"]))*1e6-actual).abs().mean())
        history.append((epoch,score))
        if score < best_error:
            best_error,best_epoch,best = score,epoch,deepcopy(net.state_dict())
    net.load_state_dict(best)
    net.eval()

    # 3. Одна цена для каждой строки теста и каждого сценария.
    for name in ("test","scenarios"):
        with torch.no_grad():
            folds[name]["Transformer"] = (torch.exp(net(inputs[name]))*1e6).numpy()
        folds[name].to_csv(ROOT/f"transformer_{name}.csv",index=False)
    pd.DataFrame(history,columns=["Эпоха","MAE на валидации, руб."]).to_csv(
        ROOT/"transformer_history.csv",index=False)
    torch.save({"weights": best, "columns": columns, "mean": average.tolist(),
                "std": scale.tolist()}, ROOT/"transformer.pt")
    (ROOT/"transformer_meta.json").write_text(json.dumps({"epoch":best_epoch,"validation_mae":best_error}),encoding="utf-8")
    print(best_epoch,best_error)


if __name__=="__main__":
    main()
