"""Подготовка одинаковых данных для Нейросимулятора и Python.

Нейросимулятор: обучающее множество — nsim_train_compat.xlsx,
валидационное — nsim_test_compat.xlsx, отдельный тест — nsim_final_test.xlsx.
"""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
data = pd.read_csv(root / 'auto_ru_cars.csv').drop_duplicates()
data = data.sample(frac=1, random_state=42).reset_index(drop=True)
data = data[['year', 'mileage', 'horsepower', 'price']]
data.columns = ['X1', 'X2', 'X3', 'D1']
for name, frame in [('nsim_train_compat.xlsx', data.iloc[:800]),
                    ('nsim_test_compat.xlsx', data.iloc[800:1000]),
                    ('nsim_final_test.xlsx', data.iloc[1000:1100])]:
    frame.to_excel(root / name, index=False)
    print(name, len(frame))
