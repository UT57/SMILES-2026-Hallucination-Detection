# SOLUTION.md

## Воспроизведение

Python 3.11+, желательно GPU (финальный запуск на RTX 4090).

```bash
pip install -r requirements.txt
python solution.py
```

Генерирует `results.json` и `predictions.csv`.

---

## Описание решения

Изменены три файла: `aggregation.py`, `probe.py`, `splitting.py`.

### aggregation.py

Для каждого из 25 hidden states (эмбеддинг + 24 трансформерных слоя) считаю два представления:
- mean pooling по реальным токенам (не padding)
- hidden state последнего токена (EOS `<|endoftext|>`)

Конкатенирую по всем слоям: `25 × 2 × 896 = 44800` признаков.

Идея взять последний токен: его hidden state формируется с учётом всего контекста через self-attention, т.е. это своего рода "итоговое состояние" модели после генерации ответа.

### probe.py

`StandardScaler → PCA(128) → LogisticRegression(C=1.0, class_weight='balanced')`

PCA нужен чтобы не переобучаться — 44800 признаков при ~470 обучающих примерах слишком много. 128 компонент оказалось оптимальным числом. Логистическая регрессия с балансировкой классов (70% галлюцинаций в датасете).

Порог классификации тюнится на val split по F1.

### splitting.py

5-fold stratified cross-validation. Внутри каждого fold — 15% val split для тюнинга порога.

---

## Эксперименты

| Конфигурация | AUROC | Accuracy |
|---|---|---|
| 4L mean, MLP | 59.11% | 69.37% |
| 8L mean, LR PCA128 | 62.06% | 69.52% |
| 4L mean + геом. фичи, LR PCA64 | 58.37% | 68.80% |
| 4L mean+last, LR PCA128 | 64.50% | 70.11% |
| 6L mean+last, LR C=2 PCA256 | 64.77% | 69.38% |
| 4L mean+last, SVM rbf | 64.30% | 70.10% |
| **25L mean+last, LR PCA128** | **67.79%** | **70.54%** |
| 25L mean+last, LR PCA256 | 67.23% | 69.52% |
| 25L mean+last, LR C=2 | 67.02% | 69.96% |
| 25L mean+last, GradientBoosting | 66.30% | 69.52% |

Что дало наибольший прирост:
1. Замена MLP на логрег — убрало переобучение (train AUROC был 100%)
2. Добавление last token к mean pool — +2.5 AUROC
3. Все 25 слоёв вместо последних 4-8 — ещё +3.3 AUROC

Что не помогло:
- MLP сильно переобучается при ~470 сэмплах
- SVM (RBF) не лучше логрега
- Gradient Boosting — хуже логрега после PCA
- Геометрические признаки (межслойные cosine similarity, нормы) — добавлял в aggregate(), портило результат
- PCA(256) — чуть хуже PCA(128)
- C отличный от 1.0 — что 0.5, что 2.0 дают хуже
