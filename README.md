# ml-model-evaluator

Lightweight Python utilities to evaluate classification models — accuracy, precision, recall, F1 and confusion matrix, with zero heavy dependencies.

## Usage

```python
from evaluator import accuracy, precision_recall_f1

y_true = [1, 0, 1, 1, 0]
y_pred = [1, 0, 1, 0, 0]
print(accuracy(y_true, y_pred))
print(precision_recall_f1(y_true, y_pred))
```

## License
MIT
