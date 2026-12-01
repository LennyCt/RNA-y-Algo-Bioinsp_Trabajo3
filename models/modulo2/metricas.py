"""Métricas de clasificación y análisis de la política de alertas."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def classification_metrics(y_true, prob, classes) -> dict:
    y_pred = prob.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)),
                                                 zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "por_clase": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "soporte": int(s[i])} for i, c in enumerate(classes)},
        "matriz_confusion": confusion_matrix(y_true, y_pred, labels=range(len(classes))).tolist(),
    }


def alert_scores(prob, classes, no_alert_classes):
    """P(alerta) = suma de probabilidades de las clases que sí disparan alerta."""
    alert_idx = [i for i, c in enumerate(classes) if c not in no_alert_classes]
    return prob[:, alert_idx].sum(1)


def alert_table(y_true, prob, classes, no_alert_classes, thresholds=None,
                cost_fa=1.0, cost_miss=5.0, prevalence=None):
    """Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes para cada umbral.

    Con prevalence=None se usan las proporciones del conjunto evaluado. Si se da una
    prevalencia real de distracción (p. ej. 0.05), los conteos por 1.000 se recalculan con
    ella a partir de la sensibilidad y la especificidad, que no dependen de la prevalencia:
      FA/1000 = 1000 (1 - pi)(1 - especificidad),  no detectadas/1000 = 1000 pi (1 - sensibilidad).
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)
    score = alert_scores(prob, classes, no_alert_classes)
    is_alert = np.isin(np.array(classes)[y_true], [c for c in classes if c not in no_alert_classes])
    pi = float(is_alert.mean()) if prevalence is None else float(prevalence)
    rows = []
    for t in thresholds:
        fire = score >= t
        sens = float((fire & is_alert).sum() / max(is_alert.sum(), 1))
        spec = float((~fire & ~is_alert).sum() / max((~is_alert).sum(), 1))
        fa = 1000 * (1 - pi) * (1 - spec)
        miss = 1000 * pi * (1 - sens)
        rows.append(dict(umbral=float(t), falsas_alarmas_x1000=fa, no_detectadas_x1000=miss,
                         sensibilidad=sens, especificidad=spec,
                         costo_x1000=cost_fa * fa + cost_miss * miss, prevalencia=pi))
    return rows
