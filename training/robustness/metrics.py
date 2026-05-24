import numpy as np
from sklearn import metrics as sk_metrics


EPS_LABELS = (
    (1.0 / 255.0, '1/255'),
    (2.0 / 255.0, '2/255'),
    (4.0 / 255.0, '4/255'),
    (8.0 / 255.0, '8/255'),
)


def format_eps_label(eps):
    if eps is None or eps == '':
        return 'clean'
    eps = float(eps)
    for value, label in EPS_LABELS:
        if abs(eps - value) < 5e-6:
            return label
    numerator = round(eps * 255)
    if abs(eps - numerator / 255.0) < 5e-6 and numerator > 0:
        return f'{numerator}/255'
    return f'{eps:.6f}'


def _safe_float(value):
    if value is None:
        return None
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return float(value)


def _safe_auc(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = sk_metrics.roc_curve(y_true, y_score, pos_label=1)
    return sk_metrics.auc(fpr, tpr)


def _safe_eer(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = sk_metrics.roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    return fpr[np.nanargmin(np.absolute(fnr - fpr))]


def _safe_ap(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return None
    return sk_metrics.average_precision_score(y_true, y_score)


def _safe_video_auc(y_true, y_score, video_ids):
    if video_ids is None:
        return None
    video_scores = {}
    video_labels = {}
    for label, score, video_id in zip(y_true, y_score, video_ids):
        video_id = str(video_id)
        video_scores.setdefault(video_id, []).append(float(score))
        video_labels.setdefault(video_id, []).append(int(label))
    if not video_scores:
        return None
    labels = []
    scores = []
    for video_id, values in video_scores.items():
        scores.append(float(np.mean(values)))
        labels.append(int(round(float(np.mean(video_labels[video_id])))))
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return None
    fpr, tpr, _ = sk_metrics.roc_curve(labels, scores, pos_label=1)
    return sk_metrics.auc(fpr, tpr)


def _print_auc_diagnostics(attack_type, auc):
    if auc is None:
        return
    if attack_type == 'clean' and auc < 0.5:
        print(
            'Warning: clean AUC is below 0.5. label=1 should mean fake and '
            'pred_score should be fake probability; pred_score direction may be reversed.'
        )
    elif attack_type != 'clean' and auc <= 0.05 and (1.0 - auc) >= 0.95:
        print(
            f'Warning: {attack_type} AUC is near 0 while 1-AUC is near 1. '
            'Scores are not auto-flipped; this can indicate an effective attack '
            'has reversed the ranking.'
        )


def compute_binary_metrics(y_true, y_score, attack_type, eps, alpha, steps,
                           existing_metrics=None, video_ids=None):
    y_true = np.asarray(y_true).astype(int)
    y_true = np.clip(y_true, 0, 1)
    y_score = np.asarray(y_score).reshape(-1)
    y_pred = (y_score > 0.5).astype(int)

    fake_idx = y_true == 1
    real_idx = y_true == 0
    result = {
        'attack_type': attack_type,
        'eps': None if eps is None else float(eps),
        'alpha': None if alpha is None else float(alpha),
        'steps': None if steps is None else int(steps),
        'num_samples': int(len(y_true)),
        'auc': _safe_auc(y_true, y_score),
        'acc': float((y_pred == y_true).mean()) if len(y_true) else None,
        'eer': _safe_eer(y_true, y_score),
        'ap': _safe_ap(y_true, y_score),
        'fake_acc': float((y_pred[fake_idx] == 1).mean()) if fake_idx.any() else None,
        'real_acc': float((y_pred[real_idx] == 0).mean()) if real_idx.any() else None,
        'fake_to_real_error_rate': float((y_pred[fake_idx] == 0).mean()) if fake_idx.any() else None,
        'real_to_fake_error_rate': float((y_pred[real_idx] == 1).mean()) if real_idx.any() else None,
        'avg_pred_fake_prob': float(y_score.mean()) if len(y_score) else None,
    }

    if existing_metrics is not None:
        for key in ('auc', 'acc', 'eer', 'ap', 'video_auc'):
            if key in existing_metrics:
                result[key] = _safe_float(existing_metrics[key])
    if 'video_auc' not in result or result['video_auc'] is None:
        result['video_auc'] = _safe_video_auc(y_true, y_score, video_ids)
    _print_auc_diagnostics(attack_type, result.get('auc'))
    return result
