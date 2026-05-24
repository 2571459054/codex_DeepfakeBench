import torch


LOGIT_KEYS = ('cls', 'logits', 'logit', 'pred', 'output', 'outputs')
FEATURE_KEYS = ('feat', 'feature', 'features', 'embedding', 'embeddings')


def pool_feature(feature):
    """Convert detector features to [B, C] before SCA.

    Frame-level Xception already returns [B, C]. For feature maps we use global
    average pooling instead of flattening spatial dimensions into a much larger
    vector, which keeps the SCA loss scale stable.
    """
    if feature.dim() <= 2:
        return feature
    if feature.dim() == 4:
        return feature.mean(dim=(2, 3))
    if feature.dim() == 5:
        return feature.mean(dim=(1, 3, 4))
    return torch.flatten(feature, start_dim=1)


def _find_tensor_by_keys(output, keys):
    for key in keys:
        value = output.get(key)
        if torch.is_tensor(value):
            return value
    return None


def extract_logits_and_features(output):
    """Extract logits and penultimate features from common detector outputs.

    Supported formats:
      - dict with logits under cls/logits/... and features under feat/features/...
      - tuple/list like (logits, features)

    A bare tensor can only represent logits, so this function raises a clear
    error if features are unavailable. Do not use final logits as SCA features.
    """
    logits = None
    features = None

    if isinstance(output, dict):
        logits = _find_tensor_by_keys(output, LOGIT_KEYS)
        features = _find_tensor_by_keys(output, FEATURE_KEYS)
    elif isinstance(output, (tuple, list)):
        tensors = [item for item in output if torch.is_tensor(item)]
        if len(tensors) >= 1:
            logits = tensors[0]
        if len(tensors) >= 2:
            features = tensors[1]
        for item in output:
            if isinstance(item, dict):
                nested_logits, nested_features = extract_logits_and_features(item)
                logits = logits if logits is not None else nested_logits
                features = features if features is not None else nested_features
    elif torch.is_tensor(output):
        logits = output
    else:
        raise ValueError(f'Unsupported detector output type: {type(output)}')

    if logits is None:
        raise ValueError('Cannot extract logits from detector output.')
    if features is None:
        raise ValueError(
            'Cannot extract features from detector output. The detector should '
            'return a penultimate feature tensor under keys such as feat/features, '
            'or support return_feat=True without changing default behavior.'
        )

    return logits, pool_feature(features)

