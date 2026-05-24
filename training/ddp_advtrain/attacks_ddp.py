import copy
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def _as_channel_tensor(values, device, dtype, ndim):
    values = torch.as_tensor(values, device=device, dtype=dtype)
    if ndim == 5:
        return values.view(1, 1, -1, 1, 1)
    return values.view(1, -1, 1, 1)


def normalize_image(images, mean, std):
    return (images - mean) / std


def denormalize_image(images, mean, std):
    return images * std + mean


def extract_logits(output):
    if torch.is_tensor(output):
        return output

    if isinstance(output, dict):
        for key in ('cls', 'logits', 'logit', 'pred', 'output', 'outputs'):
            if key in output and torch.is_tensor(output[key]):
                return output[key]
        if 'prob' in output and torch.is_tensor(output['prob']):
            prob = output['prob'].clamp(1e-6, 1 - 1e-6)
            return torch.stack((torch.log1p(-prob), torch.log(prob)), dim=1)

    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
            if isinstance(item, dict):
                return extract_logits(item)

    raise ValueError('Cannot extract logits from model output.')


def classification_loss(logits, labels):
    labels = labels.long()
    if logits.dim() == 1 or logits.size(-1) == 1:
        return F.binary_cross_entropy_with_logits(logits.view(-1), labels.float())
    return F.cross_entropy(logits, labels)


def _forward_logits(model, data_dict, images):
    model_input = copy.copy(data_dict)
    model_input['image'] = images
    return extract_logits(model(model_input, inference=True))


@contextmanager
def freeze_model_parameters(model):
    params = [param for param in model.parameters()]
    requires_grad = [param.requires_grad for param in params]
    try:
        for param in params:
            param.requires_grad_(False)
        yield
    finally:
        for param, flag in zip(params, requires_grad):
            param.requires_grad_(flag)


class PixelSpaceAttack:
    """Pixel-space FGSM/PGD for DDP training.

    Parameters are temporarily frozen during attack generation so backward only
    computes input gradients. This avoids touching DDP reducer hooks before the
    real training backward pass.
    """

    def __init__(self, model, mean, std, inputs_normalized=True):
        self.model = model
        self.inputs_normalized = inputs_normalized
        self.mean_values = mean
        self.std_values = std

    def _mean_std(self, images):
        mean = _as_channel_tensor(self.mean_values, images.device, images.dtype, images.dim())
        std = _as_channel_tensor(self.std_values, images.device, images.dtype, images.dim())
        return mean, std

    def to_pixel(self, images):
        mean, std = self._mean_std(images)
        if self.inputs_normalized:
            return denormalize_image(images, mean, std).clamp(0.0, 1.0)
        return images.clamp(0.0, 1.0)

    def to_model_space(self, images):
        mean, std = self._mean_std(images)
        if self.inputs_normalized:
            return normalize_image(images, mean, std)
        return images

    def fgsm(self, data_dict, eps):
        images = data_dict['image']
        labels = data_dict['label']
        clean_pixels = self.to_pixel(images).detach()
        adv_pixels = clean_pixels.clone().detach()

        with freeze_model_parameters(self.model):
            adv_model = self.to_model_space(adv_pixels).detach().requires_grad_(True)
            logits = _forward_logits(self.model, data_dict, adv_model)
            loss = classification_loss(logits, labels)

            self.model.zero_grad(set_to_none=True)
            loss.backward()
            grad = adv_model.grad.detach()

        adv_pixels = adv_pixels + eps * grad.sign()
        adv_pixels = torch.max(torch.min(adv_pixels, clean_pixels + eps), clean_pixels - eps)
        adv_pixels = adv_pixels.clamp(0.0, 1.0)

        adv_model.grad = None
        self.model.zero_grad(set_to_none=True)
        return self.to_model_space(adv_pixels).detach()

    def pgd(self, data_dict, eps, alpha, steps, random_start=True):
        images = data_dict['image']
        labels = data_dict['label']
        clean_pixels = self.to_pixel(images).detach()

        if random_start:
            adv_pixels = clean_pixels + torch.empty_like(clean_pixels).uniform_(-eps, eps)
            adv_pixels = adv_pixels.clamp(0.0, 1.0)
        else:
            adv_pixels = clean_pixels.clone()

        for _ in range(steps):
            with freeze_model_parameters(self.model):
                adv_model = self.to_model_space(adv_pixels).detach().requires_grad_(True)
                logits = _forward_logits(self.model, data_dict, adv_model)
                loss = classification_loss(logits, labels)

                self.model.zero_grad(set_to_none=True)
                loss.backward()
                grad = adv_model.grad.detach()

            adv_pixels = adv_pixels.detach() + alpha * grad.sign()
            adv_pixels = torch.max(torch.min(adv_pixels, clean_pixels + eps), clean_pixels - eps)
            adv_pixels = adv_pixels.clamp(0.0, 1.0)

            adv_model.grad = None
            self.model.zero_grad(set_to_none=True)

        return self.to_model_space(adv_pixels).detach()

