import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = CURRENT_DIR.parent
PROJECT_ROOT = TRAINING_DIR.parent
for path in (str(PROJECT_ROOT), str(TRAINING_DIR)):
    if path in sys.path:
        sys.path.remove(path)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from detectors import DETECTOR
from metrics.utils import get_test_metrics

try:
    from training.robustness.attacks import PixelSpaceAttack
    from training.robustness.attacks import extract_logits
    from training.robustness.metrics import compute_binary_metrics
    from training.robustness.metrics import format_eps_label
except ImportError:
    from attacks import PixelSpaceAttack
    from attacks import extract_logits
    from metrics import compute_binary_metrics
    from metrics import format_eps_label


def parse_args():
    parser = argparse.ArgumentParser(description='Adversarial robustness evaluation.')
    parser.add_argument('--detector_path', type=str, required=True)
    parser.add_argument('--weights_path', type=str, required=True)
    parser.add_argument('--test_dataset', nargs='+', required=True)
    parser.add_argument('--attack_type', choices=['clean', 'fgsm', 'pgd', 'all', 'full_suite'], default='all')
    parser.add_argument('--eps_list', nargs='+', type=float,
                        default=[0.007843, 0.015686, 0.031373])
    parser.add_argument('--alpha', type=float, default=0.003921)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--random_start', action='store_true')
    parser.add_argument('--save_csv', action='store_true', default=True)
    parser.add_argument('--save_json', action='store_true', default=True)
    parser.add_argument('--output_dir', type=str,
                        default='./training/robustness/results')
    parser.add_argument('--max_batches', type=int, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mean', nargs=3, type=float, default=None)
    parser.add_argument('--std', nargs=3, type=float, default=None)
    parser.add_argument('--inputs_normalized', action='store_true', default=True)
    parser.add_argument('--no_inputs_normalized', dest='inputs_normalized',
                        action='store_false')
    return parser.parse_args()


def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    np.random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda'] and torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['manualSeed'])


def load_config(detector_path, test_dataset, weights_path, mean, std):
    with open(detector_path, 'r') as f:
        config = yaml.safe_load(f)
    with open(PROJECT_ROOT / 'training/config/test_config.yaml', 'r') as f:
        test_config = yaml.safe_load(f)
    if 'label_dict' in config:
        test_config['label_dict'] = config['label_dict']
    config.update(test_config)
    config['test_dataset'] = test_dataset
    config['weights_path'] = weights_path
    if mean is not None:
        config['mean'] = mean
    if std is not None:
        config['std'] = std
    if 'mean' not in config or 'std' not in config:
        raise ValueError('mean/std not found in config. Pass --mean and --std explicitly.')
    return config


def prepare_testing_data(config):
    def get_test_data_loader(test_name):
        dataset_config = config.copy()
        dataset_config['test_dataset'] = test_name
        test_set = DeepfakeAbstractBaseDataset(config=dataset_config, mode='test')
        return torch.utils.data.DataLoader(
            dataset=test_set,
            batch_size=config['test_batchSize'],
            shuffle=False,
            num_workers=int(config['workers']),
            collate_fn=test_set.collate_fn,
            drop_last=False,
        )

    return {name: get_test_data_loader(name) for name in config['test_dataset']}


def load_model(config, weights_path, device):
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    ckpt = torch.load(weights_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        ckpt = ckpt['model']
    if isinstance(ckpt, dict) and any(key.startswith('module.') for key in ckpt):
        ckpt = {key.replace('module.', '', 1): value for key, value in ckpt.items()}
    model.load_state_dict(ckpt, strict=True)
    model.eval()
    return model


def move_batch_to_device(data_dict, device):
    data_dict = dict(data_dict)
    data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)
    for key, value in data_dict.items():
        if value is not None and torch.is_tensor(value):
            data_dict[key] = value.to(device)
    return data_dict


def predict_scores(model, data_dict):
    with torch.no_grad():
        output = model(data_dict, inference=True)
        if isinstance(output, dict) and 'prob' in output:
            prob = output['prob']
        else:
            logits = extract_logits(output)
            if logits.dim() == 1 or logits.size(-1) == 1:
                prob = torch.sigmoid(logits.view(-1))
            else:
                prob = torch.softmax(logits, dim=1)[:, 1]
    return prob.detach()


def attack_plan(attack_type, eps_list, alpha, steps, random_start):
    plan = []
    if attack_type == 'full_suite':
        full_eps = [1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0]
        pgd_eps = [1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0]
        pgd_alpha = alpha if alpha is not None else 1.0 / 255.0
        plan.append({'attack_type': 'clean', 'attack_method': 'clean', 'eps': None,
                     'alpha': None, 'steps': None, 'random_start': False})
        for eps in full_eps:
            plan.append({'attack_type': 'fgsm', 'attack_method': 'fgsm', 'eps': eps,
                         'alpha': None, 'steps': 1, 'random_start': False})
        for eps in pgd_eps:
            plan.append({'attack_type': 'pgd-5', 'attack_method': 'pgd', 'eps': eps,
                         'alpha': pgd_alpha, 'steps': 5, 'random_start': True})
        for eps in pgd_eps:
            plan.append({'attack_type': 'pgd-10', 'attack_method': 'pgd', 'eps': eps,
                         'alpha': pgd_alpha, 'steps': 10, 'random_start': True})
        return plan
    if attack_type in ('clean', 'all'):
        plan.append({'attack_type': 'clean', 'attack_method': 'clean', 'eps': None, 'alpha': None,
                     'steps': None, 'random_start': False})
    if attack_type in ('fgsm', 'all'):
        for eps in eps_list:
            plan.append({'attack_type': 'fgsm', 'attack_method': 'fgsm', 'eps': eps, 'alpha': None,
                         'steps': 1, 'random_start': False})
    if attack_type in ('pgd', 'all'):
        for eps in eps_list:
            plan.append({'attack_type': 'pgd', 'attack_method': 'pgd', 'eps': eps, 'alpha': alpha,
                         'steps': steps, 'random_start': random_start})
    return plan


def path_to_video_id(path):
    if isinstance(path, list):
        path = path[0]
    path = str(path)
    parts = path.replace('\\', '/').split('/')
    if len(parts) >= 2:
        return parts[-2]
    return ''


def evaluate_one_setting(model, data_loader, dataset_name, setting, attack,
                         device, max_batches=None):
    labels = []
    scores = []
    raw_rows = []
    dataset_paths = data_loader.dataset.data_dict['image']
    sample_offset = 0

    eps_label = format_eps_label(setting['eps'])
    progress = tqdm(enumerate(data_loader), total=len(data_loader),
                    desc=f"{dataset_name}:{setting['attack_type']}:{eps_label}")
    for batch_idx, batch in progress:
        if max_batches is not None and batch_idx >= max_batches:
            break

        data_dict = move_batch_to_device(batch, device)
        attack_method = setting.get('attack_method', setting['attack_type'])
        if attack_method == 'clean':
            eval_images = data_dict['image']
        elif attack_method == 'fgsm':
            eval_images = attack.fgsm(data_dict, setting['eps'])
        elif attack_method == 'pgd':
            eval_images = attack.pgd(
                data_dict,
                setting['eps'],
                setting['alpha'],
                setting['steps'],
                setting['random_start'],
            )
        else:
            raise ValueError(f"Unknown attack type: {setting['attack_type']}")

        eval_dict = dict(data_dict)
        eval_dict['image'] = eval_images
        prob = predict_scores(model, eval_dict)
        pred_label = (prob > 0.5).long()

        batch_labels = data_dict['label'].detach().cpu().numpy()
        batch_scores = prob.detach().cpu().numpy()
        batch_preds = pred_label.detach().cpu().numpy()
        batch_correct = (batch_preds == batch_labels).astype(int)
        labels.extend(batch_labels.tolist())
        scores.extend(batch_scores.tolist())

        batch_size = len(batch_labels)
        batch_paths = dataset_paths[sample_offset:sample_offset + batch_size]
        for path, label, score, pred, correct in zip(
                batch_paths, batch_labels, batch_scores, batch_preds, batch_correct):
            raw_rows.append({
                'dataset': dataset_name,
                'attack_type': setting['attack_type'],
                'eps': setting['eps'],
                'eps_label': eps_label,
                'alpha': setting['alpha'],
                'steps': setting['steps'],
                'sample_id': str(path),
                'frame_path': str(path),
                'video_id': path_to_video_id(path),
                'label': int(label),
                'pred_score': float(score),
                'pred_label': int(pred),
                'correct': int(correct),
            })
        sample_offset += batch_size

        model.zero_grad(set_to_none=True)
        if data_dict['image'].grad is not None:
            data_dict['image'].grad = None
        del eval_images, eval_dict, prob
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    used_paths = dataset_paths[:len(labels)]
    video_ids = [path_to_video_id(path) for path in used_paths]
    try:
        existing = get_test_metrics(
            y_pred=np.asarray(scores),
            y_true=np.asarray(labels),
            img_names=used_paths,
        )
    except Exception as exc:
        print(f"Warning: get_test_metrics failed for {dataset_name} {setting}: {exc}")
        existing = None

    metric = compute_binary_metrics(
        labels,
        scores,
        setting['attack_type'],
        setting['eps'],
        setting['alpha'],
        setting['steps'],
        existing_metrics=existing,
        video_ids=video_ids,
    )
    metric['dataset'] = dataset_name
    metric['eps_label'] = eps_label
    metric['random_start'] = setting['random_start']
    return metric, raw_rows


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def main():
    args = parse_args()
    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
    config = load_config(
        args.detector_path,
        args.test_dataset,
        args.weights_path,
        args.mean,
        args.std,
    )
    config['cuda'] = device.type == 'cuda'
    init_seed(config)
    if config['cudnn'] and device.type == 'cuda':
        cudnn.benchmark = True

    data_loaders = prepare_testing_data(config)
    model = load_model(config, args.weights_path, device)
    attack = PixelSpaceAttack(
        model,
        mean=config['mean'],
        std=config['std'],
        inputs_normalized=args.inputs_normalized,
    )

    settings = attack_plan(
        args.attack_type,
        args.eps_list,
        args.alpha,
        args.steps,
        args.random_start,
    )

    all_metrics = []
    all_raw_rows = []
    for dataset_name, loader in data_loaders.items():
        for setting in settings:
            metric, raw_rows = evaluate_one_setting(
                model,
                loader,
                dataset_name,
                setting,
                attack,
                device,
                max_batches=args.max_batches,
            )
            all_metrics.append(metric)
            all_raw_rows.extend(raw_rows)
            print(metric)

    os.makedirs(args.output_dir, exist_ok=True)
    if args.save_csv:
        write_csv(os.path.join(args.output_dir, 'results.csv'), all_metrics)
        write_csv(os.path.join(args.output_dir, 'raw_predictions.csv'), all_raw_rows)
    if args.save_json:
        write_json(os.path.join(args.output_dir, 'results.json'), all_metrics)
    print(f"Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
