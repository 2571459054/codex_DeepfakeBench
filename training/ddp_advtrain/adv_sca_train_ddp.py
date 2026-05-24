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
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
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
    from training.ddp_advtrain.attacks_ddp import PixelSpaceAttack
    from training.ddp_advtrain.attacks_ddp import extract_logits
    from training.robustness.feature_utils import extract_logits_and_features
    from training.robustness.metrics import compute_binary_metrics
    from training.robustness.sca_loss import compute_sca_loss
except ImportError:
    from attacks_ddp import PixelSpaceAttack
    from attacks_ddp import extract_logits
    from training.robustness.feature_utils import extract_logits_and_features
    from training.robustness.metrics import compute_binary_metrics
    from training.robustness.sca_loss import compute_sca_loss


def parse_args():
    parser = argparse.ArgumentParser(description='Adversarial fine-tuning with SCA loss.')
    parser.add_argument('--detector_path', type=str, required=True)
    parser.add_argument('--train_dataset', nargs='+', required=True)
    parser.add_argument('--test_dataset', nargs='+', default=None)
    parser.add_argument('--student_init_weights', type=str, required=True)
    parser.add_argument('--teacher_weights', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)

    parser.add_argument('--adv_method', choices=['fgsm', 'pgd', 'none'], default='fgsm')
    parser.add_argument('--adv_eps', type=float, default=0.001961)
    parser.add_argument('--adv_alpha', type=float, default=0.001961)
    parser.add_argument('--adv_steps', type=int, default=2)
    parser.add_argument('--random_start', action='store_true')
    parser.add_argument('--adv_loss_weight', type=float, default=0.25)
    parser.add_argument('--clean_loss_weight', type=float, default=1.0)
    parser.add_argument('--adv_ratio', type=float, default=0.5)

    parser.add_argument('--sca_enable', action='store_true')
    parser.add_argument('--sca_loss_weight', type=float, default=0.01)
    parser.add_argument('--sca_normalize_feature', action='store_true')
    parser.add_argument('--feature_layer', type=str, default=None)

    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--max_batches', type=int, default=None)
    parser.add_argument('--eval_interval', type=int, default=1)
    parser.add_argument('--save_interval', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--ddp', action='store_true')
    parser.add_argument('--sync_bn', action='store_true')
    parser.add_argument('--find_unused_parameters', action='store_true')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--dist_backend', type=str, default='nccl')
    return parser.parse_args()


def setup_distributed(args):
    if args.ddp:
        if not torch.cuda.is_available():
            raise RuntimeError('DDP mode requires CUDA.')
        local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
        rank = int(os.environ.get('RANK', 0))
        world_size = int(os.environ.get('WORLD_SIZE', 1))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=args.dist_backend)
        device = torch.device('cuda', local_rank)
        return True, rank, local_rank, world_size, device

    if args.device == 'cpu' or not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device(args.device if ':' in args.device else 'cuda:0')
    return False, 0, 0, 1, device


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def distributed_barrier(distributed):
    if distributed and dist.is_available() and dist.is_initialized():
        dist.barrier()


def reduce_mean(tensor, world_size):
    if world_size < 2:
        return tensor.detach()
    reduced = tensor.detach().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= world_size
    return reduced


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def init_seed(seed, cuda=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(args):
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)
    with open(PROJECT_ROOT / 'training/config/train_config.yaml', 'r') as f:
        train_config = yaml.safe_load(f)
    if 'label_dict' in config:
        train_config['label_dict'] = config['label_dict']
    config.update(train_config)

    config['train_dataset'] = args.train_dataset
    if args.test_dataset is not None:
        config['test_dataset'] = args.test_dataset
    elif 'test_dataset' not in config:
        config['test_dataset'] = args.train_dataset
    config['manualSeed'] = args.seed
    if args.batch_size is not None:
        config['train_batchSize'] = args.batch_size
        config['test_batchSize'] = args.batch_size
    if args.num_workers is not None:
        config['workers'] = args.num_workers
    if args.lr is not None:
        opt_type = config.get('optimizer', {}).get('type', 'adam')
        config['optimizer'][opt_type]['lr'] = args.lr
    if 'mean' not in config or 'std' not in config:
        raise ValueError('mean/std must exist in detector config for pixel-space adversarial training.')
    return config


def prepare_training_data(config, distributed=False, rank=0, world_size=1):
    train_set = DeepfakeAbstractBaseDataset(config=config, mode='train')
    sampler = None
    if distributed:
        sampler = DistributedSampler(
            train_set,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )
    return torch.utils.data.DataLoader(
        dataset=train_set,
        batch_size=config['train_batchSize'],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=int(config['workers']),
        collate_fn=train_set.collate_fn,
        drop_last=False,
    ), sampler


def prepare_testing_data(config):
    loaders = {}
    for test_name in config.get('test_dataset', []):
        dataset_config = config.copy()
        dataset_config['test_dataset'] = test_name
        test_set = DeepfakeAbstractBaseDataset(config=dataset_config, mode='test')
        loaders[test_name] = torch.utils.data.DataLoader(
            dataset=test_set,
            batch_size=config['test_batchSize'],
            shuffle=False,
            num_workers=int(config['workers']),
            collate_fn=test_set.collate_fn,
            drop_last=False,
        )
    return loaders


def strip_module_prefix(state_dict):
    if not any(key.startswith('module.') for key in state_dict):
        return state_dict
    return {key.replace('module.', '', 1): value for key, value in state_dict.items()}


def load_state_dict(path, device):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        ckpt = ckpt['model']
    return strip_module_prefix(ckpt)


def build_model(config, weights_path, device):
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    model.load_state_dict(load_state_dict(weights_path, device), strict=True)
    return model


def freeze_teacher(teacher):
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False


def choose_optimizer(model, config):
    opt_config = config['optimizer']
    opt_name = opt_config['type']
    if opt_name == 'sgd':
        cfg = opt_config['sgd']
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg['lr'],
            momentum=cfg['momentum'],
            weight_decay=cfg['weight_decay'],
        )
    if opt_name == 'adam':
        cfg = opt_config['adam']
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg['lr'],
            betas=(cfg['beta1'], cfg['beta2']),
            eps=cfg['eps'],
            weight_decay=cfg['weight_decay'],
            amsgrad=cfg['amsgrad'],
        )
    raise NotImplementedError(f'Optimizer {opt_name} is not supported in adv_sca_train.py.')


def move_batch_to_device(data_dict, device):
    data_dict = dict(data_dict)
    data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)
    for key, value in data_dict.items():
        if value is not None and torch.is_tensor(value):
            data_dict[key] = value.to(device)
    return data_dict


def subset_data_dict(data_dict, indices):
    subset = {}
    for key, value in data_dict.items():
        if value is not None and torch.is_tensor(value) and value.size(0) == data_dict['image'].size(0):
            subset[key] = value[indices]
        else:
            subset[key] = value
    return subset


def select_adv_subset(data_dict, adv_ratio):
    batch_size = data_dict['image'].size(0)
    if adv_ratio >= 1.0:
        return data_dict
    adv_size = int(round(batch_size * max(0.0, adv_ratio)))
    if adv_size <= 0:
        return None
    adv_size = min(batch_size, max(1, adv_size))
    indices = torch.randperm(batch_size, device=data_dict['image'].device)[:adv_size]
    return subset_data_dict(data_dict, indices)


def forward_logits_features(model, data_dict):
    output = model(data_dict, inference=True)
    return extract_logits_and_features(output)


def compute_ce_loss(logits, labels):
    labels = labels.long()
    if logits.dim() == 1 or logits.size(-1) == 1:
        return F.binary_cross_entropy_with_logits(logits.view(-1), labels.float())
    return F.cross_entropy(logits, labels)


def generate_adv_examples(student, data_dict, attack, args):
    if args.adv_method == 'fgsm':
        return attack.fgsm(data_dict, args.adv_eps).detach()
    if args.adv_method == 'pgd':
        return attack.pgd(
            data_dict,
            args.adv_eps,
            args.adv_alpha,
            args.adv_steps,
            args.random_start,
        ).detach()
    raise ValueError(f'Unsupported adversarial method: {args.adv_method}')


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


def path_to_video_id(path):
    if isinstance(path, list):
        path = path[0]
    path = str(path)
    parts = path.replace('\\', '/').split('/')
    if len(parts) >= 2:
        return parts[-2]
    return ''


def evaluate_clean(model, data_loader, device, dataset_name, max_batches=None):
    model.eval()
    labels = []
    scores = []
    for batch_idx, batch in tqdm(enumerate(data_loader), total=len(data_loader),
                                 desc=f'eval-clean:{dataset_name}'):
        if max_batches is not None and batch_idx >= max_batches:
            break
        data_dict = move_batch_to_device(batch, device)
        prob = predict_scores(model, data_dict)
        labels.extend(data_dict['label'].detach().cpu().numpy().tolist())
        scores.extend(prob.detach().cpu().numpy().tolist())
    used_paths = data_loader.dataset.data_dict['image'][:len(labels)]
    try:
        existing = get_test_metrics(np.asarray(scores), np.asarray(labels), used_paths)
    except Exception as exc:
        print(f'Warning: clean validation metrics failed for {dataset_name}: {exc}')
        existing = None
    video_ids = [path_to_video_id(path) for path in used_paths]
    metric = compute_binary_metrics(
        labels,
        scores,
        'clean',
        None,
        None,
        None,
        existing,
        video_ids=video_ids,
    )
    metric['dataset'] = dataset_name
    return metric


def evaluate_robust(model, data_loader, device, dataset_name, attack, args, max_batches=None):
    if args.adv_method == 'none':
        return None
    model.eval()
    labels = []
    scores = []
    setting = {
        'attack_type': args.adv_method,
        'eps': args.adv_eps,
        'alpha': args.adv_alpha if args.adv_method == 'pgd' else None,
        'steps': args.adv_steps if args.adv_method == 'pgd' else 1,
    }
    for batch_idx, batch in tqdm(enumerate(data_loader), total=len(data_loader),
                                 desc=f"eval-{args.adv_method}:{dataset_name}"):
        if max_batches is not None and batch_idx >= max_batches:
            break
        data_dict = move_batch_to_device(batch, device)
        if args.adv_method == 'fgsm':
            images_adv = attack.fgsm(data_dict, args.adv_eps)
        else:
            images_adv = attack.pgd(
                data_dict,
                args.adv_eps,
                args.adv_alpha,
                args.adv_steps,
                args.random_start,
            )
        eval_dict = dict(data_dict)
        eval_dict['image'] = images_adv.detach()
        prob = predict_scores(model, eval_dict)
        labels.extend(data_dict['label'].detach().cpu().numpy().tolist())
        scores.extend(prob.detach().cpu().numpy().tolist())
        model.zero_grad(set_to_none=True)
        if data_dict['image'].grad is not None:
            data_dict['image'].grad = None
    used_paths = data_loader.dataset.data_dict['image'][:len(labels)]
    try:
        existing = get_test_metrics(np.asarray(scores), np.asarray(labels), used_paths)
    except Exception as exc:
        print(f'Warning: robust validation metrics failed for {dataset_name}: {exc}')
        existing = None
    video_ids = [path_to_video_id(path) for path in used_paths]
    metric = compute_binary_metrics(
        labels,
        scores,
        setting['attack_type'],
        setting['eps'],
        setting['alpha'],
        setting['steps'],
        existing,
        video_ids=video_ids,
    )
    metric['dataset'] = dataset_name
    return metric


def save_checkpoint(path, model, optimizer=None, epoch=None, args=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw_model = unwrap_model(model)
    state_dict = raw_model.state_dict()
    checkpoint = {
        'epoch': epoch,
        'model': state_dict,
        'state_dict': state_dict,
        'optimizer': None if optimizer is None else optimizer.state_dict(),
        'args': {} if args is None else vars(args),
    }
    torch.save(checkpoint, path)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def write_yaml(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def append_log(path, row, fieldnames):
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train_one_epoch(student, teacher, optimizer, train_loader, attack, args, device, epoch,
                    log_path, log_fields, distributed=False, rank=0, world_size=1):
    student.train()
    teacher.eval()
    running = []

    for batch_idx, batch in tqdm(enumerate(train_loader), total=len(train_loader),
                                 desc=f'train:{epoch}', disable=not is_main_process(rank)):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break

        data_dict = move_batch_to_device(batch, device)
        labels = data_dict['label']

        optimizer.zero_grad(set_to_none=True)
        adv_data = None
        images_adv = None
        if args.adv_method != 'none' and args.adv_loss_weight > 0:
            adv_data = select_adv_subset(data_dict, args.adv_ratio)
            if adv_data is not None:
                images_adv = generate_adv_examples(student, adv_data, attack, args).detach()
                student.zero_grad(set_to_none=True)

        logits_clean, feat_student_clean = forward_logits_features(student, data_dict)
        loss_clean = compute_ce_loss(logits_clean, labels)

        if images_adv is not None:
            adv_forward = dict(adv_data)
            adv_forward['image'] = images_adv
            logits_adv, _ = forward_logits_features(student, adv_forward)
            loss_adv = compute_ce_loss(logits_adv, adv_data['label'])
        else:
            loss_adv = loss_clean.new_tensor(0.0)

        if args.sca_enable and args.sca_loss_weight > 0:
            with torch.no_grad():
                _, feat_teacher_clean = forward_logits_features(teacher, data_dict)
            loss_sca = compute_sca_loss(
                feat_student_clean,
                feat_teacher_clean.detach(),
                normalize=args.sca_normalize_feature,
            )
        else:
            loss_sca = loss_clean.new_tensor(0.0)

        loss_total = (
            args.clean_loss_weight * loss_clean
            + args.adv_loss_weight * loss_adv
            + args.sca_loss_weight * loss_sca
        )

        optimizer.zero_grad(set_to_none=True)
        loss_total.backward()
        optimizer.step()

        student.zero_grad(set_to_none=True)
        teacher.zero_grad(set_to_none=True)
        if data_dict['image'].grad is not None:
            data_dict['image'].grad = None

        lr = optimizer.param_groups[0]['lr']
        row = {
            'epoch': epoch,
            'iter': batch_idx,
            'loss_total': float(reduce_mean(loss_total, world_size).cpu().item()),
            'loss_clean': float(reduce_mean(loss_clean, world_size).cpu().item()),
            'loss_adv': float(reduce_mean(loss_adv, world_size).cpu().item()),
            'loss_sca': float(reduce_mean(loss_sca, world_size).cpu().item()),
            'lr': lr,
            'adv_method': args.adv_method,
            'adv_eps': args.adv_eps,
            'adv_alpha': args.adv_alpha,
            'adv_steps': args.adv_steps,
            'sca_loss_weight': args.sca_loss_weight if args.sca_enable else 0.0,
            'clean_auc': '',
            'clean_acc': '',
            'fake_acc': '',
            'real_acc': '',
            'video_auc': '',
            'robust_auc': '',
            'robust_acc': '',
            'robust_video_auc': '',
            'combined_score': '',
            'best_clean_auc': '',
            'best_robust_auc': '',
            'best_combined_score': '',
            'is_best_clean_auc': '',
            'is_best_robust_auc': '',
            'is_best_combined': '',
        }
        if is_main_process(rank):
            append_log(log_path, row, log_fields)
            running.append(row)

    return running


def main():
    args = parse_args()
    distributed, rank, local_rank, world_size, device = setup_distributed(args)

    try:
        if is_main_process(rank):
            os.makedirs(args.output_dir, exist_ok=True)
        distributed_barrier(distributed)

        config = load_config(args)
        config['cuda'] = device.type == 'cuda'
        config['ddp'] = distributed
        init_seed(args.seed + rank, cuda=config['cuda'])
        if config.get('cudnn', False) and device.type == 'cuda':
            cudnn.benchmark = True

        if is_main_process(rank):
            write_json(os.path.join(args.output_dir, 'args.json'), vars(args))
            write_yaml(os.path.join(args.output_dir, 'config_used.yaml'), config)

        train_loader, train_sampler = prepare_training_data(
            config,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
        )
        test_loaders = prepare_testing_data(config) if args.test_dataset and is_main_process(rank) else {}

        student = build_model(config, args.student_init_weights, device)
        teacher = build_model(config, args.teacher_weights, device)
        freeze_teacher(teacher)

        if any(param.requires_grad for param in teacher.parameters()):
            raise RuntimeError('Teacher parameters must be frozen, but at least one requires grad.')

        if distributed and args.sync_bn:
            student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student)

        if distributed:
            student = DDP(
                student,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=args.find_unused_parameters,
            )

        optimizer = choose_optimizer(student, config)
        attack_model = unwrap_model(student)
        attack = PixelSpaceAttack(
            attack_model,
            mean=config['mean'],
            std=config['std'],
            inputs_normalized=True,
        )

        log_path = os.path.join(args.output_dir, 'training_log.csv')
        log_fields = [
            'epoch', 'iter', 'loss_total', 'loss_clean', 'loss_adv', 'loss_sca',
            'lr', 'adv_method', 'adv_eps', 'adv_alpha', 'adv_steps',
            'sca_loss_weight', 'clean_auc', 'clean_acc', 'fake_acc', 'real_acc',
            'video_auc', 'robust_auc', 'robust_acc', 'robust_video_auc',
            'combined_score', 'best_clean_auc', 'best_robust_auc',
            'best_combined_score', 'is_best_clean_auc', 'is_best_robust_auc',
            'is_best_combined',
        ]

        best_clean_auc = float('-inf')
        best_robust_auc = float('-inf')
        best_combined_score = float('-inf')
        last_path = os.path.join(args.output_dir, 'ckpt_last.pth')
        latest_path = os.path.join(args.output_dir, 'ckpt_latest.pth')
        best_clean_auc_path = os.path.join(args.output_dir, 'ckpt_best_clean_auc.pth')
        best_robust_auc_path = os.path.join(args.output_dir, 'ckpt_best_robust_auc.pth')
        best_combined_path = os.path.join(args.output_dir, 'ckpt_best_combined.pth')
        best_clean_alias_path = os.path.join(args.output_dir, 'ckpt_best_clean.pth')
        best_robust_alias_path = os.path.join(args.output_dir, 'ckpt_best_robust.pth')

        if is_main_process(rank):
            print(f'Loaded student from {args.student_init_weights}')
            print(f'Loaded frozen teacher from {args.teacher_weights}')
            if distributed:
                print(f'DDP enabled: rank={rank}, local_rank={local_rank}, world_size={world_size}')

        for epoch in range(args.epochs):
            if distributed and train_sampler is not None:
                train_sampler.set_epoch(epoch)

            train_one_epoch(
                student,
                teacher,
                optimizer,
                train_loader,
                attack,
                args,
                device,
                epoch,
                log_path,
                log_fields,
                distributed=distributed,
                rank=rank,
                world_size=world_size,
            )

            if is_main_process(rank):
                save_checkpoint(last_path, student, optimizer, epoch, args)
                save_checkpoint(latest_path, student, optimizer, epoch, args)
                save_checkpoint(
                    os.path.join(args.output_dir, f'ckpt_epoch_{epoch + 1}.pth'),
                    student,
                    optimizer,
                    epoch,
                    args,
                )

            if test_loaders and is_main_process(rank) and (epoch + 1) % args.eval_interval == 0:
                eval_rows = []
                eval_log_rows = []
                clean_auc_values = []
                robust_auc_values = []
                eval_model = unwrap_model(student)
                eval_attack = PixelSpaceAttack(
                    eval_model,
                    mean=config['mean'],
                    std=config['std'],
                    inputs_normalized=True,
                )
                eval_model.eval()
                for dataset_name, loader in test_loaders.items():
                    clean_metric = evaluate_clean(
                        eval_model,
                        loader,
                        device,
                        dataset_name,
                        max_batches=args.max_batches,
                    )
                    robust_metric = evaluate_robust(
                        eval_model,
                        loader,
                        device,
                        dataset_name,
                        eval_attack,
                        args,
                        max_batches=args.max_batches,
                    )
                    clean_auc_values.append(clean_metric.get('auc'))
                    if robust_metric is not None:
                        robust_auc_values.append(robust_metric.get('auc'))

                    row = {
                        'epoch': epoch,
                        'iter': 'eval',
                        'loss_total': '',
                        'loss_clean': '',
                        'loss_adv': '',
                        'loss_sca': '',
                        'lr': optimizer.param_groups[0]['lr'],
                        'adv_method': args.adv_method,
                        'adv_eps': args.adv_eps,
                        'adv_alpha': args.adv_alpha,
                        'adv_steps': args.adv_steps,
                        'sca_loss_weight': args.sca_loss_weight if args.sca_enable else 0.0,
                        'clean_auc': clean_metric.get('auc'),
                        'clean_acc': clean_metric.get('acc'),
                        'fake_acc': clean_metric.get('fake_acc'),
                        'real_acc': clean_metric.get('real_acc'),
                        'video_auc': clean_metric.get('video_auc'),
                        'robust_auc': '' if robust_metric is None else robust_metric.get('auc'),
                        'robust_acc': '' if robust_metric is None else robust_metric.get('acc'),
                        'robust_video_auc': '' if robust_metric is None else robust_metric.get('video_auc'),
                        'combined_score': '',
                        'best_clean_auc': '',
                        'best_robust_auc': '',
                        'best_combined_score': '',
                        'is_best_clean_auc': '',
                        'is_best_robust_auc': '',
                        'is_best_combined': '',
                    }
                    eval_log_rows.append(row)
                    eval_rows.append({'clean': clean_metric, 'robust': robust_metric})
                    print(row)

                clean_auc_values = [v for v in clean_auc_values if v is not None and np.isfinite(v)]
                robust_auc_values = [v for v in robust_auc_values if v is not None and np.isfinite(v)]
                mean_clean_auc = float(np.mean(clean_auc_values)) if clean_auc_values else None
                mean_robust_auc = float(np.mean(robust_auc_values)) if robust_auc_values else None
                combined_score = (
                    mean_robust_auc + 0.5 * mean_clean_auc
                    if mean_clean_auc is not None and mean_robust_auc is not None
                    else None
                )

                is_best_clean_auc = mean_clean_auc is not None and mean_clean_auc > best_clean_auc
                is_best_robust_auc = mean_robust_auc is not None and mean_robust_auc > best_robust_auc
                is_best_combined = combined_score is not None and combined_score > best_combined_score

                if is_best_clean_auc:
                    best_clean_auc = mean_clean_auc
                    save_checkpoint(best_clean_auc_path, student, optimizer, epoch, args)
                    save_checkpoint(best_clean_alias_path, student, optimizer, epoch, args)
                if is_best_robust_auc:
                    best_robust_auc = mean_robust_auc
                    save_checkpoint(best_robust_auc_path, student, optimizer, epoch, args)
                    save_checkpoint(best_robust_alias_path, student, optimizer, epoch, args)
                if is_best_combined:
                    best_combined_score = combined_score
                    save_checkpoint(best_combined_path, student, optimizer, epoch, args)

                for row in eval_log_rows:
                    row['combined_score'] = '' if combined_score is None else combined_score
                    row['best_clean_auc'] = '' if best_clean_auc == float('-inf') else best_clean_auc
                    row['best_robust_auc'] = '' if best_robust_auc == float('-inf') else best_robust_auc
                    row['best_combined_score'] = (
                        '' if best_combined_score == float('-inf') else best_combined_score
                    )
                    row['is_best_clean_auc'] = int(is_best_clean_auc)
                    row['is_best_robust_auc'] = int(is_best_robust_auc)
                    row['is_best_combined'] = int(is_best_combined)
                    append_log(log_path, row, log_fields)
                write_json(os.path.join(args.output_dir, 'last_eval.json'), eval_rows)

            distributed_barrier(distributed)
            teacher.eval()
            freeze_teacher(teacher)

        if is_main_process(rank):
            save_checkpoint(last_path, student, optimizer, args.epochs - 1, args)
            save_checkpoint(latest_path, student, optimizer, args.epochs - 1, args)
            print(f'Training done. Last checkpoint: {last_path}')
            print(f'Latest checkpoint alias: {latest_path}')
            print(f'Best clean AUC checkpoint: {best_clean_auc_path}')
            if args.adv_method != 'none':
                print(f'Best robust AUC checkpoint: {best_robust_auc_path}')
                print(f'Best combined checkpoint: {best_combined_path}')
    finally:
        cleanup_distributed()


if __name__ == '__main__':
    main()
