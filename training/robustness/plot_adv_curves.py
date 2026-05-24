import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    from PIL import Image, ImageDraw, ImageFont


CURRENT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = CURRENT_DIR.parent
PROJECT_ROOT = TRAINING_DIR.parent
for path in (str(PROJECT_ROOT), str(TRAINING_DIR)):
    if path in sys.path:
        sys.path.remove(path)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))

try:
    from training.robustness.metrics import format_eps_label
except Exception:
    def format_eps_label(eps):
        if eps is None or eps == '':
            return 'clean'
        eps = float(eps)
        for value, label in (
                (1.0 / 255.0, '1/255'),
                (2.0 / 255.0, '2/255'),
                (4.0 / 255.0, '4/255'),
                (8.0 / 255.0, '8/255')):
            if abs(eps - value) < 5e-6:
                return label
        numerator = round(eps * 255)
        if abs(eps - numerator / 255.0) < 5e-6 and numerator > 0:
            return f'{numerator}/255'
        return f'{eps:.6f}'


ATTACK_ORDER = ('fgsm', 'pgd-5', 'pgd-10')
ATTACK_LABELS = {
    'fgsm': 'FGSM',
    'pgd-5': 'PGD-5',
    'pgd-10': 'PGD-10',
}
METRICS = (
    ('auc', 'AUC', 'auc_vs_eps_curve.png'),
    ('acc', 'ACC', 'acc_vs_eps_curve.png'),
    ('fake_acc', 'fake_acc', 'fake_acc_vs_eps_curve.png'),
    ('video_auc', 'video AUC', 'video_auc_vs_eps_curve.png'),
)
COLORS = ('#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf')


def parse_args():
    parser = argparse.ArgumentParser(description='Plot adversarial robustness curves.')
    parser.add_argument('--results_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default=None)
    return parser.parse_args()


def _to_float(value):
    if value is None or value == '':
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def load_rows(path):
    suffix = Path(path).suffix.lower()
    if suffix == '.json':
        with open(path, 'r') as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError('JSON results must contain a list of rows.')
        return rows
    if suffix == '.csv':
        with open(path, 'r', newline='') as f:
            return list(csv.DictReader(f))
    raise ValueError('results_path must point to a .csv or .json file.')


def normalize_rows(rows):
    normalized = []
    for row in rows:
        item = dict(row)
        item['attack_type'] = str(item.get('attack_type', '')).lower()
        item['eps'] = _to_float(item.get('eps'))
        for metric, _, _ in METRICS:
            item[metric] = _to_float(item.get(metric))
        item['dataset'] = str(item.get('dataset', ''))
        item['eps_label'] = item.get('eps_label') or format_eps_label(item.get('eps'))
        normalized.append(item)
    return normalized


def write_curve_data(path, rows):
    fields = ['dataset', 'attack_type', 'eps', 'eps_label', 'auc', 'acc', 'fake_acc', 'video_auc']
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def clean_baseline_text(rows, metric):
    clean_values = [
        row.get(metric) for row in rows
        if row.get('attack_type') == 'clean' and row.get(metric) is not None
    ]
    if not clean_values:
        return ''
    return f'clean={sum(clean_values) / len(clean_values):.4f}'


def collect_series(rows, metric):
    datasets = sorted({row.get('dataset', '') for row in rows if row.get('dataset', '')})
    multi_dataset = len(datasets) > 1
    series = []
    for dataset in (datasets or ['']):
        for attack in ATTACK_ORDER:
            points = [
                row for row in rows
                if row.get('attack_type') == attack
                and row.get('eps') is not None
                and row.get(metric) is not None
                and (not multi_dataset or row.get('dataset') == dataset)
            ]
            points = sorted(points, key=lambda row: row['eps'])
            if not points:
                continue
            label = ATTACK_LABELS[attack]
            if multi_dataset:
                label = f'{dataset} {label}'
            series.append((label, points))
    return series


def plot_metric_matplotlib(rows, metric, ylabel, filename, output_dir, series):
    plt.figure(figsize=(7.5, 5.0))
    for label, points in series:
        plt.plot(
            [row['eps'] for row in points],
            [row[metric] for row in points],
            marker='o',
            label=label,
        )

    xtick_values = [1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0]
    plt.xticks(xtick_values, [format_eps_label(value) for value in xtick_values])
    baseline = clean_baseline_text(rows, metric)
    title = f'{ylabel} vs eps'
    if baseline:
        title = f'{title} ({baseline})'
    plt.title(title)
    plt.xlabel('eps')
    plt.ylabel(ylabel)
    plt.ylim(0.0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=200)
    plt.close()


def _font(size=16):
    try:
        return ImageFont.truetype('arial.ttf', size=size)
    except Exception:
        return ImageFont.load_default()


def plot_metric_pillow(rows, metric, ylabel, filename, output_dir, series):
    width, height = 1500, 1000
    margin_left, margin_right = 150, 60
    margin_top, margin_bottom = 110, 150
    plot_left, plot_right = margin_left, width - margin_right
    plot_top, plot_bottom = margin_top, height - margin_bottom
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    title_font = _font(34)
    label_font = _font(24)
    tick_font = _font(20)

    baseline = clean_baseline_text(rows, metric)
    title = f'{ylabel} vs eps'
    if baseline:
        title = f'{title} ({baseline})'
    draw.text((margin_left, 35), title, fill='black', font=title_font)

    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill='black', width=3)
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill='black', width=3)

    xtick_values = [1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0]
    xmin, xmax = xtick_values[0], xtick_values[-1]

    def x_to_px(value):
        return plot_left + (value - xmin) / (xmax - xmin) * (plot_right - plot_left)

    def y_to_px(value):
        return plot_bottom - value / 1.02 * (plot_bottom - plot_top)

    for i in range(6):
        y_value = i * 0.2
        y = y_to_px(y_value)
        draw.line((plot_left, y, plot_right, y), fill='#dddddd', width=1)
        draw.text((55, y - 12), f'{y_value:.1f}', fill='black', font=tick_font)

    for value in xtick_values:
        x = x_to_px(value)
        draw.line((x, plot_bottom, x, plot_bottom + 10), fill='black', width=2)
        draw.text((x - 28, plot_bottom + 18), format_eps_label(value), fill='black', font=tick_font)

    draw.text(((plot_left + plot_right) / 2 - 20, height - 70), 'eps', fill='black', font=label_font)
    draw.text((20, plot_top - 35), ylabel, fill='black', font=label_font)

    for series_idx, (label, points) in enumerate(series):
        color = COLORS[series_idx % len(COLORS)]
        xy = [(x_to_px(row['eps']), y_to_px(row[metric])) for row in points]
        if len(xy) > 1:
            draw.line(xy, fill=color, width=5)
        for x, y in xy:
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline='white', width=2)
        legend_y = plot_top + 25 * series_idx
        draw.line((plot_right - 220, legend_y + 8, plot_right - 170, legend_y + 8), fill=color, width=5)
        draw.text((plot_right - 160, legend_y), label, fill='black', font=tick_font)

    image.save(os.path.join(output_dir, filename))


def plot_metric(rows, metric, ylabel, filename, output_dir):
    series = collect_series(rows, metric)
    if not series:
        print(f'Warning: no adversarial points found for {metric}; writing empty plot.')
    if plt is not None:
        plot_metric_matplotlib(rows, metric, ylabel, filename, output_dir, series)
    else:
        plot_metric_pillow(rows, metric, ylabel, filename, output_dir, series)


def main():
    args = parse_args()
    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.results_path))
    os.makedirs(output_dir, exist_ok=True)

    rows = normalize_rows(load_rows(args.results_path))
    curve_rows = [row for row in rows if row.get('attack_type') in ATTACK_ORDER]
    write_curve_data(os.path.join(output_dir, 'adversarial_curve_data_used.csv'), curve_rows)

    for metric, ylabel, filename in METRICS:
        plot_metric(rows, metric, ylabel, filename, output_dir)

    print(f'Curves saved to {output_dir}')


if __name__ == '__main__':
    main()
