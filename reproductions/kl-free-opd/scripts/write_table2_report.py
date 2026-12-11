from datetime import datetime
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TRACKING = ROOT / 'work/iclr2027-repro'
RUNS = ROOT / 'work/runs'
RESULTS = TRACKING / 'metrics'
PUBLISHED = {'student': 41.0, 'teacher': 56.5, 'opd': 54.7, 'binaryopd': 54.9}
LABEL = {'student': '初始学生', 'teacher': '教师', 'opd': 'OPD', 'binaryopd': 'BinaryOPD'}
BENCHMARKS = ['AIME24', 'AIME25', 'AMC', 'MATH500', 'Minerva', 'OlympiadBench']


def read_text(path):
    return path.read_text(encoding='utf-8', errors='replace') if path.is_file() else ''


def run_status(group):
    state = read_text(TRACKING / f'{group}.status').strip()
    timestamp, _, phase = state.partition(' ')
    if phase.startswith('training '):
        method = phase.split()[1]
        run = RUNS / f'iclr2027-{method}'
        log = read_text(run / f'logs/iclr2027-{method}.log')
        steps = re.findall(r'Training Progress:.*?\|\s*(\d+)/(\d+)', log)
        last = f'已完成 {steps[-1][0]}/{steps[-1][1]} 步' if steps else '正在初始化训练'
        marker = read_text(run / 'checkpoints/latest_checkpointed_iteration.txt').strip()
        saved = f'，已保存 step {marker} checkpoint' if marker else ''
        return f'{LABEL[method]} {last}{saved}', False
    if phase.startswith('evaluating '):
        method = phase.split()[1]
        log = read_text(RUNS / f'iclr2027-{method}/logs/eval.log')
        batches = log.count('validation generation end')
        return f'{LABEL[method]} Avg@8，已完成 {batches}/216 个生成批次', False
    if phase == 'complete':
        return f'已完成（{timestamp}）', True
    if phase.startswith('failed'):
        return f'进程已退出。详情见 {group}.log（{timestamp}）', True
    return '等待启动', False


def write_report():
    training, train_done = run_status('train')
    baseline, baseline_done = run_status('baselines')
    rows = [
        '# ICLR 2027 投稿版表 2 的 1.5B 数学复现',
        '',
        '学生为 DeepSeek-R1-Distill-Qwen-1.5B，教师为 JustRL-DeepSeek-1.5B，使用作者发布的 DAPO-Math-17k。',
        '',
        f'更新时间 {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}',
        '',
        f'- 蒸馏训练与评估。{training}',
        f'- 原始模型评估。{baseline}',
        '',
        '| 模型 | 论文六基准均值 (%) | 本地六基准均值 (%) | 本地减论文 (百分点) |',
        '| --- | ---: | ---: | ---: |',
    ]
    available = {}
    for method, published in PUBLISHED.items():
        result = RESULTS / f'{method}.json'
        raw = read_text(result)
        if raw:
            metric = json.loads(raw)
            if metric['scope'] != 'six_benchmark_avg_at_8':
                raise ValueError(f'Unexpected result scope in {result}')
            available[method] = metric
            average = metric['macro_average_percent']
            rows.append(
                f'| {LABEL[method]} | {published:.1f} | {average:.2f} | {average-published:+.2f} |'
            )
        else:
            rows.append(f'| {LABEL[method]} | {published:.1f} | 待完成 | — |')
    if available:
        rows += [
            '',
            '| 模型 | ' + ' | '.join(BENCHMARKS) + ' |',
            '| --- | ' + ' | '.join(['---:'] * len(BENCHMARKS)) + ' |',
        ]
        for method, result in available.items():
            scores = [f"{result['benchmarks'][key]['accuracy_percent']:.2f}" for key in BENCHMARKS]
            rows.append(f'| {LABEL[method]} | ' + ' | '.join(scores) + ' |')
    rows += [
        '',
        '训练使用两张 H100，batch 256，学习率 1e-6，每种方法 165 步，采样回答上限 8,192 token。评估每题 8 次采样，温度 0.7，top-p 0.95，回答上限 16,384 token。评估提示上限设为 1,280 token，以保留两道长题的完整题面。',
        '',
        '论文均值使用六个数学基准的等权平均。发布数据另有 IMO-Bench 的 136 题，它们不进入均值。',
        '',
        '[OpenReview 投稿页](https://openreview.net/forum?id=kK5dgC2n6K)',
        '',
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = RESULTS / 'table2.md'
    temporary = report.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(rows), encoding='utf-8')
    temporary.replace(report)
    return train_done and baseline_done


if __name__ == '__main__':
    while not write_report() and '--watch' in sys.argv:
        time.sleep(60)
