"""Build the LaTeX result tables from the committed result files of the repository."""
import csv, collections, statistics, pathlib, sys
REPO = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])
ORDER = [('pcnme', 'PCNME'), ('d3qn-greedy', 'D3QN + greedy demos'), ('d3qn-scratch', 'D3QN (scratch)'),
         ('vfc-ppo', 'VFC PPO'), ('tang-wong', 'Tang \\& Wong'),
         ('qeco', 'QECO'), ('greedy', 'Greedy'), ('random', 'Random')]
SC = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']
def means(m, col, scale):
    acc = collections.defaultdict(list)
    for r in csv.DictReader(open(REPO / f'data/{m}/results/summary.csv')):
        acc[(r['method'], r['scenario'])].append(float(r[col]) * scale)
    assert all(len(v) == 20 for v in acc.values())
    return {k: statistics.fmean(v) for k, v in acc.items()}
def paired(m, metric):
    p = {}
    for r in csv.DictReader(open(REPO / f'data/{m}/results/paired.csv')):
        if r['metric'] == metric: p[(r['baseline'], r['scenario'])] = (float(r['diff']), float(r['p']))
    return p
def ontime_block(m):
    mu, pr = means(m, 'on_time', 100), paired(m, 'on_time')
    rows = []
    for key, name in ORDER:
        cells = []
        for s in SC:
            v = f'{mu[(key, s)]:.1f}'
            best = max(f'{mu[(k, s)]:.1f}' for k, _ in ORDER)
            v = f'\\textbf{{{v}}}' if float(v) == float(best) else v
            if key != 'pcnme':
                d, p = pr[(key, s)]
                v += '$^{\\ast}$' if (p < 0.05 and d > 0) else ('$^{\\dagger}$' if (p < 0.05 and d < 0) else '')
            cells.append(v)
        rows.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
    return rows
with open(OUT / 'tab-ontime.tex', 'w') as f:
    f.write('\\begin{table*}[t]\n\\centering\n\\caption{Tasks delivered on time (\\%), mean of 20 evaluation seeds per cell. Bold: best in the column. '
            '$^{\\ast}$: PCNME is better than this method in a paired $t$ test over the same seeds ($p<0.05$); $^{\\dagger}$: this method is better than PCNME; '
            'no mark: no significant difference.}\n\\label{tab:ontime}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.2pt}\n'
            '\\begin{tabular}{l' + 'r' * 6 + '@{\\hspace{14pt}}' + 'r' * 6 + '}\n\\toprule\n'
            '& \\multicolumn{6}{c}{VFC grid} & \\multicolumn{6}{c}{LuST (Luxembourg)} \\\\\n\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n'
            'Method & ' + ' & '.join(SC + SC) + ' \\\\\n\\midrule\n')
    v, l = ontime_block('vfc'), ontime_block('lust')
    for a, b in zip(v, l):
        f.write(a[:-3] + ' & ' + b.split(' & ', 1)[1] + '\n')
    f.write('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
# S3 detail on the grid
cols = [('on_time', 100, '.1f', max, 'On time'), ('dropped', 100, '.1f', min, 'Dropped'), ('latency_mean_s', 1000, '.0f', min, 'Mean $L$'),
        ('latency_p99_s', 1000, '.0f', min, 'p99 $L$'), ('energy_per_task_j', 1, '.2f', min, '$E$/task')]
data = {c[0]: means('vfc', c[0], c[1]) for c in cols}
with open(OUT / 'tab-s3.tex', 'w') as f:
    f.write('\\begin{table}[t]\n\\centering\n\\caption{VFC grid, scenario S3 (overload, $\\rho_{fog}=1.5$): mean of 20 seeds. On time and dropped in \\%, latency $L$ in ms, energy per task in J. Bold: best in the column.}\n\\label{tab:s3}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.6pt}\n'
            '\\begin{tabular}{l' + 'r' * len(cols) + '}\n\\toprule\nMethod & ' + ' & '.join(c[4] for c in cols) + ' \\\\\n\\midrule\n')
    for key, name in ORDER:
        cells = []
        for c, sc, fmt, best, _ in cols:
            vals = [format(data[c][(k, 'S3')], fmt) for k, _ in ORDER]
            b = best(vals, key=float); v = format(data[c][(key, 'S3')], fmt)
            cells.append(f'\\textbf{{{v}}}' if float(v) == float(b) else v)
        f.write(name.split('~')[0].replace(' + greedy demos', ' + greedy').replace(' (scratch)', ' scratch') + ' & ' + ' & '.join(cells) + ' \\\\\n')
    f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
print('tables written')
# Cold start from the training logs: first training episode against the last ten, scenario S3, both maps
LEARN = [('pcnme', 'PCNME'), ('d3qn-greedy', 'D3QN + greedy demos'), ('d3qn-scratch', 'D3QN (scratch)'),
         ('vfc-ppo', 'VFC PPO'), ('tang-wong', 'Tang \\& Wong'), ('qeco', 'QECO')]
def episodes(m, s, key):
    r = list(csv.DictReader(open(REPO / f'data/{m}/train/{s}-{key}/episodes.csv')))
    ot = [float(x['on_time']) * 100 for x in r]
    return ot[0], statistics.fmean(ot[-10:]), int(r[0]['decisions_used'])
with open(OUT / 'tab-cold.tex', 'w') as f:
    first_dec = episodes('vfc', 'S3', 'pcnme')[2]
    f.write('\\begin{table}[t]\n\\centering\n\\caption{Cold start under overload (S3): share of tasks on time (\\%) in the first training episode '
            f'(about {first_dec // 1000}\\,000 decisions, starting from the pretrained or the random weights) and in the last ten episodes of the one-million-decision budget.}}\n'
            '\\label{tab:cold}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrr}\n\\toprule\n'
            '& \\multicolumn{2}{c}{VFC grid} & \\multicolumn{2}{c}{LuST} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n'
            'Method & First & Last 10 & First & Last 10 \\\\\n\\midrule\n')
    for key, name in LEARN:
        a, b, _ = episodes('vfc', 'S3', key); c, d, _ = episodes('lust', 'S3', key)
        f.write(f'{name} & {a:.1f} & {b:.1f} & {c:.1f} & {d:.1f} \\\\\n')
    f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
print('cold-start table written')
