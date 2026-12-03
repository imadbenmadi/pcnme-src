"""Build the paper's plot data and tables from the committed result files of the repository.

Run from the repository root:  python paper/v1/scripts/build_data.py
Reads data/<map>/results/{summary,paired,extra-runs,extra-hypervolume}.csv, data/<map>/train/*/episodes.csv,
data/<map>/nsga/fronts.csv, data/vfc/testbed/summary.csv. Writes paper/v1/data/*.csv and paper/v1/tables/*.tex.
Nothing in the paper's plots or result tables is typed by hand.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DATA = ROOT / "paper/v1/data"
OUT_TAB = ROOT / "paper/v1/tables"
MAPS = ("vfc", "lust")
SC = ("S1", "S2", "S3", "S4", "S5", "S6")
METHODS = (
    ("pcnme", "PCNME"),
    ("d3qn-greedy", "D3QN + greedy demos"),
    ("d3qn-scratch", "D3QN (scratch)"),
    ("vfc-ppo", "VFC PPO"),
    ("tang-wong", "Tang \\& Wong"),
    ("qeco", "QECO"),
    ("greedy", "Greedy"),
    ("random", "Random"),
)
LEARNERS = METHODS[:6]
T19 = 2.093  # Student t, 0.975, 19 degrees of freedom


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def summary(m: str) -> dict[tuple[str, str], list[dict[str, str]]]:
    acc: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in read(ROOT / f"data/{m}/results/summary.csv"):
        acc[(r["method"], r["scenario"])].append(r)
    for k, v in acc.items():
        if k[1] in SC:
            assert len(v) == 20, (m, k, len(v))
    return acc


def mean_ci(vals: list[float]) -> tuple[float, float]:
    mu = statistics.fmean(vals)
    half = T19 * statistics.stdev(vals) / math.sqrt(len(vals))
    return mu, half


def paired(m: str, metric: str) -> dict[tuple[str, str], tuple[float, float]]:
    out = {}
    for r in read(ROOT / f"data/{m}/results/paired.csv"):
        if r["metric"] == metric:
            out[(r["baseline"], r["scenario"])] = (float(r["diff"]), float(r["p"]))
    return out


def per_scenario_csv(m: str, s: dict, col: str, scale: float, name: str) -> None:
    header = ["x", "scenario"]
    for key, _ in METHODS:
        header += [key, key + "_ci"]
    rows = []
    for i, sc in enumerate(SC):
        row: list[object] = [i, sc]
        for key, _ in METHODS:
            mu, half = mean_ci([float(r[col]) * scale for r in s[(key, sc)]])
            row += [round(mu, 4), round(half, 4)]
        rows.append(row)
    write(OUT_DATA / f"{name}-{m}.csv", header, rows)


def training(m: str) -> dict[tuple[str, str], list[dict[str, str]]]:
    out = {}
    for sc in SC:
        for key, _ in LEARNERS:
            rows = read(ROOT / f"data/{m}/train/{sc}-{key}/episodes.csv")
            out[(sc, key)] = rows
            pts, window = [], []
            for r in rows:
                window.append(100 * float(r["on_time"]))
                window = window[-5:]
                pts.append([round(int(r["decisions_used"]) / 1e6, 4), round(100 * float(r["on_time"]), 3),
                            round(statistics.fmean(window), 3)])
            write(OUT_DATA / f"train/{m}-{sc}-{key}.csv", ["mdec", "ontime", "ma5"], pts)
    return out


def fronts(m: str) -> list[dict[str, str]]:
    rows = read(ROOT / f"data/{m}/nsga/fronts.csv")
    pts = []
    for i, r in enumerate(rows):
        if r["knee_w"]:
            s = SC.index(r["scenario"])
            x = round(s + (-0.15 if m == "vfc" else 0.15) + (int(r["window"]) - 2.5) * 0.035, 3)
            pts.append([i, r["scenario"], r["window"], round(float(r["knee_w"]), 5), s, x])
    write(OUT_DATA / f"kneew-{m}.csv", ["i", "scenario", "window", "w", "s", "x"], pts)
    return rows


def sgn(v: object) -> str:
    """A signed percentage in math mode, with -0.0 shown as 0.0 and a missing value as a dash."""
    if v == "":
        return "--"
    x = float(v)  # type: ignore[arg-type]
    return "0.0" if abs(x) < 0.05 else f"${x:+.1f}$"


def mark(d: float, p: float) -> str:
    if p < 0.05 and d > 0:
        return "$^{\\ast}$"
    if p < 0.05 and d < 0:
        return "$^{\\dagger}$"
    return ""


def tab_ontime(S: dict, P: dict) -> None:
    lines = []
    for key, name in METHODS:
        cells = []
        for m in MAPS:
            for sc in SC:
                mus = {k: round(100 * statistics.fmean(float(r["on_time"]) for r in S[m][(k, sc)]), 1) for k, _ in METHODS}
                v = f"{mus[key]:.1f}"
                if mus[key] == max(mus.values()):
                    v = f"\\textbf{{{v}}}"
                if key != "pcnme":
                    v += mark(*P[m][(key, sc)])
                cells.append(v)
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    (OUT_TAB / "tab-ontime.tex").write_text(
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Tasks delivered on time (\\%), mean of 20 evaluation seeds per cell. Bold: best in the column. "
        "$^{\\ast}$: PCNME is better than this method in a paired $t$ test over the same seeds ($p<0.05$); "
        "$^{\\dagger}$: this method is better than PCNME; no mark: no significant difference.}\n"
        "\\label{tab:ontime}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.4pt}\n"
        "\\begin{tabular}{l" + "r" * 6 + "@{\\hspace{12pt}}" + "r" * 6 + "}\n\\toprule\n"
        "& \\multicolumn{6}{c}{VFC grid} & \\multicolumn{6}{c}{LuST (Luxembourg)} \\\\\n"
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n"
        "Method & " + " & ".join(SC + SC) + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )


def tab_s3(S: dict) -> None:
    cols = [("on_time", 100, ".1f", max, "On time"), ("dropped", 100, ".1f", min, "Dropped"),
            ("latency_mean_s", 1000, ".0f", min, "Mean $L$"), ("latency_p99_s", 1000, ".0f", min, "p99 $L$"),
            ("energy_per_task_j", 1, ".2f", min, "$E$/task"), ("refusal_rate", 100, ".1f", min, "Refused")]
    short = {"d3qn-greedy": "D3QN + greedy", "d3qn-scratch": "D3QN scratch"}
    lines = []
    for key, name in METHODS:
        cells = []
        for c, sc, fmt, best, _ in cols:
            vals = {k: format(statistics.fmean(float(r[c]) * sc for r in S["vfc"][(k, "S3")]), fmt) for k, _ in METHODS}
            v = vals[key]
            cells.append(f"\\textbf{{{v}}}" if float(v) == float(best(vals.values(), key=float)) else v)
        lines.append(short.get(key, name) + " & " + " & ".join(cells) + " \\\\")
    (OUT_TAB / "tab-s3.tex").write_text(
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Overload on the VFC grid (S3, $\\rho_{\\mathrm{fog}}=1.5$), mean of 20 seeds. On time, dropped and "
        "refused in \\% (refused: share of placements a full node turned away), latency $L$ in ms, dynamic energy per "
        "task in J. Bold: best in the column.}\n\\label{tab:s3}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\nMethod & " + " & ".join(c[4] for c in cols)
        + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )


def stable(m: str) -> dict[tuple[str, str], tuple[int, float | None]]:
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    count: dict[tuple[str, str], int] = defaultdict(int)
    for r in read(ROOT / f"data/{m}/results/extra-runs.csv"):
        k = (r["method"], r["scenario"])
        count[k] += 0
        if r["decisions_until_stable"] not in ("", "nan"):
            acc[k].append(float(r["decisions_until_stable"]))
    return {k: (len(acc[k]), statistics.median(acc[k]) if acc[k] else None) for k in count}


def tab_ablation(S: dict, T: dict, P: dict) -> None:
    """A1 = D3QN from scratch (no pretraining), A2 = D3QN pretrained on the greedy expert, against full PCNME."""
    rows = []
    for m, mname in (("vfc", "Grid"), ("lust", "LuST")):
        st = stable(m)
        for sc in ("S2", "S3", "S4", "S5", "S6"):
            cells = [mname if sc == "S2" else "", sc]
            for key in ("pcnme", "d3qn-greedy", "d3qn-scratch"):
                tr = T[m][(sc, key)]
                first = 100 * float(tr[0]["on_time"])
                ev = 100 * statistics.fmean(float(r["on_time"]) for r in S[m][(key, sc)])
                cells += [f"{first:.1f}", f"{ev:.1f}"]
            for key in ("d3qn-greedy", "d3qn-scratch"):
                d, p = P[m][(key, sc)]
                cells.append(f"${100 * d:+.2f}$" + ("" if p < 0.05 else "$^{\\circ}$"))
            rows.append(" & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    (OUT_TAB / "tab-ablation.tex").write_text(
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Ablation study. A1 removes pretraining (the same D3QN trained from scratch); A2 keeps pretraining but "
        "replaces the NSGA-II knee expert by the greedy rule. ``First'': on-time share (\\%) in the first training "
        "episode, about 15\\,000 decisions after deployment. ``Eval'': on-time share (\\%) after one million decisions, "
        "mean of 20 evaluation seeds. $\\Delta$: PCNME minus the ablation in the evaluation, in percentage points; "
        "$^{\\circ}$: not significant in a paired $t$ test ($p \\ge 0.05$). S1 is omitted: every method is at its "
        "ceiling.}\n\\label{tab:ablation}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{ll rr rr rr rr}\n\\toprule\n"
        "& & \\multicolumn{2}{c}{PCNME (full)} & \\multicolumn{2}{c}{A2: greedy expert} & "
        "\\multicolumn{2}{c}{A1: no pretraining} & \\multicolumn{2}{c}{$\\Delta$ PCNME $-$} \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
        "Map & Sc. & First & Eval & First & Eval & First & Eval & A2 & A1 \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )


def tab_cold(S: dict, T: dict) -> None:
    lines = []
    for key, name in LEARNERS:
        cells = []
        for m in MAPS:
            tr = T[m][("S3", key)]
            first = 100 * float(tr[0]["on_time"])
            last = 100 * statistics.fmean(float(r["on_time"]) for r in tr[-10:])
            cells += [f"{first:.1f}", f"{last:.1f}"]
        st = stable("vfc")[(key, "S3")]
        cells.append(f"{st[0]}/20")
        cells.append("--" if st[1] is None else f"{st[1]:,.0f}".replace(",", "\\,"))
        lines.append(name.replace(" + greedy demos", " + greedy").replace(" (scratch)", " scratch") + " & " + " & ".join(cells) + " \\\\")
    (OUT_TAB / "tab-cold.tex").write_text(
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Cold start under overload (S3). On-time share (\\%) in the first training episode and over the last "
        "10 episodes of one million decisions. Right: evaluation runs on the grid in which the on-time share of the last "
        "1\\,000 tasks stays at or above 95\\,\\% until the end, and the median number of decisions until it does.}\n"
        "\\label{tab:cold}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{l rr rr rr}\n\\toprule\n"
        "& \\multicolumn{2}{c}{Grid} & \\multicolumn{2}{c}{LuST} & \\multicolumn{2}{c}{Grid, stable}\\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
        "Method & First & Last 10 & First & Last 10 & Runs & Decisions \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )


def expert_vs_greedy(F: dict) -> None:
    """Per scenario: windows, knees, median relative change of the knee plan against the greedy plan."""
    rows = []
    hv = {m: {r["scenario"]: [] for r in read(ROOT / f"data/{m}/results/extra-hypervolume.csv")} for m in MAPS}
    for m in MAPS:
        for r in read(ROOT / f"data/{m}/results/extra-hypervolume.csv"):
            hv[m][r["scenario"]].append(float(r["hv_ratio"]))
    for m in MAPS:
        for sc in SC:
            ws = [r for r in F[m] if r["scenario"] == sc]
            k = [r for r in ws if r["knee_w"]]
            d1 = [100 * (float(r["knee_f1"]) - float(r["greedy_f1"])) / float(r["greedy_f1"]) for r in k]
            d2 = [100 * (float(r["knee_f2"]) - float(r["greedy_f2"])) / float(r["greedy_f2"]) for r in k]
            genes = [int(r["genes"]) for r in ws]
            drops = [int(r["greedy_drops"]) for r in ws]
            rows.append([m, sc, len(ws), f"{min(genes)}--{max(genes)}", len(k),
                         round(statistics.median(d1), 1) if d1 else "", round(statistics.median(d2), 1) if d2 else "",
                         round(statistics.fmean(drops), 1), round(statistics.fmean(hv[m][sc]), 2),
                         round(sum(float(r["seconds"]) for r in ws) / 3600, 1)])
    write(OUT_DATA / "expert.csv", ["map", "scenario", "windows", "genes", "knees", "df1_pct", "df2_pct",
                                    "greedy_drops", "hv_ratio", "hours"], rows)
    lines = []
    for m, mname in (("vfc", "Grid"), ("lust", "LuST")):
        for r in [x for x in rows if x[0] == m]:
            cells = [mname if r[1] == "S1" else "", r[1], r[3], f"{r[4]}/6",
                     sgn(r[5]), sgn(r[6]),
                     r[7], f"{r[8]:.2f}", r[9]]
            lines.append(" & ".join(str(v) for v in cells) + " \\\\")
        lines.append("\\midrule")
    (OUT_TAB / "tab-expert.tex").write_text(
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{The NSGA-II expert, 6 windows per scenario. Genes: tasks per window. Knees: windows whose front has "
        "at least two distinct plans. $\\Delta f_1$, $\\Delta f_2$: median change of the knee plan's mean time and "
        "energy cost against the greedy plan of the same window (\\%; negative is better). Drops: mean number of tasks "
        "the greedy plan drops per window. HV: hypervolume of the front divided by that of the greedy plan alone. "
        "Hours: computing time of the 6 windows.}\n\\label{tab:expert}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\begin{tabular}{llcc rr rrr}\n\\toprule\n"
        "Map & Sc. & Genes & Knees & $\\Delta f_1$ & $\\Delta f_2$ & Drops & HV & Hours \\\\\n\\midrule\n"
        + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )


def testbed() -> None:
    """Testbed runs and their fast-mode twins (same scenario, method, seed and 40-car fleet)."""
    acc: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in read(ROOT / "data/vfc/testbed/summary.csv"):
        if r["scenario"] in SC:
            acc[(r["mode"], r["method"], r["scenario"])].append(100 * float(r["on_time"]))
    for mode in ("testbed", "fast"):
        header = ["x", "scenario"] + [k for k, _ in METHODS]
        rows = []
        for i, sc in enumerate(SC):
            rows.append([i + 1, sc] + [round(statistics.fmean(acc[(mode, k, sc)]), 2) for k, _ in METHODS])
        write(OUT_DATA / f"{mode}-twin-vfc.csv", header, rows)


def main() -> None:
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    S = {m: summary(m) for m in MAPS}
    P = {m: paired(m, "on_time") for m in MAPS}
    T = {m: training(m) for m in MAPS}
    F = {m: fronts(m) for m in MAPS}
    for m in MAPS:
        per_scenario_csv(m, S[m], "on_time", 100, "ontime")
        per_scenario_csv(m, S[m], "energy_per_task_j", 1, "energy")
        per_scenario_csv(m, S[m], "latency_p99_s", 1000, "p99")
    tab_ontime(S, P)
    tab_s3(S)
    tab_ablation(S, T, P)
    tab_cold(S, T)
    expert_vs_greedy(F)
    testbed()
    print("paper data and tables written")


if __name__ == "__main__":
    main()
