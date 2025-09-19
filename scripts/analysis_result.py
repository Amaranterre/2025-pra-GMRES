import re
import sys
import os
from pprint import pprint

def parse_gmres_log(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        log_text = f.read()

    pattern = re.compile(
        r"Running GMRES for (?P<file>.+?)\n"
        r"=+\n"
        r"(?P<name>.+?): M = (?P<M>\d+), N = (?P<N>\d+)\n"
        r"start running gmres\n"
        r"iters = (?P<iters>\d+), time = (?P<time>[\d.]+)ms, resid = (?P<resid>[\deE.+-]+)"
    )

    results = {}
    for match in pattern.finditer(log_text):
        results[match.group("file")] = {
            "matrix": match.group("name"),
            "M": int(match.group("M")),
            "N": int(match.group("N")),
            "iters": int(match.group("iters")),
            "time_ms": float(match.group("time")),
            "resid": float(match.group("resid")),
        }
    return results

def compare_results(ref_results, cur_results, top_n=3):
    diffs = []
    for fname, ref in ref_results.items():
        if fname not in cur_results:
            continue
        cur = cur_results[fname]
        # 计算时间差（正数 = 当前更慢，负数 = 当前更快）
        diff = cur["time_ms"] - ref["time_ms"]
        ratio = cur["time_ms"] / ref["time_ms"] if ref["time_ms"] > 0 else float("inf")
        diffs.append((fname, ref["time_ms"], cur["time_ms"], diff, ratio))

    # 按照差值排序（最差在前）
    diffs.sort(key=lambda x: x[3], reverse=True)

    print(f"\nTop {top_n} 最差结果（cur 比 ref 更慢）：\n")
    print(f"{'File':<10} {'Ref_time(ms)':>12} {'Cur_time(ms)':>12} {'Diff(ms)':>10} {'Ratio':>8}")
    print("-" * 60)
    for fname, ref_time, cur_time, diff, ratio in diffs[:top_n]:
        print(f"{fname:<10} {ref_time:12.2f} {cur_time:12.2f} {diff:10.2f} {ratio:8.2f}")



if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python parse_gmres.py [参考文件] [当前文件]")
        sys.exit(1)

    ref_file = sys.argv[1]
    cur_file = sys.argv[2]

    ref_results = parse_gmres_log(ref_file)
    cur_results = parse_gmres_log(cur_file)

    top_n = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    compare_results(ref_results, cur_results, top_n)