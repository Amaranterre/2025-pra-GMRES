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
    failed_cases = []
    for fname, ref in ref_results.items():
        if fname not in cur_results:
            continue
        cur = cur_results[fname]

        iters = cur["iters"]
        resid = cur["resid"]
        M = cur["M"]
        N = cur["N"]
        time_per_iter = cur["time_ms"] / iters
        score = 1.25 * (1 - cur["time_ms"] / ref["time_ms"])

        if resid > 1e-6:
            failed_cases.append(fname)

        # 加速比（>1 表示 cur 更快）
        speedup = ref["time_ms"] / cur["time_ms"] if cur["time_ms"] > 0 else 0
        improvement = ref["time_ms"] - cur["time_ms"]  # 节省的时间
        diffs.append((fname, iters, time_per_iter, "(" + str(M) + ", " + str(N) + ")" , ref["time_ms"], cur["time_ms"], speedup, score))

    # 按照加速比排序（由小到大）
    diffs.sort(key=lambda x: x[7])

    print(f"\nTop {top_n} 最差优化结果（cur 比 ref 更慢）：\n")
    print(f"{'File':<12} {'Iters':>10} {'Time per iter(ms)':>20} {'Shape(M,N)':>20} {'Ref_time(ms)':>15} {'Cur_time(ms)':>15} {'Speedup':>10} {'Score':>10}")
    print("-" * 100)
    for fname, iters, time_per_iter, MN, ref_time, cur_time, speedup, score in diffs[:top_n]:
        print(f"{fname:<12} {iters:10.2f} {time_per_iter:20.2f} {MN:>20} {ref_time:15.2f} {cur_time:15.2f}  {speedup:10.2f} {score:10.2f}")

    score = 0
    for _, _, _, _, ref_time, cur_time, _, _ in diffs:
        score += 1.25 * (1 - cur_time / ref_time)
    print(f"totoal score: {score}")
    
    for name in failed_cases:
        print(f"{name} failed!")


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