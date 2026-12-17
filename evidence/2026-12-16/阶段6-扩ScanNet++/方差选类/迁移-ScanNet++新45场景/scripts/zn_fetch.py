"""从 zipnerf 镜像的场景 zip 里取前 120 张 iPhone 原图：一次范围请求取回这些图所在的连续字节段，再在本地拆出成员。
（逐个文件请求会频繁撞上 hf-mirror 的全局限流，一张图要等两分多钟。）
    python zn_fetch.py <zip-url> <成员清单 tsv> <场景号> <输出目录> [帧数=120]
挑帧：按帧号排序，取最前面的 N 张（镜像在整段视频上稀疏抽帧，前 1200 帧里往往只有 30 来张）。
"""
import re, struct, sys, time, urllib.error, urllib.request, zlib
from pathlib import Path

url, listing, sid, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
n = int(sys.argv[5]) if len(sys.argv) > 5 else 120
rows = []
for line in open(listing):
    name, size, csize, method, offset = line.rstrip("\n").split("\t")
    m = re.fullmatch(rf"{sid}/images/iphone/frame_(\d{{6}})\.jpg", name)
    if m:
        rows.append((int(m.group(1)), name, int(size), int(csize), int(method), int(offset)))
rows.sort()
rows = rows[:n]
lo = min(r[5] for r in rows)
hi = max(r[5] + 30 + len(r[1].encode()) + 512 + r[3] for r in rows)


def resolve():
    for attempt in range(60):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.geturl()
        except Exception as error:
            print("resolve retry", attempt, error, flush=True)
            time.sleep(5 + 2 * attempt)
    raise RuntimeError("cannot resolve " + url)


blob = None
for attempt in range(8):
    try:
        cdn = resolve()
        t = time.time()
        req = urllib.request.Request(cdn, headers={"Range": f"bytes={lo}-{hi}"})
        with urllib.request.urlopen(req, timeout=600) as r:
            blob = r.read()
        if len(blob) < hi - lo + 1 - 1024:
            raise IOError(f"short read {len(blob)}/{hi - lo + 1}")
        print(f"{sid} 取回 {len(blob) / 1e6:.1f} MB 用时 {time.time() - t:.1f}s", flush=True)
        break
    except Exception as error:
        print("range retry", attempt, error, flush=True)
        time.sleep(10 * (attempt + 1))
if blob is None:
    raise SystemExit(f"{sid}: 下载失败")

for frame, name, size, csize, method, offset in rows:
    p = offset - lo
    head = blob[p:p + 30]
    assert struct.unpack("<I", head[:4])[0] == 0x04034B50, f"bad local header for {name}"
    nlen, xlen = struct.unpack("<HH", head[26:30])
    data = blob[p + 30 + nlen + xlen: p + 30 + nlen + xlen + csize]
    if method == 8:
        data = zlib.decompressobj(-15).decompress(data)
    assert len(data) == size, f"{name}: {len(data)} != {size}"
    target = out / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
print(sid, "帧数", len(rows), "帧号范围", rows[0][0], "-", rows[-1][0], flush=True)
