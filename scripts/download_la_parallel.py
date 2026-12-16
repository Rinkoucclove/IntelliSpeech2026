import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://hf-mirror.com/datasets/RohitGENAICODER/ASVspoofLADataset/resolve/main/LA.zip"
OUT = "LA.zip"
PARTS = "LA.zip.parts"
CHUNK = 16 * 1024 * 1024
WORKERS = 24
TOTAL = 7648686107

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_range(start, end, dest, mode):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with opener.open(req, timeout=120) as r, open(dest, mode) as f:
        while True:
            buf = r.read(1024 * 256)
            if not buf:
                break
            f.write(buf)


def download_chunk(i):
    start = i * CHUNK
    end = min(start + CHUNK, TOTAL) - 1
    expected = end - start + 1
    part = os.path.join(PARTS, f"{i:05d}")
    for attempt in range(100):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        if done >= expected:
            return i, expected
        try:
            fetch_range(start + done, end, part, "ab" if done else "wb")
        except Exception as e:
            print(f"chunk {i} attempt {attempt} failed: {e}", flush=True)
            time.sleep(min(2 ** min(attempt, 5), 30))
    raise RuntimeError(f"chunk {i} failed after retries")


def main():
    os.makedirs(PARTS, exist_ok=True)
    n = (TOTAL + CHUNK - 1) // CHUNK
    t0 = time.time()
    finished = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(download_chunk, i): i for i in range(n)}
        for fut in as_completed(futures):
            fut.result()
            finished += 1
            if finished % 20 == 0 or finished == n:
                got = sum(
                    os.path.getsize(os.path.join(PARTS, f))
                    for f in os.listdir(PARTS)
                )
                el = time.time() - t0
                speed = got / el / 1024
                eta = (TOTAL - got) / max(got / el, 1) / 60
                print(
                    f"{finished}/{n} chunks, {got/1e9:.2f}/{TOTAL/1e9:.2f} GB, "
                    f"{speed:.0f} KB/s, ETA {eta:.0f} min",
                    flush=True,
                )
    with open(OUT, "wb") as out:
        for i in range(n):
            with open(os.path.join(PARTS, f"{i:05d}"), "rb") as p:
                while True:
                    buf = p.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
    size = os.path.getsize(OUT)
    assert size == TOTAL, f"size mismatch: {size} != {TOTAL}"
    print(f"DONE: {OUT} {size} bytes", flush=True)


if __name__ == "__main__":
    main()