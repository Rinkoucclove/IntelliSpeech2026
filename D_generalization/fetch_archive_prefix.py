from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

BASE = Path(__file__).resolve().parent / 'external'
URLS = {'LA': 'https://zenodo.org/api/records/4837263/files/ASVspoof2021_LA_eval.tar.gz/content',
        'DF': 'https://zenodo.org/api/records/4835108/files/ASVspoof2021_DF_eval_part00.tar.gz/content'}
CHUNK = 4 * 1024 * 1024


def read_chunk(job):
    track, index = job
    path = BASE / f'{track}-prefix-{index:02}.chunk'
    if path.exists() and path.stat().st_size == CHUNK:
        return path
    start = index * CHUNK
    end = start + CHUNK - 1
    for url in (URLS[track], URLS[track] + f'?part={index}', URLS[track] + f'?download=1&part={index}'):
        try:
            with requests.get(url, headers={'Range': f'bytes={start}-{end}'},
                              stream=True, timeout=(15, 25)) as response:
                if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(
                        f'bytes {start}-{end}/'):
                    raise RuntimeError(f'Invalid ranged response: {response.status_code}')
                data = response.content
            if len(data) != CHUNK:
                raise RuntimeError(f'Truncated byte range: {len(data)}')
            tmp = path.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(path)
            print(track, index, len(data), flush=True)
            return path
        except (requests.RequestException, RuntimeError) as error:
            print(track, index, type(error).__name__, str(error)[:150], flush=True)
    raise RuntimeError(f'Could not download {track} part {index}')


if __name__ == '__main__':
    import sys
    track = sys.argv[1]
    chunks = int(sys.argv[2])
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(read_chunk, [(track, i) for i in range(chunks)]):
            pass
