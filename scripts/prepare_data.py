#!/usr/bin/env python3
"""Download and build the paper's datasets as <out_root>/<name>/{trainA,trainB,testA,testB}/.

Usage:
    python scripts/prepare_data.py {afhq,celebahq,edges2shoes,sar2rgb} [--out_root data] [--work_dir DIR] [--keep_raw_data]

The raw downloads go to --work_dir (default <out_root>/_download) and are deleted at the end unless --keep_raw_data.
Re-running is safe: a dataset that is already complete is skipped, an incomplete one is rebuilt, and a finished
download is reused.
"""
import argparse
import hashlib
import http.client
import io
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile

SUBDIRS = ('trainA', 'trainB', 'testA', 'testB')

AFHQ_URL = 'https://www.dropbox.com/s/vkzjokiwof5h8w6/afhq_v2.zip?dl=1'   # StarGAN v2 download.sh, afhq-v2-dataset
AFHQ_COUNTS = {'train': {'cat': 5065, 'dog': 4678, 'wild': 4593},
               'test': {'cat': 493, 'dog': 491, 'wild': 483}}
AFHQ_PAIRS = {'afhq_cat2dog': ('cat', 'dog'), 'afhq_dog2wild': ('dog', 'wild')}

CELEBAHQ_REPO = 'mattymchen/celeba-hq'
CELEBAHQ_COUNTS = {'trainA': 10052, 'trainB': 17924, 'testA': 1000, 'testB': 1000}

EDGES2SHOES_URL = 'http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/edges2shoes.tar.gz'
EDGES2SHOES_COUNTS = {'trainA': 49825, 'trainB': 49825, 'testA': 200, 'testB': 200}

WHU_ZIP_URL = 'https://huggingface.co/datasets/yedvvard/whu-opt-sar-partition512/resolve/main/whu-opt-sar-512.zip'
WHU_ZIP_BYTES = 6847448047
WHU_SPLIT_URL = ('https://raw.githubusercontent.com/AmberHen/WHU-OPT-SAR-dataset/main/'
                 'The%20division%20of%20the%20dataset.txt')
WHU_TILES = 7000
SAR2RGB_COUNTS = {'trainA': 5600, 'trainB': 5600, 'testA': 1400, 'testB': 1400}


def download(url, dest, connections=1, piece=1 << 25):
    """Download url to dest (reused if it exists). With connections > 1 the file is fetched in 32 MB pieces over
    parallel connections (the servers are slow per connection) and the finished pieces are recorded, so running the
    script again resumes an interrupted download. The file only appears under its final name once complete."""
    if os.path.exists(dest):
        print(f'using existing {dest}')
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f'downloading {url} -> {dest}')
    part, done_path = dest + '.part', dest + '.part.done'
    if connections > 1:
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=120) as r:
            size = int(r.headers['Content-Length'])
            if r.headers.get('Accept-Ranges') != 'bytes':
                connections = 1
    if connections == 1:
        with urllib.request.urlopen(url, timeout=120) as r, open(part, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 22)
    else:
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        done = set()
        if os.path.exists(part) and os.path.getsize(part) == size and os.path.exists(done_path):
            with open(done_path) as f:
                done = {int(x) for x in f.read().split()}
        else:
            with open(part, 'wb') as f:
                f.truncate(size)
            open(done_path, 'w').close()
        n_pieces = -(-size // piece)
        todo = [i for i in range(n_pieces) if i not in done]
        if done:
            print(f'resuming: {len(done)} of {n_pieces} pieces already downloaded')
        lock = threading.Lock()

        def fetch(i):
            pos, end = i * piece, min((i + 1) * piece, size) - 1
            for attempt in range(20):   # resume the piece after a dropped connection
                try:
                    req = urllib.request.Request(url, headers={'Range': f'bytes={pos}-{end}'})
                    with urllib.request.urlopen(req, timeout=120) as r, open(part, 'r+b') as f:
                        if r.status != 206:
                            raise OSError(f'HTTP {r.status} instead of 206 for a range request')
                        f.seek(pos)
                        while pos <= end and (chunk := r.read(1 << 20)):
                            f.write(chunk)
                            pos += len(chunk)
                    if pos > end:
                        break
                except (OSError, http.client.HTTPException):
                    time.sleep(min(2 ** attempt, 60))
            else:
                raise RuntimeError(f'download of {url} failed repeatedly; run the script again to resume it')
            with lock, open(done_path, 'a') as f:
                f.write(f'{i}\n')
                done.add(i)
                print(f'  {len(done)}/{n_pieces} pieces', end='\r', flush=True)

        with ThreadPoolExecutor(connections) as ex:
            list(ex.map(fetch, todo))
        os.remove(done_path)
    os.replace(part, dest)
    return dest


def counts(root):
    return {s: len(os.listdir(os.path.join(root, s))) if os.path.isdir(os.path.join(root, s)) else 0
            for s in SUBDIRS}


def is_complete(name, root, expected):
    """True if <root> already holds the full dataset; otherwise clear any partial build so it can be rebuilt."""
    if os.path.isdir(root) and counts(root) == expected:
        print(f'[{name}] already complete in {root}, skipping')
        return True
    if os.path.exists(root):
        print(f'[{name}] removing the incomplete {root}')
        shutil.rmtree(root)
    for s in SUBDIRS:
        os.makedirs(os.path.join(root, s))
    return False


def check_counts(name, root, expected):
    got = counts(root)
    print(f'[{name}] ' + '  '.join(f'{k}={v}' for k, v in got.items()))
    if got != expected:
        sys.exit(f'ERROR: {name} counts {got} differ from the expected {expected}')


def remove_raw(a, *paths):
    if a.keep_raw_data:
        return
    for p in paths:
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)
    if os.path.isdir(a.work_dir) and not os.listdir(a.work_dir):
        os.rmdir(a.work_dir)


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# --- AFHQ v2 ----------------------------------------------------------------------------------------------------------

def prepare_afhq(a):
    expected = {name: {'trainA': AFHQ_COUNTS['train'][ca], 'trainB': AFHQ_COUNTS['train'][cb],
                       'testA': AFHQ_COUNTS['test'][ca], 'testB': AFHQ_COUNTS['test'][cb]}
                for name, (ca, cb) in AFHQ_PAIRS.items()}
    roots = {name: os.path.join(a.out_root, name) for name in AFHQ_PAIRS}
    todo = [name for name in AFHQ_PAIRS if not is_complete(name, roots[name], expected[name])]
    zpath = os.path.join(a.work_dir, 'afhq_v2.zip')
    src = os.path.join(a.work_dir, 'afhq_v2')
    if todo:
        download(AFHQ_URL, zpath, connections=8)
        if os.path.exists(src):
            shutil.rmtree(src)
        print(f'extracting -> {src}')
        with zipfile.ZipFile(zpath) as z:
            z.extractall(src)
    for name in todo:
        root, lines = roots[name], []
        for split in ('train', 'test'):
            for letter, cls in zip('AB', AFHQ_PAIRS[name]):
                sub = f'{split}{letter}'
                for f in sorted(os.listdir(os.path.join(src, split, cls))):
                    dst = os.path.join(root, sub, f)
                    shutil.copyfile(os.path.join(src, split, cls, f), dst)
                    lines.append(f'{md5_file(dst)}  {sub}/{f}')
        with open(os.path.join(root, 'MD5SUMS'), 'w') as fh:   # `md5sum -c MD5SUMS` compatible
            fh.write('\n'.join(sorted(lines, key=lambda s: s.split('  ', 1)[1])) + '\n')
        check_counts(name, root, expected[name])
    remove_raw(a, zpath, src)


# --- CelebA-HQ ----------------------------------------------------------------------------------------------------

def save_unique(images, out_dir, prefix, size):
    """Write 256x256 JPEG q95 files <prefix>_<i:06d>.jpg, skipping exact pixel duplicates (SHA1 of the RGB bytes)."""
    from PIL import Image
    seen, written, skipped = set(), 0, 0
    for img in images:
        if isinstance(img, dict):
            img = Image.open(io.BytesIO(img['bytes']))
        img = img.convert('RGB')
        h = hashlib.sha1(img.tobytes()).hexdigest()
        if h in seen:
            skipped += 1
            continue
        seen.add(h)
        img.resize((size, size)).save(os.path.join(out_dir, f'{prefix}_{written:06d}.jpg'), quality=95)
        written += 1
    return written, skipped


def build_celebahq(name, root, hf_dir):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    print(f'[{name}] downloading {CELEBAHQ_REPO} -> {hf_dir}')
    raw = snapshot_download(CELEBAHQ_REPO, repo_type='dataset', local_dir=os.path.join(hf_dir, 'raw'))
    ds = load_dataset(raw, cache_dir=os.path.join(hf_dir, 'cache'))
    train, held = ds['train'], ds['validation']
    labels = train.features['label'].names
    for dom, lb in (('A', 'male'), ('B', 'female')):
        idx = labels.index(lb)
        for split, part in (('train', train), ('test', held)):
            sub = f'{split}{dom}'
            images = (r['image'] for r in part.filter(lambda e, _i=idx: e['label'] == _i))
            w, sk = save_unique(images, os.path.join(root, sub), f'{name}_{sub}', 256)
            print(f'[{name}]   {sub}: {w} images ({sk} duplicates skipped)')


def prepare_celebahq(a):
    import gc
    name = 'celebahq_male2female'
    root = os.path.join(a.out_root, name)
    hf_dir = os.path.join(a.work_dir, 'celeba-hq')
    if not is_complete(name, root, CELEBAHQ_COUNTS):
        build_celebahq(name, root, hf_dir)
        gc.collect()   # close the memory-mapped Arrow files before they are deleted
        check_counts(name, root, CELEBAHQ_COUNTS)
    remove_raw(a, hf_dir)


# --- Edges2Shoes ----------------------------------------------------------------------------------------------------

def prepare_edges2shoes(a):
    from PIL import Image
    name = 'edges2shoes'
    root = os.path.join(a.out_root, name)
    tar_path = os.path.join(a.work_dir, 'edges2shoes.tar.gz')
    if not is_complete(name, root, EDGES2SHOES_COUNTS):
        download(EDGES2SHOES_URL, tar_path, connections=64)
        print(f'[{name}] splitting the pairs of {tar_path} ...')
        with tarfile.open(tar_path, 'r:gz') as tar:
            for m in tar:
                parts = m.name.strip('/').split('/')   # edges2shoes/{train,val}/<id>_AB.jpg
                if not m.isfile() or len(parts) != 3 or parts[1] not in ('train', 'val'):
                    continue
                split = 'train' if parts[1] == 'train' else 'test'
                img_id = parts[2].split('_')[0]
                canvas = Image.open(io.BytesIO(tar.extractfile(m).read()))
                w, h = canvas.size
                canvas.crop((0, 0, w // 2, h)).save(os.path.join(root, f'{split}A', f'{img_id}.jpg'))   # edges
                canvas.crop((w // 2, 0, w, h)).save(os.path.join(root, f'{split}B', f'{img_id}.jpg'))   # shoes
        check_counts(name, root, EDGES2SHOES_COUNTS)
    remove_raw(a, tar_path)


# --- SAR2RGB (WHU-OPT-SAR) -------------------------------------------------------------------------------------------

def read_whu_split(path):
    """Official scene split of WHU-OPT-SAR ('train:' / 'test:' sections of scene file names) -> {scene: split}."""
    split, scenes = None, {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(('train:', 'test:')):
                split = line.split(':')[0]
                continue
            scenes[os.path.splitext(line)[0]] = split
    return scenes


def prepare_sar2rgb(a):
    name = 'sar2rgb'
    root = os.path.join(a.out_root, name)
    zip_path = os.path.join(a.work_dir, 'whu-opt-sar-512.zip')
    split_path = os.path.join(a.work_dir, 'whu_split_official.txt')
    if not is_complete(name, root, SAR2RGB_COUNTS):
        download(WHU_ZIP_URL, zip_path, connections=16)
        if os.path.getsize(zip_path) != WHU_ZIP_BYTES:
            sys.exit(f'ERROR: {zip_path} has {os.path.getsize(zip_path)} bytes, expected {WHU_ZIP_BYTES}; delete it and re-run')
        scenes = read_whu_split(download(WHU_SPLIT_URL, split_path))
        print(f'[{name}] sorting the tiles of {zip_path} into the official train/test scenes ...')
        tiles = {'sar': 0, 'opt': 0}
        with zipfile.ZipFile(zip_path) as zf:
            for m in zf.infolist():
                parts = m.filename.strip('/').split('/')   # .../{sar,opt}/<scene>_<k>.tif
                if m.is_dir() or '__MACOSX' in parts or len(parts) < 2 or parts[-2] not in tiles \
                        or not parts[-1].lower().endswith('.tif'):
                    continue
                tiles[parts[-2]] += 1
                scene = parts[-1].split('_')[0]   # tiles are named <scene>_<row>_<col>.tif
                if scene not in scenes:
                    sys.exit(f'ERROR: tile {m.filename} belongs to no scene of the official split')
                domain = 'A' if parts[-2] == 'sar' else 'B'   # A = SAR, B = optical (RGB)
                with zf.open(m) as src, open(os.path.join(root, f'{scenes[scene]}{domain}', parts[-1]), 'wb') as dst:
                    shutil.copyfileobj(src, dst, 1 << 22)
        if tiles != {'sar': WHU_TILES, 'opt': WHU_TILES}:
            sys.exit(f'ERROR: expected {WHU_TILES} SAR and {WHU_TILES} optical tiles in {zip_path}, found {tiles}')
        check_counts(name, root, SAR2RGB_COUNTS)
    remove_raw(a, zip_path, split_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', choices=('afhq', 'celebahq', 'edges2shoes', 'sar2rgb'))
    ap.add_argument('--out_root', default='data', help='datasets are written to <out_root>/<name>/')
    ap.add_argument('--work_dir', help='where the raw downloads go (default <out_root>/_download)')
    ap.add_argument('--keep_raw_data', action='store_true', help='keep the raw downloads in --work_dir')
    a = ap.parse_args()
    a.work_dir = a.work_dir or os.path.join(a.out_root, '_download')
    {'afhq': prepare_afhq, 'celebahq': prepare_celebahq, 'edges2shoes': prepare_edges2shoes,
     'sar2rgb': prepare_sar2rgb}[a.dataset](a)


if __name__ == '__main__':
    main()
