"""Fetch only the published E03 weights and frozen D03 test assets for E04."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from zipfile import ZipFile

from extract_trans10k_v1 import extract


RELEASES = 'https://github.com/YUANJIAYI-UST/MAIE5421_Group24/releases/download'
DATA = 'trans10k-course-data-20261114'
MODELS = 'group24-e03-20261118'
D03 = Path('manifests/member1_final_20261029/d03')
ASSETS = {
    'dataset_assets.json': (5229, '7672cee2e9293dd21a3398819f435c4bd8a59f6ab33589cedace511fc07dffd9'),
    'test.zip': (3997412881, '514d3788091058e41ad226a9d3a99ca29523150403f9e5a1efc99b23e1bd88bb'),
    'Trans10K_v2_category_masks_3445e93.zip': (101731420, 'ce1f0a06a8886a221604c55a42916fd9b176d099c59769855d537faef2c95754'),
    'Member1_Final_D01_D02_D03_20261029.zip': (35786279, 'b67ba5f5b8c3eccb3b65fe184af78bbf8febfddb6a9dafaf0f65fcef7a3521ba'),
    'E03_A_best.pt': (44850699, 'a2de25f110caf3d10b48642e30bb33646dadb186b33997ca137612d6855c0f9a'),
    'E03_D_best.pt': (46626475, 'f0915d5204e918c5964b08964ab850eaab71a91b3a3ddca168dc37bb125b9818'),
}


def check(path, size, sha):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if path.stat().st_size != size or digest != sha:
        raise ValueError(f'Unexpected size or SHA256 for {path.name}')


def download(folder, tag, name, receipts, expected=None):
    if PurePosixPath(name).name != name or '\\' in name:
        raise ValueError(f'Invalid asset name: {name}')
    size, sha = expected or ASSETS[name]
    path = folder / name
    url = f'{RELEASES}/{tag}/{name}'
    subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error', '--retry', '3',
                    '--connect-timeout', '30', '--max-time', '600', '--output', str(path), url], check=True)
    check(path, size, sha)
    receipts.append({'name': name, 'url': url, 'bytes': size, 'sha256': sha})
    print(f'Verified {name}', flush=True)
    return path


def extract_members(archive_path, names):
    with ZipFile(archive_path) as bundle:
        if len(set(bundle.namelist())) != len(bundle.namelist()):
            raise ValueError(f'Duplicate paths in {archive_path.name}')
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or '\\' in name or '..' in path.parts:
                raise ValueError(f'Unsafe requested archive entry: {name}')
            destination = Path(*path.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as source, destination.open('xb') as output:
                shutil.copyfileobj(source, output)


def prepare(model, downloads, evidence):
    downloads.mkdir(parents=True, exist_ok=False)
    evidence.mkdir(parents=True, exist_ok=False)
    receipts = []
    index = download(downloads, DATA, 'dataset_assets.json', receipts)
    catalog = json.loads(index.read_bytes())
    [test] = [entry for entry in catalog['artifacts'] if entry['archive'] == 'test.zip']
    if (test['bytes'], test['sha256']) != ASSETS['test.zip']:
        raise ValueError('Test archive differs from frozen source')
    test_path = downloads / 'test.zip'
    with test_path.open('xb') as output:
        for n, part in enumerate(test['parts'], 1):
            if part['name'] != f'test.zip.part{n:03d}':
                raise ValueError('Test archive parts are incomplete or out of sequence')
            path = download(downloads, DATA, part['name'], receipts, (part['bytes'], part['sha256']))
            with path.open('rb') as source:
                shutil.copyfileobj(source, output, length=8 * 1024**2)
            path.unlink()
    check(test_path, *ASSETS['test.zip'])
    extract('test', downloads, Path('data/Trans10K'), evidence)
    test_path.unlink()

    handoff = download(downloads, DATA, 'Member1_Final_D01_D02_D03_20261029.zip', receipts)
    extract_members(handoff, [(D03 / f'{section}.json').as_posix() for section in
                              ('train', 'validation', 'test', 'test_seen', 'test_heldout')])
    test_manifest = json.loads((D03 / 'test.json').read_bytes())
    labels = ['data/' + row['v2_category_mask'] for row in test_manifest['samples']]
    if len(set(labels)) != 4428 or any(not path.startswith('data/Trans10K_v2_mirror_3445e93/test/masks_12/')
                                       for path in labels):
        raise ValueError('Unexpected D03 test V2 inventory')
    v2 = download(downloads, DATA, 'Trans10K_v2_category_masks_3445e93.zip', receipts)
    extract_members(v2, labels)
    checkpoint = download(downloads, MODELS, f'E03_{model}_best.pt', receipts)
    (evidence / 'inputs.json').write_text(json.dumps({
        'model': model, 'mode': 'public releases on clean runner', 'downloaded_assets': receipts,
        'test_zip': {'bytes': test['bytes'], 'sha256': test['sha256']}, 'v2_test_masks': len(labels),
        'checkpoint': checkpoint.name,
    }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=('A', 'D'))
    parser.add_argument('--downloads', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.model, args.downloads, args.evidence)
