#!/usr/bin/env python3
"""Install revision-pinned feature/alignment models; never access an ASR victim."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def install(model_root, output_config, *, cache_dir=None, endpoint=None, offline=False):
    from huggingface_hub import hf_hub_download
    model_root = Path(model_root).expanduser().resolve()
    output_config = Path(output_config).expanduser().resolve()
    sources = json.loads((ROOT / 'configs/auxiliary_sources.json').read_text())['models']
    models = {}
    prior = json.loads(output_config.read_text()) if output_config.exists() else None
    for role, source in sources.items():
        destination = model_root / source['repo_id'].split('/')[-1]
        destination.mkdir(parents=True, exist_ok=True)
        files = {}
        for filename in source['files']:
            target = destination / filename
            if not target.exists():
                kwargs = dict(repo_id=source['repo_id'], revision=source['revision'],
                    filename=filename, cache_dir=cache_dir, local_files_only=offline)
                if endpoint:
                    kwargs['endpoint'] = endpoint
                downloaded = Path(hf_hub_download(**kwargs)).resolve()
                try:
                    os.link(downloaded, target)
                except OSError:
                    shutil.copyfile(downloaded, target)
            files[filename] = digest(target)
            if filename == 'pytorch_model.bin' and files[filename] != source['weight_sha256']:
                raise ValueError(f'Weight SHA differs from registered source: {role}')
            if prior:
                expected = prior['models'][role]['files'].get(filename)
                if expected != files[filename]:
                    raise ValueError(f'Preserve changed auxiliary metadata before retry: {role}/{filename}')
        models[role] = {'path': str(destination), 'repo_id': source['repo_id'],
                        'revision': source['revision'], 'files': files}
        print(f'Verified auxiliary {role}: {len(files)} files', flush=True)
    result = {'schema': 1, 'models': models}
    output_config.parent.mkdir(parents=True, exist_ok=True)
    if prior is not None and prior != result:
        raise FileExistsError('Auxiliary paths/config changed; use a new output config')
    if prior is None:
        temporary = output_config.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(output_config)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--output-config', type=Path, default=ROOT/'configs/auxiliary.json')
    parser.add_argument('--cache-dir')
    parser.add_argument('--endpoint', help='Optional HF-compatible mirror, e.g. https://hf-mirror.com')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    install(args.model_root, args.output_config, cache_dir=args.cache_dir,
            endpoint=args.endpoint, offline=args.offline)
