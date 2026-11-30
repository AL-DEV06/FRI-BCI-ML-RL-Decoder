"""Download the small execution-session subset for the Ofner child comparison."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .baseline import write_json
from .ofner2017 import read_json
from .ofner_download import download_file


def main():
    config = read_json('configs/ofner_child_sweep.json')
    base = read_json(read_json(config['primer'])['dataset_config'])
    data = Path(base['data_dir'])
    record = read_json(data / 'record.json')
    if record['metadata']['license']['id'] != 'cc-by-4.0':
        raise ValueError('Unexpected source license.')
    files = {entry['key']: entry for entry in record['files']}
    names = [f'motorexecution_subject{s}_run{r}.gdf' for s in base['subjects'] for r in config['execution_runs']]
    with ThreadPoolExecutor(max_workers=5) as pool:
        verified = list(pool.map(lambda name: download_file(files[name], data), names))
    write_json(data / 'execution_subset_manifest.json', {'doi': '10.5281/zenodo.834976', 'license': 'CC-BY-4.0', 'files': verified})


if __name__ == '__main__':
    main()
