"""Bounded transport-only prefetch for the approved, unchanged Task008 runner.

Does not convert signals, update shard ledgers, fit models or change the freeze.
Verified files enter the runner's existing checksum-validated raw-file cache.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eeg_decoder.phase2_confirm import verify_freeze_manifest, verify_split_and_manifest_invariants, SUPPLIED_MD5_BY_FILE_ID
from eeg_decoder.stieger import download_figshare_file

def main():
    protocol_path = ROOT/'configs/phase2_007_confirmation_protocol.json'
    verify_freeze_manifest(ROOT/'configs/phase2_007_freeze_manifest.json',protocol_path,repo_root=ROOT,enforce_code_hashes=True)
    protocol = json.loads(protocol_path.read_text())
    cfg = protocol['reserved_cohort_and_manifests']
    split = json.loads((ROOT/cfg['split_config_path']).read_text())
    manifest = json.loads((ROOT/cfg['figshare_manifest_path']).read_text())
    subjects, by_subject = verify_split_and_manifest_invariants(protocol,split,manifest,cohort_mode='reserved_test')
    rows = [r for sid in subjects for r in by_subject[sid]]
    base = ROOT.parent/'fri_006b_nvme/FRI_BCI/phase2_reserved_confirmation_008'
    shards, raw, private = base/'shards_reserved_100hz_9ch',base/'_raw_tmp',base/'_verified_prefetch'
    if not (shards/'shard_manifest.json').is_file():
        raise RuntimeError('Start the explicitly authorized confirmation runner first')
    private.mkdir(exist_ok=True)
    log = (ROOT/'outputs/agent_bridge/008_prefetch_receipts.jsonl').open('a',encoding='utf-8')
    def fetch(row):
        dest = private/row['filename']
        rep = download_figshare_file(row['download_url'],dest,expected_size=int(row['size_bytes']),
                                    expected_md5=str(row.get('computed_md5') or SUPPLIED_MD5_BY_FILE_ID[row['file_id']]).lower())
        target = raw/row['filename']
        # Atomic no-overwrite hard link, separate private temporary directory.
        # Main runner independently revalidates bytes/MD5 before conversion.
        if not (shards/(row['session_key']+'.npz')).exists() and not target.with_name(target.name+'.partial').exists():
            try:
                target.hardlink_to(dest)
            except FileExistsError:
                pass
        dest.unlink()
        return {'session_key':row['session_key'],**rep}
    pending, attempted = {}, set()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        while time.monotonic()-start < 7200:
            for key, future in list(pending.items()):
                if future.done():
                    try:
                        rec = future.result()
                        print('Verified prefetch',key,flush=True)
                    except Exception as exc:
                        rec = {'session_key':key,'error':str(exc)}
                        print('Prefetch failed; original runner retains retries:',key,str(exc),flush=True)
                    log.write(json.dumps(rec)+'\n'); log.flush()
                    del pending[key]
            missing = [r for r in rows if not (shards/(r['session_key']+'.npz')).exists()]
            if not missing and not pending:
                break
            # Leave current and next session to the original sequential runner.
            # At most six future files occupy disk; never replace runner writes.
            if shutil.disk_usage(base).free > 6*1024**3:
                for row in missing[2:8]:
                    key = row['session_key']
                    if len(pending) >= 2:
                        break
                    if key not in attempted and not (raw/row['filename']).exists():
                        attempted.add(key)
                        pending[key] = pool.submit(fetch,row)
            time.sleep(3)
    log.close()

if __name__ == '__main__':
    main()
