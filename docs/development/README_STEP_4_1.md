# E1 STEP 4-1 — Episode Loader & Sampler

## Scope
Only new files are added. Existing `OptimalExitEnv`, accounting, rewards, processed data, and manifest remain unchanged.

## Install
Unzip into repository root, preserving paths:
- `src/data/episode_loader.py`
- `tests/test_episode_loader.py`
- `scripts/audit_episode_loader.py`

The code uses existing pandas, NumPy, and the project's parquet engine (`pyarrow` or `fastparquet`).

## Run from PowerShell in project root
```powershell
conda activate optimal-risk-exit
python -m unittest discover -s tests -p test_episode_loader.py -v
python -m unittest discover -s tests -p "test_*.py" -v
python -m scripts.audit_episode_loader
```
Expected test count: 10 new tests, 69 total if prior 59 tests remain unchanged. Real-data audit loads every manifest window; this may take some time. It prints episode counts, within-split overlaps, deterministic samples and PASS.

## Use
```python
from src.data.episode_loader import EpisodeLoader, EpisodeSampler
loader = EpisodeLoader('data/processed/episodes/episode_manifest.csv', 'data/processed/s1')
sampler = EpisodeSampler(loader, split='train', seed=42)
episode_id, frame = sampler.sample()
env = loader.make_env(episode_id, expected_split='train')
```

## Important limitations
- Split is enforced by explicit `expected_split` in `load`/`make_env`. Direct `load(id)` without expected_split is intended for manual diagnostics only; training code must pass `expected_split='train'`.
- This is a loader, **not** a training-ready reset-sampling wrapper. STEP 4-2/4-3 will connect it to vectorized environments and normalization.
- Date ranges of train/validation/test are not automatically asserted disjoint; manifest split definitions are trusted. Inspect audit ranges. Overlapping episodes within a split are reported, not rejected.
- Corporate actions, dividends, adjusted price accounting, and historical transaction tax changes remain unresolved. This step does not silently remove or alter episodes. Do not treat current PnL as validated economic total return.
- Sampled episode probabilities are uniform over manifest rows, not uniform over stock symbols or calendar periods.

## Backup after PASS
```powershell
git add src/data/episode_loader.py tests/test_episode_loader.py scripts/audit_episode_loader.py
git diff --cached --check
git diff --cached --stat
git commit -m "feat: add reproducible split-safe episode loader"
git push origin HEAD
```
