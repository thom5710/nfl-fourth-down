"""Download nflverse play-by-play files (one parquet per season) into data/raw.

Usage: python python/pull_data.py [--force]
--force re-downloads files that already exist (use it to pick up new weeks).
"""
import sys
import urllib.request

from config import PBP_URL, RAW_DIR, TRAIN_SEASONS, EVAL_SEASONS


def pull(season: int, force: bool = False) -> None:
    dest = RAW_DIR / f"play_by_play_{season}.parquet"
    if dest.exists() and not force:
        print(f"{season}: already have {dest.name}")
        return
    url = PBP_URL.format(season=season)
    print(f"{season}: downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"{season}: {dest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    force = "--force" in sys.argv
    for season in sorted(set(TRAIN_SEASONS) | set(EVAL_SEASONS)):
        # The current season changes every week, so always refresh it.
        pull(season, force=force or season == max(EVAL_SEASONS))
