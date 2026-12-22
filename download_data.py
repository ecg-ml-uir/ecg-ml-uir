"""Téléchargement reproductible des bases publiques PhysioNet (version 1.0.0).

Données brutes non versionnées. MIT-BIH : 44 ECG hors pacemakers.
INCART : 75 ECG. Vérification HTTP et écriture atomique.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import requests

BASES = ("mitdb", "incartdb")
PACED = {"102", "104", "107", "217"}


def fetch(url, path):
    if path.exists() and path.stat().st_size > 0:
        return
    error = None
    for attempt in range(3):
        temp = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(url, timeout=(15, 120), stream=True) as response:
                response.raise_for_status()
                with temp.open("wb") as f:
                    for chunk in response.iter_content(1024*1024):
                        f.write(chunk)
            if not temp.stat().st_size:
                raise ValueError("fichier vide")
            temp.replace(path)
            return
        except (requests.RequestException, OSError, ValueError) as exc:
            error = exc
            temp.unlink(missing_ok=True)
            time.sleep(attempt + 1)
    raise RuntimeError(f"Échec du téléchargement {url}: {error}")


def download(db, root, jobs):
    folder = Path(root)/db
    folder.mkdir(parents=True, exist_ok=True)
    url=f"https://physionet.org/files/{db}/1.0.0/"
    fetch(url+"RECORDS",folder/"RECORDS")
    records=(folder/"RECORDS").read_text().split()
    if db=="mitdb":
        records=[r for r in records if r not in PACED]
    files=[r+"."+e for r in records for e in ("hea","atr","dat")]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda name: fetch(url+name,folder/name),files))
    print(f"{db}: {len(records)} enregistrements, {len(files)} fichiers dans {folder}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", nargs="+", choices=BASES, default=list(BASES))
    p.add_argument("--data-dir",default="data")
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    for db in a.db:
        download(db,a.data_dir,a.jobs)
