"""Range le prototype 1 dans son propre dossier (à lancer UNE fois, depuis la racine du projet).

    python organiser_prototype1.py

Ce que fait le script :
  1. crée prototype1/ (avec docs/), prototype2/ et prototype3/ ;
  2. déplace les notebooks etape1 à etape8 et les scripts etape3/etape4 dans prototype1/
     avec « git mv » (Git garde l'historique des fichiers) ;
  3. ajoute en tête de chaque notebook une cellule qui le fait travailler depuis la racine
     du projet : src/, data/mitdb et outputs/ restent trouvés, les sorties sont conservées ;
  4. ajoute la même correction de chemin aux scripts etape3/etape4 ;
  5. met à jour le README.

src/, tests/, main.py, data/ et outputs/ ne bougent pas : ils sont communs aux 3 prototypes.
Si le script s'arrête en cours de route, corrige le problème, fais « git restore --staged . » puis relance-le.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P1 = ROOT / "prototype1"
MARKER = "# --- chemins du projet (ajouté par organiser_prototype1.py) ---"

NOTEBOOK_CELL = [
    MARKER + "\n",
    "# Ce notebook est dans prototype1/ : on travaille depuis la racine du projet,\n",
    "# pour que src/, data/mitdb et outputs/ soient trouvés comme avant.\n",
    "import os\n",
    "import sys\n",
    "from pathlib import Path\n",
    "\n",
    "ROOT = Path.cwd()\n",
    "while not (ROOT / \"src\").is_dir() and ROOT != ROOT.parent:\n",
    "    ROOT = ROOT.parent\n",
    "os.chdir(ROOT)\n",
    "for p in (ROOT, ROOT / \"prototype1\"):\n",
    "    if str(p) not in sys.path:\n",
    "        sys.path.insert(0, str(p))\n",
    "print(\"Dossier de travail :\", ROOT)",
]

SCRIPT_HEADER = (
    MARKER + "\n"
    "import sys as _sys\n"
    "from pathlib import Path as _Path\n"
    "\n"
    "_ROOT = _Path(__file__).resolve().parents[1]   # racine du projet (contient src/)\n"
    "for _p in (_ROOT, _ROOT / \"prototype1\"):\n"
    "    if str(_p) not in _sys.path:\n"
    "        _sys.path.insert(0, str(_p))\n"
    "# ---------------------------------------------------------------------------\n\n"
)

README_STRUCTURE = """## Structure
```
├── main.py              # point d'entrée unique (argparse), commun aux prototypes
├── src/                 # modules Python réutilisables, communs aux prototypes
├── tests/               # tests unitaires (python -m pytest tests)
├── data/mitdb/          # fichiers MIT-BIH (non versionnés)
├── outputs/             # figures et résultats de toutes les étapes (datasets et cache non versionnés)
├── prototype1/          # pipeline supervisé : notebooks etape1 à etape8, scripts etape3/etape4
│   └── docs/            # rapport et présentation du prototype 1
├── prototype2/          # réduction de dimension (PCA, sélection de features)
├── prototype3/          # analyse sans annotations (pics R, clustering, pseudo-labels)
└── requirements.txt
```
Les notebooks se lancent depuis leur dossier (VS Code, kernel `.venv`) : leur première cellule
remet le dossier de travail à la racine du projet.
"""


def run(cmd):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def git_mv(src, dst):
    if dst.exists():
        print(f"  déjà déplacé : {dst.relative_to(ROOT)}")
        return
    if not src.exists():
        print(f"  introuvable, ignoré : {src.relative_to(ROOT)}")
        return
    run(["git", "mv", str(src.relative_to(ROOT)), str(dst.relative_to(ROOT))])


def fix_notebook(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    if any(MARKER in "".join(c.get("source", [])) for c in cells):
        print(f"  déjà corrigé : {path.name}")
        return
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": NOTEBOOK_CELL}
    if any("id" in c for c in cells):
        cell["id"] = "chemins-projet"
    cells.insert(0, cell)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"  cellule de chemins ajoutée : {path.name}")


def fix_script(path):
    text = path.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"  déjà corrigé : {path.name}")
        return
    lines = text.splitlines(keepends=True)
    # insérer juste avant le premier import (après la docstring et les éventuels __future__)
    i = next((k for k, l in enumerate(lines)
              if l.startswith(("import ", "from ")) and "__future__" not in l), 0)
    lines.insert(i, SCRIPT_HEADER)
    path.write_text("".join(lines), encoding="utf-8")
    print(f"  chemins ajoutés : {path.name}")


def fix_readme(path):
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    new = re.sub(r"`(etape\d+_[\w]+\.(?:ipynb|py))`", r"`prototype1/\1`", text)
    new = new.replace("prototype1/prototype1/", "prototype1/")
    new = new.replace("python etape4_segmentation.py --help", "python prototype1/etape4_segmentation.py --help")
    if "## Structure" in new:
        new = re.sub(r"## Structure\n.*?(?=\n## |\Z)", README_STRUCTURE, new, flags=re.S)
    else:
        new = new.rstrip() + "\n\n" + README_STRUCTURE
    if new != text:
        path.write_text(new, encoding="utf-8")
        print("  README mis à jour")


def main():
    if not ((ROOT / "src").is_dir() and (ROOT / "main.py").exists()):
        sys.exit("Lance ce script depuis la racine du projet (là où se trouvent main.py et src/).")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = [l for l in status.splitlines() if not l.endswith("organiser_prototype1.py")]
    if dirty:
        sys.exit("Il reste des modifications non enregistrées (git status). Fais d'abord un commit, puis relance.")

    print("1. Dossiers")
    for d in (P1 / "docs", ROOT / "prototype2", ROOT / "prototype3"):
        d.mkdir(parents=True, exist_ok=True)
    notes = {
        P1 / "docs" / "README.md": "# Documents du prototype 1\n\nRapport et présentation (PDF) du prototype 1.\n",
        ROOT / "prototype2" / "README.md": "# Prototype 2 : réduction de dimension\n\nPCA contre sélection de features (étapes 9 et suivantes).\n",
        ROOT / "prototype3" / "README.md": "# Prototype 3 : analyse sans annotations\n\nDétection des pics R, clustering, pseudo-labels.\n",
    }
    for path, text in notes.items():
        if not path.exists():
            path.write_text(text, encoding="utf-8")
            print(f"  créé : {path.relative_to(ROOT)}")

    print("2. Déplacement des fichiers du prototype 1")
    files = sorted(ROOT.glob("etape*.ipynb")) + [ROOT / "etape3_pretraitement.py", ROOT / "etape4_segmentation.py"]
    for f in files:
        git_mv(f, P1 / f.name)

    print("3. Notebooks")
    for nb in sorted(P1.glob("etape*.ipynb")):
        fix_notebook(nb)

    print("4. Scripts")
    for s in sorted(P1.glob("etape*.py")):
        fix_script(s)

    print("5. README")
    fix_readme(ROOT / "README.md")

    run(["git", "add", "-A", "prototype1", "prototype2", "prototype3", "README.md"])
    print("\nTerminé. Vérifie avec : git status")


if __name__ == "__main__":
    main()
