"""Archive all reproducibility inputs except large derived matrices and build caches."""

import zipfile
from pathlib import Path

from study import HERE, LOCK, OUT, RESULT, ROOT, SRC, sha, tqdm


def package():
    files = [
        p for p in RESULT.rglob("*") if p.is_file() and not p.name.endswith(".tmp")
    ]
    files += list(LOCK.glob("*.ok")) + list((OUT / "executed").glob("*.ipynb"))
    dst = OUT / "journal_results.zip"
    tmp = dst.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for file in tqdm(sorted(files), desc="Đóng gói kết quả"):
            z.write(file, file.relative_to(OUT))
        for d in (HERE, SRC):
            for file in sorted(d.iterdir()):
                if file.suffix in [".py", ".cpp", ".ipynb", ".zip"]:
                    z.write(file, Path("code") / file.relative_to(ROOT))
        z.write(ROOT / "requirements.txt", "code/requirements.txt")
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(dst)
    print(dst, sha(dst))
