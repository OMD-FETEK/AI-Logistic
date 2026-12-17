import zipfile

from protocol import EXE, LOCK, OUT, RESULT, ROOT, sha, source_files, tqdm


def package(tag):
    if tag == "tables":
        files = [
            p
            for p in RESULT.iterdir()
            if p.is_file()
            and p.name.startswith(
                ("E", "environment", "budget", "references", "dev_choices")
            )
            and "scores_" not in p.name
            and not (p.name.startswith("E5_scale_") and p.suffix == ".gz")
            and not p.name.endswith(".tmp")
        ]
    else:
        files = [
            p for p in RESULT.rglob("*") if p.is_file() and not p.name.endswith(".tmp")
        ]
    if tag == "tables":
        for folder in ("figures", "tables"):
            files.extend(p for p in (RESULT / folder).rglob("*") if p.is_file())
    files += list(LOCK.glob("*")) + list(EXE.glob("*.ipynb"))
    dst = OUT / ("e1_e9_" + tag + ".zip")
    tmp = dst.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in tqdm(sorted(files), desc="Archive " + tag):
            z.write(p, p.relative_to(OUT))
        for p in source_files():
            z.write(p, "code/" + str(p.relative_to(ROOT)))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(dst)
    digest = sha(dst)
    dst.with_suffix(".sha256").write_text(digest + "  " + dst.name + "\n")
    print(dst, digest, flush=True)
