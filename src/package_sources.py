"""Empacota todos os códigos-fonte, notebook, lista de processos e resultados em um arquivo .zip limpo."""

from __future__ import annotations

import zipfile
from pathlib import Path

from config import BASE_DIR, DELIVERABLES_DIR


def package_sources() -> Path:
    out_zip = DELIVERABLES_DIR / "cafe_pdi_fontes.zip"
    include_top = ["README.md", "requirements.txt", "config.py", "LISTA_DE_PROCESSOS.md", "docs/index.html"]
    include_dirs = ["src", "notebooks", "results"]

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in include_top:
            fp = BASE_DIR / fname
            if fp.exists():
                zf.write(fp, arcname=f"cafe_pdi_projeto/{fname}")
        for dname in include_dirs:
            dp = BASE_DIR / dname
            if not dp.exists():
                continue
            for fp in sorted(dp.rglob("*")):
                if fp.is_dir() or "__pycache__" in fp.parts or fp.suffix == ".pyc":
                    continue
                rel = fp.relative_to(BASE_DIR)
                zf.write(fp, arcname=f"cafe_pdi_projeto/{rel.as_posix()}")

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Pacote de fontes salvo em {out_zip} ({size_mb:.2f} MB)")
    return out_zip


if __name__ == "__main__":
    package_sources()
