"""Auditoria automatizada e validação executável completa do projeto PdI Café (Sessão 10).

Executa:
1. Execução real ponta a ponta (via nbclient) dos notebooks `Cafe_PdI_Colab_Demo.ipynb`
   e `cafe_pdi_pipeline_completo.ipynb` sem pular células, registrando tempos, gráficos
   renderizados, saídas ao vivo e exigindo 0 erros.
2. Verificação de integridade de todos os 10 JSONs de resultados em `results/`.
3. Verificação de existência e dimensões válidas de todas as figuras em `results/figures/`
   e de todas as imagens/links locais em `docs/index.html` (GitHub Page).
4. Auditoria de consistência textual contra contagens obsoletas (`13 datasets`, `17 datasets`,
   `8 datasets de classificação`) em README, Lista de Processos, Artigo, Notebooks e GitHub Page.

Salva `results/colab_validation_report.json` e `results/final_audit_report.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import nbformat
from nbclient import NotebookClient
from PIL import Image

from config import BASE_DIR, DELIVERABLES_DIR, FIGURES_DIR, NOTEBOOKS_DIR, RESULTS_DIR

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def validate_single_notebook(nb_path: Path, cwd: Path, timeout_s: int = 360) -> Dict[str, Any]:
    """Executa todas as células de um notebook com nbclient e coleta estatísticas reais."""
    nb = nbformat.read(str(nb_path), as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout_s,
        kernel_name="python3",
        allow_errors=True,
        resources={"metadata": {"path": str(cwd)}},
    )
    t0 = time.perf_counter()
    client.execute()
    elapsed_s = round(time.perf_counter() - t0, 2)

    code_cells = 0
    total_images = 0
    total_tables = 0
    errors: List[Dict[str, Any]] = []
    live_highlights: List[str] = []
    per_cell: List[Dict[str, Any]] = []

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        code_cells += 1
        outs = cell.get("outputs", [])
        imgs = 0
        tbls = 0
        cell_errs = []
        stream_txt = []
        for o in outs:
            otype = o.get("output_type")
            if otype == "error":
                err_rec = {
                    "cell_index": idx,
                    "ename": o.get("ename"),
                    "evalue": o.get("evalue"),
                }
                errors.append(err_rec)
                cell_errs.append(err_rec)
            elif otype in ("display_data", "execute_result"):
                data = o.get("data", {})
                if "image/png" in data:
                    imgs += 1
                if "text/html" in data and "<table" in "".join(data["text/html"]):
                    tbls += 1
            elif otype == "stream":
                txt = "".join(o.get("text", ""))
                stream_txt.append(txt)
                for line in txt.splitlines():
                    if any(k in line for k in ("[AO VIVO", "PyTorch ", "Época ", "Dimensão do vetor", "Datasets catalogados")):
                        live_highlights.append(line.strip())
        total_images += imgs
        total_tables += tbls
        per_cell.append({
            "cell_index": idx,
            "outputs_count": len(outs),
            "images_rendered": imgs,
            "tables_rendered": tbls,
            "errors": cell_errs,
            "stream_preview": " ".join(stream_txt).strip()[:240],
        })

    return {
        "notebook": str(nb_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "total_cells": len(nb.cells),
        "code_cells": code_cells,
        "elapsed_seconds": elapsed_s,
        "images_rendered": total_images,
        "tables_rendered": total_tables,
        "error_count": len(errors),
        "passed": len(errors) == 0,
        "errors": errors,
        "live_highlights": live_highlights,
        "per_cell": per_cell,
    }


def run_notebooks_validation() -> Dict[str, Any]:
    colab_nb = NOTEBOOKS_DIR / "Cafe_PdI_Colab_Demo.ipynb"
    local_nb = NOTEBOOKS_DIR / "cafe_pdi_pipeline_completo.ipynb"

    print(f"[Audit] Executando {colab_nb.name} ponta a ponta (nbclient)...", flush=True)
    colab_res = validate_single_notebook(colab_nb, cwd=NOTEBOOKS_DIR)
    print(
        f"  -> {colab_nb.name}: passed={colab_res['passed']} | {colab_res['code_cells']} code cells | "
        f"{colab_res['images_rendered']} imgs | {colab_res['tables_rendered']} tables | "
        f"{colab_res['error_count']} errors | {colab_res['elapsed_seconds']}s",
        flush=True,
    )

    print(f"[Audit] Executando {local_nb.name} ponta a ponta (nbclient)...", flush=True)
    local_res = validate_single_notebook(local_nb, cwd=NOTEBOOKS_DIR)
    print(
        f"  -> {local_nb.name}: passed={local_res['passed']} | {local_res['code_cells']} code cells | "
        f"{local_res['images_rendered']} imgs | {local_res['tables_rendered']} tables | "
        f"{local_res['error_count']} errors | {local_res['elapsed_seconds']}s",
        flush=True,
    )

    # Garante sincronia exata entre deliverables/Cafe_PdI_Colab_Demo.ipynb e notebooks/Cafe_PdI_Colab_Demo.ipynb
    deliv_nb = DELIVERABLES_DIR / "Cafe_PdI_Colab_Demo.ipynb"
    notebooks_identical = (
        deliv_nb.exists()
        and colab_nb.read_bytes() == deliv_nb.read_bytes()
    )

    report = {
        "validated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "all_passed": colab_res["passed"] and local_res["passed"] and notebooks_identical,
        "colab_deliverable_copy_synced": notebooks_identical,
        "colab_demo": colab_res,
        "local_pipeline": local_res,
    }
    out_p = RESULTS_DIR / "colab_validation_report.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Audit] Relatório de validação salvo em {out_p}", flush=True)
    return report


def run_consistency_audit(skip_notebooks: bool = False) -> Dict[str, Any]:
    issues: List[str] = []

    # 1. Validação dos JSONs principais
    expected_jsons = [
        "catalog_datasets.json",
        "classification_results.json",
        "classification_refined.json",
        "cross_dataset_results.json",
        "interpretability_results.json",
        "detection_results.json",
        "segmentation_results.json",
        "segmentation_refined.json",
        "onnx_edge_benchmark.json",
        "onnx_ptq_static_ablation.json",
        "refinement_plan.json",
    ]
    json_status: Dict[str, Any] = {}
    for jname in expected_jsons:
        jp = RESULTS_DIR / jname
        if not jp.exists():
            issues.append(f"JSON ausente: results/{jname}")
            json_status[jname] = {"exists": False}
            continue
        try:
            parsed = json.loads(jp.read_text(encoding="utf-8"))
            json_status[jname] = {"exists": True, "size_bytes": jp.stat().st_size, "top_keys": len(parsed)}
        except Exception as exc:
            issues.append(f"JSON inválido em results/{jname}: {exc}")
            json_status[jname] = {"exists": True, "error": str(exc)}

    # 2. Validação de todas as figuras em results/figures/
    fig_files = sorted(FIGURES_DIR.glob("*.png"))
    fig_report = []
    for fp in fig_files:
        try:
            with Image.open(fp) as im:
                w, h = im.size
            if w < 200 or h < 100:
                issues.append(f"Figura muito pequena: {fp.name} ({w}x{h})")
            fig_report.append({"name": fp.name, "width": w, "height": h, "size_kb": round(fp.stat().st_size / 1024, 1)})
        except Exception as exc:
            issues.append(f"Figura corrompida {fp.name}: {exc}")

    # 3. Validação da GitHub Page (docs/index.html + assets locais)
    docs_dir = BASE_DIR / "docs"
    index_p = docs_dir / "index.html"
    docs_audit: Dict[str, Any] = {"index_exists": index_p.exists()}
    if index_p.exists():
        html = index_p.read_text(encoding="utf-8")
        nojekyll = (docs_dir / ".nojekyll").exists()
        if not nojekyll:
            issues.append("Arquivo docs/.nojekyll ausente")
        srcs = re.findall(r"""(?:src|href|data-full)=["']([^"']+)["']""", html)
        local_refs = [s for s in srcs if not s.startswith(("http://", "https://", "#", "mailto:", "javascript:", "data:"))]
        missing_local = []
        for ref in sorted(set(local_refs)):
            clean_ref = ref.split("?")[0].split("#")[0]
            if not (docs_dir / clean_ref).exists():
                missing_local.append(clean_ref)
                issues.append(f"Asset local quebrado em docs/index.html: {clean_ref}")
        docs_figs = sorted((docs_dir / "figures").glob("*.png")) if (docs_dir / "figures").exists() else []
        docs_thumbs = sorted((docs_dir / "figures" / "thumbs").glob("*.webp")) if (docs_dir / "figures" / "thumbs").exists() else []
        if len(docs_figs) < len(fig_files):
            issues.append(f"docs/figures tem {len(docs_figs)} PNGs, mas results/figures tem {len(fig_files)}")
        docs_audit.update({
            "size_kb": round(index_p.stat().st_size / 1024, 1),
            "nojekyll_exists": nojekyll,
            "local_refs_checked": len(set(local_refs)),
            "missing_local_refs": missing_local,
            "docs_png_count": len(docs_figs),
            "docs_webp_thumb_count": len(docs_thumbs),
        })
    else:
        issues.append("docs/index.html não encontrado")

    # 4. Auditoria de contagens obsoletas nos entregáveis textuais
    stale_patterns = [
        (r"\b13\s+datasets?\b", "referência obsoleta '13 datasets'"),
        (r"\b17\s+(?:datasets?|bases?)\b", "referência obsoleta '17 datasets'"),
        (r"\b8\s+datasets?\s+de\s+classifica", "referência obsoleta '8 datasets de classificação'"),
    ]
    text_files = [
        BASE_DIR / "README.md",
        BASE_DIR / "LISTA_DE_PROCESSOS.md",
        DELIVERABLES_DIR / "Artigo_Visao_Computacional_Cafe_PdI.md",
        DELIVERABLES_DIR / "Lista_de_Processos_Cafe_PdI.md",
        NOTEBOOKS_DIR / "Cafe_PdI_Colab_Demo.ipynb",
        NOTEBOOKS_DIR / "cafe_pdi_pipeline_completo.ipynb",
        docs_dir / "index.html",
    ]
    stale_hits: Dict[str, List[str]] = {}
    for tf in text_files:
        if not tf.exists():
            continue
        txt = tf.read_text(encoding="utf-8", errors="ignore")
        rel = str(tf.relative_to(BASE_DIR)).replace("\\", "/")
        for pat, desc in stale_patterns:
            if re.search(pat, txt, re.I):
                stale_hits.setdefault(rel, []).append(desc)
                issues.append(f"{rel}: {desc}")

    # 5. Entregáveis binários esperados
    deliv_check = {}
    for df in [
        "Artigo_Visao_Computacional_Cafe_PdI.docx",
        "Artigo_Visao_Computacional_Cafe_PdI.md",
        "Apresentacao_Visao_Computacional_Cafe_PdI.pptx",
        "Cafe_PdI_Colab_Demo.ipynb",
        "Lista_de_Processos_Cafe_PdI.md",
        "cafe_pdi_fontes.zip",
    ]:
        p = DELIVERABLES_DIR / df
        exists = p.exists() and p.stat().st_size > 1000
        deliv_check[df] = {"exists": exists, "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0}
        if not exists:
            issues.append(f"Entregável ausente ou vazio: deliverables/{df}")

    # 6. Validação executável dos notebooks (ou reutiliza relatório recente se --skip-notebooks)
    nb_report_p = RESULTS_DIR / "colab_validation_report.json"
    if not skip_notebooks:
        nb_report = run_notebooks_validation()
    elif nb_report_p.exists():
        nb_report = json.loads(nb_report_p.read_text(encoding="utf-8"))
    else:
        nb_report = {"all_passed": False, "note": "not run"}
        issues.append("Validação dos notebooks não foi executada")

    if not nb_report.get("all_passed"):
        issues.append("Validação executável dos notebooks reportou falha ou dessincronia")

    audit = {
        "audited_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "passed": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
        "json_files_count": len(json_status),
        "figures_count": len(fig_report),
        "docs_audit": docs_audit,
        "deliverables": deliv_check,
        "stale_text_hits": stale_hits,
        "notebooks_validation_summary": {
            "all_passed": nb_report.get("all_passed", False),
            "colab_elapsed_s": nb_report.get("colab_demo", {}).get("elapsed_seconds"),
            "colab_code_cells": nb_report.get("colab_demo", {}).get("code_cells"),
            "colab_images": nb_report.get("colab_demo", {}).get("images_rendered"),
            "colab_tables": nb_report.get("colab_demo", {}).get("tables_rendered"),
            "colab_errors": nb_report.get("colab_demo", {}).get("error_count"),
            "local_elapsed_s": nb_report.get("local_pipeline", {}).get("elapsed_seconds"),
            "local_images": nb_report.get("local_pipeline", {}).get("images_rendered"),
            "local_errors": nb_report.get("local_pipeline", {}).get("error_count"),
        },
    }
    out_p = RESULTS_DIR / "final_audit_report.json"
    out_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Audit] Auditoria final salva em {out_p} | passed={audit['passed']} | issues={len(issues)}", flush=True)
    for iss in issues:
        print(f"  [ISSUE] {iss}", flush=True)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoria completa e validação dos notebooks (Sessão 10).")
    parser.add_argument("--notebooks-only", action="store_true", help="Executa apenas a validação dos notebooks.")
    parser.add_argument("--skip-notebooks", action="store_true", help="Audita arquivos reutilizando colab_validation_report.json.")
    args = parser.parse_args()

    if args.notebooks_only:
        rep = run_notebooks_validation()
        raise SystemExit(0 if rep["all_passed"] else 1)

    res = run_consistency_audit(skip_notebooks=args.skip_notebooks)
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
