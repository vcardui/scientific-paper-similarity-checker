from analyzer import analyze_papers
from fetcher import DEFAULT_CATEGORIES, gather_papers, get_random_ids_by_category
from visualizer import export_full_report

print("""==={ Identificador de similitud entre textos }===
   Modelo PLN para reconocimiento semántico, comparación de texto 
   y clasificación porcentual de parentesco entre dos o más textos.

[1] Comparar artículos curados relacionados a PLN (4 artículos)
[2] Experimentar aleatoriamente entre dominios (10 campos)
[3] Introduzca manualmente identificadores personalizados de arXiv""")

choice = input("\nSeleccione una opción [1/2/3]: ").strip()

if choice == "2":
    paper_specs = get_random_ids_by_category(DEFAULT_CATEGORIES)
elif choice == "3":
    raw_ids = input("Ingrese IDs de arXiv separados por coma (ej: 1706.03762, 1810.04805): ")
    paper_specs = [(pid.strip(), "") for pid in raw_ids.split(",") if pid.strip()]
else:
    paper_specs = [
        ("1706.03762", "Transformers"),
        ("1810.04805", "BERT"),
        ("2005.14165", "GPT-3"),
        ("1907.11692", "RoBERTa"),
    ]

if len(paper_specs) < 2:
    print("[*] Error: Por favor introduzca al menos 2 IDs de arXiv válidos")
    exit()

papers = gather_papers(paper_specs)
results = analyze_papers(papers)
export_full_report(results, papers, output_dir="outputs")