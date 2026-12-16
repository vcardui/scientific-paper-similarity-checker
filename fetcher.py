import random
import arxiv
import requests
import time
from bs4 import BeautifulSoup

DEFAULT_CATEGORIES = {
    "AI": "cs.AI",
    "Robotics": "cs.RO",
    "Probability": "math.PR",
    "Number Theory": "math.NT",
    "Astrophysics": "astro-ph.GA",
    "Quantum Physics": "quant-ph",
    "Biomolecules": "q-bio.BM",
    "Neuroscience": "q-bio.NC",
    "Medical Physics": "physics.med-ph",
    "Quant Finance": "q-fin.PM",
}


def get_random_ids_by_category(
    categories: dict[str, str] = DEFAULT_CATEGORIES, pool_size: int = 50
) -> list[tuple[str, str]]:
    client = arxiv.Client()
    selected = []

    for domain, cat_code in categories.items():
        search = arxiv.Search(
            query=f"cat:{cat_code}",
            max_results=pool_size,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )
        results = list(client.results(search))
        if results:
            chosen = random.choice(results)
            clean_id = chosen.get_short_id().split("v")[0]
            print(f"[{domain}] Selected {clean_id}: {chosen.title[:55]}...")
            selected.append((clean_id, domain))

    return selected


def get_abstract(arxiv_id: str) -> tuple[str, str]:
    client = arxiv.Client()
    search = arxiv.Search(id_list=[arxiv_id])
    paper = next(client.results(search))
    clean_abstract = paper.summary.replace("\n", " ").strip()
    return paper.title, clean_abstract


def get_conclusion(md_text: str) -> str:
    # Desde '# ... Conclusion' hasta el siguiente '#'
    collecting = False
    conclusion_lines = []

    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            if not collecting and "conclusion" in stripped.lower():
                collecting = True
                continue
            elif collecting:
                break
        elif collecting:
            conclusion_lines.append(stripped)

    return " ".join(conclusion_lines).strip()


def gather_papers(paper_specs: list[tuple[str, str]]) -> list[dict]:
    time.sleep(3.5)

    papers = []
    headers = {"User-Agent": "Mozilla/5.0"}


    for pid, tag in paper_specs:
        print(f"Extrayendo secciones para {pid}...")
        title, abstract = get_abstract(pid)

        md_url = f"https://alphaxiv.org/abs/{pid}.md"
        resp = requests.get(md_url, headers=headers, timeout=15)
        conclusion = get_conclusion(resp.text) if resp.status_code == 200 else ""

        if not conclusion:
            html_url = f"https://ar5iv.labs.arxiv.org/html/{pid}"
            html_resp = requests.get(html_url, headers=headers, timeout=15)
            if html_resp.status_code == 200:
                soup = BeautifulSoup(html_resp.text, "html.parser")
                for sec in soup.find_all("section"):
                    heading = sec.find(["h2", "h3"])
                    if heading and "conclusion" in heading.get_text().lower():
                        conclusion = " ".join(
                            p.get_text() for p in sec.find_all("p")
                        ).strip()
                        break

        papers.append({
            "id": pid,
            "tag": tag,
            "title": title,
            "abstract": abstract,
            "conclusion": conclusion if conclusion else abstract,
        })

    return papers