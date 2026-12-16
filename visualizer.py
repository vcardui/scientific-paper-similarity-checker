import os
import matplotlib
matplotlib.use("Agg")
# Renders plots directly to image files in memory rather than opening a graphical user interface (GUI) windo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

def _save_dual_format(fig: plt.Figure, base_path: str) -> None:
    # Salvar en PNG (300 DPI) y en PDF (LaTeX)
    fig.savefig(f"{base_path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{base_path}.pdf", bbox_inches="tight")
    plt.close(fig)


def print_reference_table(papers: list[dict]) -> None:
    print("\n--- Paper Reference Key ---")
    for p in papers:
        tag = f"[{p['tag']}] " if p.get("tag") else ""
        print(f"  {p['id']:<12} | {tag}{p['title']}")


def export_similarity_matrix(matrix: np.ndarray, papers: list[dict], base_path: str, mask_upper: bool = True, palette: str = "mako_r",) -> pd.DataFrame:
    ids = [p["id"] for p in papers]
    df = pd.DataFrame(matrix, index=ids, columns=ids)

    print_reference_table(papers)
    print("\n--- Matriz de similitud final ---")
    print(df.round(3))

    sns.set_theme(style="white", font="serif")
    n = len(papers)
    fig_size = (9, 8) if n > 6 else (6.5, 5.5)
    annot_size = 8.5 if n > 6 else 10.5
    mask = np.triu(np.ones_like(df, dtype=bool), k=1) if mask_upper else None

    fig, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(
        df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=palette,
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": annot_size, "weight": "medium"},
        cbar_kws={"shrink": 0.78, "label": "Similaridad por coseno", "pad": 0.03},
        ax=ax,
    )
    ax.set_title("Matriz de similitud semántica por pares", fontsize=13, fontweight="bold", pad=16)
    ax.set_xlabel("ID del artículo de arXiv", fontsize=10, labelpad=10)
    ax.set_ylabel("ID del artículo de arXiv", fontsize=10, labelpad=10)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)

    plt.tight_layout()
    _save_dual_format(fig, base_path)
    return df


def export_section_scatter(sim_abstracts: np.ndarray, sim_conclusions: np.ndarray, papers: list[dict], base_path: str,) -> None:
    # Similitud de resúmenes por pares (abstract) vs similitud entre conclusión y = x
    n = len(papers)
    iu = np.triu_indices(n, k=1)  # Unique off-diagonal pairs only
    x_vals = sim_abstracts[iu]
    y_vals = sim_conclusions[iu]

    sns.set_theme(style="whitegrid", font="serif")
    fig, ax = plt.subplots(figsize=(6.5, 6))

    # Línea de referencia diagonal (y = x)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Equal Alignment (y = x)")
    ax.scatter(x_vals, y_vals, color="#2a788e", edgecolor="white", s=70, alpha=0.85, zorder=3)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Alineación por pares Resumen vs. Conclusión", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Similitud del coseno del resumen", fontsize=10)
    ax.set_ylabel("Conclusión Similitud del coseno", fontsize=10)
    ax.legend(frameon=True, loc="upper left")
    sns.despine()

    plt.tight_layout()
    _save_dual_format(fig, base_path)


def export_pca_map( abstract_embeddings: np.ndarray, conclusion_embeddings: np.ndarray, papers: list[dict], base_path: str,) -> None:
    # Proyecta embeddings de 384D (dimensiones) a 2D (x/y) por PCA (Principal Component Analysis) y señala flechas que describen la relación
    # resumen (abstract) -> conclusión

    combined = np.vstack([abstract_embeddings, conclusion_embeddings])
    pca = PCA(n_components=2)
    coords = pca.fit_transform(combined)
    var_ratio = pca.explained_variance_ratio_ * 100

    n = len(papers)
    abs_xy = coords[:n]
    conc_xy = coords[n:]

    sns.set_theme(style="whitegrid", font="serif")
    fig, ax = plt.subplots(figsize=(8, 6.5))

    ax.scatter(abs_xy[:, 0], abs_xy[:, 1], color="#1f4e79", s=75, label="Abstract", zorder=4)
    ax.scatter(conc_xy[:, 0], conc_xy[:, 1], color="#d95f02", marker="^", s=75, label="Conclusion", zorder=4)

    for i, p in enumerate(papers):
        # Flecha que muestra la relación semántica entre el resumen y la conclusión.
        ax.annotate(
            "",
            xy=(conc_xy[i, 0], conc_xy[i, 1]),
            xytext=(abs_xy[i, 0], abs_xy[i, 1]),
            arrowprops=dict(arrowstyle="->", color="gray", lw=1.0, alpha=0.7),
            zorder=3,
        )
        label = p["tag"] if p.get("tag") else p["id"]
        ax.text(abs_xy[i, 0], abs_xy[i, 1] + 0.015, label, fontsize=8.5, ha="center", fontweight="medium")

    ax.set_title("2D Semantic Space (PCA) & Section Drift", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}% variance)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}% variance)", fontsize=10)
    ax.legend(frameon=True)
    sns.despine()

    plt.tight_layout()
    _save_dual_format(fig, base_path)


def export_full_report(results: dict[str, np.ndarray], papers: list[dict], output_dir: str = "outputs",) -> None:
    os.makedirs(output_dir, exist_ok=True)

    export_similarity_matrix(
        results["avg_similarity"], papers, os.path.join(output_dir, "similarity_matrix")
    )
    export_section_scatter(
        results["sim_abstracts"], results["sim_conclusions"], papers, os.path.join(output_dir, "section_scatter")
    )
    export_pca_map(
        results["abstract_embeddings"], results["conclusion_embeddings"], papers, os.path.join(output_dir, "semantic_map_pca")
    )

    print(f"\nTodas las figuras analíticas (.png + .pdf) han sido salvadas en: ./{output_dir}/")