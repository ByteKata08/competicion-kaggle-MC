"""Genera las particiones train, test público y test privado para Kaggle (Fase 4).

Divide `data/survey_preprocessed.csv` en tres bloques (~60% train, ~20% test público,
~20% test privado) mediante partición estratificada agrupada por vector de características
para evitar cualquier fuga de información por duplicados entre particiones.

Salidas generadas:
- `data/kaggle/train.csv`: conjunto de entrenamiento con la etiqueta `treatment`.
- `data/kaggle/test.csv`: conjunto de test (público + privado mezclados y barajados)
  con columna `id` y sin etiqueta.
- `data/kaggle/sample_submission.csv`: plantilla de envío (`id,treatment`).
- `data/private/solution.csv`: soluciones reales (`id,treatment,Usage`) para evaluación
  privada en Kaggle (ignorado en `.gitignore` para no publicarse).
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

SEED = 42
TARGET_COLUMN = "treatment"
RATIOS = {"train": 0.60, "public": 0.20, "private": 0.20}

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "data" / "survey_preprocessed.csv"
KAGGLE_DIR = BASE_DIR / "data" / "kaggle"
PRIVATE_DIR = BASE_DIR / "data" / "private"


def comprobar_fugas_previas(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Comprueba nulos, correlaciones sospechosas con la etiqueta y duplicados."""
    nulos = int(df.isna().sum().sum())
    exact_dups = int(df.duplicated().sum())
    feat_dups = int(df.duplicated(subset=feature_cols).sum())
    max_corr = float(
        df[feature_cols]
        .corrwith(df[TARGET_COLUMN])
        .abs()
        .max()
    )

    print("=== Comprobación previa de datos ===")
    print(f"Filas totales: {len(df)} | Columnas: {len(df.columns)}")
    print(f"Valores nulos totales: {nulos}")
    print(f"Correlación absoluta máxima feature-objetivo: {max_corr:.4f}")
    print(f"Filas duplicadas exactas (todas las columnas): {exact_dups}")
    print(f"Filas con vector de características duplicado: {feat_dups}")

    if nulos > 0:
        raise ValueError(f"El dataset contiene {nulos} valores nulos.")
    if max_corr > 0.90:
        raise ValueError(
            f"Posible fuga directa de etiqueta: correlación máxima = {max_corr:.4f}"
        )


def particion_estratificada_agrupada(
    df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Asigna grupos de características idénticas a train/public/private (~60/20/20)
    manteniendo la proporción de clases y evitando duplicados entre particiones.
    """
    rng = np.random.default_rng(seed)

    # Agrupar por vector de características para que filas idénticas queden juntas
    grouped = df.groupby(feature_cols, sort=False)
    groups = []
    for _, grp in grouped:
        n_rows = len(grp)
        n_pos = int((grp[TARGET_COLUMN] == 1).sum())
        n_neg = n_rows - n_pos
        groups.append((grp, n_rows, n_pos, n_neg))

    # Barajar los grupos con semilla fija y procesarlos por tamaño descendente
    # dentro de un orden aleatorio para facilitar el ajuste exacto de proporciones
    perm = rng.permutation(len(groups))
    groups = [groups[i] for i in perm]
    groups.sort(key=lambda item: item[1], reverse=True)

    total_pos = int((df[TARGET_COLUMN] == 1).sum())
    total_neg = len(df) - total_pos

    target_pos = {k: total_pos * r for k, r in RATIOS.items()}
    target_neg = {k: total_neg * r for k, r in RATIOS.items()}

    cur_pos = {k: 0 for k in RATIOS}
    cur_neg = {k: 0 for k in RATIOS}
    buckets: dict[str, list[pd.DataFrame]] = {k: [] for k in RATIOS}

    for grp, _, n_pos, n_neg in groups:
        # Elegir la partición con mayor déficit relativo de positivos y negativos
        best_split = max(
            RATIOS.keys(),
            key=lambda k: (
                (target_pos[k] - cur_pos[k]) / max(target_pos[k], 1.0)
                + (target_neg[k] - cur_neg[k]) / max(target_neg[k], 1.0)
            ),
        )
        buckets[best_split].append(grp)
        cur_pos[best_split] += n_pos
        cur_neg[best_split] += n_neg

    splits = {
        k: pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed + idx)
        .reset_index(drop=True)
        for idx, (k, parts) in enumerate(buckets.items())
    }
    return splits


def verificar_particiones(
    splits: dict[str, pd.DataFrame],
    feature_cols: list[str],
    test_df: pd.DataFrame,
    solution_df: pd.DataFrame,
) -> None:
    """Verifica ausencia de fuga entre particiones, distribuciones y formato Kaggle."""
    sets_por_bloque = {
        k: set(map(tuple, v[feature_cols].to_numpy())) for k, v in splits.items()
    }
    pares = [("train", "public"), ("train", "private"), ("public", "private")]
    for a, b in pares:
        solape = len(sets_por_bloque[a] & sets_por_bloque[b])
        if solape != 0:
            raise AssertionError(
                f"Fuga detectada: {solape} patrones duplicados entre {a} y {b}."
            )

    if TARGET_COLUMN in test_df.columns:
        raise AssertionError("La columna objetivo está presente en test.csv.")

    if not test_df["id"].equals(solution_df["id"]):
        raise AssertionError("Los IDs de test.csv y solution.csv no coinciden.")

    # Comprobar que el ID no guarda correlación informativa con la etiqueta ni con Usage
    corr_id_target = abs(float(solution_df["id"].corr(solution_df[TARGET_COLUMN])))
    usage_num = (solution_df["Usage"] == "Private").astype(int)
    corr_id_usage = abs(float(solution_df["id"].corr(usage_num)))

    print("\n=== Resumen de particiones (semilla =", SEED, ") ===")
    total = sum(len(v) for v in splits.values())
    for nombre in ["train", "public", "private"]:
        sub = splits[nombre]
        n = len(sub)
        pct = 100.0 * n / total
        c0 = int((sub[TARGET_COLUMN] == 0).sum())
        c1 = int((sub[TARGET_COLUMN] == 1).sum())
        p1 = 100.0 * c1 / n
        print(
            f"{nombre:8s}: {n:4d} filas ({pct:5.2f}%) | "
            f"clase 0: {c0:3d} ({100 - p1:5.2f}%) | "
            f"clase 1: {c1:3d} ({p1:5.2f}%)"
        )

    print("\n=== Comprobaciones antifuga ===")
    print("Solapamiento de características entre train/public/private: 0")
    print(f"Correlación |id vs treatment| en test: {corr_id_target:.4f}")
    print(f"Correlación |id vs Usage| en test:     {corr_id_usage:.4f}")


def main() -> None:
    """Punto de entrada del script."""
    if not INPUT_PATH.is_file():
        print(f"Error: no se encontró '{INPUT_PATH}'.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(INPUT_PATH)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    comprobar_fugas_previas(df, feature_cols)
    splits = particion_estratificada_agrupada(df, feature_cols, seed=SEED)

    # Preparar test combinado (público + privado) barajado para ocultar Usage e ID
    public_tagged = splits["public"].assign(Usage="Public")
    private_tagged = splits["private"].assign(Usage="Private")
    combined_test = (
        pd.concat([public_tagged, private_tagged], ignore_index=True)
        .sample(frac=1.0, random_state=SEED + 100)
        .reset_index(drop=True)
    )
    combined_test.insert(0, "id", np.arange(len(combined_test), dtype=int))

    train_df = splits["train"]
    test_df = combined_test[["id"] + feature_cols]
    sample_sub_df = pd.DataFrame(
        {"id": combined_test["id"], TARGET_COLUMN: np.zeros(len(combined_test), dtype=int)}
    )
    solution_df = combined_test[["id", TARGET_COLUMN, "Usage"]]

    verificar_particiones(splits, feature_cols, test_df, solution_df)

    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(KAGGLE_DIR / "train.csv", index=False)
    test_df.to_csv(KAGGLE_DIR / "test.csv", index=False)
    sample_sub_df.to_csv(KAGGLE_DIR / "sample_submission.csv", index=False)
    solution_df.to_csv(PRIVATE_DIR / "solution.csv", index=False)

    print("\nArchivos generados:")
    print(f"  - {KAGGLE_DIR / 'train.csv'}")
    print(f"  - {KAGGLE_DIR / 'test.csv'}")
    print(f"  - {KAGGLE_DIR / 'sample_submission.csv'}")
    print(f"  - {PRIVATE_DIR / 'solution.csv'} (NO PUBLICAR)")


if __name__ == "__main__":
    main()
