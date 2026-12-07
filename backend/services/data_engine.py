import io
import math
import numpy as np
import pandas as pd
from scipy import stats


def leer_archivo_a_dataframe(contenido: bytes, nombre_archivo: str) -> pd.DataFrame:
    """Lee un archivo CSV o Excel (.xlsx) y lo convierte a DataFrame de Pandas."""
    nombre_lower = nombre_archivo.lower()

    if nombre_lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(contenido))

    if nombre_lower.endswith(".csv") or nombre_lower.endswith(".txt"):
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                texto = contenido.decode(encoding)
                return pd.read_csv(io.StringIO(texto), sep=None, engine="python")
            except Exception:
                continue
        raise ValueError("No se pudo decodificar el archivo CSV. Verificá que sea UTF-8 o Latin-1.")

    raise ValueError("Formato no soportado. Subí un archivo .csv o .xlsx.")


def _limpiar_valor_json(val):
    """Convierte valores de Pandas/NumPy (NaN, Inf, np.int64) a tipos JSON seguros."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if math.isnan(val) or math.isinf(val):
            return None
        return round(float(val), 4)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if pd.isna(val):
        return None
    return str(val)


def dataframe_a_vista_previa(df: pd.DataFrame, limite: int = 15) -> list[dict]:
    muestra = df.head(limite)
    filas = []
    for _, row in muestra.iterrows():
        filas.append({col: _limpiar_valor_json(row[col]) for col in df.columns})
    return filas


def detectar_outliers_serie(serie: pd.Series, metodo: str = "zscore", umbral: float = 3.0) -> pd.Series:
    """Devuelve una mascara booleana marcando que posiciones de la serie son outliers."""
    mascara = pd.Series(False, index=serie.index)
    validos = serie.dropna()

    if len(validos) < 4:
        return mascara

    if metodo == "iqr":
        q1 = validos.quantile(0.25)
        q3 = validos.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return mascara
        lim_inf = q1 - 1.5 * iqr
        lim_sup = q3 + 1.5 * iqr
        outliers = (validos < lim_inf) | (validos > lim_sup)
        mascara.loc[validos.index] = outliers
        return mascara

    # Por defecto: Z-Score (|Z| > umbral)
    if validos.std(ddof=0) == 0:
        return mascara
    z_scores = np.abs(stats.zscore(validos))
    mascara.loc[validos.index] = z_scores > umbral
    return mascara


def calcular_histograma(serie: pd.Series, bins: int = 8) -> dict:
    """Calcula intervalos y frecuencias para graficar en Chart.js."""
    validos = serie.dropna()
    if len(validos) < 2:
        return {"etiquetas": [], "valores": []}

    conteos, bordes = np.histogram(validos, bins=min(bins, max(2, len(validos.unique()))))
    etiquetas = [f"{bordes[i]:.1f} - {bordes[i + 1]:.1f}" for i in range(len(conteos))]
    return {
        "etiquetas": etiquetas,
        "valores": [int(c) for c in conteos],
    }


def diagnosticar_dataframe(df: pd.DataFrame, nombre_dataset: str = "dataset") -> dict:
    """Genera una auditoria completa de calidad de datos sobre el DataFrame."""
    total_filas = int(len(df))
    total_columnas = int(len(df.columns))
    total_celdas = max(1, total_filas * total_columnas)

    total_nulos = int(df.isna().sum().sum())
    filas_duplicadas = int(df.duplicated().sum())

    columnas_info = []
    columnas_numericas = []
    total_outliers_zscore = 0
    total_outliers_iqr = 0
    celdas_numericas = 0

    for col in df.columns:
        serie = df[col]
        nulos_col = int(serie.isna().sum())
        pct_nulos = round((nulos_col / max(1, total_filas)) * 100, 2)
        es_numerica = bool(pd.api.types.is_numeric_dtype(serie))

        info_col = {
            "nombre": str(col),
            "tipo": "numerica" if es_numerica else "categorica",
            "nulos": nulos_col,
            "porcentaje_nulos": pct_nulos,
            "unicos": int(serie.nunique(dropna=True)),
            "media": None,
            "mediana": None,
            "min": None,
            "max": None,
            "desvio_std": None,
            "outliers_zscore": 0,
            "outliers_iqr": 0,
            "histograma": None,
        }

        if es_numerica:
            columnas_numericas.append(str(col))
            validos = serie.dropna()
            celdas_numericas += len(validos)

            if len(validos) > 0:
                info_col["media"] = _limpiar_valor_json(validos.mean())
                info_col["mediana"] = _limpiar_valor_json(validos.median())
                info_col["min"] = _limpiar_valor_json(validos.min())
                info_col["max"] = _limpiar_valor_json(validos.max())
                info_col["desvio_std"] = _limpiar_valor_json(validos.std())

                out_z = int(detectar_outliers_serie(serie, "zscore", 3.0).sum())
                out_iqr = int(detectar_outliers_serie(serie, "iqr").sum())
                info_col["outliers_zscore"] = out_z
                info_col["outliers_iqr"] = out_iqr
                total_outliers_zscore += out_z
                total_outliers_iqr += out_iqr
                info_col["histograma"] = calcular_histograma(serie)

        columnas_info.append(info_col)

    # Puntaje de calidad (0 a 100): penaliza nulos, duplicados y outliers
    ratio_nulos = total_nulos / total_celdas
    ratio_dup = filas_duplicadas / max(1, total_filas)
    ratio_out = total_outliers_zscore / max(1, celdas_numericas)

    penalizacion = min(45.0, ratio_nulos * 180.0) + min(30.0, ratio_dup * 150.0) + min(25.0, ratio_out * 220.0)
    puntaje_calidad = round(max(0.0, min(100.0, 100.0 - penalizacion)), 1)

    return {
        "dataset": nombre_dataset,
        "resumen": {
            "filas": total_filas,
            "columnas": total_columnas,
            "total_nulos": total_nulos,
            "porcentaje_nulos": round((total_nulos / total_celdas) * 100, 2),
            "filas_duplicadas": filas_duplicadas,
            "outliers_zscore": total_outliers_zscore,
            "outliers_iqr": total_outliers_iqr,
            "puntaje_calidad": puntaje_calidad,
        },
        "columnas_numericas": columnas_numericas,
        "columnas": columnas_info,
        "vista_previa": dataframe_a_vista_previa(df, limite=15),
    }



def limpiar_dataframe(
    df_original: pd.DataFrame,
    eliminar_duplicados: bool = True,
    estrategia_nulos: str = "mediana",
    estrategia_outliers: str = "iqr",
    umbral_zscore: float = 3.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Aplica limpieza configurable en orden estadisticamente correcto:
    1) Duplicados -> 2) Outliers (para que no distorsionen media/mediana) -> 3) Nulos.
    """
    df = df_original.copy()
    filas_inicio = len(df)
    nulos_inicio = int(df.isna().sum().sum())

    # 1. Duplicados
    duplicados_eliminados = 0
    if eliminar_duplicados:
        antes_dup = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        duplicados_eliminados = antes_dup - len(df)

    # 2. Outliers (antes de imputar nulos para no sesgar media/mediana)
    outliers_eliminados = 0
    if estrategia_outliers in ("zscore", "iqr"):
        mascara_fila_outlier = pd.Series(False, index=df.index)
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                out_col = detectar_outliers_serie(df[col], metodo=estrategia_outliers, umbral=umbral_zscore)
                mascara_fila_outlier = mascara_fila_outlier | out_col
        outliers_eliminados = int(mascara_fila_outlier.sum())
        df = df.loc[~mascara_fila_outlier].reset_index(drop=True)

    # 3. Valores nulos
    if estrategia_nulos == "eliminar":
        df = df.dropna().reset_index(drop=True)
    elif estrategia_nulos in ("media", "mediana", "moda"):
        for col in df.columns:
            if df[col].isna().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                if estrategia_nulos == "media":
                    valor = df[col].mean()
                elif estrategia_nulos == "mediana":
                    valor = df[col].median()
                else:
                    modas = df[col].mode(dropna=True)
                    valor = modas.iloc[0] if len(modas) > 0 else df[col].median()
                if not pd.isna(valor):
                    df[col] = df[col].fillna(round(float(valor), 4))
            else:
                modas = df[col].mode(dropna=True)
                if len(modas) > 0:
                    df[col] = df[col].fillna(modas.iloc[0])

    nulos_fin = int(df.isna().sum().sum())
    resumen_cambios = {
        "filas_antes": filas_inicio,
        "filas_despues": int(len(df)),
        "filas_eliminadas_total": filas_inicio - int(len(df)),
        "duplicados_eliminados": duplicados_eliminados,
        "outliers_eliminados": outliers_eliminados,
        "nulos_antes": nulos_inicio,
        "nulos_despues": nulos_fin,
        "nulos_resueltos": max(0, nulos_inicio - nulos_fin),
    }
    return df, resumen_cambios


def dataframe_a_csv_bytes(df: pd.DataFrame) -> bytes:
    """Exporta el DataFrame a CSV UTF-8 con BOM para compatibilidad directa con Excel."""
    csv_texto = df.to_csv(index=False)
    return ("\ufeff" + csv_texto).encode("utf-8")
