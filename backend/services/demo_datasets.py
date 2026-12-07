import numpy as np
import pandas as pd


def generar_dataset_salarios() -> pd.DataFrame:
    """Dataset de salarios IT con nulos, duplicados y outliers intencionales."""
    rng = np.random.default_rng(42)
    n = 55

    experiencia = np.round(rng.uniform(0.5, 10.0, n), 1)
    proyectos = np.clip(np.round(experiencia * 2.2 + rng.normal(2, 2.5, n)), 1, 30).astype(int)
    ingles = rng.integers(1, 5, n)  # 1=Basico, 2=Intermedio, 3=Avanzado, 4=Bilingue
    horas = rng.integers(32, 46, n)

    # Relacion lineal real + ruido natural para que la regresion de Scikit-learn tenga sentido
    salario = np.round(
        950 + experiencia * 420 + proyectos * 65 + ingles * 310 + rng.normal(0, 260, n),
        0,
    )

    seniority = np.where(experiencia < 2.5, "Junior", np.where(experiencia < 6, "Semi-Senior", "Senior"))
    modalidad = rng.choice(["Remoto", "Hibrido", "Presencial"], size=n, p=[0.6, 0.3, 0.1])

    df = pd.DataFrame(
        {
            "anios_experiencia": experiencia.astype(float),
            "proyectos_completados": proyectos.astype(float),
            "nivel_ingles": ingles.astype(float),
            "horas_semanales": horas.astype(float),
            "seniority": seniority,
            "modalidad": modalidad,
            "salario_usd": salario.astype(float),
        }
    )

    # Inyectamos valores nulos (NaN) intencionales
    df.loc[[3, 14, 29, 41], "anios_experiencia"] = np.nan
    df.loc[[7, 22, 35], "salario_usd"] = np.nan
    df.loc[[11, 38], "modalidad"] = np.nan
    df.loc[[19, 44], "horas_semanales"] = np.nan

    # Inyectamos outliers extremos (atipicos) intencionales
    df.loc[5, "salario_usd"] = 48500.0
    df.loc[25, "salario_usd"] = 62000.0
    df.loc[48, "anios_experiencia"] = 89.0
    df.loc[31, "horas_semanales"] = 190.0

    # Inyectamos 4 filas duplicadas
    duplicados = df.iloc[[0, 2, 8, 12]].copy()
    df = pd.concat([df, duplicados], ignore_index=True)

    return df


def generar_dataset_ventas() -> pd.DataFrame:
    """Dataset de ventas e-commerce con nulos, duplicados y outliers intencionales."""
    rng = np.random.default_rng(108)
    n = 55

    precio = np.round(rng.uniform(15000, 120000, n), 0)
    cantidad = rng.integers(1, 7, n)
    descuento = rng.choice([0, 5, 10, 15, 20], size=n)
    edad = rng.integers(19, 62, n)
    categoria = rng.choice(["Tecnologia", "Indumentaria", "Hogar", "Deportes"], size=n)

    total = np.round(precio * cantidad * (1 - descuento / 100.0) + rng.normal(0, 4500, n), 0)
    total = np.maximum(total, 5000)

    df = pd.DataFrame(
        {
            "categoria": categoria,
            "precio_unitario": precio.astype(float),
            "cantidad": cantidad.astype(float),
            "descuento_pct": descuento.astype(float),
            "edad_cliente": edad.astype(float),
            "monto_total": total.astype(float),
        }
    )

    # Nulos intencionales
    df.loc[[2, 17, 33], "precio_unitario"] = np.nan
    df.loc[[9, 26, 42, 50], "edad_cliente"] = np.nan
    df.loc[[15, 40], "categoria"] = np.nan

    # Outliers intencionales
    df.loc[6, "monto_total"] = 9850000.0
    df.loc[28, "precio_unitario"] = 2400000.0
    df.loc[45, "edad_cliente"] = 175.0

    # Duplicados intencionales
    duplicados = df.iloc[[1, 4, 10]].copy()
    df = pd.concat([df, duplicados], ignore_index=True)

    return df


DEMO_CATALOG = {
    "salarios_tech": {
        "id": "salarios_tech",
        "nombre": "Salarios Tech (IT)",
        "descripcion": "Dataset de sueldos en tecnologia con experiencia, proyectos, ingles y modalidad (incluye nulos, duplicados y outliers).",
        "target_sugerido": "salario_usd",
        "generador": generar_dataset_salarios,
    },
    "ventas_ecommerce": {
        "id": "ventas_ecommerce",
        "nombre": "Ventas E-Commerce",
        "descripcion": "Ordenes de compra online con precios, cantidades, descuentos y edad de clientes (incluye nulos, duplicados y outliers).",
        "target_sugerido": "monto_total",
        "generador": generar_dataset_ventas,
    },
}


def listar_demos() -> list[dict]:
    return [
        {
            "id": item["id"],
            "nombre": item["nombre"],
            "descripcion": item["descripcion"],
            "target_sugerido": item["target_sugerido"],
        }
        for item in DEMO_CATALOG.values()
    ]


def obtener_demo_df(demo_id: str) -> pd.DataFrame | None:
    item = DEMO_CATALOG.get(demo_id)
    if not item:
        return None
    return item["generador"]()