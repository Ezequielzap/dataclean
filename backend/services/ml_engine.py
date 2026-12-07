import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def entrenar_regresion_lineal(df: pd.DataFrame, target: str, features: list[str]) -> tuple[LinearRegression, dict]:
    """Entrena un modelo de Regresion Lineal Multiple (70% train / 30% test) con Scikit-learn."""
    if target not in df.columns:
        raise ValueError(f"La variable objetivo '{target}' no existe en el dataset.")

    if not features:
        raise ValueError("Debés seleccionar al menos una variable predictora (X).")

    if target in features:
        raise ValueError("La variable objetivo (Y) no puede estar repetida dentro de las variables predictoras (X).")

    columnas_uso = features + [target]
    for col in columnas_uso:
        if col not in df.columns:
            raise ValueError(f"La columna '{col}' no existe en el dataset.")
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"La columna '{col}' debe ser numérica para Regresión Lineal.")

    datos = df[columnas_uso].dropna()
    if len(datos) < 10:
        raise ValueError("Se necesitan al menos 10 filas válidas (sin nulos) para entrenar el modelo.")

    X = datos[features].values
    y = datos[target].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_test, y_pred)))

    coeficientes = [
        {"variable": feat, "coeficiente": round(float(coef), 4)}
        for feat, coef in zip(features, modelo.coef_)
    ]

    comparativa = [
        {
            "indice": idx + 1,
            "real": round(float(real), 2),
            "predicho": round(float(pred), 2),
        }
        for idx, (real, pred) in enumerate(zip(y_test[:25], y_pred[:25]))
    ]

    resultado = {
        "target": target,
        "features": features,
        "filas_entrenamiento": int(len(X_train)),
        "filas_prueba": int(len(X_test)),
        "metricas": {
            "r2": round(r2, 4),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
        },
        "intercepto": round(float(modelo.intercept_), 4),
        "coeficientes": coeficientes,
        "comparativa": comparativa,
    }
    return modelo, resultado


def predecir_valor(modelo: LinearRegression, features: list[str], valores: dict[str, float]) -> float:
    fila = []
    for feat in features:
        if feat not in valores:
            raise ValueError(f"Falta ingresar el valor para '{feat}'.")
        fila.append(float(valores[feat]))

    pred = modelo.predict(np.array([fila]))[0]
    return round(float(pred), 2)
