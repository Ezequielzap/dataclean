import io
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from services.data_engine import (
    dataframe_a_csv_bytes,
    diagnosticar_dataframe,
    leer_archivo_a_dataframe,
    limpiar_dataframe,
)
from services.demo_datasets import listar_demos, obtener_demo_df
from services.ml_engine import entrenar_regresion_lineal, predecir_valor
from services.session_store import (
    crear_sesion,
    guardar_df_limpio,
    guardar_modelo,
    obtener_sesion,
)

app = FastAPI(
    title="DataClean API",
    description="API de diagnóstico, limpieza configurable de datasets y regresión lineal con Python, Pandas y Scikit-learn.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConfigLimpieza(BaseModel):
    session_id: str
    eliminar_duplicados: bool = True
    estrategia_nulos: Literal["mantener", "eliminar", "media", "mediana", "moda"] = "mediana"
    estrategia_outliers: Literal["mantener", "zscore", "iqr"] = "iqr"
    umbral_zscore: float = Field(default=3.0, ge=1.5, le=5.0)


class ConfigEntrenamiento(BaseModel):
    session_id: str
    target: str
    features: list[str]
    usar_datos_limpios: bool = True


class DatosPrediccion(BaseModel):
    session_id: str
    valores: dict[str, float]


@app.get("/", tags=["Sistema"])
def root():
    return {"app": "DataClean API", "estado": "activo", "documentacion": "/docs"}


@app.get("/health", tags=["Sistema"])
def health_check():
    return {"status": "ok"}


@app.get("/api/demos", tags=["Datasets Demo"])
def obtener_demos():
    return {"demos": listar_demos()}


@app.post("/api/diagnostico/demo/{demo_id}", tags=["Diagnóstico"])
def diagnosticar_demo(demo_id: str):
    df = obtener_demo_df(demo_id)
    if df is None:
        raise HTTPException(status_code=404, detail=f"Dataset demo '{demo_id}' no encontrado")

    nombre = f"{demo_id}.csv"
    session_id = crear_sesion(df, nombre)
    diag = diagnosticar_dataframe(df, nombre_dataset=nombre)
    return {"session_id": session_id, **diag}


@app.post("/api/diagnostico/archivo", tags=["Diagnóstico"])
async def diagnosticar_archivo(archivo: UploadFile = File(...)):
    if not archivo.filename:
        raise HTTPException(status_code=400, detail="Archivo inválido")

    contenido = await archivo.read()
    if len(contenido) == 0:
        raise HTTPException(status_code=400, detail="El archivo está vacío")

    try:
        df = leer_archivo_a_dataframe(contenido, archivo.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    session_id = crear_sesion(df, archivo.filename)
    diag = diagnosticar_dataframe(df, nombre_dataset=archivo.filename)
    return {"session_id": session_id, **diag}


@app.post("/api/limpiar", tags=["Limpieza"])
def limpiar_dataset(config: ConfigLimpieza):
    sesion = obtener_sesion(config.session_id)
    if not sesion:
        raise HTTPException(status_code=404, detail="Sesión expirada o inexistente. Volvé a cargar el dataset.")

    df_original = sesion["df_original"]
    diag_antes = diagnosticar_dataframe(df_original, sesion["nombre_archivo"])

    df_limpio, cambios = limpiar_dataframe(
        df_original,
        eliminar_duplicados=config.eliminar_duplicados,
        estrategia_nulos=config.estrategia_nulos,
        estrategia_outliers=config.estrategia_outliers,
        umbral_zscore=config.umbral_zscore,
    )

    guardar_df_limpio(config.session_id, df_limpio)
    diag_despues = diagnosticar_dataframe(df_limpio, f"limpio_{sesion['nombre_archivo']}")

    mejora_calidad = round(
        diag_despues["resumen"]["puntaje_calidad"] - diag_antes["resumen"]["puntaje_calidad"],
        1,
    )

    return {
        "session_id": config.session_id,
        "cambios": {**cambios, "mejora_calidad": mejora_calidad},
        "antes": diag_antes["resumen"],
        "despues": diag_despues,
    }


@app.get("/api/descargar/{session_id}", tags=["Limpieza"])
def descargar_csv_limpio(session_id: str):
    sesion = obtener_sesion(session_id)
    if not sesion:
        raise HTTPException(status_code=404, detail="Sesión no encontrada.")

    df_objetivo = sesion["df_limpio"] if sesion["df_limpio"] is not None else sesion["df_original"]
    csv_bytes = dataframe_a_csv_bytes(df_objetivo)
    nombre_salida = f"dataclean_limpio_{sesion['nombre_archivo'].rsplit('.', 1)[0]}.csv"

    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{nombre_salida}"'},
    )


@app.post("/api/ml/entrenar", tags=["Machine Learning"])
def entrenar_modelo(config: ConfigEntrenamiento):
    sesion = obtener_sesion(config.session_id)
    if not sesion:
        raise HTTPException(status_code=404, detail="Sesión no encontrada.")

    df = sesion["df_limpio"] if (config.usar_datos_limpios and sesion["df_limpio"] is not None) else sesion["df_original"]

    try:
        modelo, resultado = entrenar_regresion_lineal(df, config.target, config.features)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    guardar_modelo(config.session_id, modelo, config.features, config.target)
    return {"session_id": config.session_id, **resultado}


@app.post("/api/ml/predecir", tags=["Machine Learning"])
def predecir(datos: DatosPrediccion):
    sesion = obtener_sesion(datos.session_id)
    if not sesion or sesion["modelo"] is None:
        raise HTTPException(status_code=400, detail="Primero entrená un modelo para esta sesión.")

    try:
        prediccion = predecir_valor(sesion["modelo"], sesion["features"], datos.valores)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "target": sesion["target"],
        "prediccion": prediccion,
    }
