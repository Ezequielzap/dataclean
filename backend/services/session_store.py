from collections import OrderedDict
from uuid import uuid4
import pandas as pd

MAX_SESIONES = 20
_SESIONES: OrderedDict[str, dict] = OrderedDict()


def crear_sesion(df: pd.DataFrame, nombre_archivo: str) -> str:
    """Guarda el DataFrame original en memoria y devuelve un session_id unico."""
    session_id = uuid4().hex[:12]
    _SESIONES[session_id] = {
        "nombre_archivo": nombre_archivo,
        "df_original": df.copy(),
        "df_limpio": None,
        "modelo": None,
        "features": [],
        "target": None,
    }
    if len(_SESIONES) > MAX_SESIONES:
        _SESIONES.popitem(last=False)
    return session_id


def obtener_sesion(session_id: str) -> dict | None:
    return _SESIONES.get(session_id)


def guardar_df_limpio(session_id: str, df_limpio: pd.DataFrame) -> None:
    sesion = _SESIONES.get(session_id)
    if sesion is not None:
        sesion["df_limpio"] = df_limpio.copy()
        sesion["modelo"] = None


def guardar_modelo(session_id: str, modelo, features: list[str], target: str) -> None:
    sesion = _SESIONES.get(session_id)
    if sesion is not None:
        sesion["modelo"] = modelo
        sesion["features"] = features
        sesion["target"] = target
