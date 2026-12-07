from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_flujo_completo_diagnostico_limpieza_y_ml():
    # 1. Diagnostico sobre dataset demo
    resp_diag = client.post("/api/diagnostico/demo/salarios_tech")
    assert resp_diag.status_code == 200
    data_diag = resp_diag.json()
    session_id = data_diag["session_id"]
    assert data_diag["resumen"]["total_nulos"] > 0
    assert data_diag["resumen"]["filas_duplicadas"] > 0
    assert data_diag["resumen"]["outliers_iqr"] > 0

    # 2. Limpieza configurable
    resp_limp = client.post(
        "/api/limpiar",
        json={
            "session_id": session_id,
            "eliminar_duplicados": True,
            "estrategia_nulos": "mediana",
            "estrategia_outliers": "iqr",
        },
    )
    assert resp_limp.status_code == 200
    data_limp = resp_limp.json()
    assert data_limp["despues"]["resumen"]["total_nulos"] == 0
    assert data_limp["despues"]["resumen"]["filas_duplicadas"] == 0
    assert data_limp["despues"]["resumen"]["puntaje_calidad"] > data_diag["resumen"]["puntaje_calidad"]

    # 3. Descarga de CSV limpio
    resp_csv = client.get(f"/api/descargar/{session_id}")
    assert resp_csv.status_code == 200
    assert "text/csv" in resp_csv.headers["content-type"]

    # 4. Entrenamiento de Regresion Lineal
    resp_ml = client.post(
        "/api/ml/entrenar",
        json={
            "session_id": session_id,
            "target": "salario_usd",
            "features": ["anios_experiencia", "proyectos_completados", "nivel_ingles"],
            "usar_datos_limpios": True,
        },
    )
    assert resp_ml.status_code == 200
    assert resp_ml.json()["metricas"]["r2"] > 0.7

    # 5. Prediccion en vivo
    resp_pred = client.post(
        "/api/ml/predecir",
        json={
            "session_id": session_id,
            "valores": {
                "anios_experiencia": 3.0,
                "proyectos_completados": 8.0,
                "nivel_ingles": 3.0,
            },
        },
    )
    assert resp_pred.status_code == 200
    assert resp_pred.json()["prediccion"] > 1000



def test_subida_csv_punto_y_coma_y_limpieza():
    csv_sucio = (
        "producto;precio;cantidad\n"
        "Mouse;15000;2\n"
        "Mouse;15000;2\n"
        "Teclado;;3\n"
        "Monitor;220000;1\n"
        "Auricular;35000;4\n"
        "Pad;9000;5\n"
    ).encode("utf-8")

    resp = client.post(
        "/api/diagnostico/archivo",
        files={"archivo": ("prueba.csv", csv_sucio, "text/csv")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["resumen"]["filas"] == 6
    assert body["resumen"]["filas_duplicadas"] == 1
    assert body["resumen"]["total_nulos"] == 1


def test_errores_formato_y_sesion_invalida():
    resp_bad_ext = client.post(
        "/api/diagnostico/archivo",
        files={"archivo": ("notas.pdf", b"contenido falso", "application/pdf")},
    )
    assert resp_bad_ext.status_code == 400

    resp_bad_sid = client.post(
        "/api/limpiar",
        json={"session_id": "inexistente"},
    )
    assert resp_bad_sid.status_code == 404
