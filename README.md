# DataClean — Auditoría, Limpieza y Análisis Predictivo de Datos

Plataforma web Full-Stack diseñada para **auditar calidad de datos, limpiar datasets de forma configurable y entrenar modelos de Regresión Lineal** directamente desde el navegador. Construida con **Python (FastAPI, Pandas, NumPy, SciPy, Scikit-learn)** en el backend, **Angular 22 (Signals) + Chart.js** en el frontend, pruebas automatizadas con **Pytest** y contenedorización con **Docker**.

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Angular-DD0031?style=for-the-badge&logo=angular&logoColor=white" alt="Angular" />
  <img src="https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white" alt="Chart.js" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
</p>

---

## Despliegue en Producción

- **Aplicación Web (Vercel):** [https://dataclean-gamma.vercel.app/](https://dataclean-gamma.vercel.app/)
- **API REST (Render + Docker):** [https://dataclean-backend-61u0.onrender.com](https://dataclean-backend-61u0.onrender.com)
- **Documentación Interactiva (Swagger):** [https://dataclean-backend-61u0.onrender.com/docs](https://dataclean-backend-61u0.onrender.com/docs)

---

## Funcionalidades Principales

### 1. Ingesta y Diagnóstico Automático
- Carga por **Drag & Drop** o selector de archivos `.csv` y `.xlsx` con detección automática de separador (`,` o `;`) y codificación (`UTF-8` / `Latin-1`).
- Auditoría estadística con **Pandas y SciPy**: conteo de nulos, filas duplicadas, detección de outliers mediante **IQR (Rango Intercuartílico)** y **Z-Score (`|Z| > 3`)**, métricas descriptivas por columna y un **Puntaje de Calidad (0–100%)**.
- Alternancia instantánea entre tabla de resumen por columna y **vista previa real de las primeras 15 filas** con resaltado visual de celdas `null`.

### 2. Limpieza Configurable y Exportación para Excel
- Orden estadístico riguroso: **1) eliminación de duplicados -> 2) filtrado de valores atípicos -> 3) resolución de nulos** (eliminación de filas o imputación por media, mediana o moda), evitando que los outliers distorsionen las medidas de tendencia central.
- Resumen comparativo *Antes vs. Después* con cálculo de mejora de calidad y descarga directa del dataset limpio en **CSV UTF-8 con BOM (`\ufeff`)** compatible con Microsoft Excel.

### 3. Visualización y Regresión Lineal en Vivo
- Histogramas dinámicos por columna numérica en **Chart.js** que se redibujan automáticamente tras la limpieza.
- Entrenamiento interactivo de **Regresión Lineal Múltiple (`Scikit-learn`)** con división 70% entrenamiento / 30% prueba, devolviendo **R², MAE, RMSE**, gráfico *Valor Real vs. Predicción* y formulario de predicción en tiempo real.

---

## Arquitectura del Proyecto

```text
dataclean/
├── backend/                     # API REST en Python 3.11 + FastAPI
│   ├── main.py                  # Endpoints REST, validación Pydantic y Swagger (/docs)
│   ├── services/
│   │   ├── data_engine.py       # Lectura CSV/XLSX, diagnóstico, limpieza y exportación BOM
│   │   ├── ml_engine.py         # Regresión Lineal Múltiple y predicciones (Scikit-learn)
│   │   ├── session_store.py     # Caché de sesiones en memoria (FIFO)
│   │   └── demo_datasets.py     # Generadores de datasets para pruebas automatizadas
│   ├── test_api.py              # Suite de pruebas integrales con Pytest
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                    # SPA en Angular 22 (Standalone + Signals + Chart.js)
│   ├── src/app/
│   │   ├── services/dataflow.service.ts
│   │   └── app.ts / app.html / app.css
│   └── vercel.json
└── docker-compose.yml
```

---

## Endpoints de la API (Swagger en `/docs`)

| Método | Ruta | Descripción |
| :---: | :--- | :--- |
| `GET` | `/health` | Verificación de estado del servicio |
| `POST` | `/api/diagnostico/archivo` | Sube un `.csv`/`.xlsx` y devuelve diagnóstico + `session_id` |
| `POST` | `/api/limpiar` | Aplica limpieza configurable y retorna comparativo Antes/Después |
| `GET` | `/api/descargar/{session_id}` | Descarga el dataset limpio en CSV UTF-8 BOM |
| `POST` | `/api/ml/entrenar` | Entrena Regresión Lineal Múltiple y devuelve R², MAE y RMSE |
| `POST` | `/api/ml/predecir` | Ejecuta una predicción en vivo sobre el modelo entrenado |

---

## Ejecución en Entorno Local

### Backend (FastAPI)
```bash
cd backend
python -m venv venv
./venv/Scripts/pip.exe install -r requirements.txt
./venv/Scripts/uvicorn.exe main:app --reload --port 8000
```
Documentación interactiva Swagger disponible en `http://localhost:8000/docs`.

### Tests Automatizados (Pytest)
```bash
cd backend
./venv/Scripts/pytest.exe -v
```

### Contenedor Docker (Backend)
```bash
docker compose up --build
```

### Frontend (Angular)
```bash
cd frontend
npm install
npm start
```
Aplicación disponible en `http://localhost:4200`.

---

## Autor

**Ezequiel Hernán Zapata** — Técnico Universitario en Programación (UTN-FRA)  
GitHub: [@Ezequielzap](https://github.com/Ezequielzap)
