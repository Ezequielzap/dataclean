import { Injectable, inject, isDevMode } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface DemoItem {
  id: string;
  nombre: string;
  descripcion: string;
  target_sugerido: string;
}

export interface ResumenCalidad {
  filas: number;
  columnas: number;
  total_nulos: number;
  porcentaje_nulos: number;
  filas_duplicadas: number;
  outliers_zscore: number;
  outliers_iqr: number;
  puntaje_calidad: number;
}

export interface ColumnaDiagnostico {
  nombre: string;
  tipo: 'numerica' | 'categorica';
  nulos: number;
  porcentaje_nulos: number;
  unicos: number;
  media: number | null;
  mediana: number | null;
  min: number | null;
  max: number | null;
  desvio_std: number | null;
  outliers_zscore: number;
  outliers_iqr: number;
  histograma: { etiquetas: string[]; valores: number[] } | null;
}

export interface RespuestaDiagnostico {
  session_id: string;
  dataset: string;
  resumen: ResumenCalidad;
  columnas_numericas: string[];
  columnas: ColumnaDiagnostico[];
  vista_previa: Record<string, string | number | null>[];
}

export interface ConfigLimpieza {
  session_id: string;
  eliminar_duplicados: boolean;
  estrategia_nulos: 'mantener' | 'eliminar' | 'media' | 'mediana' | 'moda';
  estrategia_outliers: 'mantener' | 'zscore' | 'iqr';
  umbral_zscore: number;
}

export interface RespuestaLimpieza {
  session_id: string;
  cambios: {
    filas_antes: number;
    filas_despues: number;
    filas_eliminadas_total: number;
    duplicados_eliminados: number;
    outliers_eliminados: number;
    nulos_antes: number;
    nulos_despues: number;
    nulos_resueltos: number;
    mejora_calidad: number;
  };
  antes: ResumenCalidad;
  despues: Omit<RespuestaDiagnostico, 'session_id'>;
}

export interface RespuestaEntrenamiento {
  session_id: string;
  target: string;
  features: string[];
  filas_entrenamiento: number;
  filas_prueba: number;
  metricas: {
    r2: number;
    mae: number;
    rmse: number;
  };
  intercepto: number;
  coeficientes: { variable: string; coeficiente: number }[];
  comparativa: { indice: number; real: number; predicho: number }[];
}

@Injectable({
  providedIn: 'root',
})
export class DataflowService {
  private readonly http = inject(HttpClient);

  // En local apunta a FastAPI (puerto 8000); cuando lo subamos a Render cambiamos la URL de produccion
  private readonly API_URL = isDevMode()
    ? 'http://localhost:8000'
    : 'https://dataclean-backend-61u0.onrender.com';

  readonly docsUrl = `${this.API_URL}/docs`;

  obtenerDemos(): Observable<{ demos: DemoItem[] }> {
    return this.http.get<{ demos: DemoItem[] }>(`${this.API_URL}/api/demos`);
  }

  diagnosticarDemo(demoId: string): Observable<RespuestaDiagnostico> {
    return this.http.post<RespuestaDiagnostico>(`${this.API_URL}/api/diagnostico/demo/${demoId}`, {});
  }

  diagnosticarArchivo(archivo: File): Observable<RespuestaDiagnostico> {
    const formData = new FormData();
    formData.append('archivo', archivo);
    return this.http.post<RespuestaDiagnostico>(`${this.API_URL}/api/diagnostico/archivo`, formData);
  }

  limpiarDataset(config: ConfigLimpieza): Observable<RespuestaLimpieza> {
    return this.http.post<RespuestaLimpieza>(`${this.API_URL}/api/limpiar`, config);
  }

  obtenerUrlDescarga(sessionId: string): string {
    return `${this.API_URL}/api/descargar/${sessionId}`;
  }

  entrenarModelo(payload: {
    session_id: string;
    target: string;
    features: string[];
    usar_datos_limpios: boolean;
  }): Observable<RespuestaEntrenamiento> {
    return this.http.post<RespuestaEntrenamiento>(`${this.API_URL}/api/ml/entrenar`, payload);
  }

  predecir(sessionId: string, valores: Record<string, number>): Observable<{ target: string; prediccion: number }> {
    return this.http.post<{ target: string; prediccion: number }>(`${this.API_URL}/api/ml/predecir`, {
      session_id: sessionId,
      valores,
    });
  }
}