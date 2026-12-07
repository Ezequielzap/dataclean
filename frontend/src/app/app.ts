import { DecimalPipe } from '@angular/common';
import { Component, ElementRef, OnDestroy, ViewChild, computed, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import Chart from 'chart.js/auto';
import {
  ColumnaDiagnostico,
  DataflowService,
  RespuestaDiagnostico,
  RespuestaEntrenamiento,
  RespuestaLimpieza,
} from './services/dataflow.service';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [FormsModule, DecimalPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnDestroy {
  readonly api = inject(DataflowService);

  @ViewChild('histCanvas') histCanvas?: ElementRef<HTMLCanvasElement>;
  @ViewChild('mlCanvas') mlCanvas?: ElementRef<HTMLCanvasElement>;

  private chartHist: Chart | null = null;
  private chartMl: Chart | null = null;

  readonly arrastrando = signal(false);
  readonly cargando = signal(false);
  readonly cargandoLimpieza = signal(false);
  readonly cargandoMl = signal(false);
  readonly errorMensaje = signal<string | null>(null);
  readonly pestanaTabla = signal<'auditoria' | 'datos'>('auditoria');

  readonly sessionId = signal<string | null>(null);
  readonly diagnosticoInicial = signal<RespuestaDiagnostico | null>(null);
  readonly resultadoLimpieza = signal<RespuestaLimpieza | null>(null);
  readonly resultadoMl = signal<RespuestaEntrenamiento | null>(null);
  readonly prediccionResultado = signal<{ target: string; prediccion: number } | null>(null);

  readonly vistaActual = computed(() => {
    const limp = this.resultadoLimpieza();
    if (limp) return limp.despues;
    return this.diagnosticoInicial();
  });

  readonly nombresColumnas = computed(() => {
    const actual = this.vistaActual();
    return actual ? actual.columnas.map((c) => c.nombre) : [];
  });

  eliminarDuplicados = true;
  estrategiaNulos: 'mantener' | 'eliminar' | 'media' | 'mediana' | 'moda' = 'mediana';
  estrategiaOutliers: 'mantener' | 'zscore' | 'iqr' = 'iqr';
  umbralZscore = 3.0;

  readonly columnaHistograma = signal<string>('');

  targetY = '';
  readonly featuresX = signal<string[]>([]);
  usarDatosLimpios = true;
  valoresPrediccion: Record<string, number> = {};

  ngOnDestroy(): void {
    this.chartHist?.destroy();
    this.chartMl?.destroy();
  }

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.arrastrando.set(true);
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    this.arrastrando.set(false);
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    this.arrastrando.set(false);
    const archivo = event.dataTransfer?.files?.[0];
    if (archivo) {
      this.procesarArchivo(archivo);
    }
  }

  onArchivoSeleccionado(event: Event): void {
    const input = event.target as HTMLInputElement;
    const archivo = input.files?.[0];
    if (!archivo) return;
    this.procesarArchivo(archivo);
    input.value = '';
  }

  private procesarArchivo(archivo: File): void {
    this.reiniciarResultados();
    this.cargando.set(true);

    this.api.diagnosticarArchivo(archivo).subscribe({
      next: (res) => {
        this.inicializarConDiagnostico(res);
        this.cargando.set(false);
      },
      error: (err) => {
        this.errorMensaje.set(
          err.error?.detail ||
            'No se pudo procesar el archivo. Verificá que el backend esté activo y el archivo sea .csv o .xlsx.',
        );
        this.cargando.set(false);
      },
    });
  }

  aplicarLimpieza(): void {
    const sid = this.sessionId();
    if (!sid) return;

    this.errorMensaje.set(null);
    this.cargandoLimpieza.set(true);
    this.resultadoMl.set(null);
    this.prediccionResultado.set(null);

    this.api
      .limpiarDataset({
        session_id: sid,
        eliminar_duplicados: this.eliminarDuplicados,
        estrategia_nulos: this.estrategiaNulos,
        estrategia_outliers: this.estrategiaOutliers,
        umbral_zscore: Number(this.umbralZscore) || 3.0,
      })
      .subscribe({
        next: (res) => {
          this.resultadoLimpieza.set(res);
          this.cargandoLimpieza.set(false);
          setTimeout(() => this.renderizarHistograma(), 0);
        },
        error: (err) => {
          this.errorMensaje.set(err.error?.detail || 'Error al limpiar el dataset.');
          this.cargandoLimpieza.set(false);
        },
      });
  }

  descargarCsvLimpio(): void {
    const sid = this.sessionId();
    if (!sid) return;
    window.open(this.api.obtenerUrlDescarga(sid), '_blank');
  }

  seleccionarColumnaHistograma(col: string): void {
    this.columnaHistograma.set(col);
    setTimeout(() => this.renderizarHistograma(), 0);
  }

  onCambioTarget(): void {
    this.featuresX.update((list) => list.filter((f) => f !== this.targetY));
  }

  toggleFeature(col: string): void {
    if (col === this.targetY) return;
    this.featuresX.update((list) =>
      list.includes(col) ? list.filter((c) => c !== col) : [...list, col],
    );
  }

  esFeatureActiva(col: string): boolean {
    return this.featuresX().includes(col);
  }

  entrenarModelo(): void {
    const sid = this.sessionId();
    if (!sid || !this.targetY || this.featuresX().length === 0) {
      this.errorMensaje.set('Elegí una variable objetivo (Y) y al menos una predictora (X).');
      return;
    }

    this.errorMensaje.set(null);
    this.cargandoMl.set(true);
    this.prediccionResultado.set(null);

    this.api
      .entrenarModelo({
        session_id: sid,
        target: this.targetY,
        features: this.featuresX(),
        usar_datos_limpios: this.usarDatosLimpios,
      })
      .subscribe({
        next: (res) => {
          this.resultadoMl.set(res);
          const actual = this.vistaActual();
          const iniciales: Record<string, number> = {};
          for (const feat of res.features) {
            const info = actual?.columnas.find((c) => c.nombre === feat);
            iniciales[feat] = info?.mediana ?? 1;
          }
          this.valoresPrediccion = iniciales;
          this.cargandoMl.set(false);
          setTimeout(() => this.renderizarGraficoMl(), 0);
        },
        error: (err) => {
          this.errorMensaje.set(err.error?.detail || 'No se pudo entrenar el modelo.');
          this.cargandoMl.set(false);
        },
      });
  }

  ejecutarPrediccion(): void {
    const sid = this.sessionId();
    if (!sid) return;

    this.errorMensaje.set(null);
    this.api.predecir(sid, this.valoresPrediccion).subscribe({
      next: (res) => this.prediccionResultado.set(res),
      error: (err) => this.errorMensaje.set(err.error?.detail || 'Error al predecir.'),
    });
  }

  private reiniciarResultados(): void {
    this.errorMensaje.set(null);
    this.resultadoLimpieza.set(null);
    this.resultadoMl.set(null);
    this.prediccionResultado.set(null);
    this.pestanaTabla.set('auditoria');
    this.chartHist?.destroy();
    this.chartMl?.destroy();
  }

  private inicializarConDiagnostico(res: RespuestaDiagnostico): void {
    this.sessionId.set(res.session_id);
    this.diagnosticoInicial.set(res);

    const numericas = res.columnas_numericas;
    if (numericas.length > 0) {
      const target = numericas[numericas.length - 1];
      this.targetY = target;
      this.featuresX.set(numericas.filter((c) => c !== target).slice(0, 3));
      this.columnaHistograma.set(target);
      setTimeout(() => this.renderizarHistograma(), 0);
    }
  }

  private renderizarHistograma(): void {
    const canvas = this.histCanvas?.nativeElement;
    const actual = this.vistaActual();
    if (!canvas || !actual) return;

    const colInfo: ColumnaDiagnostico | undefined = actual.columnas.find(
      (c) => c.nombre === this.columnaHistograma(),
    );
    if (!colInfo?.histograma) return;

    this.chartHist?.destroy();
    this.chartHist = new Chart(canvas, {
      type: 'bar',
      data: {
        labels: colInfo.histograma.etiquetas,
        datasets: [
          {
            label: `Distribución de ${colInfo.nombre}`,
            data: colInfo.histograma.valores,
            backgroundColor: 'rgba(20, 184, 166, 0.75)',
            borderColor: '#14b8a6',
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } },
        },
        scales: {
          x: { ticks: { color: '#94a3b8', maxRotation: 30 }, grid: { color: 'rgba(255, 255, 255, 0.05)' } },
          y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.07)' } },
        },
      },
    });
  }

  private renderizarGraficoMl(): void {
    const canvas = this.mlCanvas?.nativeElement;
    const ml = this.resultadoMl();
    if (!canvas || !ml) return;

    this.chartMl?.destroy();
    this.chartMl = new Chart(canvas, {
      type: 'line',
      data: {
        labels: ml.comparativa.map((p) => `#${p.indice}`),
        datasets: [
          {
            label: `Valor real (${ml.target})`,
            data: ml.comparativa.map((p) => p.real),
            borderColor: '#38bdf8',
            backgroundColor: 'rgba(56, 189, 248, 0.14)',
            tension: 0.25,
          },
          {
            label: `Predicción (${ml.target})`,
            data: ml.comparativa.map((p) => p.predicho),
            borderColor: '#14b8a6',
            backgroundColor: 'rgba(20, 184, 166, 0.14)',
            borderDash: [5, 5],
            tension: 0.25,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } },
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.05)' } },
          y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.07)' } },
        },
      },
    });
  }
}
