"""Herramientas del Agente Analista de Reputación (Patrón 1: Tool Use + Patrón 6: CodeAct).

Carga en caché (lazy singleton) los artefactos reales del primer parcial usando
rutas absolutas basadas en `Path(__file__).resolve().parents[1]`, sin importar
nunca desde `api/`.
"""

from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path
from typing import Any

import joblib

from .comun.herramientas import Herramienta, RegistroHerramientas
from .sandbox_python import TIMEOUT_DEFECTO, ejecutar_codigo_aislado

RUTA_RAIZ = Path(__file__).resolve().parents[1]
RUTA_MODELOS = RUTA_RAIZ / "src" / "models"
RUTA_METRICAS = RUTA_MODELOS / "metricas.json"
RUTA_CSV = RUTA_RAIZ / "data" / "resenas.csv"

ARCHIVOS_MODELOS = {
    "produccion": "modelo_sentimiento.joblib",
    "regresion_logistica": "modelo_logistica.joblib",
    "naive_bayes": "modelo_naive_bayes.joblib",
}

_CACHE_MODELOS: dict[str, Any] = {}
_CACHE_METRICAS: dict[str, Any] | None = None
_CACHE_COLUMNAS_CSV: list[str] | None = None
_NLP_INICIALIZADO = False


def _asegurar_nlp_en_main() -> Any:
    """Importa `src.nlp.limpieza_texto` y asegura `limpiar_lote_textos` para joblib."""
    global _NLP_INICIALIZADO
    from src.nlp import limpieza_texto

    if not _NLP_INICIALIZADO:
        import __main__

        if not hasattr(__main__, "limpiar_lote_textos"):
            __main__.limpiar_lote_textos = limpieza_texto.limpiar_lote_textos
        _NLP_INICIALIZADO = True
    return limpieza_texto


def _cargar_modelo(modelo_elegido: str) -> Any:
    """Carga en caché (lazy singleton) el pipeline `.joblib` solicitado."""
    clave = (modelo_elegido or "produccion").strip().lower()
    if clave not in ARCHIVOS_MODELOS:
        raise ValueError(
            f"Modelo '{modelo_elegido}' no válido. Opciones válidas: {sorted(ARCHIVOS_MODELOS)}."
        )
    if clave not in _CACHE_MODELOS:
        _asegurar_nlp_en_main()
        ruta_archivo = RUTA_MODELOS / ARCHIVOS_MODELOS[clave]
        if not ruta_archivo.exists():
            raise FileNotFoundError(f"No se encontró el artefacto del modelo: {ruta_archivo}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _CACHE_MODELOS[clave] = joblib.load(ruta_archivo)
    return _CACHE_MODELOS[clave]


def _cargar_metricas() -> dict[str, Any]:
    """Carga en caché `src/models/metricas.json`."""
    global _CACHE_METRICAS
    if _CACHE_METRICAS is None:
        if not RUTA_METRICAS.exists():
            raise FileNotFoundError(f"No se encontró el archivo de métricas: {RUTA_METRICAS}")
        with open(RUTA_METRICAS, mode="r", encoding="utf-8") as archivo:
            _CACHE_METRICAS = json.load(archivo)
    return _CACHE_METRICAS


def obtener_columnas_dataset() -> list[str]:
    """Lee la cabecera exacta de `data/resenas.csv` (lazy singleton)."""
    global _CACHE_COLUMNAS_CSV
    if _CACHE_COLUMNAS_CSV is None:
        if not RUTA_CSV.exists():
            _CACHE_COLUMNAS_CSV = ["id", "texto", "etiqueta", "canal"]
        else:
            with open(RUTA_CSV, mode="r", encoding="utf-8", newline="") as archivo:
                lector = csv.reader(archivo)
                _CACHE_COLUMNAS_CSV = next(lector, ["id", "texto", "etiqueta", "canal"])
    return list(_CACHE_COLUMNAS_CSV)


def _nombre_legible_modelo(clave: str, metricas: dict[str, Any]) -> str:
    if clave == "produccion":
        nombre_prod = metricas.get("modelo_en_produccion", {}).get("nombre", "Regresión Logística")
        return f"{nombre_prod} (producción)"
    return {
        "regresion_logistica": "Regresión Logística",
        "naive_bayes": "Naive Bayes Multinomial",
    }.get(clave, clave)


def _predecir_con_pipeline(pipeline: Any, texto: str) -> dict[str, Any]:
    etiqueta = str(pipeline.predict([texto])[0])
    probs = pipeline.predict_proba([texto])[0]
    clases = list(pipeline.classes_)
    prob_pos = float(probs[clases.index("positivo")])
    prob_neg = float(probs[clases.index("negativo")])
    return {
        "sentimiento": etiqueta,
        "probabilidad_positivo": round(prob_pos, 4),
        "probabilidad_negativo": round(prob_neg, 4),
        "confianza": round(max(prob_pos, prob_neg), 4),
    }


# ---------------------------------------------------------------------- #
# Funciones ejecutables de las herramientas
# ---------------------------------------------------------------------- #
def clasificar_resena(
    texto: str,
    modelo_elegido: str = "produccion",
    simular_fallo: bool = False,
) -> dict[str, Any]:
    """Patrón 1 (Tool Use): clasifica una reseña con los modelos reales del primer parcial."""
    if simular_fallo:
        raise RuntimeError("Servicio de predicción temporalmente no disponible (fallo simulado).")

    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("El texto de la reseña no puede estar vacío.")

    texto_limpio = texto.strip()
    clave = (modelo_elegido or "produccion").strip().lower()
    if clave not in ARCHIVOS_MODELOS:
        raise ValueError(
            f"Modelo '{modelo_elegido}' no válido. Opciones válidas: {sorted(ARCHIVOS_MODELOS)}."
        )

    limpieza_texto = _asegurar_nlp_en_main()
    metricas = _cargar_metricas()
    pipeline_principal = _cargar_modelo(clave)
    resultado_principal = _predecir_con_pipeline(pipeline_principal, texto_limpio)

    nombre_prod = metricas.get("modelo_en_produccion", {}).get("nombre", "")
    clave_prod = "naive_bayes" if "Naive" in nombre_prod else "regresion_logistica"
    clave_efectiva = clave_prod if clave == "produccion" else clave
    clave_alternativa = "naive_bayes" if clave_efectiva == "regresion_logistica" else "regresion_logistica"

    comparacion_alternativa = None
    ruta_alt = RUTA_MODELOS / ARCHIVOS_MODELOS[clave_alternativa]
    if ruta_alt.exists():
        pipeline_alt = _cargar_modelo(clave_alternativa)
        res_alt = _predecir_con_pipeline(pipeline_alt, texto_limpio)
        comparacion_alternativa = {
            "nombre_modelo": _nombre_legible_modelo(clave_alternativa, metricas),
            "sentimiento": res_alt["sentimiento"],
            "probabilidad_positivo": res_alt["probabilidad_positivo"],
            "probabilidad_negativo": res_alt["probabilidad_negativo"],
            "coincide_con_principal": res_alt["sentimiento"] == resultado_principal["sentimiento"],
        }

    radiografia = limpieza_texto.procesar_paso_a_paso(texto_limpio)
    return {
        "texto": texto_limpio,
        "sentimiento": resultado_principal["sentimiento"],
        "probabilidad_positivo": resultado_principal["probabilidad_positivo"],
        "probabilidad_negativo": resultado_principal["probabilidad_negativo"],
        "confianza": resultado_principal["confianza"],
        "modelo_usado": _nombre_legible_modelo(clave, metricas),
        "modelo_alternativo": comparacion_alternativa,
        "paso_a_paso_nlp": radiografia,
    }


def consultar_metricas_modelo() -> dict[str, Any]:
    """Patrón 1 (Tool Use): devuelve las métricas reales de `src/models/metricas.json`."""
    metricas = _cargar_metricas()
    return {
        "resumen_dataset": {
            "total_datos": metricas.get("total_datos"),
            "datos_entrenamiento": metricas.get("datos_entrenamiento"),
            "datos_prueba": metricas.get("datos_prueba"),
            "semilla_reproducibilidad": metricas.get("semilla_reproducibilidad"),
        },
        "modelo_en_produccion": metricas.get("modelo_en_produccion", {}),
        "hiperparametros_optimos": metricas.get("hiperparametros_optimos", {}),
        "comparacion_modelos": metricas.get("comparacion_modelos", {}),
        "palabras_relevantes": metricas.get("palabras_relevantes", {}),
        "analisis_errores": metricas.get("analisis_errores", []),
    }


def ejecutar_codigo_analisis(
    codigo_python: str,
    simular_fallo: bool = False,
    timeout: int = TIMEOUT_DEFECTO,
) -> dict[str, Any]:
    """Patrón 6 (CodeAct): ejecuta código Python en el sandbox aislado sobre `data/resenas.csv`."""
    return ejecutar_codigo_aislado(
        codigo=codigo_python,
        timeout=timeout,
        simular_fallo=simular_fallo,
    )


# ---------------------------------------------------------------------- #
# Catálogo de herramientas expuesto al LLM
# ---------------------------------------------------------------------- #
def crear_registro_herramientas(simular_fallo: bool = False) -> RegistroHerramientas:
    """Construye el `RegistroHerramientas` con Tool Use (2 herramientas) y CodeAct (1 herramienta)."""
    columnas = obtener_columnas_dataset()
    columnas_texto = ", ".join(f"'{c}'" for c in columnas)

    def _clasificar(texto: str, modelo_elegido: str = "produccion") -> dict[str, Any]:
        return clasificar_resena(
            texto=texto,
            modelo_elegido=modelo_elegido,
            simular_fallo=simular_fallo,
        )

    def _ejecutar_codeact(codigo_python: str) -> dict[str, Any]:
        return ejecutar_codigo_analisis(
            codigo_python=codigo_python,
            simular_fallo=simular_fallo,
            timeout=TIMEOUT_DEFECTO,
        )

    return RegistroHerramientas(
        [
            Herramienta(
                nombre="clasificar_resena",
                descripcion=(
                    "[Patrón Tool Use] Clasifica el sentimiento ('positivo' o 'negativo') de una reseña "
                    "individual de hotel o restaurante en español usando los modelos entrenados del primer parcial "
                    "(Regresión Logística / Naive Bayes). Devuelve sentimiento, probabilidades, confianza, "
                    "comparación con el modelo alternativo y la radiografía NLP de 6 pasos. "
                    "Úsala cuando el usuario pida clasificar o evaluar una reseña concreta."
                ),
                funcion=_clasificar,
                parametros={
                    "texto": {
                        "type": "string",
                        "description": "Texto exacto de la reseña en español a clasificar (no vacío).",
                    },
                    "modelo_elegido": {
                        "type": "string",
                        "description": (
                            "Modelo a utilizar: 'produccion' (por defecto), 'regresion_logistica' o 'naive_bayes'."
                        ),
                    },
                },
                requeridos=["texto"],
            ),
            Herramienta(
                nombre="consultar_metricas_modelo",
                descripcion=(
                    "[Patrón Tool Use] Consulta las métricas reales de evaluación de los modelos del primer parcial "
                    "(src/models/metricas.json): Escalera de Modelos (Línea Base DummyClassifier, Naive Bayes "
                    "Multinomial y Regresión Logística), F1-Macro, exactitud, hiperparámetros óptimos, matrices "
                    "de confusión y top palabras/bigramas con mayor peso positivo y negativo. No requiere parámetros."
                ),
                funcion=consultar_metricas_modelo,
                parametros={},
                requeridos=[],
            ),
            Herramienta(
                nombre="ejecutar_codigo_analisis",
                descripcion=(
                    "[Patrón CodeAct] Ejecuta código Python en un entorno aislado (sandbox AST + subproceso) para "
                    "responder preguntas analíticas, estadísticas, filtrados o cruces sobre el dataset de reseñas. "
                    f"Ya están precargados: `df` (DataFrame de solo lectura con 1.200 filas de data/resenas.csv y "
                    f"columnas exactas [{columnas_texto}], donde `etiqueta` es 'positivo'/'negativo' y `canal` es "
                    "'web'/'google_maps'/'tripadvisor'/'redes_sociales'/'app_movil'), las librerías `pd` (pandas), "
                    "`np` (numpy), `math`, `statistics`, `json`, `re`, `collections`, y la función "
                    "`predecir_sentimiento(texto, modelo_elegido='produccion') -> dict` conectada al clasificador "
                    "real del primer parcial. El código DEBE usar `print(...)` para mostrar todos los resultados "
                    "calculados. Prohibido importar `os`, `sys`, `subprocess` o usar `open`/`eval`/`exec`."
                ),
                funcion=_ejecutar_codeact,
                parametros={
                    "codigo_python": {
                        "type": "string",
                        "description": (
                            "Bloque de código Python válido usando `df`, `pd`, `np`, `re`, `predecir_sentimiento(...)` "
                            "y `print(...)` para imprimir resultados exactos."
                        ),
                    }
                },
                requeridos=["codigo_python"],
            ),
        ]
    )
