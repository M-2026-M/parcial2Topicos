"""Orquestador del Agente Analista de Reputación (Patrón 1: Tool Use + Patrón 6: CodeAct).

Combina en un único bucle agéntico sin frameworks externos:
- Patrón 1 (Tool Use): herramientas deterministas `clasificar_resena` y
  `consultar_metricas_modelo` respaldadas por los pipelines `.joblib` y `metricas.json`.
- Patrón 6 (CodeAct): herramienta `ejecutar_codigo_analisis` donde el LLM escribe
  código Python ejecutable en un sandbox aislado (AST + subproceso `python -I`)
  para análisis abiertos sobre `data/resenas.csv` y llamadas a `predecir_sentimiento()`.
- Reglas del Harness: límite estricto de iteraciones (`MAX_ITERACIONES = 5`),
  captura de excepciones por herramienta (`try/except`), validación estática AST,
  autocorrección en CodeAct y prohibición de inventar predicciones ante fallos.
"""

from __future__ import annotations

import json
from typing import Any

from .comun.cliente import ClienteLLM, llamadas_de, pensamientos_de, texto_de
from .comun.config import cargar_config
from .comun.herramientas import RegistroHerramientas, resultado_herramienta
from .comun.traza import Traza
from .herramientas_codeact import crear_registro_herramientas

MAX_ITERACIONES = 5

PROMPT_SISTEMA = """Eres el Agente Analista de Reputación para reseñas de hoteles y restaurantes en español.

ALCANCE ESTRICTO DE TU DOMINIO:
Tu único propósito es ayudar con:
1. El análisis estadístico o exploratorio del dataset de 1.200 reseñas (`data/resenas.csv`, columnas: `id`, `texto`, `etiqueta`, `canal`).
2. La clasificación de sentimiento (`positivo` vs `negativo`) usando los modelos entrenados del primer parcial (`Regresión Logística` en producción y `Naive Bayes Multinomial`) y la consulta de sus métricas (`metricas.json`).

REGLAS DE DECISIÓN (SIN INVENTAR DATOS):
1. SOLICITUD INCOMPLETA O AMBIGUA:
   Si el usuario pide revisar, analizar o clasificar reseñas pero NO incluye el texto de ninguna reseña ni especifica qué análisis estadístico desea sobre el dataset (por ejemplo: "revisa unas opiniones de clientes"), NO llames ninguna herramienta. Responde amablemente pidiéndole que proporcione el texto de la reseña o concrete qué métricas o análisis del dataset necesita.
2. SOLICITUD FUERA DE ALCANCE:
   Si el usuario pide tareas ajenas al dominio (recetas, clima, descargar videos, programación general no vinculada a las reseñas, etc.), NO llames ninguna herramienta. Rechaza la petición amablemente indicando que está fuera de alcance y recuerda que solo atiendes análisis de reseñas de hoteles/restaurantes y su clasificador de sentimiento.
3. PATRÓN 1 (Tool Use):
   - Si pide clasificar una reseña concreta, llama a `clasificar_resena`.
   - Si pide métricas, F1-Macro, matrices de confusión, hiperparámetros o palabras más influyentes, llama a `consultar_metricas_modelo`.
4. PATRÓN 6 (CodeAct):
   - Si pide conteos, porcentajes, filtros por palabra clave, agrupaciones por canal/etiqueta, comparaciones sobre `data/resenas.csv`, o combinar estadísticas del dataset con la clasificación de una reseña nueva, llama a `ejecutar_codigo_analisis`.
   - Escribe código Python limpio usando `df`, `pd`, `np`, `re`, `predecir_sentimiento(texto)` y `print(...)` para mostrar cada cifra exacta.
   - Si `ejecutar_codigo_analisis` devuelve un error de sintaxis o ejecución, corrige el código y vuelve a intentarlo.
5. MANEJO DE FALLOS (HARNESS):
   - Si `clasificar_resena` o `predecir_sentimiento` falla (por ejemplo, servicio temporalmente no disponible), NUNCA inventes ni estimes una clasificación por tu cuenta. Informa con total transparencia que el servicio de predicción falló y muestra el motivo técnico reportado."""


MENSAJE_TOPE = (
    "Se alcanzó el límite de {n} iteraciones sin completar la respuesta. "
    "Por favor, reformula o acota la consulta."
)


class AgenteCodeActResenas:
    """Agente sin frameworks que integra Tool Use y CodeAct bajo reglas de Harness."""

    def __init__(
        self,
        cliente: Any | None = None,
        traza: Traza | None = None,
        simular_fallo: bool = False,
        max_iteraciones: int = MAX_ITERACIONES,
    ) -> None:
        self.traza = traza if traza is not None else Traza(activa=True)
        self.simular_fallo = simular_fallo
        self.max_iteraciones = max_iteraciones
        # Patrón 1 + Patrón 6: catálogo unificado de herramientas expuesto al LLM
        self.registro: RegistroHerramientas = crear_registro_herramientas(
            simular_fallo=simular_fallo
        )
        if cliente is not None:
            self.cliente = cliente
        else:
            config = cargar_config()
            self.cliente = ClienteLLM(config)

    def _clasificar_sin_herramientas(self, solicitud: str, respuesta_texto: str) -> str:
        """Distingue entre solicitud incompleta y fuera de alcance cuando no hubo tool calls."""
        texto_resp = respuesta_texto.lower()
        texto_sol = solicitud.lower()

        marcadores_fuera = (
            "fuera de alcance",
            "fuera de mi alcance",
            "fuera del alcance",
            "no está dentro de mi alcance",
            "no puedo ayudar",
            "solo puedo ayudar",
            "únicamente",
            "alcance de este asistente",
            "clima",
            "youtube",
            "descargar videos",
        )
        if any(m in texto_resp for m in marcadores_fuera):
            return "fuera_de_alcance"

        marcadores_dominio_sol = (
            "reseña",
            "resena",
            "opinión",
            "opinion",
            "comentario",
            "sentimiento",
            "dataset",
            "hotel",
            "restaurante",
            "modelo",
            "métrica",
            "metrica",
        )
        if not any(m in texto_sol for m in marcadores_dominio_sol):
            return "fuera_de_alcance"
        return "solicitud_incompleta"

    def _determinar_ruta(
        self,
        herramientas_usadas: list[str],
        fallo_prediccion: bool,
        solicitud: str,
        respuesta_texto: str,
    ) -> str:
        if fallo_prediccion:
            return "error_prediccion"
        uso_codeact = "ejecutar_codigo_analisis" in herramientas_usadas
        uso_tool_use = any(
            h in herramientas_usadas for h in ("clasificar_resena", "consultar_metricas_modelo")
        )
        if uso_codeact and uso_tool_use:
            return "codeact+tool_use"
        if uso_codeact:
            return "codeact"
        if uso_tool_use:
            return "tool_use"
        return self._clasificar_sin_herramientas(solicitud, respuesta_texto)

    def _ejecutar_llamada(
        self, llamada: Any
    ) -> tuple[dict[str, Any], str | None, str | None, bool, str | None]:
        """Ejecuta una llamada de herramienta con captura de errores (Regla del Harness).

        Retorna `(tool_result_dict, codigo_python, salida_codigo, fallo_prediccion, error_texto)`.
        """
        nombre = getattr(llamada, "name", "")
        entrada = dict(getattr(llamada, "input", None) or {})
        id_llamada = getattr(llamada, "id", "call_0")

        self.traza.accion(nombre, entrada if nombre != "ejecutar_codigo_analisis" else None)
        if nombre == "ejecutar_codigo_analisis":
            self.traza.codigo(entrada.get("codigo_python", ""), lenguaje="python")

        codigo_python: str | None = (
            entrada.get("codigo_python") if nombre == "ejecutar_codigo_analisis" else None
        )
        salida_codigo: str | None = None
        fallo_prediccion = False
        error_texto: str | None = None

        try:
            contenido, es_error = self.registro.ejecutar(nombre, entrada)
        except Exception as exc:  # salvaguarda adicional del Harness
            contenido = f"Error inesperado en {nombre}: {type(exc).__name__}: {exc}"
            es_error = True

        # En Patrón 6 (CodeAct), inspeccionamos el resultado estructurado del sandbox
        if nombre == "ejecutar_codigo_analisis" and not es_error:
            try:
                datos_sandbox = json.loads(contenido)
                exito_sandbox = bool(datos_sandbox.get("exito", False))
                salida_bruta = datos_sandbox.get("salida", "") or ""
                error_bruto = datos_sandbox.get("error")
                if exito_sandbox:
                    salida_codigo = salida_bruta
                else:
                    es_error = True
                    error_texto = error_bruto or "Error al ejecutar código en el sandbox."
                    salida_codigo = error_texto
                    if "Servicio de predicción temporalmente no disponible" in error_texto:
                        fallo_prediccion = True
            except (TypeError, ValueError):
                salida_codigo = contenido
        elif es_error:
            error_texto = contenido
            if (
                nombre == "clasificar_resena"
                or "Servicio de predicción temporalmente no disponible" in contenido
            ):
                fallo_prediccion = True

        self.traza.observacion(contenido, es_error=es_error)
        bloque_resultado = resultado_herramienta(id_llamada, contenido, es_error=es_error)
        bloque_resultado["name"] = nombre
        return bloque_resultado, codigo_python, salida_codigo, fallo_prediccion, error_texto

    def responder(self, solicitud: str) -> dict[str, Any]:
        """Procesa `solicitud` aplicando Tool Use y CodeAct bajo las reglas del Harness."""
        if not isinstance(solicitud, str) or not solicitud.strip():
            raise ValueError("La solicitud no puede estar vacía.")

        solicitud_limpia = solicitud.strip()
        self.traza.titulo("Agente Analista de Reputación", "Patrón 1 (Tool Use) + Patrón 6 (CodeAct)")
        self.traza.entrada(solicitud_limpia)

        mensajes: list[dict[str, Any]] = [{"role": "user", "content": solicitud_limpia}]
        herramientas_api = self.registro.a_api()

        herramientas_usadas: list[str] = []
        codigo_ejecutado: str | None = None
        salida_codigo: str | None = None
        ultimo_error: str | None = None
        fallo_prediccion = False
        respuesta_final = ""

        # Bucle principal del Harness con tope estricto MAX_ITERACIONES
        for iteracion in range(1, self.max_iteraciones + 1):
            self.traza.seccion(f"Iteración {iteracion}/{self.max_iteraciones}")
            respuesta = self.cliente.completar(
                mensajes,
                sistema=PROMPT_SISTEMA,
                herramientas=herramientas_api,
            )

            for pensamiento in pensamientos_de(respuesta):
                self.traza.pensamiento(pensamiento)

            # Preservamos el turno completo (incluyendo thought_signature en ClienteLLM)
            mensajes.append({"role": "assistant", "content": respuesta.content})

            llamadas = llamadas_de(respuesta)
            if not llamadas:
                respuesta_final = texto_de(respuesta)
                break

            resultados_turno: list[dict[str, Any]] = []
            for llamada in llamadas:
                nombre_herramienta = getattr(llamada, "name", "")
                if nombre_herramienta and nombre_herramienta not in herramientas_usadas:
                    herramientas_usadas.append(nombre_herramienta)

                (
                    bloque_res,
                    codigo_actual,
                    salida_actual,
                    hubo_fallo_pred,
                    err_actual,
                ) = self._ejecutar_llamada(llamada)

                if codigo_actual is not None:
                    codigo_ejecutado = codigo_actual
                if salida_actual is not None:
                    salida_codigo = salida_actual
                if hubo_fallo_pred:
                    fallo_prediccion = True
                if err_actual is not None:
                    ultimo_error = err_actual
                elif nombre_herramienta == "ejecutar_codigo_analisis" and not bloque_res.get("is_error"):
                    # Si la autocorrección de CodeAct tuvo éxito, limpiamos el error transitorio previo
                    if not fallo_prediccion:
                        ultimo_error = None

                resultados_turno.append(bloque_res)

            mensajes.append({"role": "user", "content": resultados_turno})
        else:
            self.traza.nota("Harness (tope alcanzado):", f"{self.max_iteraciones} iteraciones", "red")
            respuesta_final = MENSAJE_TOPE.format(n=self.max_iteraciones)
            if ultimo_error is None:
                ultimo_error = respuesta_final

        ruta = self._determinar_ruta(
            herramientas_usadas=herramientas_usadas,
            fallo_prediccion=fallo_prediccion,
            solicitud=solicitud_limpia,
            respuesta_texto=respuesta_final,
        )
        self.traza.nota("Ruta activada:", ruta)
        self.traza.respuesta(respuesta_final)
        self.traza.uso(self.cliente.uso)

        return {
            "respuesta": respuesta_final,
            "ruta": ruta,
            "herramientas_usadas": herramientas_usadas,
            "codigo_ejecutado": codigo_ejecutado,
            "salida_codigo": salida_codigo,
            "error": ultimo_error if (fallo_prediccion or ruta == "error_prediccion") else None,
            "traza": self.traza.obtener_registro(),
        }
