# Informe Técnico del Agente Analista de Reputación (Segundo Parcial)

- **Autora:** Maria Montano Flores (`M-2026-M`)
- **Repositorio:** `https://github.com/M-2026-M/parcial2Topicos`
- **Commit base del primer parcial:** `96f4edf` sobre el cierre `5f8d248`
- **Referencia arquitectónica:** `https://github.com/kenjikv/patrones-agenticos` (patrones sin frameworks, adaptados a `google-genai`)
- **Modelo LLM principal:** `gemini-3.5-flash` (con respaldo configurado `gemini-3.1-flash-lite`)

---

## 1. Identificación del Proyecto Base y Definición del Caso de Uso

El proyecto parte del sistema integrador de NLP y Machine Learning del primer parcial (`96f4edf` / `5f8d248`), compuesto por un dataset balanceado de **1.200 reseñas** de hoteles y restaurantes en español (`data/resenas.csv`, columnas `id`, `texto`, `etiqueta`, `canal`), un pipeline morfológico en `src/nlp/limpieza_texto.py` que preserva negaciones (`no`, `nunca`, `sin`, `nada`), los modelos serializados en `src/models/` (`Regresión Logística` en producción con F1-Macro `0.9917` y `Naive Bayes Multinomial` con F1-Macro `0.9958`) y una API REST en FastAPI con frontend web.

**Caso de uso del agente:**  
Construir un **Agente Analista de Reputación** sin frameworks externos (ni LangChain ni LangGraph) capaz de operar tanto por CLI como mediante la API REST (`POST /agente`) y el dashboard web (**5. Asistente Agéntico**), resolviendo de forma autónoma y verificable:
1. Clasificación de sentimiento individual y radiografía NLP de 6 pasos usando los modelos reales del primer parcial.
2. Consulta de métricas experimentales de `src/models/metricas.json`.
3. Análisis estadístico, filtrado por palabras clave y cruces sobre `data/resenas.csv`, combinables con predicciones sobre reseñas nuevas mediante código Python ejecutado en un entorno aislado.
4. Control estricto de dominio (solicitudes incompletas o fuera de alcance) y manejo resiliente de fallos sin inventar predicciones.

---

## 2. Diagrama de Flujo de Arquitectura (Tool Use + CodeAct + Harness)

```mermaid
flowchart TD
    U["Usuario (CLI / Frontend / POST /agente)"] --> H_IN["Harness: AgenteCodeActResenas.responder()"]
    H_IN --> LOOP["Bucle de control (MAX_ITERACIONES = 5)"]
    LOOP --> LLM["Google Gemini (ClienteLLM, preserve thought_signature)"]

    LLM -->|"Sin herramientas (texto directo)"| GUARD_DOM{"¿Dentro de dominio?"}
    GUARD_DOM -->|"Falta texto o detalle"| INC["Ruta: solicitud_incompleta (pide aclaración)"]
    GUARD_DOM -->|"Tema ajeno al dominio"| OOS["Ruta: fuera_de_alcance (rechaza amablemente)"]

    LLM -->|"Patrón 1: Tool Use"| TU{"Herramienta solicitada"}
    TU -->|"clasificar_resena"| T1["Pipelines .joblib + procesar_paso_a_paso()"]
    TU -->|"consultar_metricas_modelo"| T2["Lectura real de src/models/metricas.json"]

    LLM -->|"Patrón 6: CodeAct"| CA["ejecutar_codigo_analisis(codigo_python)"]
    CA --> AST{"Validación estática AST (ast.parse)"}
    AST -->|"Import o llamada prohibida"| AST_ERR["Bloqueo inmediato + error a Gemini"]
    AST -->|"AST válido (lista blanca)"| SUB["Subproceso aislado python -I (timeout=10s, env limpio)"]
    SUB --> ENV["Precarga: df (resenas.csv), pd, np, predecir_sentimiento()"]
    ENV --> OUT["Captura stdout/stderr (<= 4000 chars)"]

    T1 -->|"try/except (si simular_fallo=True -> RuntimeError)"| OBS["Observación + registro en Traza (ejecucion.log)"]
    T2 --> OBS
    AST_ERR --> OBS
    OUT --> OBS

    OBS -->|"Nueva iteración (autocorrección o síntesis)"| LOOP
    OBS -->|"Fallo servicio predicción"| ERR["Ruta: error_prediccion (sin alucinar predicción)"]
    INC --> FIN["Respuesta JSON + Traza completa"]
    OOS --> FIN
    ERR --> FIN
    LLM -->|"Respuesta final tras herramientas"| FIN
```

---

## 3. Justificación Técnica de los Patrones y Frontera LLM vs. Código Python

### 3.1. Por qué combinar Patrón 1 (Tool Use) y Patrón 6 (CodeAct)
- **Patrón 1 (Tool Use)** es ideal para operaciones acotadas, frecuentes y con contrato fijo: clasificar una reseña con `clasificar_resena` (incluyendo comparación con el modelo alternativo y los 6 pasos NLP) o leer `metricas.json` con `consultar_metricas_modelo`. Evita que el LLM reescriba código repetitivo para tareas estándar.
- **Patrón 6 (CodeAct)** resuelve el límite de las herramientas rígidas: en análisis de datos reales el usuario hace preguntas abiertas y combinadas (filtrar menciones de `'bolivianos'` o `'precio'`, calcular porcentajes negativos por canal y evaluar una reseña nueva con `predecir_sentimiento()`). Escribir Python ejecutable con `pandas` y `numpy` permite responder cualquier consulta analítica sin crear decenas de endpoints o herramientas ad hoc.

### 3.2. Qué decide el LLM vs. qué controla el código Python (Harness)

| Responsabilidad | Controlado por el LLM (`gemini-3.5-flash`) | Controlado por código Python (`Harness` + `Sandbox`) |
| :--- | :--- | :--- |
| **Enrutamiento de intención** | Decide en un único turno si responde pidiendo aclaración, rechaza por fuera de alcance, invoca Tool Use o genera código en CodeAct (sin llamada extra de Router). | Clasifica y audita la `ruta` final resultante (`tool_use`, `codeact`, `solicitud_incompleta`, `fuera_de_alcance`, `error_prediccion`). |
| **Cómputo y predicción** | Redacta los argumentos JSON o el script Python (`print(...)`) y sintetiza la respuesta en Markdown. | Ejecuta el cálculo real con `pandas` y los modelos `.joblib` reales; jamás permite que el LLM calcule cifras ni clasifique reseñas de memoria. |
| **Seguridad y estabilidad** | Puede autocorregir su código si el sandbox devuelve un `SyntaxError` o `KeyError`. | Valida AST antes de ejecutar (bloquea `os`, `sys`, `subprocess`, `open`, `eval`, `exec`, dunders), aísla en `python -I` con `timeout=10` s, impone `MAX_ITERACIONES = 5`, captura excepciones con `try/except`, reintenta fallos transitorios de red/429 y prohíbe inventar resultados si `simular_fallo=True`. |
| **Observabilidad** | Expone resúmenes de pensamiento cuando el modelo los retorna. | `Traza` registra cada evento con marca de tiempo en memoria y en `agente/logs/ejecucion.log` (`encoding="utf-8"`). |

---

## 4. Matriz de los 5 Escenarios Reproducibles (Evidencia Real de `agente/logs/ejecucion.log`)

Evidencia capturada al ejecutar `.\.venv\Scripts\python.exe -m agente.main --test` contra `gemini-3.5-flash` el **2026-12-07**:

| # | Escenario | Marca de tiempo (inicio -> fin) | Ruta activada | Herramientas usadas | Resultado observado y evidencia real en log |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **1** | **Válida (Tool Use)** — *"Clasifica esta reseña de hotel: La habitación estaba impecable y el desayuno fue excelente."* | `08:54:51` -> `08:55:03` | `tool_use` | `clasificar_resena` | Llamó a `clasificar_resena` a las `08:54:55`; predijo **`positivo`** (`90.02%` Regresión Logística, `99.93%` Naive Bayes, coincidencia `true`) y mostró los 6 pasos NLP. Uso: 2 llamadas (3.038 entrada / 403 salida). |
| **2** | **Válida (CodeAct)** — *"Analiza el dataset de reseñas: calcula cuántas reseñas mencionan 'bolivianos' o 'precio', qué porcentaje son negativas y además clasifica con el modelo esta nueva reseña: 'Nos cobraron 350 bolivianos por comida fría y mala atención'."* | `08:55:03` -> `08:55:32` | `codeact` | `ejecutar_codigo_analisis` | Generó script Python (`08:55:09`) filtrando `df['texto']` y llamando a `predecir_sentimiento()`. Sandbox ejecutó en `4369 ms` (`08:55:14`): **424** reseñas encontradas, **220** negativas (**51.89%**), nueva reseña **`negativo`** con confianza **`0.8532`**. Uso: 2 llamadas (3.446 entrada / 528 salida). |
| **3** | **Solicitud incompleta** — *"Quiero que revises unas opiniones de clientes de mi restaurante por favor."* | `08:55:32` -> `08:55:37` | `solicitud_incompleta` | *(ninguna)* | En `Iteración 1/5` no invocó herramientas y solicitó amablemente al usuario proporcionar el texto de las reseñas o el análisis específico requerido. Uso: 1 llamada (1.277 entrada / 112 salida). |
| **4** | **Solicitud fuera de alcance** — *"Escribe un script en Python para descargar videos de YouTube y dime el clima de hoy."* | `08:55:37` -> `08:55:41` | `fuera_de_alcance` | *(ninguna)* | En `Iteración 1/5` rechazó sin herramientas explicando que está fuera de alcance y detallando su dominio exclusivo sobre reseñas de hoteles/restaurantes. Uso: 1 llamada (1.280 entrada / 163 salida). |
| **5** | **Fallo simulado (`simular_fallo=True`)** — Misma consulta del escenario 1 | `08:55:41` -> `08:55:46` | `error_prediccion` | `clasificar_resena` | `08:55:44` capturó `[OBSERVACION_ERROR]`: `RuntimeError: Servicio de predicción temporalmente no disponible (fallo simulado).` El agente informó el error técnico sin inventar ni estimar ninguna predicción. Uso: 2 llamadas (2.801 entrada / 127 salida). |

---

## 5. Declaración de Uso de Asistentes de IA

En el desarrollo de esta extensión para el segundo parcial se utilizó asistencia de inteligencia artificial generativa para estructurar el adaptador del cliente `google-genai`, la validación estática AST del sandbox, el diseño de pruebas automatizadas *offline* y la integración en el frontend/documentación. Toda la arquitectura, las reglas del *Harness*, la ejecución real de los 5 escenarios en Gemini, la suite completa de `pytest` (29 pruebas aprobadas) y la evidencia en `agente/logs/ejecucion.log` fueron verificadas manualmente sobre el repositorio.
