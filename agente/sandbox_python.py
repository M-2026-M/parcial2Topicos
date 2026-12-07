"""Entorno aislado de ejecución Python para Patrón 6 (CodeAct).

Aplica defensa en profundidad:
1. Validación estática del AST (`ast.parse`) previa a cualquier ejecución:
   - Lista blanca estricta de módulos permitidos (`pandas`, `numpy`, `math`,
     `statistics`, `json`, `re`, `collections`).
   - Bloqueo explícito de módulos de sistema/red (`os`, `sys`, `subprocess`,
     `socket`, `shutil`, `pathlib`, `urllib`, `requests`, `http`, `ctypes`,
     `importlib`, `builtins`, etc.).
   - Bloqueo de llamadas peligrosas (`open`, `eval`, `exec`, `__import__`,
     `compile`, `input`, `globals`, `locals`) y atributos dunder riesgosos
     (`__subclasses__`, `__bases__`, `__globals__`, `__builtins__`, etc.).
2. Ejecución aislada en subproceso con `python -I` (`subprocess.run`), timeout
   configurable (10 s por defecto), entorno limpio UTF-8 sin secretos y
   recorte de salida a 4000 caracteres.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

RUTA_RAIZ = Path(__file__).resolve().parents[1]
RUTA_CSV = RUTA_RAIZ / "data" / "resenas.csv"
RUTA_MODELOS = RUTA_RAIZ / "src" / "models"

MAX_SALIDA_CHARS = 4000
TIMEOUT_DEFECTO = 10

MODULOS_PERMITIDOS = frozenset({
    "pandas",
    "numpy",
    "math",
    "statistics",
    "json",
    "re",
    "collections",
})

MODULOS_PROHIBIDOS = frozenset({
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "urllib",
    "requests",
    "http",
    "httpx",
    "httpx2",
    "ctypes",
    "importlib",
    "builtins",
    "pickle",
    "joblib",
    "tempfile",
    "glob",
    "io",
    "multiprocessing",
    "threading",
    "signal",
    "gc",
    "inspect",
    "code",
    "pty",
    "webbrowser",
})

FUNCIONES_PROHIBIDAS = frozenset({
    "open",
    "eval",
    "exec",
    "__import__",
    "compile",
    "input",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
})

ATRIBUTOS_PROHIBIDOS = frozenset({
    "__subclasses__",
    "__bases__",
    "__globals__",
    "__builtins__",
    "__mro__",
    "__class__",
    "__code__",
    "__closure__",
    "__dict__",
    "__getattribute__",
    "__import__",
    "__loader__",
    "__spec__",
})


def _recortar(texto: str, limite: int = MAX_SALIDA_CHARS) -> str:
    """Limita el tamaño de stdout/stderr para proteger la ventana de contexto."""
    if len(texto) <= limite:
        return texto
    mitad = limite // 2
    omitidos = len(texto) - 2 * mitad
    return f"{texto[:mitad]}\n[... {omitidos} caracteres omitidos ...]\n{texto[-mitad:]}"


def validar_codigo_ast(codigo: str) -> tuple[bool, str | None]:
    """Valida estáticamente el código Python mediante `ast.parse`.

    Devuelve `(True, None)` si es seguro o `(False, mensaje_error)` si incumple
    las reglas del sandbox.
    """
    if not isinstance(codigo, str) or not codigo.strip():
        return False, "El código Python está vacío."

    try:
        arbol = ast.parse(codigo, mode="exec")
    except SyntaxError as exc:
        return False, f"Error de sintaxis en línea {exc.lineno}: {exc.msg}"

    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for alias in nodo.names:
                raiz = alias.name.split(".")[0]
                if raiz in MODULOS_PROHIBIDOS or raiz not in MODULOS_PERMITIDOS:
                    return (
                        False,
                        f"Importación bloqueada por seguridad: '{alias.name}'. "
                        f"Solo se permiten: {sorted(MODULOS_PERMITIDOS)}.",
                    )

        elif isinstance(nodo, ast.ImportFrom):
            if nodo.level and nodo.level > 0:
                return False, "Las importaciones relativas están bloqueadas en el sandbox."
            modulo = nodo.module or ""
            raiz = modulo.split(".")[0]
            if raiz in MODULOS_PROHIBIDOS or raiz not in MODULOS_PERMITIDOS:
                return (
                    False,
                    f"Importación bloqueada por seguridad: 'from {modulo} import ...'. "
                    f"Solo se permiten: {sorted(MODULOS_PERMITIDOS)}.",
                )

        elif isinstance(nodo, ast.Name):
            if nodo.id in FUNCIONES_PROHIBIDAS:
                return False, f"Uso de función o símbolo prohibido por seguridad: '{nodo.id}'."
            if nodo.id in MODULOS_PROHIBIDOS and nodo.id not in MODULOS_PERMITIDOS:
                return False, f"Acceso a módulo prohibido por seguridad: '{nodo.id}'."
            if nodo.id == "__builtins__":
                return False, "Acceso a '__builtins__' bloqueado por seguridad."

        elif isinstance(nodo, ast.Attribute):
            attr = nodo.attr
            if attr in ATRIBUTOS_PROHIBIDOS or (attr.startswith("__") and attr.endswith("__")):
                return False, f"Acceso a atributo dunder bloqueado por seguridad: '{attr}'."

        elif isinstance(nodo, ast.Call):
            if isinstance(nodo.func, ast.Name) and nodo.func.id in FUNCIONES_PROHIBIDAS:
                return False, f"Llamada bloqueada por seguridad: '{nodo.func.id}()'."
            if isinstance(nodo.func, ast.Attribute):
                attr = nodo.func.attr
                # Permitimos re.compile(...), pero bloqueamos eval/exec/open/system/popen en objetos
                if attr in {"eval", "exec", "open", "__import__", "system", "popen", "spawn"}:
                    return False, f"Llamada de método bloqueada por seguridad: '.{attr}()'."

    return True, None


_SCRIPT_EJECUTOR = r'''
import collections
import contextlib
import io
import json
import math
import os
import re
import statistics
import sys
import traceback
from pathlib import Path

config_path = Path(sys.argv[1])
cfg = json.loads(config_path.read_text(encoding="utf-8"))

for ruta in cfg["sys_paths"]:
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import joblib
import numpy as np
import pandas as pd

# Importamos src.nlp.limpieza_texto para que joblib deserialice `limpiar_lote_textos`
from src.nlp import limpieza_texto  # noqa: F401
import __main__
if not hasattr(__main__, "limpiar_lote_textos"):
    __main__.limpiar_lote_textos = limpieza_texto.limpiar_lote_textos

RUTA_CSV = Path(cfg["ruta_csv"])
RUTA_MODELOS = Path(cfg["ruta_modelos"])
SIMULAR_FALLO = bool(cfg["simular_fallo"])
MODULOS_PERMITIDOS = set(cfg["modulos_permitidos"])

ARCHIVOS_MODELOS = {
    "produccion": "modelo_sentimiento.joblib",
    "regresion_logistica": "modelo_logistica.joblib",
    "naive_bayes": "modelo_naive_bayes.joblib",
}
_CACHE_MODELOS = {}


def predecir_sentimiento(texto: str, modelo_elegido: str = "produccion") -> dict:
    """Clasifica una reseña usando los modelos reales (.joblib) del primer parcial."""
    if SIMULAR_FALLO:
        raise RuntimeError("Servicio de predicción temporalmente no disponible (fallo simulado).")
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("El texto a clasificar no puede estar vacío.")
    clave = (modelo_elegido or "produccion").strip().lower()
    if clave not in ARCHIVOS_MODELOS:
        raise ValueError(
            f"Modelo '{modelo_elegido}' no válido. Opciones: {sorted(ARCHIVOS_MODELOS)}."
        )
    if clave not in _CACHE_MODELOS:
        import warnings
        ruta_modelo = RUTA_MODELOS / ARCHIVOS_MODELOS[clave]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _CACHE_MODELOS[clave] = joblib.load(ruta_modelo)

    pipeline = _CACHE_MODELOS[clave]
    etiqueta = str(pipeline.predict([texto])[0])
    probs = pipeline.predict_proba([texto])[0]
    clases = list(pipeline.classes_)
    prob_pos = float(probs[clases.index("positivo")])
    prob_neg = float(probs[clases.index("negativo")])
    return {
        "texto": texto,
        "sentimiento": etiqueta,
        "probabilidad_positivo": round(prob_pos, 4),
        "probabilidad_negativo": round(prob_neg, 4),
        "confianza": round(max(prob_pos, prob_neg), 4),
        "modelo_usado": clave,
    }


def _importar_seguro(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Importaciones relativas bloqueadas en el sandbox.")
    raiz = name.split(".")[0]
    if raiz not in MODULOS_PERMITIDOS:
        raise ImportError(f"Módulo '{name}' no permitido en el sandbox.")
    return __import__(name, globals, locals, fromlist, level)


BUILTINS_SEGUROS = {
    "__import__": _importar_seguro,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
}

df = pd.read_csv(RUTA_CSV, encoding="utf-8")

entorno_usuario = {
    "__name__": "__main__",
    "__builtins__": BUILTINS_SEGUROS,
    "df": df,
    "pd": pd,
    "np": np,
    "math": math,
    "statistics": statistics,
    "json": json,
    "re": re,
    "collections": collections,
    "predecir_sentimiento": predecir_sentimiento,
}

codigo = cfg["codigo"]
buffer = io.StringIO()
error_texto = None

with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
    try:
        compilado = compile(codigo, "<codeact_sandbox>", "exec")
        exec(compilado, entorno_usuario, entorno_usuario)
    except Exception:
        error_texto = traceback.format_exc()

resultado = {
    "exito": error_texto is None,
    "salida": buffer.getvalue(),
    "error": error_texto,
}
sys.stdout.write(json.dumps(resultado, ensure_ascii=False))
sys.stdout.flush()
'''


def _entorno_subproceso() -> dict[str, str]:
    """Construye un entorno mínimo seguro en Windows sin filtrar secretos (.env/API keys)."""
    claves_so = (
        "SYSTEMROOT",
        "WINDIR",
        "PATH",
        "TEMP",
        "TMP",
        "COMSPEC",
        "APPDATA",
        "LOCALAPPDATA",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "NLTK_DATA",
    )
    env = {k: os.environ[k] for k in claves_so if k in os.environ}
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _rutas_python_entorno() -> list[str]:
    """Obtiene rutas necesarias para que `python -I` encuentre `.venv` y `src/`."""
    rutas = [str(RUTA_RAIZ)]
    for ruta in sys.path:
        if ruta and ruta not in rutas:
            rutas.append(ruta)
    return rutas


def ejecutar_codigo_aislado(
    codigo: str,
    timeout: int = TIMEOUT_DEFECTO,
    simular_fallo: bool = False,
) -> dict[str, Any]:
    """Valida por AST y ejecuta `codigo` en un subproceso Python aislado (`-I`).

    Devuelve siempre:
        {"exito": bool, "salida": str, "error": str | None, "duracion_ms": int}
    """
    inicio = time.monotonic()
    valido, motivo = validar_codigo_ast(codigo)
    if not valido:
        return {
            "exito": False,
            "salida": "",
            "error": motivo,
            "duracion_ms": int((time.monotonic() - inicio) * 1000),
        }

    with tempfile.TemporaryDirectory(prefix="codeact_sandbox_") as tmpdir:
        tmp_path = Path(tmpdir)
        runner_path = tmp_path / "runner.py"
        config_path = tmp_path / "config.json"

        runner_path.write_text(_SCRIPT_EJECUTOR, encoding="utf-8")
        config_data = {
            "codigo": codigo,
            "ruta_csv": str(RUTA_CSV),
            "ruta_modelos": str(RUTA_MODELOS),
            "simular_fallo": simular_fallo,
            "modulos_permitidos": sorted(MODULOS_PERMITIDOS),
            "sys_paths": _rutas_python_entorno(),
        }
        config_path.write_text(json.dumps(config_data, ensure_ascii=False), encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path), str(config_path)],
                cwd=tmpdir,
                env=_entorno_subproceso(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {
                "exito": False,
                "salida": "",
                "error": f"TimeoutError: la ejecución superó el límite de {timeout} segundos.",
                "duracion_ms": int((time.monotonic() - inicio) * 1000),
            }

        duracion_ms = int((time.monotonic() - inicio) * 1000)
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()

        if proc.returncode != 0 or not stdout:
            detalle = stderr or stdout or f"El subproceso finalizó con código {proc.returncode}."
            return {
                "exito": False,
                "salida": "",
                "error": _recortar(detalle),
                "duracion_ms": duracion_ms,
            }

        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            return {
                "exito": False,
                "salida": _recortar(stdout),
                "error": _recortar(stderr) if stderr else "Respuesta inválida del subproceso.",
                "duracion_ms": duracion_ms,
            }

        salida = _recortar(payload.get("salida", "").strip())
        error = payload.get("error")
        if error:
            error = _recortar(str(error).strip())
        return {
            "exito": bool(payload.get("exito", False)),
            "salida": salida,
            "error": error,
            "duracion_ms": duracion_ms,
        }
