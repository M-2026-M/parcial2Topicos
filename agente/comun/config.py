"""Configuración compartida del agente para Google Gemini.

Lee la llave y los modelos desde archivos .env y variables de entorno. Orden de prioridad:
1. Variables de entorno ya definidas en la terminal.
2. El .env de la carpeta indicada (si aplica).
3. El .env de la raíz del repositorio.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

RAIZ = Path(__file__).resolve().parents[2]
RUTA_ENV_RAIZ = RAIZ / ".env"

# Cargamos .env de la raíz sin sobrescribir variables ya exportadas en el entorno
if RUTA_ENV_RAIZ.exists():
    load_dotenv(RUTA_ENV_RAIZ, override=False, encoding="utf-8")

MODELO_POR_DEFECTO = "gemini-3.5-flash"
MODELO_RAPIDO_POR_DEFECTO = "gemini-3.1-flash-lite"
ESFUERZO_POR_DEFECTO = "medium"


def obtener_api_key() -> str:
    """Devuelve la clave de Google Gemini configurada en el entorno o .env."""
    valores = _leer_env(RUTA_ENV_RAIZ)
    return (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or valores.get("GEMINI_API_KEY")
        or valores.get("GOOGLE_API_KEY")
        or ""
    ).strip()


def obtener_modelo() -> str:
    """Devuelve el modelo principal configurado en el entorno o .env."""
    valores = _leer_env(RUTA_ENV_RAIZ)
    return (
        os.environ.get("MODELO")
        or valores.get("MODELO")
        or MODELO_POR_DEFECTO
    ).strip()


def obtener_modelo_rapido() -> str:
    """Devuelve el modelo rápido configurado en el entorno o .env."""
    valores = _leer_env(RUTA_ENV_RAIZ)
    return (
        os.environ.get("MODELO_RAPIDO")
        or valores.get("MODELO_RAPIDO")
        or MODELO_RAPIDO_POR_DEFECTO
    ).strip()


class ErrorConfiguracion(RuntimeError):
    """Error lanzado cuando falta una configuración obligatoria (ej. GEMINI_API_KEY)."""


@dataclass(frozen=True)
class Config:
    """Valores que necesita el agente para comunicarse con Google Gemini."""

    api_key: str
    modelo: str
    modelo_rapido: str
    esfuerzo: str
    usar_fallback: bool
    vertexai: bool = False


def _leer_env(ruta: Path) -> dict[str, str]:
    """Devuelve las variables no vacías de un archivo .env (o {} si no existe)."""
    if not ruta.exists():
        return {}
    return {
        clave: valor
        for clave, valor in dotenv_values(ruta, encoding="utf-8").items()
        if valor
    }


def cargar_config(carpeta_proyecto: str | Path | None = None) -> Config:
    """Combina los .env y las variables de entorno en un objeto Config.

    Lanza ErrorConfiguracion si no encuentra GEMINI_API_KEY.
    """
    valores: dict[str, str] = {}
    valores.update(_leer_env(RUTA_ENV_RAIZ))
    if carpeta_proyecto is not None:
        valores.update(_leer_env(Path(carpeta_proyecto) / ".env"))
    valores.update({clave: valor for clave, valor in os.environ.items() if valor})

    api_key = (valores.get("GEMINI_API_KEY") or valores.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise ErrorConfiguracion(
            "Falta la llave de Google Gemini (GEMINI_API_KEY). "
            "Copia .env.example como .env en la raíz del proyecto y configura tu clave."
        )

    vertexai_env = valores.get("GEMINI_VERTEXAI", "").strip().lower()
    if vertexai_env in ("1", "true", "si", "yes"):
        usar_vertexai = True
    elif vertexai_env in ("0", "false", "no"):
        usar_vertexai = False
    else:
        usar_vertexai = False

    return Config(
        api_key=api_key,
        modelo=valores.get("MODELO", MODELO_POR_DEFECTO).strip(),
        modelo_rapido=valores.get("MODELO_RAPIDO", MODELO_RAPIDO_POR_DEFECTO).strip(),
        esfuerzo=valores.get("ESFUERZO", ESFUERZO_POR_DEFECTO).strip(),
        usar_fallback=valores.get("USAR_FALLBACK", "1").strip().lower() not in ("0", "false", "no"),
        vertexai=usar_vertexai,
    )
