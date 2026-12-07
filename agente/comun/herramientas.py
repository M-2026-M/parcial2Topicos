"""Herramientas: funciones de Python que el modelo puede pedir ejecutar.

Una herramienta tiene tres partes que el modelo lee (nombre, descripción y
esquema de parámetros) y una que solo usa nuestro código (la función).
El modelo nunca ejecuta nada: devuelve un bloque `tool_use` con el nombre y
los argumentos, y es nuestro programa el que llama a la función.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Herramienta:
    """Una función de Python descrita para que el modelo sepa cuándo usarla."""

    nombre: str
    descripcion: str
    funcion: Callable[..., Any]
    parametros: dict[str, dict] = field(default_factory=dict)
    requeridos: list[str] | None = None

    def a_api(self) -> dict:
        """Definición en el formato que espera la Messages API."""
        requeridos = self.requeridos if self.requeridos is not None else list(self.parametros)
        return {
            "name": self.nombre,
            "description": self.descripcion,
            "input_schema": {
                "type": "object",
                "properties": self.parametros,
                "required": requeridos,
                "additionalProperties": False,
            },
        }

    def ejecutar(self, entrada: dict) -> str:
        """Llama a la función con los argumentos del modelo y devuelve texto."""
        resultado = self.funcion(**entrada)
        if isinstance(resultado, str):
            return resultado
        return json.dumps(resultado, ensure_ascii=False, default=str)


class RegistroHerramientas:
    """Catálogo de herramientas disponibles para un agente."""

    def __init__(self, herramientas: list[Herramienta]) -> None:
        self._por_nombre = {h.nombre: h for h in herramientas}

    def __contains__(self, nombre: str) -> bool:
        return nombre in self._por_nombre

    def nombres(self) -> list[str]:
        """Nombres de las herramientas registradas."""
        return list(self._por_nombre)

    def a_api(self) -> list[dict]:
        """Lista de definiciones para el parámetro `tools` de la API."""
        return [h.a_api() for h in self._por_nombre.values()]

    def ejecutar(self, nombre: str, entrada: dict) -> tuple[str, bool]:
        """Ejecuta una herramienta. Devuelve (texto, es_error).

        Los errores no detienen al agente: se devuelven como texto para que el
        modelo los lea y decida qué hacer (corregir argumentos, probar otra vía).
        """
        herramienta = self._por_nombre.get(nombre)
        if herramienta is None:
            disponibles = ", ".join(self._por_nombre)
            return f"La herramienta '{nombre}' no existe. Disponibles: {disponibles}.", True
        try:
            return herramienta.ejecutar(entrada), False
        except Exception as error:  # el modelo debe enterarse de cualquier fallo
            return f"Error al ejecutar {nombre}: {type(error).__name__}: {error}", True

    def resolver(self, llamada: Any) -> dict:
        """Ejecuta un bloque `tool_use` y arma el bloque `tool_result`."""
        contenido, es_error = self.ejecutar(llamada.name, dict(llamada.input))
        return resultado_herramienta(llamada.id, contenido, es_error)


def resultado_herramienta(id_llamada: str, contenido: str, es_error: bool = False) -> dict:
    """Bloque `tool_result` que responde a un `tool_use` con el mismo id."""
    bloque = {"type": "tool_result", "tool_use_id": id_llamada, "content": contenido}
    if es_error:
        bloque["is_error"] = True
    return bloque
