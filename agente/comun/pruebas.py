"""Doble de prueba de `ClienteLLM`: respuestas guionizadas, sin red ni llave.

Sirve para probar la lógica de cada patrón (el bucle, el enrutado, la
aprobación humana...) sin gastar tokens:

    cliente = ClienteGuion([
        respuesta_herramienta("consultar_clima", {"ciudad": "La Paz"}),
        respuesta_texto("En La Paz hace 12 °C."),
    ])
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

from .cliente import Uso


def _mensaje(bloques: list, stop_reason: str) -> SimpleNamespace:
    uso = SimpleNamespace(input_tokens=0, output_tokens=0)
    return SimpleNamespace(content=bloques, stop_reason=stop_reason, usage=uso)


def respuesta_texto(texto: str, pensamiento: str | None = None) -> SimpleNamespace:
    """Mensaje final del modelo, solo con texto."""
    bloques = []
    if pensamiento:
        bloques.append(SimpleNamespace(type="thinking", thinking=pensamiento))
    bloques.append(SimpleNamespace(type="text", text=texto))
    return _mensaje(bloques, "end_turn")


def respuesta_herramienta(
    nombre: str,
    entrada: dict,
    id_llamada: str = "toolu_prueba",
    pensamiento: str | None = None,
) -> SimpleNamespace:
    """Mensaje en el que el modelo pide ejecutar una herramienta."""
    return respuesta_herramientas([(nombre, entrada, id_llamada)], pensamiento)


def respuesta_herramientas(
    llamadas: list[tuple[str, dict, str]], pensamiento: str | None = None
) -> SimpleNamespace:
    """Mensaje con varias llamadas a herramientas en el mismo turno."""
    bloques = []
    if pensamiento:
        bloques.append(SimpleNamespace(type="thinking", thinking=pensamiento))
    for nombre, entrada, id_llamada in llamadas:
        bloques.append(SimpleNamespace(type="tool_use", name=nombre, input=entrada, id=id_llamada))
    return _mensaje(bloques, "tool_use")


class ClienteGuion:
    """Imita la interfaz de `ClienteLLM` devolviendo respuestas preparadas.

    Acepta una lista (se consume en orden) o una función `responder` que
    recibe (tipo, mensajes, opciones) y devuelve la respuesta; la función es
    útil cuando las llamadas ocurren en paralelo y el orden no es fijo.
    """

    def __init__(
        self,
        respuestas: list | None = None,
        responder: Callable[[str, Any, dict], Any] | None = None,
    ) -> None:
        self._respuestas = list(respuestas or [])
        self._responder = responder
        self.llamadas: list[dict] = []
        self.uso = Uso()
        self.config = SimpleNamespace(
            modelo="modelo-de-prueba", modelo_rapido="modelo-rapido-de-prueba", esfuerzo="low"
        )

    def _siguiente(self, tipo: str, mensajes: Any, opciones: dict) -> Any:
        self.llamadas.append({"tipo": tipo, "mensajes": mensajes, **opciones})
        self.uso.llamadas += 1
        if self._responder is not None:
            return self._responder(tipo, mensajes, opciones)
        if not self._respuestas:
            raise AssertionError("ClienteGuion se quedó sin respuestas preparadas.")
        return self._respuestas.pop(0)

    def completar(self, mensajes: Any, **opciones: Any) -> Any:
        return self._siguiente("completar", mensajes, opciones)

    def estructurado(self, esquema: type, mensajes: Any, **opciones: Any) -> Any:
        respuesta = self._siguiente("estructurado", mensajes, {"esquema": esquema, **opciones})
        return respuesta if isinstance(respuesta, esquema) else esquema.model_validate(respuesta)

    async def acompletar(self, mensajes: Any, **opciones: Any) -> Any:
        return self.completar(mensajes, **opciones)

    async def aestructurado(self, esquema: type, mensajes: Any, **opciones: Any) -> Any:
        return self.estructurado(esquema, mensajes, **opciones)
