"""Cliente LLM sobre el SDK oficial `google-genai` para Google Gemini.

Conserva las mismas abstracciones y nombres en español (`ClienteLLM`, `Uso`,
`RespuestaRechazada`, `texto_de`, `pensamientos_de`, `llamadas_de`) para que los
patrones agénticos funcionen sin dependencias de Anthropic ni frameworks externos.

Soporta:
- Function calling traduciendo `input_schema` a `FunctionDeclaration` (`parameters_json_schema`).
- Preservación de `thought_signature` entre turnos multi-vuelta.
- Reintentos con espera exponencial corta ante errores transitorios `429` por minuto
  (cortando de inmediato si el límite es diario), `503 UNAVAILABLE` y cortes de socket
  en Windows (`httpx`/`httpx2`, `ConnectionResetError`, `WinError 10054`), recreando
  `genai.Client` tras errores de red.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

try:
    import httpx2
except ImportError:  # pragma: no cover - httpx2 acompaña a google-genai
    httpx2 = None

from .config import Config

T = TypeVar("T", bound=BaseModel)

# Precios referenciales USD por millón de tokens (entrada, salida). Solo estimación.
PRECIOS: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-4-hydrogen": (0.15, 0.60),
}

Mensajes = str | list[dict[str, Any]]

_INDICADORES_CUOTA_DIARIA = (
    "perday",
    "per day",
    "daily",
    "generaterequestsperday",
    "requestsperday",
    "limit: 0",
)


def _tipos_error_red() -> tuple[type[BaseException], ...]:
    tipos: list[type[BaseException]] = [
        httpx.ReadError,
        httpx.ConnectError,
        httpx.RemoteProtocolError,
        httpx.TimeoutException,
        ConnectionResetError,
        TimeoutError,
    ]
    if httpx2 is not None:
        for nombre in ("ReadError", "ConnectError", "RemoteProtocolError", "TimeoutException"):
            clase = getattr(httpx2, nombre, None)
            if isinstance(clase, type):
                tipos.append(clase)
    return tuple(tipos)


ERRORES_RED = _tipos_error_red()


class RespuestaRechazada(RuntimeError):
    """El modelo declinó responder por seguridad o bloqueo."""


@dataclass
class Uso:
    """Contador de llamadas y tokens de una ejecución."""

    llamadas: int = 0
    tokens_entrada: int = 0
    tokens_salida: int = 0
    costo_usd: float = 0.0
    por_modelo: dict[str, int] = field(default_factory=dict)

    def registrar(self, modelo: str, usage: Any) -> None:
        """Suma el uso de una respuesta de la API."""
        entrada = (
            getattr(usage, "prompt_token_count", None)
            or getattr(usage, "input_tokens", 0)
            or 0
        )
        salida = (
            getattr(usage, "candidates_token_count", None)
            or getattr(usage, "output_tokens", 0)
            or 0
        )
        precio_entrada, precio_salida = PRECIOS.get(modelo, (0.0, 0.0))
        self.llamadas += 1
        self.tokens_entrada += int(entrada)
        self.tokens_salida += int(salida)
        self.costo_usd += (entrada * precio_entrada + salida * precio_salida) / 1_000_000
        self.por_modelo[modelo] = self.por_modelo.get(modelo, 0) + 1


class ClienteLLM:
    """Envoltura delgada de `google-genai` con reintentos y soporte de herramientas."""

    def __init__(self, config: Config, max_reintentos: int = 3, espera_base: float = 2.0) -> None:
        self.config = config
        self.uso = Uso()
        self.max_reintentos = max_reintentos
        self.espera_base = espera_base
        self._sync = self._crear_cliente()

    def _crear_cliente(self) -> genai.Client:
        """Crea una instancia fresca de `genai.Client`."""
        kwargs: dict[str, Any] = {"api_key": self.config.api_key}
        if self.config.vertexai:
            kwargs["vertexai"] = True
        return genai.Client(**kwargs)

    def _es_error_red(self, error: BaseException) -> bool:
        """Detecta cortes de socket o timeouts en Windows (`10054`, `httpx`, etc.)."""
        if isinstance(error, ERRORES_RED):
            return True
        if isinstance(error, OSError) and (
            getattr(error, "winerror", None) == 10054 or "10054" in str(error)
        ):
            return True
        texto = str(error).lower()
        return any(
            marca in texto
            for marca in ("10054", "connection reset", "readerror", "connecterror", "remoteprotocolerror")
        )

    def _clasificar_api_error(self, error: genai_errors.APIError) -> tuple[bool, bool]:
        """Devuelve `(reintentar, es_error_red)` para un `APIError` de Gemini."""
        codigo = getattr(error, "code", None)
        mensaje = str(error).lower()
        if codigo == 429 or "429" in mensaje or "resource_exhausted" in mensaje:
            if any(ind in mensaje for ind in _INDICADORES_CUOTA_DIARIA):
                return False, False
            return True, False
        if (
            codigo in (500, 502, 503, 504)
            or any(
                marca in mensaje
                for marca in ("unavailable", "503", "high demand", "no capacity available", "overloaded")
            )
        ):
            return True, False
        return False, False

    def _es_error_saturacion(self, error: BaseException) -> bool:
        """Detecta errores 503 / saturación de capacidad en el modelo principal."""
        codigo = getattr(error, "code", None)
        mensaje = str(error).lower()
        return codigo == 503 or any(
            marca in mensaje
            for marca in ("503", "unavailable", "high demand", "no capacity available", "overloaded")
        )

    def _traducir_herramientas(self, herramientas: list[dict] | None) -> list[types.Tool] | None:
        """Traduce herramientas con `input_schema` a `types.Tool` de Gemini."""
        if not herramientas:
            return None
        declaraciones: list[types.FunctionDeclaration] = []
        for h in herramientas:
            esquema = dict(h.get("input_schema", {"type": "object", "properties": {}}))
            esquema.pop("additionalProperties", None)
            declaraciones.append(
                types.FunctionDeclaration(
                    name=h["name"],
                    description=h.get("description", ""),
                    parameters_json_schema=esquema,
                )
            )
        return [types.Tool(function_declarations=declaraciones)]

    def _traducir_mensajes(self, mensajes: Mensajes) -> list[types.Content]:
        """Convierte mensajes estilo lista de turnos a `list[types.Content]` de Gemini."""
        if isinstance(mensajes, str):
            return [types.Content(role="user", parts=[types.Part.from_text(text=mensajes)])]

        contenidos: list[types.Content] = []
        nombres_por_id: dict[str, str] = {}

        for turno in mensajes:
            rol = turno.get("role", "user")
            contenido = turno.get("content", "")

            if rol == "assistant":
                partes: list[types.Part] = []
                if isinstance(contenido, str):
                    partes.append(types.Part.from_text(text=contenido))
                else:
                    for bloque in contenido:
                        tipo = getattr(bloque, "type", None)
                        if tipo == "tool_use":
                            nombres_por_id[bloque.id] = bloque.name

                        raw_part = getattr(bloque, "_raw_part", None)
                        if isinstance(raw_part, types.Part):
                            partes.append(raw_part)
                            continue

                        firma = getattr(bloque, "thought_signature", None)
                        if tipo == "thinking":
                            partes.append(
                                types.Part(
                                    text=getattr(bloque, "thinking", ""),
                                    thought=True,
                                    thought_signature=firma,
                                )
                            )
                        elif tipo == "tool_use":
                            partes.append(
                                types.Part(
                                    function_call=types.FunctionCall(
                                        id=getattr(bloque, "id", None),
                                        name=bloque.name,
                                        args=dict(bloque.input or {}),
                                    ),
                                    thought_signature=firma,
                                )
                            )
                        else:
                            partes.append(
                                types.Part(
                                    text=getattr(bloque, "text", str(bloque)),
                                    thought_signature=firma,
                                )
                            )
                if partes:
                    contenidos.append(types.Content(role="model", parts=partes))
                continue

            # Turno "user"
            if isinstance(contenido, str):
                contenidos.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=contenido)])
                )
            elif isinstance(contenido, list):
                partes_user: list[types.Part] = []
                for item in contenido:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        id_llamada = item.get("tool_use_id", "")
                        nombre_fn = item.get("name") or nombres_por_id.get(id_llamada, "herramienta")
                        texto_res = item.get("content", "")
                        try:
                            datos_json = json.loads(texto_res)
                            if not isinstance(datos_json, dict):
                                datos_json = {"resultado": datos_json}
                        except (TypeError, ValueError):
                            datos_json = {"resultado": str(texto_res)}
                        if item.get("is_error"):
                            payload = {"error": str(texto_res)}
                        else:
                            payload = datos_json
                        partes_user.append(
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=id_llamada or None,
                                    name=nombre_fn,
                                    response=payload,
                                )
                            )
                        )
                    elif isinstance(item, dict) and "text" in item:
                        partes_user.append(types.Part.from_text(text=str(item["text"])))
                    else:
                        partes_user.append(types.Part.from_text(text=str(item)))
                if partes_user:
                    contenidos.append(types.Content(role="user", parts=partes_user))
            else:
                contenidos.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=str(contenido))])
                )

        return contenidos

    def _normalizar_respuesta(self, modelo: str, respuesta: Any) -> SimpleNamespace:
        """Convierte la respuesta de Gemini al formato uniforme esperado por los agentes."""
        self.uso.registrar(modelo, getattr(respuesta, "usage_metadata", None))
        candidatos = getattr(respuesta, "candidates", None) or []
        if not candidatos:
            raise RespuestaRechazada("Gemini no devolvió candidatos de respuesta.")

        candidato = candidatos[0]
        razon_fin = str(getattr(candidato, "finish_reason", "") or "").upper()
        if any(clave in razon_fin for clave in ("SAFETY", "PROHIBITED", "BLOCKLIST", "RECITATION")):
            raise RespuestaRechazada(f"El modelo declinó la petición ({razon_fin}).")

        bloques: list[SimpleNamespace] = []
        hay_tool_use = False
        contenido = getattr(candidato, "content", None)
        partes = getattr(contenido, "parts", None) or []

        for idx, part in enumerate(partes):
            firma = getattr(part, "thought_signature", None)
            if getattr(part, "function_call", None) is not None:
                hay_tool_use = True
                fc = part.function_call
                id_call = getattr(fc, "id", None) or f"gemini_call_{self.uso.llamadas}_{idx}"
                args = dict(getattr(fc, "args", None) or {})
                bloques.append(
                    SimpleNamespace(
                        type="tool_use",
                        id=id_call,
                        name=fc.name,
                        input=args,
                        thought_signature=firma,
                        _raw_part=part,
                    )
                )
            elif getattr(part, "thought", False) and getattr(part, "text", None):
                bloques.append(
                    SimpleNamespace(
                        type="thinking",
                        thinking=part.text,
                        thought_signature=firma,
                        _raw_part=part,
                    )
                )
            elif getattr(part, "text", None):
                bloques.append(
                    SimpleNamespace(
                        type="text",
                        text=part.text,
                        thought_signature=firma,
                        _raw_part=part,
                    )
                )

        stop_reason = "tool_use" if hay_tool_use else "end_turn"
        return SimpleNamespace(
            content=bloques,
            stop_reason=stop_reason,
            usage=getattr(respuesta, "usage_metadata", None),
            model=modelo,
        )

    def _completar_con_modelo(
        self,
        modelo_objetivo: str,
        contenidos: list[types.Content],
        config_gen: types.GenerateContentConfig,
    ) -> Any:
        """Ejecuta `generate_content` sobre un modelo concreto aplicando reintentos."""
        ultimo_error: BaseException | None = None
        for intento in range(self.max_reintentos + 1):
            try:
                respuesta = self._sync.models.generate_content(
                    model=modelo_objetivo,
                    contents=contenidos,
                    config=config_gen,
                )
                return self._normalizar_respuesta(modelo_objetivo, respuesta)
            except genai_errors.APIError as error:
                ultimo_error = error
                reintentar, _ = self._clasificar_api_error(error)
                if not reintentar or intento >= self.max_reintentos:
                    raise
                time.sleep(self.espera_base * (2**intento))
            except Exception as error:
                ultimo_error = error
                if not self._es_error_red(error) or intento >= self.max_reintentos:
                    raise
                self._sync = self._crear_cliente()
                time.sleep(self.espera_base * (2**intento))

        if ultimo_error is not None:  # pragma: no cover
            raise ultimo_error
        raise RuntimeError("No se obtuvo respuesta del modelo Gemini.")

    def completar(
        self,
        mensajes: Mensajes,
        *,
        sistema: str | None = None,
        herramientas: list[dict] | None = None,
        modelo: str | None = None,
        esfuerzo: str | None = None,
        max_tokens: int = 8192,
    ) -> Any:
        """Ejecuta una llamada síncrona a Gemini con reintentos y fallback ante 503."""
        del esfuerzo  # mantenido por compatibilidad con la interfaz del docente
        modelo_activo = modelo or self.config.modelo
        contenidos = self._traducir_mensajes(mensajes)
        herramientas_gemini = self._traducir_herramientas(herramientas)

        config_gen = types.GenerateContentConfig(
            system_instruction=sistema or None,
            tools=herramientas_gemini,
            max_output_tokens=max_tokens,
            temperature=0.2,
        )

        try:
            return self._completar_con_modelo(modelo_activo, contenidos, config_gen)
        except genai_errors.APIError as error:
            modelo_rapido = (self.config.modelo_rapido or "").strip()
            puede_fallback = (
                self.config.usar_fallback
                and bool(modelo_rapido)
                and modelo_rapido != modelo_activo
                and self._es_error_saturacion(error)
            )
            if not puede_fallback:
                raise
            return self._completar_con_modelo(modelo_rapido, contenidos, config_gen)

    def estructurado(
        self,
        esquema: type[T],
        mensajes: Mensajes,
        *,
        sistema: str | None = None,
        modelo: str | None = None,
        esfuerzo: str | None = None,
        max_tokens: int = 8192,
    ) -> T:
        """Llamada con salida estructurada validada por Pydantic."""
        del esfuerzo
        modelo_activo = modelo or self.config.modelo
        contenidos = self._traducir_mensajes(mensajes)
        config_gen = types.GenerateContentConfig(
            system_instruction=sistema or None,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            response_schema=esquema,
        )
        respuesta = self._sync.models.generate_content(
            model=modelo_activo,
            contents=contenidos,
            config=config_gen,
        )
        self.uso.registrar(modelo_activo, getattr(respuesta, "usage_metadata", None))
        if getattr(respuesta, "parsed", None) is not None:
            return respuesta.parsed
        return esquema.model_validate_json(respuesta.text)


# ---------------------------------------------------------------------- #
# Lectura de un mensaje de respuesta (compatible con ClienteGuion)
# ---------------------------------------------------------------------- #
def texto_de(mensaje: Any) -> str:
    """Une todos los bloques de texto de la respuesta."""
    return "\n".join(b.text for b in mensaje.content if b.type == "text").strip()


def pensamientos_de(mensaje: Any) -> list[str]:
    """Resúmenes del razonamiento del modelo (pueden venir vacíos)."""
    return [
        b.thinking.strip()
        for b in mensaje.content
        if b.type == "thinking" and getattr(b, "thinking", "").strip()
    ]


def llamadas_de(mensaje: Any) -> list[Any]:
    """Bloques `tool_use`: las herramientas que el modelo pidió ejecutar."""
    return [b for b in mensaje.content if b.type == "tool_use"]
