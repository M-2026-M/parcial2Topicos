"""Traza en consola, archivo de log y memoria para cada paso del agente.

No requiere librerías externas (como `rich`): imprime texto limpio compatible
con UTF-8 en consolas de Windows, guarda cada evento con marca de tiempo en
`agente/logs/ejecucion.log` y conserva la lista estructurada en memoria
accesible mediante `obtener_registro()`.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
RUTA_LOG_DEFECTO = RAIZ_PROYECTO / "agente" / "logs" / "ejecucion.log"


class Traza:
    """Registra los eventos de un agente en memoria, archivo UTF-8 y consola."""

    def __init__(
        self,
        activa: bool = True,
        archivo_log: str | Path | None = RUTA_LOG_DEFECTO,
    ) -> None:
        self.activa = activa
        self.archivo_log = Path(archivo_log) if archivo_log is not None else None
        self._eventos: list[dict[str, Any]] = []

    def obtener_registro(self) -> list[dict[str, Any]]:
        """Devuelve una copia de la lista estructurada de eventos registrados en memoria."""
        return [dict(evento) for evento in self._eventos]

    def limpiar_registro(self) -> None:
        """Limpia los eventos almacenados en memoria para esta instancia."""
        self._eventos.clear()

    def _marca_tiempo(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _escribir_consola(self, linea: str) -> None:
        if not self.activa:
            return
        try:
            print(linea)
        except UnicodeEncodeError:
            codificacion = getattr(sys.stdout, "encoding", None) or "utf-8"
            segura = linea.encode(codificacion, errors="replace").decode(codificacion, errors="replace")
            print(segura)

    def _escribir_archivo(self, timestamp: str, tipo: str, detalle: str) -> None:
        if self.archivo_log is None:
            return
        self.archivo_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.archivo_log, mode="a", encoding="utf-8") as archivo:
            archivo.write(f"[{timestamp}] [{tipo}] {detalle}\n")

    def _registrar(self, tipo: str, texto: str, detalle_extra: Any = None, linea_consola: str | None = None) -> None:
        timestamp = self._marca_tiempo()
        evento: dict[str, Any] = {
            "timestamp": timestamp,
            "tipo": tipo,
            "mensaje": texto,
        }
        if detalle_extra is not None:
            evento["detalle"] = detalle_extra
        self._eventos.append(evento)

        linea_log = texto if detalle_extra is None else f"{texto} | {json.dumps(detalle_extra, ensure_ascii=False, default=str)}"
        self._escribir_archivo(timestamp, tipo.upper(), linea_log)
        self._escribir_consola(linea_consola if linea_consola is not None else f"[{timestamp}] [{tipo.upper()}] {texto}")

    def titulo(self, texto: str, subtitulo: str | None = None) -> None:
        """Encabezado de la ejecución (nombre del patrón y del caso)."""
        completo = f"{texto} — {subtitulo}" if subtitulo else texto
        borde = "=" * min(max(len(completo), 40), 78)
        self._registrar(
            "titulo",
            completo,
            linea_consola=f"\n{borde}\n{completo}\n{borde}",
        )

    def seccion(self, texto: str) -> None:
        """Separador para una etapa (por ejemplo, 'Iteración 1')."""
        self._registrar("seccion", texto, linea_consola=f"\n--- {texto} ---")

    def entrada(self, texto: str) -> None:
        """Lo que pidió el usuario."""
        self._registrar("entrada", texto, linea_consola=f"Usuario: {texto}")

    def pensamiento(self, texto: str) -> None:
        """Resumen del razonamiento del modelo."""
        if texto:
            self._registrar("pensamiento", texto, linea_consola=f"Pensamiento: {texto}")

    def accion(self, nombre: str, entrada: Any = None) -> None:
        """Herramienta (o código) que el modelo decidió ejecutar."""
        detalle = "" if entrada is None else json.dumps(entrada, ensure_ascii=False, default=str)
        consola = f"Accion: {nombre}" + (f" {detalle}" if detalle else "")
        self._registrar("accion", nombre, detalle_extra=entrada, linea_consola=consola)

    def observacion(self, texto: str, es_error: bool = False, limite: int = 600) -> None:
        """Resultado que devolvió la herramienta."""
        recorte = texto if len(texto) <= limite else texto[:limite] + " ..."
        tipo = "observacion_error" if es_error else "observacion"
        prefijo = "Observacion (ERROR)" if es_error else "Observacion"
        self._registrar(tipo, recorte, detalle_extra={"es_error": es_error}, linea_consola=f"{prefijo}: {recorte}")

    def nota(self, etiqueta: str, texto: str = "", estilo: str = "blue") -> None:
        """Mensaje libre con etiqueta (por ejemplo 'Ruta', 'Harness', 'Error')."""
        del estilo  # mantenido por compatibilidad de firma
        mensaje = f"{etiqueta} {texto}".strip()
        self._registrar("nota", mensaje, linea_consola=mensaje)

    def codigo(self, codigo: str, lenguaje: str = "python") -> None:
        """Bloque de código generado (CodeAct)."""
        self._registrar(
            "codigo",
            codigo,
            detalle_extra={"lenguaje": lenguaje},
            linea_consola=f"--- Codigo ({lenguaje}) ---\n{codigo}\n--- Fin Codigo ---",
        )

    def respuesta(self, texto: str, titulo: str = "Respuesta final") -> None:
        """Respuesta final del agente."""
        self._registrar("respuesta", texto, detalle_extra={"titulo": titulo}, linea_consola=f"\n[{titulo}]\n{texto}")

    def uso(self, uso: Any) -> None:
        """Resumen de llamadas, tokens y costo estimado."""
        modelos = ", ".join(f"{m} x{n}" for m, n in getattr(uso, "por_modelo", {}).items())
        resumen = (
            f"{getattr(uso, 'llamadas', 0)} llamadas al modelo | "
            f"{getattr(uso, 'tokens_entrada', 0):,} tokens entrada | "
            f"{getattr(uso, 'tokens_salida', 0):,} tokens salida"
            + (f" ({modelos})" if modelos else "")
        )
        self._registrar("uso", resumen, linea_consola=f"Uso: {resumen}")
