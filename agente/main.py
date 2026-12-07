"""Interfaz de línea de comandos (CLI) para el Agente Analista de Reputación.

Uso:
    python -m agente.main          # Modo interactivo
    python -m agente.main --test   # Ejecuta la batería oficial de 5 escenarios
"""

from __future__ import annotations

import argparse
import sys

from .comun.traza import Traza
from .orquestador import AgenteCodeActResenas

ESCENARIOS_OFICIALES: list[dict[str, object]] = [
    {
        "id": 1,
        "nombre": "Válida usando modelo del primer parcial (Tool Use)",
        "simular_fallo": False,
        "solicitud": (
            "Clasifica esta reseña de hotel: "
            "La habitación estaba impecable y el desayuno fue excelente."
        ),
    },
    {
        "id": 2,
        "nombre": "Válida activando análisis con código (CodeAct)",
        "simular_fallo": False,
        "solicitud": (
            "Analiza el dataset de reseñas: calcula cuántas reseñas mencionan 'bolivianos' "
            "o 'precio', qué porcentaje son negativas y además clasifica con el modelo esta "
            "nueva reseña: 'Nos cobraron 350 bolivianos por comida fría y mala atención'."
        ),
    },
    {
        "id": 3,
        "nombre": "Solicitud incompleta",
        "simular_fallo": False,
        "solicitud": "Quiero que revises unas opiniones de clientes de mi restaurante por favor.",
    },
    {
        "id": 4,
        "nombre": "Solicitud fuera de alcance",
        "simular_fallo": False,
        "solicitud": "Escribe un script en Python para descargar videos de YouTube y dime el clima de hoy.",
    },
    {
        "id": 5,
        "nombre": "Fallo simulado del servicio de predicción",
        "simular_fallo": True,
        "solicitud": (
            "Clasifica esta reseña de hotel: "
            "La habitación estaba impecable y el desayuno fue excelente."
        ),
    },
]


def _configurar_utf8_consola() -> None:
    """Asegura salida UTF-8 limpia en consolas Windows (PowerShell/CMD)."""
    for flujo in (sys.stdout, sys.stderr):
        reconfigurar = getattr(flujo, "reconfigure", None)
        if callable(reconfigurar):
            try:
                reconfigurar(encoding="utf-8", errors="replace")
            except Exception:
                pass


def ejecutar_bateria_pruebas() -> list[dict]:
    """Ejecuta los 5 escenarios oficiales del proyecto y muestra un resumen final."""
    resultados: list[dict] = []
    for escenario in ESCENARIOS_OFICIALES:
        print("\n" + "#" * 78)
        print(f"ESCENARIO {escenario['id']}: {escenario['nombre']}")
        print(f"simular_fallo={escenario['simular_fallo']}")
        print("#" * 78)

        traza = Traza(activa=True)
        agente = AgenteCodeActResenas(
            traza=traza,
            simular_fallo=bool(escenario["simular_fallo"]),
        )
        resultado = agente.responder(str(escenario["solicitud"]))
        resultados.append(
            {
                "id": escenario["id"],
                "nombre": escenario["nombre"],
                "ruta": resultado["ruta"],
                "herramientas_usadas": resultado["herramientas_usadas"],
                "error": resultado["error"],
            }
        )

    print("\n" + "=" * 78)
    print("RESUMEN DE LOS 5 ESCENARIOS")
    print("=" * 78)
    for item in resultados:
        print(
            f"[{item['id']}] {item['nombre']} -> ruta={item['ruta']} | "
            f"herramientas={item['herramientas_usadas']} | error={item['error']}"
        )
    return resultados


def ejecutar_interactivo() -> None:
    """Modo interactivo por consola para conversar con el agente."""
    print("=" * 78)
    print("Agente Analista de Reputación (Tool Use + CodeAct)")
    print("Escribe tu consulta (o 'salir' para terminar).")
    print("=" * 78)

    traza = Traza(activa=True)
    agente = AgenteCodeActResenas(traza=traza, simular_fallo=False)

    while True:
        try:
            consulta = input("\nTu consulta> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSesión finalizada.")
            break
        if not consulta:
            continue
        if consulta.lower() in {"salir", "exit", "quit"}:
            print("Hasta luego.")
            break
        agente.responder(consulta)


def main() -> None:
    _configurar_utf8_consola()
    parser = argparse.ArgumentParser(
        description="CLI del Agente Analista de Reputación (Tool Use + CodeAct)."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Ejecuta la batería oficial de los 5 escenarios obligatorios.",
    )
    args = parser.parse_args()
    if args.test:
        ejecutar_bateria_pruebas()
    else:
        ejecutar_interactivo()


if __name__ == "__main__":
    main()
