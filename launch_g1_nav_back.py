"""Mismo recorrido que launch_g1_nav.py, pero con el "cerebro" en el backend: la navegacion autonoma la calcula el backend (/navegacion/...)
y el detector de danos tambien (/detector/evaluar). Esta simulacion pone solo el cuerpo del robot: la marcha, los sensores, el SLAM y las fotos.

Necesita el backend prendido (python main.py en g1-inspection-backend). No hace falta el servidor_detector.py aparte.

Uso:  .venv\\Scripts\\python launch_g1_nav_back.py              (dormitorio)
      .venv\\Scripts\\python launch_g1_nav_back.py hospital
Salas: edificio (el de Christian), dormitorio, hospital, ruina, abandonada, tottie
Opcional: G1_BACKEND=http://otra-pc:8000 para usar un backend en otra computadora."""
import os
import runpy
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(AQUI)
sys.path.insert(0, AQUI)

SALAS = {"edificio": "edificio_informe", "dormitorio": "escaneo_dormitorio", "hospital": "escaneo_hospital",
         "ruina": "escaneo_ruina", "abandonada": "escaneo_abandonada", "tottie": "escaneo_tottie"}
sala = sys.argv[1] if len(sys.argv) > 1 else "dormitorio"
if sala not in SALAS:
    raise SystemExit(f"sala desconocida: {sala}. Opciones: {', '.join(SALAS)}")
os.environ["G1_ESCENARIO"] = SALAS[sala]
os.environ.setdefault("G1_NAV_CONFIG", os.path.join("escaneos", "prueba_integral", "config_prueba_integral_back.yaml"))

import navegacion_back

navegacion_back.activar()
sys.argv = [os.path.join(AQUI, "launch_g1_nav.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
