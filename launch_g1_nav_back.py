"""Mismo recorrido que launch_g1_nav.py, pero con el "cerebro" en el backend: la navegacion autonoma la calcula el backend (/navegacion/...)
y el detector de danos tambien (/detector/evaluar). Esta simulacion pone solo el cuerpo del robot: la marcha, los sensores, el SLAM y las fotos.

Necesita el backend prendido (python main.py en g1-inspection-backend). No hace falta el servidor_detector.py aparte.

Uso:  .venv\\Scripts\\python launch_g1_nav_back.py              (dormitorio)
      .venv\\Scripts\\python launch_g1_nav_back.py hospital
Salas: edificio (el de Christian), dormitorio, hospital, ruina, abandonada, tottie, castillo, pompeya, muelle, escalera, salas_ruinas, pasillo, fabrica, torre, bunker, torre_chica, pyx
Opcional: G1_BACKEND=http://otra-pc:8000 para usar un backend en otra computadora."""
import json
import os
import runpy
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
os.chdir(AQUI)
sys.path.insert(0, AQUI)

SALAS = {"edificio": "edificio_informe", "dormitorio": "escaneo_dormitorio", "hospital": "escaneo_hospital",
         "ruina": "escaneo_ruina", "abandonada": "escaneo_abandonada", "tottie": "escaneo_tottie", "castillo": "escaneo_castillo", "pompeya": "escaneo_pompeya",
         "muelle": "escaneo_muelle", "escalera": "escaneo_escalera",
         "salas_ruinas": "escaneo_salas_ruinas",
         "pasillo": "escaneo_pasillo", "fabrica": "escaneo_fabrica",
         "torre": "escaneo_torre", "bunker": "escaneo_bunker",
         "torre_chica": "escaneo_torre_chica",
         "pyx": "escaneo_pyx"}
sala = sys.argv[1] if len(sys.argv) > 1 else "dormitorio"
DEMO = sala.endswith("_demo")   # <sala>_demo: corrida corta para la presentacion (config_demo.yaml y LiDAR mas liviano)
if DEMO:
    sala = sala[:-len("_demo")]
    os.environ.setdefault("G1_NAV_CONFIG", os.path.join("escaneos", "prueba_integral", "config_demo.yaml"))
    os.environ.setdefault("G1_LIDAR_HZ", "5")
    os.environ.setdefault("G1_LIDAR_PASO_AZ", "2")
    os.environ.setdefault("G1_LIDAR_N_ELEV", "8")
    RECORRIDO_DEMO = {"torre_chica": [[-1.55, -0.3], [-0.55, -1.6], [1.45, -0.7], [1.45, 0.9], [1.35, 2.7], [-0.35, 2.7], [-1.55, 3.9], [-1.55, 1.6]],   # vuelta por la sala antes de inspeccionar (puntos con 0.9 m libres alrededor)
                      "torre": [[-0.35, 2.3], [-2.55, 4.7], [-2.55, 1.6], [-2.45, -1.6], [-0.85, -4.0], [2.55, -2.3], [2.55, 1.2], [1.35, 3.8]],
                      "fabrica": [[0.65, 1.3], [-1.15, 1.6], [-0.25, -1.5], [1.35, -1.2], [3.15, -1.3], [4.45, -0.1], [5.05, 1.5], [4.45, -0.1], [3.15, -1.3], [1.35, -1.2], [-0.25, -1.5]]}
    os.environ.setdefault("G1_RECORRIDO_MIN_S", "180")   # da vueltas hasta que pasen 3 minutos reales (con ventana el primer dano aparece a los 7); despues barrido y danos (aparecen cerca de los 5 minutos)
    if sala in RECORRIDO_DEMO:
        os.environ.setdefault("G1_RECORRIDO", json.dumps(RECORRIDO_DEMO[sala]))
if sala not in SALAS:
    raise SystemExit(f"sala desconocida: {sala}. Opciones: {', '.join(SALAS)}")
os.environ["G1_ESCENARIO"] = SALAS[sala]
COBERTURA_POR_SALA = {"torre": 50, "torre_chica": 60, "pyx": 40}   # % de pared del barrido antes de la inspeccion fina, si la sala no usa el del yaml (la torre es grande: con 80 tarda mucho)
if sala in COBERTURA_POR_SALA and not DEMO:
    os.environ.setdefault("G1_COBERTURA_OBJETIVO", str(COBERTURA_POR_SALA[sala]))
os.environ.setdefault("G1_NAV_CONFIG", os.path.join("escaneos", "prueba_integral", "config_prueba_integral_back.yaml"))

import navegacion_back

navegacion_back.activar()
sys.argv = [os.path.join(AQUI, "launch_g1_nav.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
