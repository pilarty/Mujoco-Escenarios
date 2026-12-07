"""Hace que la navegacion autonoma del robot simulado la calcule el backend (rutas /navegacion/... de g1-inspection-backend).

El robot (esta simulacion) se queda con lo que necesita el cuerpo: la politica de marcha, el SLAM, los sensores, el control fino de llegada y orientacion
y las fotos. Las decisiones se las pregunta al backend, que contesta con el mismo codigo (domain/navegacion):
  explorar            a donde ir mientras explora la sala sin mapa
  planificar          la ruta hasta un punto (la usan la exploracion, el barrido y la inspeccion fina)
  replanificar        otra ruta cuando aparece un obstaculo nuevo
  inspeccion_elegir   el proximo punto de vista del barrido de paredes
  cob_foto            sumar una foto a la cobertura de paredes
El formato de las llamadas es codec_navegacion.py, copia identica del que tiene el backend.

Uso: import navegacion_back; navegacion_back.activar()  antes de correr launch_g1_nav.py (lo hace launch_g1_nav_back.py)."""
import atexit
import os
import sys
import time

import numpy as np
import requests

import codec_navegacion as codec

URL = os.environ.get("G1_BACKEND", "http://127.0.0.1:8000").rstrip("/") + "/navegacion/"
_sesion = requests.Session()
_estadisticas = {}
_params = {}


def llamar(nombre, *args):
    """Manda el calculo al backend y devuelve el resultado. Si el backend no contesta, corta la simulacion con un mensaje claro."""
    t0 = time.perf_counter()
    datos = codec.empaquetar(args)
    for intento in range(3):   # el back cierra las conexiones quietas: si justo se corto, se reintenta con una nueva
        try:
            r = _sesion.post(URL + nombre, data=datos, timeout=120)
            break
        except requests.exceptions.ConnectionError as e:
            if intento == 2:
                raise SystemExit(f"[back] el backend no contesta en {URL} ({e}). Prende el backend (python main.py) y volve a correr.")
            print(f"[back] se corto la conexion con el backend en '{nombre}', reintento", flush=True)
            time.sleep(1)
        except requests.exceptions.RequestException as e:
            raise SystemExit(f"[back] el backend no contesta en {URL} ({e}). Prende el backend (python main.py) y volve a correr.")
    if r.status_code != 200:
        raise SystemExit(f"[back] el backend rechazo '{nombre}': {r.status_code} {r.text[:200]}")
    resp = codec.desempaquetar(r.content)
    n, ms_total, ms_back = _estadisticas.get(nombre, (0, 0.0, 0.0))
    _estadisticas[nombre] = (n + 1, ms_total + 1000 * (time.perf_counter() - t0), ms_back + resp["ms"])
    if n == 0:
        print(f"[back] primera llamada a /navegacion/{nombre}: el backend calculo en {resp['ms']:.0f} ms", flush=True)
    return resp["r"]


def _reemplazar(destino, nuevo):
    """El backend devuelve una copia del estado que modifico (ex, cob): se vuelca en el mismo diccionario que tiene el robot."""
    destino.clear()
    destino.update(nuevo)


def _resumen():
    if not _estadisticas:
        return
    print("[back] calculos de navegacion hechos por el backend:")
    for nombre, (n, ms_total, ms_back) in sorted(_estadisticas.items()):
        print(f"[back]   {nombre}: {n} llamadas, {ms_back / n:.0f} ms de calculo y {ms_total / n:.0f} ms con el viaje, en promedio")


def activar():
    raiz = os.path.dirname(os.path.abspath(__file__))
    for carpeta in ("navegacion", "inspeccion_danos"):   # donde estan los modulos desde que se ordeno el repo
        ruta = os.path.join(raiz, carpeta)
        if ruta not in sys.path:
            sys.path.insert(0, ruta)
    import cobertura
    import exploracion
    import inspeccion
    import mapa_vivo
    import planificador
    from slam_vivo import slam_recortar

    def planificar(L, lo, inicio, destino, casco=False):
        return llamar("planificar", L, lo, np.asarray(inicio, dtype=float), np.asarray(destino, dtype=float), bool(casco))

    def replanificar(L, lo, off, nuevas, pos, waypoints, idx, destino):
        return llamar("replanificar", L, lo, off, nuevas, pos, waypoints, idx, destino)

    def explorar_paso(slam, pos, ex, waypoints, idx, llegada):
        L, lo = slam_recortar(slam, margen=40, bajos=True)
        wp, msg, ex_nuevo = llamar("explorar", L, lo, np.asarray(pos, dtype=float), ex, waypoints, idx, llegada)
        _reemplazar(ex, ex_nuevo)
        return wp, msg

    def cob_foto(cob, L, lo, cam_pos, R_cam, depth, f):
        _reemplazar(cob, llamar("cob_foto", cob, L, lo, cam_pos, R_cam, depth, f, dict(_params)))

    crear_original = inspeccion.inspeccion_crear

    def inspeccion_crear(cfg=None):
        cfg = cfg or {}
        _params.clear()
        _params.update({k: cfg[k] for k in ("inspeccion_ganancia_min", "inspeccion_dist_max") if k in cfg})
        return crear_original(cfg)

    def inspeccion_decidir(slam, cob, ins, pos, cam_z, t):
        """Igual que inspeccion.inspeccion_decidir, pero la eleccion del punto de vista y su ruta las hace el backend (inspeccion_elegir)."""
        if ins["t0"] is None:
            ins["t0"] = t
        ins["t_ult"] = t
        if ins["vp"] is not None:
            if t - ins["vp"]["t0"] > inspeccion.T_MAX_PUNTO:
                for e in ins["vp"]["esperados"]:
                    ins["intentos"][e] = ins["intentos"].get(e, 0) + 1
                ins["vp"], ins["listo"], ins["t_ok"] = None, False, None
                return None, "punto de vista abandonado (no llego u orientarse llevo demasiado)"
            return None, ""
        t0 = time.perf_counter()
        L, lo = slam_recortar(slam, margen=40, bajos=True)
        Lv, _ = slam_recortar(slam, margen=40)
        r = llamar("inspeccion_elegir", L, Lv, lo, cob, ins, np.asarray(pos, dtype=float), float(cam_z), dict(_params))
        _reemplazar(cob, r["cob"])
        pct = r["pct"]
        if r["estado"] == "objetivo":
            ins["terminada"] = True
            return None, f"cobertura objetivo alcanzada ({pct:.0f}% de {ins['objetivo']:.0f}%): barrido terminado"
        if r["estado"] == "sin_pared":
            ins["terminada"] = True
            return None, "no queda pared cubrible con un punto de vista nuevo: inspeccion terminada"
        xy, yaw, ganancia, esperados, wp = r["xy"], r["yaw"], r["ganancia"], r["esperados"], r["wp"]
        if r["estado"] == "sin_ruta":
            for e in esperados:
                ins["intentos"][e] = ins["intentos"].get(e, 0) + 1
            return None, f"sin ruta hasta ({xy[0]:.1f}, {xy[1]:.1f}): se descarta"
        if len(wp) == 0:
            wp = np.array([xy])
        ins["vp"] = {"xy": xy, "yaw": yaw, "esperados": esperados, "t0": t}
        ins["listo"], ins["t_ok"] = False, None
        return wp, (f"punto {ins['n'] + 1}: ir a ({xy[0]:.1f}, {xy[1]:.1f}) mirando a {np.degrees(yaw):.0f} grados, "
                    f"suma ~{ganancia} tramos (backend: {r['ms']:.0f} ms, total {1000 * (time.perf_counter() - t0):.0f} ms)")

    planificador.planificar = planificar
    mapa_vivo.replanificar = replanificar
    exploracion.explorar_paso = explorar_paso
    cobertura.cob_foto = cob_foto
    inspeccion.inspeccion_crear = inspeccion_crear
    inspeccion.inspeccion_decidir = inspeccion_decidir
    atexit.register(_resumen)
    print(f"[back] navegacion autonoma: la calcula el backend en {URL}", flush=True)
