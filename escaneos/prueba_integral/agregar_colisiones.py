"""Agrega paredes y objetos solidos a un escenario de escaneo (escenarios/escaneo_<nombre>/escenario.xml).

El escaneo es solo visual. Este script mira la malla en la franja de altura donde el robot puede chocar (desde --bajo hasta --alto
metros sobre el piso) y marca en una grilla vista desde arriba toda celda donde haya algo: paredes, columnas, muebles o escombros.
Tambien marca las celdas sin piso a la altura del salon (huecos, escaleras, afuera del escaneo). Despues junta las celdas en cajas
invisibles con choque y reescribe el escenario con el escaneo corrido para que el robot arranque en el punto mas despejado.
Guarda ademas mapa_colisiones.png para revisar que quedo solido.

Uso: python escaneos/prueba_integral/agregar_colisiones.py --carpeta berry-pomeroy-castle-gatehouse-interior --nombre castillo --escala 1 --partes 2 --piso 9.49
"""
import argparse
import os

import mujoco
import numpy as np
from PIL import Image
from scipy import ndimage

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--carpeta", required=True)
ap.add_argument("--nombre", required=True)
ap.add_argument("--escala", type=float, required=True)
ap.add_argument("--partes", type=int, required=True)
ap.add_argument("--piso", type=float, required=True, help="altura del piso del salon en el escaneo (m, ya escalada)")
ap.add_argument("--celda", type=float, default=0.1)
ap.add_argument("--bajo", type=float, default=0.12, help="desde esta altura sobre el piso algo cuenta como obstaculo (m)")
ap.add_argument("--alto", type=float, default=1.9, help="hasta esta altura sobre el piso (m)")
ap.add_argument("--escalon", type=float, default=0.15, help="desnivel maximo del piso que se considera transitable (m)")
ap.add_argument("--textura", type=int, help="lado maximo de las texturas (se guardan en escaneos/<carpeta>/mj_<lado>)")
ap.add_argument("--origen", type=float, nargs=2, help="punto de arranque del robot en coordenadas del escaneo; sin esto, el mas despejado")
a = ap.parse_args()

mj = os.path.join(RAIZ, "escaneos", a.carpeta, "mj")
assets = "".join(f'<mesh name="p{i}" file="parte_{i}.obj" scale="{a.escala} {a.escala} {a.escala}"/>' for i in range(a.partes))
geoms = "".join(f'<geom type="mesh" mesh="p{i}"/>' for i in range(a.partes))
m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler meshdir="{mj}"/><asset>{assets}</asset><worldbody>{geoms}</worldbody></mujoco>')
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

# Triangulos en coordenadas del escaneo; los grandes se muestrean para no dejar huecos en la grilla
P, N = [], []
for g in range(m.ngeom):
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    t = v[m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    lado = np.max(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2), axis=1)
    k = np.clip(np.ceil(lado / (a.celda / 2)).astype(int), 1, 40)
    for kk in np.unique(k):
        sel = t[k == kk]
        u, w = np.meshgrid(np.linspace(0, 1, kk + 1), np.linspace(0, 1, kk + 1))
        ok = (u + w) <= 1
        u, w = u[ok], w[ok]
        pts = sel[:, None, 0] + u[None, :, None] * (sel[:, None, 1] - sel[:, None, 0]) + w[None, :, None] * (sel[:, None, 2] - sel[:, None, 0])
        P.append(pts.reshape(-1, 3))
        N.append(np.repeat(n[k == kk], len(u), axis=0))
P, N = np.concatenate(P), np.concatenate(N)
lo, hi = P[:, :2].min(0), P[:, :2].max(0)
nx, ny = np.ceil((hi - lo) / a.celda).astype(int) + 1
ix = ((P[:, 0] - lo[0]) / a.celda).astype(int)
iy = ((P[:, 1] - lo[1]) / a.celda).astype(int)

# Piso: superficies que miran hacia arriba cerca de la altura del salon
cerca = (N[:, 2] > 0.7) & (np.abs(P[:, 2] - a.piso) < 0.6)
piso = np.full((nx, ny), -np.inf)
np.maximum.at(piso, (ix[cerca], iy[cerca]), P[cerca, 2])
hay_piso = np.abs(piso - a.piso) <= a.escalon
hay_piso = ndimage.binary_closing(hay_piso, iterations=2)  # tapa agujeritos del escaneo

# Obstaculos en la franja donde el robot choca
z = P[:, 2] - a.piso
franja = (z > a.bajo) & (z < a.alto)
obst = np.zeros((nx, ny), bool)
obst[ix[franja], iy[franja]] = True

solido = obst | ~hay_piso
libre = ~solido
etiquetas, cant = ndimage.label(libre)

if a.origen:
    cx, cy = int((a.origen[0] - lo[0]) / a.celda), int((a.origen[1] - lo[1]) / a.celda)
else:
    dist = ndimage.distance_transform_edt(libre)
    cx, cy = np.unravel_index(np.argmax(dist), dist.shape)
    print(f"punto mas despejado a {dist[cx, cy] * a.celda:.2f} m de todo obstaculo")
zona = etiquetas == etiquetas[cx, cy]
x0, y0 = lo[0] + (cx + 0.5) * a.celda, lo[1] + (cy + 0.5) * a.celda
print(f"arranque ({x0:.2f}, {y0:.2f}); zona transitable {zona.sum() * a.celda ** 2:.1f} m2")

# Solo hacen falta cajas en el borde de la zona donde camina el robot
borde = ndimage.binary_dilation(zona, iterations=2) & ~zona


def rectangulos(mask):
    mask = mask.copy()
    rects = []
    for i in range(mask.shape[0]):
        j = 0
        while j < mask.shape[1]:
            if not mask[i, j]:
                j += 1
                continue
            j2 = j
            while j2 + 1 < mask.shape[1] and mask[i, j2 + 1]:
                j2 += 1
            i2 = i
            while i2 + 1 < mask.shape[0] and mask[i2 + 1, j:j2 + 1].all():
                i2 += 1
            mask[i:i2 + 1, j:j2 + 1] = False
            rects.append((i, j, i2, j2))
            j = j2 + 1
    return rects


rects = rectangulos(borde)
print("cajas", len(rects))
cajas = "".join(
    f'<geom name="choque_{k}" type="box" pos="{lo[0] + (i + i2 + 1) / 2 * a.celda - x0:.3f} {lo[1] + (j + j2 + 1) / 2 * a.celda - y0:.3f} 1.0" '
    f'size="{(i2 - i + 1) * a.celda / 2:.3f} {(j2 - j + 1) * a.celda / 2:.3f} 1.0" group="3" rgba="1 0 0 0" contype="1" conaffinity="1"/>'
    for k, (i, j, i2, j2) in enumerate(rects))

img = np.zeros((nx, ny, 3), np.uint8) + 30
img[solido] = (120, 120, 120)
img[zona] = (230, 230, 230)
img[borde] = (200, 60, 60)
img[max(cx - 2, 0):cx + 3, max(cy - 2, 0):cy + 3] = (40, 110, 200)
salida = os.path.join(RAIZ, "escenarios", f"escaneo_{a.nombre}")
os.makedirs(salida, exist_ok=True)
Image.fromarray(np.flipud(img.transpose(1, 0, 2))).resize((ny * 0 + nx * 4, ny * 4), Image.NEAREST).save(os.path.join(salida, "mapa_colisiones.png"))

prefijo = f"../../escaneos/{a.carpeta}/mj/"
tex_prefijo = prefijo
if a.textura:
    chico = os.path.join(RAIZ, "escaneos", a.carpeta, f"mj_{a.textura}")
    os.makedirs(chico, exist_ok=True)
    for i in range(a.partes):
        im = Image.open(os.path.join(mj, f"tex_{i}.png"))
        im.thumbnail((a.textura, a.textura))
        im.save(os.path.join(chico, f"tex_{i}.png"))
    tex_prefijo = f"../../escaneos/{a.carpeta}/mj_{a.textura}/"
assets = "".join(f'<mesh name="esc_p{i}" file="{prefijo}parte_{i}.obj" scale="{a.escala} {a.escala} {a.escala}"/>'
                 f'<texture name="esc_t{i}" type="2d" file="{tex_prefijo}tex_{i}.png"/>'
                 f'<material name="esc_m{i}" texture="esc_t{i}" specular="0" shininess="0"/>' for i in range(a.partes))
geoms = "".join(f'<geom name="esc_g{i}" type="mesh" mesh="esc_p{i}" material="esc_m{i}" group="0" contype="0" conaffinity="0"/>'
                for i in range(a.partes))
with open(os.path.join(salida, "escenario.xml"), "w", encoding="utf-8") as f:
    f.write(f"""<mujocoinclude>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <headlight ambient="0.55 0.55 0.55" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
  </visual>
  <asset>
    {assets}
  </asset>
  <worldbody>
    <body name="escaneo" pos="{-x0:.4f} {-y0:.4f} {-a.piso:.4f}">{geoms}</body>
    <body name="choques">{cajas}</body>
  </worldbody>
</mujocoinclude>
""")
print("escrito", os.path.join(salida, "escenario.xml"))
