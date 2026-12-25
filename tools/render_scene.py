#!/usr/bin/env python3
"""Render the still life of the guide with Blender (pip install bpy): linear light, so the truth is known.

    python3 tools/render_scene.py VIEW OUT.npz [width samples]      VIEW: main, right, pan0, pan1, pan2

Writes scene-linear RGB (float16) and, for `main`, the distance of every point from the camera in metres."""
import math, pathlib, sys, tempfile
import bpy, numpy as np
view, out = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 960; SPP = int(sys.argv[4]) if len(sys.argv) > 4 else 160
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene

def mat(name, col, rough=.5, metal=0., emit=0., glass=False, tex=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if emit: b.inputs["Emission Color"].default_value = (*col, 1); b.inputs["Emission Strength"].default_value = emit
    if glass: b.inputs["Transmission Weight"].default_value = 1.; b.inputs["IOR"].default_value = 1.45
    if tex:
        n, l = m.node_tree.nodes, m.node_tree.links; t = n.new(tex[0]); c = n.new("ShaderNodeTexCoord"); mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = tex[1]; l.new(c.outputs["Object"], mp.inputs[0]); l.new(mp.outputs[0], t.inputs["Vector"])
        r = n.new("ShaderNodeValToRGB"); r.color_ramp.elements[0].color = (*tex[2], 1); r.color_ramp.elements[1].color = (*tex[3], 1); r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = tex[4]
        l.new(t.outputs["Fac" if "Fac" in t.outputs else 0], r.inputs[0]); l.new(r.outputs[0], b.inputs["Base Color"])
    return m
def put(o, m, bevel=0): o.data.materials.append(m); (setattr(o.modifiers.new("b", "BEVEL"), "width", bevel) if bevel else None); return o
def box(loc, size, m, rot=(0, 0, 0), bevel=.004): bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot); o = bpy.context.object; o.scale = size; bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); return put(o, m, bevel)
def smooth(o): bpy.ops.object.shade_smooth(); return o

wood = mat("wood", (.3, .15, .06), .45, tex=("ShaderNodeTexWave", (1.2, 9, 1), (.20, .09, .035), (.42, .23, .10), (.2, .8)))
wood.node_tree.nodes["Wave Texture"].inputs["Distortion"].default_value = 7
wall, floor = mat("wall", (.42, .40, .36), .9), mat("floor", (.2, .18, .16), .8)
box((0, .55, 0), (3.2, 1.5, .06), wood, bevel=.01)                                  # table, top at z = .03
box((0, 1.75, 1.2), (6, .05, 4), wall, bevel=0)                                      # back wall
# window: a bright sky behind a frame
box((-.98, 1.715, 1.06), (1.10, .02, 1.34), mat("sky", (.55, .74, 1.), emit=16.), bevel=0)
fr = mat("frame", (.75, .74, .70), .5)
for x in (-1.56, -.98, -.40): box((x, 1.69, 1.06), (.05, .06, 1.42), fr)
for z in (.37, 1.06, 1.75): box((-.98, 1.69, z), (1.2, .06, .05), fr)
for i, (h, x, c) in enumerate([(.34, -1.42, .10), (.5, -1.25, .06), (.28, -.8, .12), (.42, -.62, .08)]): box((x, 1.70, .40 + h / 2), (.15, .012, h), mat(f"house{i}", (.5, .45, .4), emit=2.2 + i * .5), bevel=0)
# colour chart, 24 fields (linear reflectances close to the classic chart)
hexs = "735244 c29682 627a9d 576c43 8580b1 67bdaa d67e2c 505ba6 c15a63 5e3c6c 9dbc40 e0a32e 383d96 469449 af363c e7c71f bb5695 0885a1 f3f3f2 c8c8c8 a0a0a0 7a7a79 555555 343434".split()
lin = lambda v: ((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92
piv = (.63, .72, .035); tilt = math.radians(72)
def on_board(u, v, d=0.): return (piv[0] + u, piv[1] + math.cos(tilt) * v + math.sin(tilt) * -d, piv[2] + math.sin(tilt) * v + math.cos(tilt) * d)
box(on_board(0, .2, 0), (.62, .42, .012), mat("board", (.015, .015, .015), .6), rot=(tilt, 0, 0))
for i, hx in enumerate(hexs):
    c = tuple(lin(int(hx[k:k + 2], 16)) for k in (0, 2, 4)); u, v = -.25 + (i % 6) * .1, .35 - (i // 6) * .1
    box(on_board(u, v, .008), (.084, .084, .004), mat("p" + hx, c, .9), rot=(tilt, 0, 0), bevel=0)
# figurine, books, mug, glass ball, lemons, pencil, lamp, sign
bpy.ops.mesh.primitive_monkey_add(size=.36, location=(-.06, .62, .235), rotation=(math.radians(-12), 0, math.radians(18))); o = bpy.context.object; sd = o.modifiers.new("s", "SUBSURF"); sd.levels = sd.render_levels = 2; smooth(put(o, mat("ceramic", (.72, .70, .66), .22)))
for i, (c, w) in enumerate([((.05, .13, .22), .46), ((.45, .07, .05), .42), ((.62, .45, .12), .38)]):
    box((-.66, .66, .055 + i * .05), (w, .3, .046), mat(f"book{i}", c, .55), rot=(0, 0, math.radians(8 - i * 9))); box((-.66 + .003, .66 - .004, .055 + i * .05), (w - .012, .302, .034), mat(f"paper{i}", (.75, .7, .58), .9), rot=(0, 0, math.radians(8 - i * 9)), bevel=0)
mug = mat("mug", (.04, .23, .22), .25); bpy.ops.mesh.primitive_cylinder_add(radius=.075, depth=.16, vertices=64, location=(-.66, .64, .26)); o = bpy.context.object; bpy.ops.object.shade_auto_smooth(); put(o, mug, .008)
bpy.ops.mesh.primitive_torus_add(major_radius=.045, minor_radius=.011, location=(-.575, .64, .26), rotation=(math.pi / 2, 0, 0)); smooth(put(bpy.context.object, mug))
bpy.ops.mesh.primitive_uv_sphere_add(radius=.095, segments=64, ring_count=32, location=(.17, .33, .125)); smooth(put(bpy.context.object, mat("glass", (1, 1, 1), 0., glass=True)))
for i, (x, y, r) in enumerate([(-.36, .30, .3), (-.24, .22, 1.2)]):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.052, segments=48, ring_count=24, location=(x, y, .08), rotation=(0, 1.3, r)); o = bpy.context.object; o.scale = (1, 1, 1.3); smooth(put(o, mat(f"lemon{i}", (.83, .55, .03), .4)))
for i, c in enumerate([(.7, .08, .05), (.05, .2, .55), (.06, .35, .12)]): bpy.ops.mesh.primitive_cylinder_add(radius=.009, depth=.36, vertices=6, location=(.42 + i * .035, .17 + i * .012, .04), rotation=(math.pi / 2, 0, math.radians(70 + i * 7))); put(bpy.context.object, mat(f"pen{i}", c, .4))
cloth = mat("cloth", (.5, .5, .5), .95, tex=("ShaderNodeTexChecker", (1, 1, 1), (.05, .09, .2), (.62, .6, .55), (.4, .6))); cloth.node_tree.nodes["Checker Texture"].inputs["Scale"].default_value = 62
box((.80, .38, .036), (.46, .46, .006), cloth, rot=(0, 0, math.radians(-14)), bevel=0)
bpy.ops.object.text_add(location=(.665, .30, .046), rotation=(0, 0, math.radians(-14))); o = bpy.context.object; o.data.body = "f/1.8"; o.data.size = .13; o.data.extrude = .002; put(o, mat("ink", (.9, .88, .8), .6))
bpy.ops.mesh.primitive_uv_sphere_add(radius=.07, segments=48, ring_count=24, location=(1.12, .98, .55)); smooth(put(bpy.context.object, mat("bulb", (1., .62, .28), emit=26.)))
bpy.ops.mesh.primitive_cylinder_add(radius=.012, depth=.46, vertices=24, location=(1.12, .98, .26)); put(bpy.context.object, mat("brass", (.7, .5, .2), .25, 1.)); bpy.ops.mesh.primitive_cylinder_add(radius=.09, depth=.02, vertices=48, location=(1.12, .98, .04)); put(bpy.context.object, bpy.data.materials["brass"], .004)
# light: the window as an area light, a weak fill
def area(loc, rot, size, e, c): bpy.ops.object.light_add(type="AREA", location=loc, rotation=rot); l = bpy.context.object.data; l.size = size; l.energy = e; l.color = c
area((-1.02, 1.6, 1.05), (math.radians(-78), 0, 0), 1.0, 26, (.62, .8, 1.)); area((.6, -1.6, 2.4), (math.radians(35), 0, 0), 2.4, 7, (1., .86, .7))
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.5, .55, .65, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .03
yaw = {"main": 0, "right": 0, "pan0": 17, "pan1": 0, "pan2": -17}[view]; dx = .065 if view == "right" else 0
bpy.ops.object.camera_add(location=(.02 + dx, -1.22, .66), rotation=(math.radians(79), 0, math.radians(yaw))); cam = bpy.context.object; cam.data.lens = 30; S.camera = cam
S.render.engine = "CYCLES"; S.cycles.samples = SPP; S.cycles.use_denoising = True; S.cycles.max_bounces = 8; S.cycles.device = "CPU"; S.render.resolution_x, S.render.resolution_y = W, W * 2 // 3
S.view_settings.view_transform = "Raw"; tmp = pathlib.Path(tempfile.mkdtemp())
S.render.image_settings.file_format = "OPEN_EXR"; S.render.image_settings.color_depth = "32"; S.render.image_settings.color_mode = "RGB"; S.render.filepath = str(tmp / "a.exr")
bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(str(tmp / "a.exr")); im.colorspace_settings.name = "Non-Color"; a = np.array(im.pixels[:], "float32").reshape(im.size[1], im.size[0], -1)[::-1, :, :3]
res = {"rgb": a.astype("float16")}
if view == "main":                                           # distance by casting one ray per point
    dg = bpy.context.evaluated_depsgraph_get(); H = a.shape[0]; z = np.zeros((H, W), "float32"); M = cam.matrix_world; o = M.translation; from mathutils import Vector
    f = cam.data.lens / cam.data.sensor_width * W
    for y in range(H):
        for x in range(W):
            d = M.to_quaternion() @ Vector(((x + .5 - W / 2) / f, -(y + .5 - H / 2) / f, -1)); hit, p, *_ = S.ray_cast(dg, o, d.normalized()); z[y, x] = (M.inverted() @ p).z * -1 if hit else 9
    res["depth"] = z.astype("float16")
np.savez_compressed(out, **res); print(view, a.shape, float(a.min()), float(np.percentile(a, 50)), float(a.max()))
