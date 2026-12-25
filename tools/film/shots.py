"""Blender shots for the film of Computational Photography. Run: see bl.py."""
from bl import *
def lens():
    new(bg="#0B0B0D", strength=.5); blk = mat("#0A0A0B", .35, .6); rim = mat("#3A3A40", .28, .9); amber = mat("#F4B63F", .4); blade = [mat(c, .42, .55) for c in ("#6A6A74", "#8A8A95")]
    for i, (r, d, z) in enumerate(((1.42, .5, -.3), (1.32, .4, .05), (1.2, .2, .22))): ring((0, z * -1, 0), r, .11 + .02 * i, blk if i % 2 else rim, (pi / 2, 0, 0))
    ring((0, -.42, 0), 1.5, .02, amber, (pi / 2, 0, 0)); [box((1.5 * math.cos(a), .1, 1.5 * math.sin(a)), (.05, .5, .09), blk, (0, -a, 0), .01) for a in (i / 60 * 2 * pi for i in range(60))]
    box((0, 1.4, 0), (5, .1, 5), mat("#050506", .9)); lamp = ball((0, 1.1, 0), .85, mat("#FFF3DC", .5, emit=5.)); B = []
    for i in range(8):
        a = i / 8 * 2 * pi; pts = [(1.32 * math.cos(t), 1.32 * math.sin(t)) for t in [k / 14 * rad(100) for k in range(15)]] + [(.62 * math.cos(rad(100) - t) + .0, .62 * math.sin(rad(100) - t)) for t in [k / 10 * rad(75) for k in range(11)]]
        e = bpy.data.objects.new("pivot", None); bpy.context.collection.objects.link(e); e.location = (1.3 * math.cos(a), .02 + i * .006, 1.3 * math.sin(a)); o = poly([(0, -.18), (-.55, -.34), (-1.2, -.3), (-1.62, .0), (-1.28, .32), (-.55, .36), (0, .18)], .012, blade[i % 2], bevel=.004); o.parent = e; B.append((e, a))
    ball((0, -.62, 0), 1., mat("#FFFFFF", 0., glass=1.)).scale = (1.12, .2, 1.12); area((-3, -4, 4), (0, 0, 0), 2.5, 420, "#DDE6FF"); area((4, -3, -1), (0, 0, 0), 1.5, 260, "#FFC98A"); area((-1, -6, .5), (0, 0, 0), 1.2, 120, "#C9D6FF"); c = Cam(60, 3.2)
    def up(t):
        o = ease(min(1, t * 1.6)) * .52 - .06
        for e, a in B: e.rotation_euler = (pi / 2, 0, 0); e.rotation_euler = (Vector((0, 1, 0)).to_track_quat("Z", "Y").to_euler()); e.rotation_euler = (pi / 2, -(a), 0); e.rotation_euler[1] = -a + o
        c.at((1.9 - 1.6 * t, -6.4 + .7 * t, 1.1 - .7 * t), (0, 0, 0), (0, -.3, 0))
    return up
def rain():
    new(bg="#0C0D12", strength=.6); R = random.Random(4); wall = mat("#3B3D47", .35, .5); n = 9; cols = [mat(c, .3, emit=.0) for c in ("#C0392F", "#2E8B45", "#2F62C4")]; glow = [mat(c, .3, emit=6.) for c in ("#FF6A55", "#79E08A", "#7FB0FF")]
    for x in range(n):
        for y in range(n):
            k = (0 if x % 2 == 0 else 1) if y % 2 == 0 else (1 if x % 2 == 0 else 2); px, py = x - n / 2 + .5, y - n / 2 + .5; box((px, py, -.5), (.9, .9, .06), cols[k], bevel=.01)
            for dx, dy, sx, sy in ((.47, 0, .05, .99), (0, .47, .99, .05)): box((px + dx, py + dy, -.25), (sx, sy, .5), wall, bevel=.01)
    P = []
    for i in range(190): x, y = R.randrange(n), R.randrange(n); k = (0 if x % 2 == 0 else 1) if y % 2 == 0 else (1 if x % 2 == 0 else 2); P.append((ball((0, 0, 9), .1, glow[k], 16), x - n / 2 + .5 + R.uniform(-.28, .28), y - n / 2 + .5 + R.uniform(-.28, .28), R.uniform(-.2, 1.), R.uniform(0, .13)))
    area((-4, -5, 7), (0, 0, 0), 4, 500, "#C9D6FF"); area((5, 3, 4), (0, 0, 0), 2, 150, "#FFD9A8"); c = Cam(42, 2.2)
    def up(t):
        for o, x, y, d, h in P: s = (t - d) / .22; z = 5.5 * (1 - max(0, min(1, s))) ** .9 - .38 + h; o.location = (x, y, z); o.hide_render = s < 0
        c.at((5.6 - 2.4 * t, -6.2 + .8 * t, 4.2 - 1.1 * t), (.2, .2, -.1))
    return up
def prints():
    import os; new(bg="#1A1A1D", strength=.7); img = [bpy.data.images.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/img", f)) for f in ("night-single.webp", "night-clean.webp")]; R = random.Random(9); P = []
    def pm(im):
        m = bpy.data.materials.new("p"); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; t = nt.nodes.new("ShaderNodeTexImage"); t.image = im; nt.links.new(t.outputs[0], b.inputs["Base Color"]); nt.links.new(t.outputs[0], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = .12; b.inputs["Roughness"].default_value = .28; return m
    mats = [pm(i) for i in img]; box((0, 0, -.1), (14, 14, .1), mat("#2B2B30", .5), bevel=0)
    for i in range(9):
        bpy.ops.mesh.primitive_plane_add(size=1); o = bpy.context.object; o.scale = (3., 2., 1); o.data.materials.append(mats[1 if i == 8 else 0]); w = box((0, 0, 0), (3.16, 2.16, .012), mat("#F3F3F0", .6), bevel=.004); P.append((o, w, R.uniform(-3.4, 3.4), R.uniform(-2.4, 2.4), R.uniform(-.7, .7)))
    area((-3, -3, 6), (0, 0, 0), 3, 330); area((5, 4, 4), (0, 0, 0), 2, 160, "#FFD9A8"); c = Cam(45, 5)
    def up(t):
        for i, (o, w, x, y, r) in enumerate(P):
            s = ease((t - i * .045) / .5); z = .02 + i * .016 + .9 * math.sin(pi * s) * (i < 8) + (1.6 * (1 - ease((t - .62) / .2)) if i == 8 else 0); k = 1 - s if i < 8 else 0
            for q, dz in ((o, .009), (w, 0)): q.location = (x * k, y * k, z + dz); q.rotation_euler = (0, 0, r * k); q.hide_render = i == 8 and t < .6
        c.at((-1.2 + 1.2 * t, -5.6 + 1.2 * t, 6.4 - 1.4 * t), (0, .1, 0))
    return up
def mosaic():
    new(bg="#0D0F16", strength=.55); n = 11; cols = [mat(c, .12, coat=1., emit=.35) for c in ("#D23B30", "#2F9B49", "#2E66D6")]; L = mat("#FFFFFF", .02, glass=1.); si = mat("#6B6F80", .25, .9)
    box((0, 0, -.42), (14, 14, .3), si, bevel=0)
    for x in range(n):
        for y in range(n):
            k = (0 if x % 2 == 0 else 1) if y % 2 == 0 else (1 if x % 2 == 0 else 2); p = (x - n / 2 + .5, y - n / 2 + .5); box((*p, -.1), (.93, .93, .26), cols[k], bevel=.03); o = ball((*p, .02), .46, L, 24); o.scale = (.46, .46, .2)
    area((-5, 4, 5), (0, 0, 0), 3, 700, "#DDE6FF"); area((4, -4, 3), (0, 0, 0), 1.4, 260, "#FFD0A0"); c = Cam(50, 1.6)
    def up(t): a = .5 + t * .55; c.at((5.2 * math.cos(-a * 1.7), 5.2 * math.sin(-a * 1.7), 2.1 + .9 * t), (0, 0, 0), (.6, -.6, 0))
    return up
def still():
    """the still life of the guide itself, with a moving camera"""
    import os; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../render_scene.py")).read(); src = src[:src.index('yaw = {"main"')]; a = sys.argv; sys.argv = ["x", "main", "x"]; g = {"__name__": "scene"}; exec(compile(src, "scene", "exec"), g); sys.argv = a
    S = bpy.context.scene; S.render.engine = "CYCLES"; S.cycles.use_denoising = True; S.cycles.max_bounces = 6; S.render.resolution_x, S.render.resolution_y = 1280, 720; S.view_settings.view_transform = "AgX"; S.view_settings.exposure = .6; S.cycles.sample_clamp_indirect = 4; S.render.use_persistent_data = True; c = Cam(38, 2.8)
    def up(t): e = ease(t); c.at((-.75 + 1.25 * e, -1.35 + .3 * e, .62 - .1 * e), (.05, .5, .2), (.17 - .23 * (1 - e), .33 + .3 * (1 - e), .15))
    return up
SHOTS = dict(lens=lens, rain=rain, prints=prints, mosaic=mosaic, still=still)
if __name__ == "__main__": main(SHOTS)
