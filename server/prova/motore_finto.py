import sys, time, os, trimesh
img, out, modo = sys.argv[1], sys.argv[2], sys.argv[3]
if modo == "oom": os.kill(os.getpid(), 9)
if modo == "lento": time.sleep(30)
for fase in range(2):
    for i in range(0, 101, 25):
        sys.stdout.write(f"\rSampling: {i:3d}%|####| {i//25}/4 [00:01<00:00]"); sys.stdout.flush(); time.sleep(0.05)
    print()
if modo.startswith("lastra"):
    from PIL import Image, ImageDraw
    foto = Image.open(img)
    if modo == "lastra_ritaglio":   # come Hunyuan: lascia nella cartella del lavoro la foto scontornata da lui
        al = Image.new("L", foto.size)
        ImageDraw.Draw(al).ellipse((60, 40, 240, 390), fill=255)
        r = foto.convert("RGB")
        r.putalpha(al)
        r.save(os.path.join(os.path.dirname(out), "ritaglio.png"))
    if foto.mode != "RGBA":   # con lo sfondo: tutta la foto in rilievo, con uno zoccolo che sporge
        m = trimesh.creation.box([foto.width / foto.height, 1, .1])
        z = trimesh.creation.box([.7 * foto.width / foto.height, .1, .5]); z.apply_translation([0, -.45, .25])
        os.makedirs(out, exist_ok=True)
        trimesh.util.concatenate([m, z]).export(os.path.join(out, "mesh.glb"))
        sys.exit()
m = trimesh.creation.icosphere(4, radius=1.0)
m.apply_scale([1, 2, 1])   # alta in Y (glTF)
crumb = trimesh.creation.box([0.01]*3); crumb.apply_translation([3,0,0])
os.makedirs(out, exist_ok=True)
trimesh.util.concatenate([m, crumb]).export(os.path.join(out, "mesh.glb"))
print("fatto")
