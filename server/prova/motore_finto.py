import sys, time, os, trimesh
img, out, modo = sys.argv[1], sys.argv[2], sys.argv[3]
if modo == "oom": os.kill(os.getpid(), 9)
if modo == "lento": time.sleep(30)
for fase in range(2):
    for i in range(0, 101, 25):
        sys.stdout.write(f"\rSampling: {i:3d}%|####| {i//25}/4 [00:01<00:00]"); sys.stdout.flush(); time.sleep(0.05)
    print()
m = trimesh.creation.icosphere(4, radius=1.0)
m.apply_scale([1, 2, 1])   # alta in Y (glTF)
crumb = trimesh.creation.box([0.01]*3); crumb.apply_translation([3,0,0])
os.makedirs(out, exist_ok=True)
trimesh.util.concatenate([m, crumb]).export(os.path.join(out, "mesh.glb"))
print("fatto")
