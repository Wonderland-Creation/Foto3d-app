import it.nik.foto3d.engine.*
import it.nik.foto3d.mesh.*
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * La nuca dei ritratti di TripoSG col codice VERO dell'app: volume → gusci → vista della foto → controllo da dietro (Nape). Cartella come quella di
 * bench_rilievo.py (campo.f32, fine.f32, campo.txt, foto.txt, maschera.f32, normali_moge_b.f32) più viso.f32 (478 punti, pixel della foto).
 *
 *   java … BancoNucaKt <cartella> <rilevatore>          → mesh_prima.bin (com'è uscita), vista.txt e il giudizio sulla nuca
 *   java … BancoNucaKt <cartella> <rilevatore> <mesh>   → controlla mesh_<mesh>.bin con la vista già trovata, scrive mesh_<mesh>_pulita.bin
 * Il rilevatore è rileva.py, tenuto aperto: riceve «immagine soglia», risponde si/no quando ha scritto i punti.
 */
private fun fl(f: File): FloatArray { val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); return FloatArray(b.remaining()).also { b.get(it) } }
private fun put(f: File, pos: FloatArray, idx: IntArray) {
    val b = ByteBuffer.allocate(8 + pos.size * 4 + idx.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    b.putInt(pos.size / 3); b.putInt(idx.size / 3); b.asFloatBuffer().put(pos); b.position(8 + pos.size * 4); b.asIntBuffer().put(idx); f.writeBytes(b.array())
}
private fun png(f: File, px: IntArray, s: Int) { val im = java.awt.image.BufferedImage(s, s, 1); im.setRGB(0, 0, s, s, px, 0, s); javax.imageio.ImageIO.write(im, "png", f) }

fun main(a: Array<String>) {
    val d = File(a[0]); val k = File(d, "foto.txt").readText().trim().split(" ").map { it.toInt() }; val size = k[0]; val W = k[6]; val H = k[7]; val s = k[5].toFloat() / size
    val ox = k[1] - (k[5] - k[3]) / 2f; val oy = k[2] - (k[5] - k[4]) / 2f; val pts = fl(File(d, "viso.f32")); val win = HeadPatch.window(pts)
    val proc = ProcessBuilder(a[1].split(" ")).redirectError(ProcessBuilder.Redirect.INHERIT).start(); val say = proc.outputStream.bufferedWriter(); val hear = proc.inputStream.bufferedReader()
    val detect: (IntArray, Int) -> FloatArray? = { px, sz -> val f = File(d, "creta.png"); png(f, px, sz); say.write("${f.path} ${Nape.CONFIDENCE}\n"); say.flush()
        if (hear.readLine() == "si") fl(File(f.path + ".f32")) else null }
    fun nape(tag: String, view: ShapeGuide.View, w: FloatArray, idx: IntArray): FloatArray? {
        val cam = Nape.Cam(view, ox, oy, s); val m = Mesh(w, idx); val adj = Sculpt.adjacency(m); val t0 = System.currentTimeMillis()
        fun look(name: String, q: FloatArray) = png(File(d, "dietro_$name.png"), Nape.clay(cam, q, idx, Sculpt.vertexNormals(Mesh(q, idx)), win, back = true).px, 512)
        val r = Nape.clean(cam, w, idx, Sculpt.vertexNormals(m), adj.vStart, adj.vNb, pts, detect); look(tag, w); r?.pos?.let { look("${tag}_pulita", it) }
        println("nuca $tag: " + (if (r == null) "nessun viso dietro" else "orbite %.4f, ".format(r.eyes) + if (r.pos == null) "nuca vera" else "spianata, %d vertici, %.4f larghezze di viso in media".format(r.vertices, r.moved)) +
            ", %.1f s".format((System.currentTimeMillis() - t0) / 1000.0)); return r?.pos
    }
    if (a.size > 2) {
        val b = ByteBuffer.wrap(File(d, "mesh_${a[2]}.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN); val nv = b.getInt(); val nt = b.getInt()
        val w = FloatArray(nv * 3) { b.getFloat() }; val idx = IntArray(nt * 3) { b.getInt() }; val v = File(d, "vista.txt").readText().trim().split(" ").map { it.toFloat() }
        nape(a[2], ShapeGuide.View(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], size, v[8], v[9]), w, idx)?.let { put(File(d, "mesh_${a[2]}_pulita.bin"), it, idx) }
    } else {
        val c = File(d, "campo.txt").readText().trim().split(" "); val n = c[0].toInt(); val nf = c[1].toInt(); val r = c[2].toFloat()
        val g = fl(File(d, "campo.f32")); val fine = fl(File(d, "fine.f32")); val cf = 2f * r / (nf - 1); val mask = fl(File(d, "maschera.f32")); val nm = NormalMap.unpack(fl(File(d, "normali_moge_b.f32")))
        val toP: (Float, Float, FloatArray) -> Unit = { u, v, o -> o[0] = ox + u * s; o[1] = oy + v * s }
        val inP: (Float, Float) -> Boolean = { u, v -> val e = 0.012f * maxOf(W, H); val x = ox + u * s; val y = oy + v * s; x >= e && y >= e && x <= W - 1 - e && y <= H - 1 - e }
        val raw: (FloatArray) -> FloatArray = { p -> FloatArray(p.size / 3) { ShapeGuide.trilinear(fine, nf, (p[it * 3] + r) / cf, (p[it * 3 + 1] + r) / cf, (p[it * 3 + 2] + r) / cf) } }
        val rep = Shells.repair(g, n, 0f, r, Up.PZ, raw); val add = rep.added(n, r)
        val res = Printable.build(g, n, 0f, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { _, _ -> },
            densityFn = { p -> val v = raw(p); add?.invoke(p)?.let { e -> for (i in v.indices) v[i] += e[i] }; v }, solidFn = rep.solid?.let { Shells.inSolid(it, n, r) })
        put(File(d, "mesh_prima.bin"), res.world, res.mesh.idx)
        val st = maxOf(1, res.world.size / 3 / 60_000); fun thin(x: FloatArray) = FloatArray(((x.size / 3 + st - 1) / st) * 3) { x[(it / 3) * st * 3 + it % 3] }
        val l = PhotoAlign.candidates(size, mask, inP, thin(res.world), (0 until 8).toList(), tilt = true); val top = l.maxOf { it.iou }
        val v = PhotoAlign.refine(PhotoAlign.rivals(l.filter { it.iou >= top - 0.03f }.maxBy { it.view.dx }, l), mask, inP, thin(res.world), thin(Sculpt.vertexNormals(Mesh(res.world, res.mesh.idx))), nm, toP).view
        File(d, "vista.txt").writeText(v.run { "$dx $dy $hx $hy $au $bu $av $bv $pitch $persp" }); nape("prima", v, res.world, res.mesh.idx)
    }
    say.close(); proc.waitFor()
}
