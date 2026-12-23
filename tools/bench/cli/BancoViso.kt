import it.nik.foto3d.engine.*
import it.nik.foto3d.mesh.*
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * I ritratti di TripoSG col codice VERO dell'app: volume → gusci → vista della foto → lineamenti al loro posto (FaceAlign) → mesh con il rilievo.
 * Cartella come quella di bench_rilievo.py (campo.f32, fine.f32, campo.txt, foto.txt, maschera.f32, normali_*.f32) più viso.f32 (478 punti, pixel
 * della foto). Il rilevatore è bench_viso.py, tenuto aperto: riceve il nome di un'immagine, risponde quando ha scritto i punti.
 *
 *   java … BancoVisoKt <cartella> <comando del rilevatore>        → mesh_prima.bin, mesh_viso.bin, creta_*.png
 *   java … BancoVisoKt <cartella> <comando del rilevatore> <mesh>  → solo la nuca di <cartella>/mesh_<mesh>.bin, con la vista già trovata
 */
private fun fl(f: File): FloatArray { val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); return FloatArray(b.remaining()).also { b.get(it) } }
private fun put(f: File, m: Mesh) {
    val b = ByteBuffer.allocate(8 + m.pos.size * 4 + m.idx.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    b.putInt(m.pos.size / 3); b.putInt(m.idx.size / 3); b.asFloatBuffer().put(m.pos); b.position(8 + m.pos.size * 4); b.asIntBuffer().put(m.idx); f.writeBytes(b.array())
}
private fun png(f: File, px: IntArray, s: Int) { val im = java.awt.image.BufferedImage(s, s, 1); im.setRGB(0, 0, s, s, px, 0, s); javax.imageio.ImageIO.write(im, "png", f) }

fun main(a: Array<String>) {
    val d = File(a[0]); val c = File(d, "campo.txt").readText().trim().split(" "); val n = c[0].toInt(); val nf = c[1].toInt(); val r = c[2].toFloat(); val thr = 0f
    val k = File(d, "foto.txt").readText().trim().split(" ").map { it.toInt() }; val size = k[0]; val W = k[6]; val H = k[7]; val s = k[5].toFloat() / size
    val ox = k[1] - (k[5] - k[3]) / 2f; val oy = k[2] - (k[5] - k[4]) / 2f
    val mask = fl(File(d, "maschera.f32")); val nm = NormalMap.unpack(fl(File(d, "normali_moge_b.f32")))
    val toP: (Float, Float, FloatArray) -> Unit = { u, v, o -> o[0] = ox + u * s; o[1] = oy + v * s }
    val inP: (Float, Float) -> Boolean = { u, v -> val e = 0.012f * maxOf(W, H); val x = ox + u * s; val y = oy + v * s; x >= e && y >= e && x <= W - 1 - e && y <= H - 1 - e }
    val proc = ProcessBuilder(a[1].split(" ")).redirectError(ProcessBuilder.Redirect.INHERIT).start(); val say = proc.outputStream.bufferedWriter(); val hear = proc.inputStream.bufferedReader()
    var shots = 0
    fun detect(conf: Float): (IntArray, Int) -> FloatArray? = { px, sz -> val f = File(d, "creta_${shots++}.png"); png(f, px, sz); say.write("${f.path} $conf\n"); say.flush()
        if (hear.readLine() == "si") fl(File(f.path + ".f32")) else null }

    fun nape(cam: FaceAlign.Cam, w: FloatArray, idx: IntArray, pts: FloatArray, win: FloatArray, tag: String): FloatArray {
        val nf = { q: FloatArray -> Sculpt.vertexNormals(Mesh(q, idx)) }; val adj = Sculpt.adjacency(Mesh(w, idx)); val t0 = System.currentTimeMillis()
        val k0 = Nape.clean(cam, w, idx, nf(w), adj.vStart, adj.vNb, pts, detect(Nape.CONFIDENCE))
        println("nuca$tag: " + (if (k0 == null) "nessun viso dietro" else "orbite %.4f, %d vertici, %s".format(k0.eyes, k0.vertices, if (k0.pos == null) "è una nuca vera" else "spianata di %.4f larghezze di viso in media".format(k0.moved))) + ", %.1f s".format((System.currentTimeMillis() - t0) / 1000.0))
        png(File(d, "dietro_prima$tag.png"), FaceAlign.clay(cam, w, idx, nf(w), win, back = true).px, 512)
        val o = k0?.pos ?: return w; png(File(d, "dietro_dopo$tag.png"), FaceAlign.clay(cam, o, idx, nf(o), win, back = true).px, 512); return o
    }
    if (a.size > 2) {
        val b = ByteBuffer.wrap(File(d, "mesh_${a[2]}.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN); val nv = b.getInt(); val nt = b.getInt()
        val w = FloatArray(nv * 3) { b.getFloat() }; val idx = IntArray(nt * 3) { b.getInt() }; val v = File(d, "vista.txt").readText().trim().split(" ").map { it.toFloat() }; val p = fl(File(d, "viso.f32"))
        val cam = FaceAlign.Cam(ShapeGuide.View(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], size, v[8], v[9]), v[10], v[11], v[12])
        put(File(d, "mesh_${a[2]}_pulita.bin"), Mesh(nape(cam, w, idx, p, HeadPatch.window(p), "_" + a[2]), idx)); say.close(); proc.waitFor(); return
    }

    val g0 = fl(File(d, "campo.f32")); val fine = fl(File(d, "fine.f32")); val cf = 2f * r / (nf - 1)
    var dens: (FloatArray) -> FloatArray = { p -> FloatArray(p.size / 3) { ShapeGuide.trilinear(fine, nf, (p[it * 3] + r) / cf, (p[it * 3 + 1] + r) / cf, (p[it * 3 + 2] + r) / cf) } }
    val rep = Shells.repair(g0, n, thr, r, Up.PZ, dens)
    rep.added(n, r)?.let { e -> val d0 = dens; dens = { p -> val v = d0(p); val x = e(p); for (i in v.indices) v[i] += x[i]; v } }
    val solid = rep.solid?.let { Shells.inSolid(it, n, r) }
    val par = PrintParams(null, "max", false, 0f, Up.PZ); val cell = 2f * r / (n - 1)
    fun thin(x: FloatArray): FloatArray { val st = maxOf(1, x.size / 3 / 60_000); return FloatArray(((x.size / 3 + st - 1) / st) * 3) { x[(it / 3) * st * 3 + it % 3] } }
    /** la vista della foto: prima la sagoma, poi le normali, come PhotoColor */
    fun look(w: FloatArray, nor: FloatArray): PhotoAlign.Cand {
        val l = PhotoAlign.candidates(size, mask, inP, thin(w), (0 until 8).toList(), tilt = true); val b = l.maxOf { it.iou }
        return PhotoAlign.refine(PhotoAlign.rivals(l.filter { it.iou >= b - 0.03f }.maxBy { it.view.dx }, l), mask, inP, thin(w), thin(nor), nm, toP)
    }
    fun tell(t: String, x: PhotoAlign.Cand) = println("%s: sagoma %.3f, giro %.1f°, inclinazione %.1f°, vicinanza %.2f".format(t, x.iou, Math.toDegrees(Math.atan2(x.view.dy.toDouble(), x.view.dx.toDouble())), Math.toDegrees(x.view.pitch.toDouble()), x.view.persp))
    val pts = fl(File(d, "viso.f32")); val win = HeadPatch.window(pts)
    fun build(name: String, face: Boolean) {
        var cur: PhotoAlign.Cand? = null
        val m = Printable.build(g0, n, thr, r, par, colorFn = null, progress = { _, _ -> }, densityFn = dens, solidFn = solid,
            surfaceFn = { w, nor -> cur = look(w, nor); tell(name, cur!!) },
            moveFn = if (!face) null else { w0, idx -> var w = w0; val v = cur!!.view; val cam = FaceAlign.Cam(v, ox, oy, s); val t0 = System.currentTimeMillis()
                File(d, "vista.txt").writeText(v.run { "$dx $dy $hx $hy $au $bu $av $bv $pitch $persp $ox $oy $s" })
                val nf = { q: FloatArray -> Sculpt.vertexNormals(Mesh(q, idx)) }
                w = nape(cam, w, idx, pts, win, "")
                val f = FaceAlign.align(cam, w, idx, nf, pts, detect(0.5f)) { println("  $it") }
                println(if (f == null) "lineamenti: niente da correggere" else "lineamenti: da %.4f a %.4f larghezze di viso in %d giri, %.1f s".format(f.before, f.after, f.rounds, (System.currentTimeMillis() - t0) / 1000.0)); f?.pos ?: w },
            normalFn = { w, nor -> val t = Thresholds.reliefTrust(cur!!.iou)
                if (t <= 0.05f) null else NormalAlign.targets(w, nor, cur!!.view, mask, 2.5f * cell, toP, nm, grazing = 0.25f).also { if (t < 1f) for (v in it.vis.indices) it.vis[v] *= t } })
        put(File(d, "mesh_$name.bin"), Mesh(m.world, m.mesh.idx)); m.warnings.filter { "saltat" in it }.forEach { println(it) }
    }
    build("prima", false); build("viso", true)
    say.close(); proc.waitFor()
}
