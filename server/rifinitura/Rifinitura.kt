import it.nik.foto3d.engine.*
import it.nik.foto3d.mesh.*
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/**
 * La rifinitura dell'app sul PC: stesso codice (gusci vuoti, superficie, foto allineata, rilievo dalle normali, nuca, voto), compilato in
 * rifinitura.jar da tools/compila_rifinitura.sh. La rete resta in Python (pc/rifinisci.py), che lo apre e gli risponde.
 *
 *   java -jar rifinitura.jar <cartella> voto|finale <n> <bordo> <triangoli>
 * Nella cartella: campo.f32 (n³, assi dell'app, positivo = dentro), foto.txt e maschera.f32; se ci sono, normali.f32 e viso.f32 (478 punti, pixel
 * della foto). Scrive mesh.bin. Su stdout, little-endian: Q n punti (chiede il campo in n punti, riceve n valori), V lato soglia rgb (chiede i punti
 * del viso, riceve quanti e i valori), P frazione testo (avanzamento), A testo (avviso), F voto sagoma (finito; -1 = non misurato).
 */
private val out = DataOutputStream(java.io.FileOutputStream(java.io.FileDescriptor.out).buffered(1 shl 20))
private val inp = DataInputStream(java.io.FileInputStream(java.io.FileDescriptor.`in`).buffered(1 shl 20))

private fun buf(n: Int) = ByteBuffer.allocate(n).order(ByteOrder.LITTLE_ENDIAN)
private fun floats(f: File): FloatArray = f.inputStream().channel.use { c ->
    val a = FloatArray((c.size() / 4).toInt()); val b = buf(1 shl 24); var o = 0
    while (o < a.size) { b.clear(); while (b.hasRemaining() && c.read(b) >= 0) Unit; b.flip(); val k = b.remaining() / 4; if (k == 0) break; b.asFloatBuffer().get(a, o, k); o += k }
    a
}
private fun receive(n: Int): FloatArray { val b = ByteArray(n * 4); inp.readFully(b); return FloatArray(n).also { ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) } }
private fun text(tag: Char, x: Float?, s: String) {
    val t = s.toByteArray(); val b = buf(9 + t.size); b.put(tag.code.toByte()); if (x != null) b.putFloat(x); b.putInt(t.size); b.put(t); out.write(b.array(), 0, b.position()); out.flush()
}
private fun tell(s: String) = text('A', null, s)

/** Il campo del motore in punti qualsiasi, chiesto alla scheda video. */
private fun query(p: FloatArray): FloatArray {
    val n = p.size / 3; if (n == 0) return FloatArray(0)
    val h = buf(5); h.put('Q'.code.toByte()); h.putInt(n); out.write(h.array())
    val b = buf(p.size * 4); b.asFloatBuffer().put(p); out.write(b.array()); out.flush()
    return receive(n)
}

private fun face(px: IntArray, s: Int): FloatArray? {
    val b = buf(9 + s * s * 3); b.put('V'.code.toByte()); b.putInt(s); b.putFloat(Nape.CONFIDENCE)
    for (c in px) { b.put((c shr 16).toByte()); b.put((c shr 8).toByte()); b.put(c.toByte()) }
    out.write(b.array()); out.flush()
    val n = receiveInt(); return if (n == 0) null else receive(n)
}
private fun receiveInt(): Int { val b = ByteArray(4); inp.readFully(b); return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getInt() }

/** La foto preparata: maschera e corrispondenza con i pixel della foto (stesse formule di Segmenter.Prepared). */
private class Photo(d: File) {
    private val k = File(d, "foto.txt").readText().trim().split(Regex("\\s+")).map { it.toInt() }
    val size = k[0]; val w = k[6]; val h = k[7]; val s = k[5].toFloat() / size
    val ox = k[1] - (k[5] - k[3]) / 2f; val oy = k[2] - (k[5] - k[4]) / 2f
    val subject = max(k[3], k[4])
    val mask = floats(File(d, "maschera.f32"))
    val toPhoto: (Float, Float, FloatArray) -> Unit = { u, v, o -> o[0] = ox + u * s; o[1] = oy + v * s }
    /** La maschera solo nell'ovale attorno a quei punti del viso. */
    fun around(p: FloatArray, ids: Iterable<Int>): FloatArray {
        val x0 = ids.minOf { p[it * 3] }; val x1 = ids.maxOf { p[it * 3] }; val y0 = ids.minOf { p[it * 3 + 1] }; val y1 = ids.maxOf { p[it * 3 + 1] }
        return FloatArray(mask.size) {
            val x = (ox + (it % size) * s - (x0 + x1) / 2) / ((x1 - x0) / 2); val y = (oy + (it / size) * s - (y0 + y1) / 2) / ((y1 - y0) / 2)
            if (x * x + y * y <= 1f) mask[it] else 0f
        }
    }
    val inPhoto: (Float, Float) -> Boolean = { u, v -> val m = 0.012f * max(w, h); val x = ox + u * s; val y = oy + v * s; x >= m && y >= m && x <= w - 1 - m && y <= h - 1 - m }
}

/** Dalla base del naso al mento, fra le guance: l'ovale attorno alla bocca. */
private val MOUTH = listOf(2, 61, 291, 17, 50, 280, 152)

fun main(a: Array<String>) {
    System.setOut(System.err)
    val d = File(a[0]); val last = a[1] == "finale"; val n = a[2].toInt(); val r = a[3].toFloat(); val tris = a[4].toInt()
    val g = floats(File(d, "campo.f32")); require(g.size == n * n * n) { "campo.f32: ${g.size} valori, ne servono $n³" }
    val ph = Photo(d)
    val nm = File(d, "normali.f32").takeIf { it.exists() }?.let { NormalMap.unpack(floats(it)) }
    val pts = File(d, "viso.f32").takeIf { it.exists() }?.let { floats(it) }

    text('P', 0f, "gusci vuoti")
    val rep = Shells.repair(g, n, 0f, r, Up.PZ, ::query)
    val add = rep.added(n, r)
    if (last && (rep.rescued > 0 || rep.filled > 0)) tell("Gusci sottili ricostruiti: %d pareti ritrovate, riempito il %.0f%% del pieno.".format(java.util.Locale.ITALIAN, rep.rescued, rep.share * 100))

    var view: ShapeGuide.View? = null; var iou = 0f; var nape = false
    fun thin(x: FloatArray): FloatArray { val v = x.size / 3; val st = max(1, v / 60_000); return if (st == 1) x else FloatArray(((v + st - 1) / st) * 3) { x[(it / 3) * st * 3 + it % 3] } }
    /** Come PhotoColor con TripoSG: tutti gli 8 lati, a pari merito il davanti; poi si rifinisce con le normali della foto. */
    fun align(world: FloatArray, nor: FloatArray) {
        val p = thin(world); val c = PhotoAlign.candidates(ph.size, ph.mask, ph.inPhoto, p, (0 until 8).toList(), tilt = true)
        val top = c.maxOfOrNull { it.iou } ?: return
        val f = c.filter { it.iou >= top - 0.03f }.maxByOrNull { it.view.dx } ?: return
        val b = if (nm == null) f else PhotoAlign.refine(PhotoAlign.rivals(f, c), ph.mask, ph.inPhoto, p, thin(nor), nm, ph.toPhoto)
        view = b.view; iou = b.iou
    }
    val cell = 2f * r / (n - 1)
    val res = Printable.build(g, n, 0f, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null,
        progress = { s, f -> text('P', f, s.trimEnd('…').lowercase()) },
        densityFn = { p -> val v = query(p); add?.invoke(p)?.let { e -> for (i in v.indices) v[i] += e[i] }; v },
        solidFn = rep.solid?.let { Shells.inSolid(it, n, r) },
        surfaceFn = ::align,
        // un ritratto (viso grande nella foto): se il motore ha rifatto un viso anche sulla nuca, si toglie
        moveFn = move@{ w, idx ->
            val v = view ?: return@move null; if (pts == null || iou < 0.7f) return@move null
            val m = Mesh(w, idx); val adj = Sculpt.adjacency(m)
            Nape.clean(Nape.Cam(v, ph.ox, ph.oy, ph.s), w, idx, Sculpt.vertexNormals(m), adj.vStart, adj.vNb, pts, ::face)?.pos?.also {
                nape = true; if (last) tell("Il motore aveva rifatto un viso anche sulla nuca: tolto.") }
        },
        // il voto guarda la forma com'è uscita dal motore: il rilievo la farebbe somigliare alla foto comunque
        normalFn = if (!last || nm == null) null else { w, nor -> view?.let { v ->
            val trust = Thresholds.reliefTrust(iou)
            if (trust <= 0.05f) null else NormalAlign.targets(w, nor, v, ph.mask, 2.5f * cell, ph.toPhoto, nm, grazing = 0.25f).also { t -> if (trust < 1f) for (k in t.vis.indices) t.vis[k] *= trust }
        } })
    if (last) res.warnings.filter { !it.startsWith("Nessuna quota") }.forEach(::tell)
    var mesh = Mesh(res.world, res.mesh.idx)
    val vote = view?.let { v ->
        val seen = PhotoMeasure.draw(mesh.pos, mesh.idx, v)
        val m = PhotoMeasure.measure(seen, v, ph.mask, ph.inPhoto, nm, ph.toPhoto)
        val all = Fidelity.of(m.iou, emptyList(), m.shape, m.detail).value
        // in un ritratto conta il viso: nel voto dell'app pesa quanto la giacca, e un muso al posto della bocca vinceva (0,84 contro 0,81)
        fun zone(ids: Iterable<Int>): Float? {
            val q = PhotoMeasure.measure(seen, v, ph.around(pts!!, ids), ph.inPhoto, nm, ph.toPhoto)
            return 0.5f * (((q.shape ?: return null) - 0.75f) / 0.25f).coerceIn(0f, 1f) + 0.5f * ((q.detail ?: return null) / 0.6f).coerceIn(-1f, 1f)
        }
        val face = if (pts == null || nm == null) null else zone(0 until 468); val mouth = if (face == null) null else zone(MOUTH)
        text('P', 0.94f, "voto: tutto %.3f, viso %s, bocca %s".format(java.util.Locale.ROOT, all, face, mouth))
        (if (face == null || mouth == null) all else 0.5f * all + 0.25f * face + 0.25f * mouth) - if (nape && !last) Nape.PENALTY else 0f
    } ?: -1f
    if (tris > 0 && mesh.tCount > tris) { text('P', 0.95f, "alleggerisco la mesh"); mesh = Decimate.run(mesh, tris).mesh }
    val b = buf(8 + mesh.pos.size * 4 + mesh.idx.size * 4)
    b.putInt(mesh.vCount); b.putInt(mesh.tCount); b.asFloatBuffer().put(mesh.pos); b.position(8 + mesh.pos.size * 4); b.asIntBuffer().put(mesh.idx)
    File(d, "mesh.bin").writeBytes(b.array())
    val f = buf(9); f.put('F'.code.toByte()); f.putFloat(vote); f.putFloat(iou); out.write(f.array()); out.flush()
}
