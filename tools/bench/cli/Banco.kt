import it.nik.foto3d.engine.*
import it.nik.foto3d.mesh.*
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Il codice VERO dell'app (allineamento, rilievo dalle normali, misura) fatto girare sul PC per il banco di prova:
 * si compila con i sorgenti dell'app, niente copie in Python che col tempo non corrispondono più.
 *
 *   banco forma  <cartella>   campo.f32 (257³) + fine.f32 → mesh come nell'app, poi le varianti del rilievo (varianti.txt)
 *   banco misura <cartella>   per ogni mesh_*.bin: quanto somiglia alla foto (misure.txt)
 */
private fun floats(f: File): FloatArray {
    val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
    return FloatArray(b.remaining()).also { b.get(it) }
}

private fun save(f: File, pos: FloatArray, idx: IntArray) {
    val b = ByteBuffer.allocate(8 + pos.size * 4 + idx.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    b.putInt(pos.size / 3); b.putInt(idx.size / 3)
    b.asFloatBuffer().put(pos); b.position(8 + pos.size * 4); b.asIntBuffer().put(idx)
    f.writeBytes(b.array())
}

private fun load(f: File): Mesh {
    val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
    val nv = b.getInt(); val nt = b.getInt()
    val p = FloatArray(nv * 3) { b.getFloat() }; val i = IntArray(nt * 3) { b.getInt() }
    return Mesh(p, i)
}

/** La foto preparata: maschera e corrispondenza con i pixel della foto (stesse formule di Segmenter.Prepared). */
private class Foto(d: File, nome: String = "foto") {
    private val k = File(d, "$nome.txt").readText().trim().split(Regex("\\s+")).map { it.toInt() }
    val size = k[0]; val x0 = k[1]; val y0 = k[2]; val cw = k[3]; val ch = k[4]; val side = k[5]; val w = k[6]; val h = k[7]
    val mask = floats(File(d, if (nome == "foto") "maschera.f32" else "maschera_$nome.f32"))
    fun x(u: Float) = x0 + u * side / size - (side - cw) / 2f
    fun y(v: Float) = y0 + v * side / size - (side - ch) / 2f
    val toPhoto: (Float, Float, FloatArray) -> Unit = { u, v, o -> o[0] = x(u); o[1] = y(v) }
    val inPhoto: (Float, Float) -> Boolean = { u, v ->
        val m = 0.012f * maxOf(w, h); x(u) >= m && y(v) >= m && x(u) <= w - 1 - m && y(v) <= h - 1 - m
    }
}

private fun normalMap(f: File) = NormalMap.unpack(floats(f))

/** La rete che nell'app serve all'allineamento: quella delle persone se c'è un viso, se no quella degli oggetti; qui basta la prima che c'è. */
private fun rete(d: File): NormalMap? = listOf("moge_b", "moge", "sapiens").map { File(d, "normali_$it.f32") }.firstOrNull { it.exists() }?.let { normalMap(it) }

/** Allineamento come PhotoColor con TripoSG: tutti gli 8 lati, a pari merito vince il davanti; poi rifinito con le normali. */
private fun align(world: FloatArray, idx: IntArray, ph: Foto, nm: NormalMap?): PhotoAlign.Cand? {
    val nv = world.size / 3; val st = maxOf(1, nv / 60_000)
    fun thin(a: FloatArray) = FloatArray(((nv + st - 1) / st) * 3) { a[(it / 3) * st * 3 + it % 3] }
    val sp = thin(world)
    val c = PhotoAlign.candidates(ph.size, ph.mask, ph.inPhoto, sp, (0 until 8).toList(), tilt = true)
    val best = c.maxOfOrNull { it.iou } ?: return null
    val f = c.filter { it.iou >= best - 0.03f }.maxByOrNull { it.view.dx } ?: return null
    return if (nm == null) f else PhotoAlign.refine(PhotoAlign.rivals(f, c), ph.mask, ph.inPhoto, sp, thin(Sculpt.vertexNormals(Mesh(world, idx))), nm, ph.toPhoto)
}

private fun trilinear(g: FloatArray, n: Int, r: Float): (FloatArray) -> FloatArray = { p ->
    FloatArray(p.size / 3) { q ->
        val x = ((p[q * 3] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
        val y = ((p[q * 3 + 1] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
        val z = ((p[q * 3 + 2] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
        val i = x.toInt(); val j = y.toInt(); val k = z.toInt(); val fx = x - i; val fy = y - j; val fz = z - k
        var s = 0f
        for (dk in 0..1) for (dj in 0..1) for (di in 0..1)
            s += g[i + di + n * (j + dj + n * (k + dk))] * (if (di == 0) 1 - fx else fx) * (if (dj == 0) 1 - fy else fy) * (if (dk == 0) 1 - fz else fz)
        s
    }
}

private fun forma(d: File) {
    val (ns, fs, bs) = File(d, "campo.txt").readText().trim().split(Regex("\\s+"))
    val n = ns.toInt(); val nf = fs.toInt(); val r = bs.toFloat()
    val fine = floats(File(d, "fine.f32"))
    var dens = trilinear(fine, nf, r)
    // com'era prima della riparazione dei gusci
    runCatching { Printable.build(floats(File(d, "campo.f32")), n, 0f, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { _, _ -> }, densityFn = dens) }
        .onSuccess { println("prima: ${it.warnings}"); save(File(d, "mesh_prima.bin"), it.world, it.mesh.idx) }
        .onFailure { println("prima: NIENTE FORMA, ${it.message}") }
    val campo = floats(File(d, "campo.f32"))
    val t0 = System.currentTimeMillis()
    val rep = Shells.repair(campo, n, 0f, r, Up.PZ, dens)
    println("gusci: pareti ritrovate %d (chiesti %d punti), riempite %d celle (%.0f%% del pieno di prima), %.1f s".format(rep.rescued, rep.asked, rep.filled, rep.share * 100, (System.currentTimeMillis() - t0) / 1000.0))
    rep.added(n, r)?.let { e -> println("lamiere: ${rep.sheet?.nodes ?: 0} nodi ingrossati, ${rep.weak?.nodes ?: 0} di parete debole"); val d0 = dens; dens = { p -> val v = d0(p); val a = e(p); for (i in v.indices) v[i] += a[i]; v } }
    val res = Printable.build(campo, n, 0f, r, PrintParams(null, "max", false, 0f, Up.PZ),
        colorFn = null, progress = { _, _ -> }, densityFn = dens, solidFn = rep.solid?.let { Shells.inSolid(it, n, r) })
    println("dopo: ${res.warnings}")
    val base = Mesh(res.world, res.mesh.idx)
    save(File(d, "mesh_base.bin"), base.pos, base.idx)
    val ph = Foto(d)
    val fit = align(base.pos, base.idx, ph, rete(d))
    if (fit == null) { println("allineamento non riuscito"); return }
    println("allineamento: IoU %.3f (fotocamera dritta %.3f), giro %.1f°, inclinazione %.1f°, vicinanza %.2f, %d vertici".format(fit.iou, fit.flatIou,
        Math.toDegrees(Math.atan2(fit.view.dy.toDouble(), fit.view.dx.toDouble())), Math.toDegrees(fit.view.pitch.toDouble()), fit.view.persp, base.vCount))
    if (File(d, "lato.txt").exists()) lato(d, campo, n, r, dens, rep, base.pos, fit.view)
    val cell = 2f * r / (n - 1)
    val mmPerCell = res.dimsMm.max() / (base.extents().max() / cell)
    val cells = FloatArray(base.pos.size) { (base.pos[it] + r) / cell }
    val adj = Sculpt.adjacency(Mesh(cells, base.idx))
    // nome ; rete ; forza ; limite mm ; onda lenta (archi) ; peso di taglio ; sfumatura al bordo (0 = come prima)
    for (line in File(d, "varianti.txt").readLines().filter { it.isNotBlank() }) {
        val t = line.split(";").map { it.trim() }
        val f = File(d, "normali_${t[1]}.f32"); if (!f.exists()) continue
        val m = Mesh(cells.copyOf(), base.idx)
        // onde: una per giro («120/60» = due giri, il secondo più stretto)
        for (onda in t[4].split("/").map { it.toFloat() * n / 257f }) {
            val nor = Sculpt.vertexNormals(m)
            val sm = NormalAlign.targets(FloatArray(m.pos.size) { m.pos[it] * cell - r }, nor, fit.view, ph.mask, 2.5f * cell, ph.toPhoto, normalMap(f), t[5].toFloat())
            if (sm.agreement < 0.5f) { println("${t[0]}: saltato, accordo ${sm.agreement}"); break }
            Thresholds.reliefTrust(fit.iou).let { q -> if (q < 1f && t[6].toInt() == 99) for (v in sm.vis.indices) sm.vis[v] *= q }
val mx = (t[3].toFloat() / mmPerCell).coerceIn(1.5f, 8f)
            val rep = if (t[6].toInt() == 99) Sculpt.normalRelief(m, nor, adj, BooleanArray(m.vCount), sm, t[2].toFloat(), mx, onda)
                else Sculpt.normalDetail(m, nor, adj, BooleanArray(m.vCount), sm, t[2].toFloat(), mx, onda, t[6].toInt())
            println("%s: accordo %.3f, %d punti, rilievo medio %.3f mm %s".format(t[0], sm.agreement, rep.vertices, rep.relief * mmPerCell, rep.note))
        }
        save(File(d, "mesh_${t[0]}.bin"), FloatArray(m.pos.size) { m.pos[it] * cell - r }, m.idx)
    }
}

/** Con una foto di lato (sinistra del soggetto): profondità corretta. Rifilare anche la sagoma di lato non serviva: quasi mai cambiava qualcosa, a volte toglieva volume buono. */
private fun lato(d: File, campo: FloatArray, n: Int, r: Float, dens: (FloatArray) -> FloatArray, rep: Shells.Report, pos: FloatArray, main: ShapeGuide.View) {
    val ph = Foto(d, "lato")
    val am = Math.round(Math.atan2(main.dy.toDouble(), main.dx.toDouble()) / (Math.PI / 4)).toInt().mod(8)
    val angles = listOf(1, 2, 3).map { (am + it) % 8 }
    val dp = PhotoAlign.depthFromSide(ph.size, ph.mask, ph.inPhoto, pos, main.dx, main.dy, angles)
    println("lato: " + (dp?.let { "profondità ×%.3f, sagoma di lato da %.3f a %.3f".format(it.scale, it.before, it.after) } ?: "profondità lasciata com'è"))
    var g = campo; var den = dens; var sol = rep.solid?.let { Shells.inSolid(it, n, r) }
    val p = PrintParams(null, "max", false, 0f, Up.PZ)
    val src = dp?.let { PhotoAlign.stretch(pos, r, main.dx, main.dy, it.scale) }
    if (src != null) {
        g = PhotoAlign.resample(campo, n, r, src); val s0 = sol; den = { q -> dens(src(q)) }; sol = s0?.let { f -> { q -> f(src(q)) } }
        Printable.build(g, n, 0f, r, p, null, { _, _ -> }, densityFn = den, solidFn = sol).let { save(File(d, "mesh_lato_profondita.bin"), it.world, it.mesh.idx) }
    }
}

private fun misura(d: File) {
    val ph = Foto(d)
    val nets = d.listFiles()!!.filter { it.name.startsWith("normali_") && it.name.endsWith(".f32") }.sortedBy { it.name }.map { it.name.removePrefix("normali_").removeSuffix(".f32") to normalMap(it) }
    val out = StringBuilder()
    for (f in d.listFiles()!!.filter { it.name.startsWith("mesh_") && it.name.endsWith(".bin") }.sortedBy { it.name }) {
        val m = load(f)
        val fit = align(m.pos, m.idx, ph, rete(d)) ?: continue
        val dr = PhotoMeasure.draw(m.pos, m.idx, fit.view)
        val name = f.name.removePrefix("mesh_").removeSuffix(".bin")
        out.append("$name;sagoma_app;${fit.iou}\n")
        out.append("$name;sagoma;${PhotoMeasure.measure(dr, fit.view, ph.mask, ph.inPhoto).iou}\n")
        for ((k, nm) in nets) {
            val q = PhotoMeasure.measure(dr, fit.view, ph.mask, ph.inPhoto, nm, ph.toPhoto)
            out.append("$name;${k}_forma;${q.shape}\n$name;${k}_dettaglio;${q.detail}\n")
        }
    }
    File(d, "misure.txt").writeText(out.toString())
}

fun main(a: Array<String>) {
    val d = File(a[1])
    when (a[0]) { "forma" -> forma(d); "misura" -> misura(d); else -> error("comando sconosciuto ${a[0]}") }
}
