package it.nik.foto3d.mesh

import java.io.BufferedOutputStream
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.sqrt

object MeshIO {

    /** STL binario (mm). */
    fun writeStl(m: Mesh, f: File) {
        BufferedOutputStream(FileOutputStream(f), 1 shl 16).use { os ->
            val head = ByteBuffer.allocate(84).order(ByteOrder.LITTLE_ENDIAN)
            val title = "Foto3D".toByteArray()
            head.put(title); head.position(80); head.putInt(m.tCount)
            os.write(head.array())
            val bb = ByteBuffer.allocate(50).order(ByteOrder.LITTLE_ENDIAN)
            val p = m.pos
            for (t in 0 until m.tCount) {
                val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3
                val ux = p[b] - p[a]; val uy = p[b + 1] - p[a + 1]; val uz = p[b + 2] - p[a + 2]
                val vx = p[c] - p[a]; val vy = p[c + 1] - p[a + 1]; val vz = p[c + 2] - p[a + 2]
                var nx = uy * vz - uz * vy; var ny = uz * vx - ux * vz; var nz = ux * vy - uy * vx
                val l = sqrt(nx * nx + ny * ny + nz * nz); if (l > 0) { nx /= l; ny /= l; nz /= l }
                bb.clear()
                bb.putFloat(nx).putFloat(ny).putFloat(nz)
                for (q in intArrayOf(a, b, c)) bb.putFloat(p[q]).putFloat(p[q + 1]).putFloat(p[q + 2])
                bb.putShort(0)
                os.write(bb.array())
            }
        }
    }

    /** STL binario -> mesh (vertici non condivisi: va bene per l'anteprima). */
    fun readStl(f: File): Mesh {
        RandomAccessFile(f, "r").use { raf ->
            val bb = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
            bb.position(80)
            val nt = bb.int
            require(84L + nt * 50L == raf.length()) { "STL non binario o danneggiato" }
            val pos = FloatArray(nt * 9)
            for (t in 0 until nt) {
                bb.position(84 + t * 50 + 12)
                for (q in 0 until 9) pos[t * 9 + q] = bb.float
            }
            return Mesh(pos, IntArray(nt * 3) { it })
        }
    }

    /**
     * Profilo di stampa messo nel 3MF come impostazioni dell'oggetto (Bambu Studio e Orca le leggono;
     * gli altri programmi le ignorano). "standard" = nessuna impostazione, decide il programma.
     */
    @Volatile var profile: String = "standard"

    private val PROFILES = mapOf(
        // figure piccole: strati fini, pareti in più, supporti ad albero (si staccano bene dal viso)
        "miniatura" to listOf("layer_height" to "0.08", "initial_layer_print_height" to "0.16", "wall_loops" to "3",
            "sparse_infill_density" to "15%", "enable_support" to "1", "support_type" to "tree(auto)",
            "support_threshold_angle" to "35", "seam_position" to "back", "top_shell_layers" to "6", "bottom_shell_layers" to "4"),
        "dettaglio" to listOf("layer_height" to "0.12", "wall_loops" to "3", "sparse_infill_density" to "15%",
            "enable_support" to "1", "support_type" to "tree(auto)", "seam_position" to "back"),
        "rapida" to listOf("layer_height" to "0.24", "wall_loops" to "2", "sparse_infill_density" to "10%",
            "enable_support" to "1", "support_type" to "tree(auto)"),
    )

    private fun xmlSafe(s: String) = s.replace(Regex("[<>&\"']"), "")

    /** 3MF minimale (unità mm), apribile da Bambu Studio / Handy, Orca, Prusa, Cura. */
    /**
     * [paint] = triangoli da stampare col filamento 2 (per esempio i capelli): attributo paint_color="8" di
     * Bambu Studio / Orca («4» = filamento 1, «8» = filamento 2); gli altri restano col filamento dell'oggetto.
     */
    fun write3mf(m: Mesh, f: File, name: String, paint: BooleanArray? = null) {
        ZipOutputStream(BufferedOutputStream(FileOutputStream(f), 1 shl 16)).use { zip ->
            fun text(path: String, body: String) {
                zip.putNextEntry(ZipEntry(path)); zip.write(body.toByteArray()); zip.closeEntry()
            }
            text("[Content_Types].xml", """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>""")
            text("_rels/.rels", """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>""")
            zip.putNextEntry(ZipEntry("3D/3dmodel.model"))
            val w = BufferedWriter(OutputStreamWriter(zip, Charsets.UTF_8), 1 shl 16)
            val safe = name.replace(Regex("[<>&\"']"), "")
            w.write("""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="it-IT" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
 <metadata name="Title">$safe</metadata>
 <metadata name="Application">Foto3D</metadata>
 <resources>
  <object id="1" type="model" name="$safe">
   <mesh>
    <vertices>
""")
            val p = m.pos
            for (v in 0 until m.vCount) {
                w.write("     <vertex x=\""); w.write(fmt(p[v * 3]))
                w.write("\" y=\""); w.write(fmt(p[v * 3 + 1]))
                w.write("\" z=\""); w.write(fmt(p[v * 3 + 2])); w.write("\"/>\n")
            }
            w.write("    </vertices>\n    <triangles>\n")
            for (t in 0 until m.tCount) {
                w.write("     <triangle v1=\""); w.write(m.idx[t * 3].toString())
                w.write("\" v2=\""); w.write(m.idx[t * 3 + 1].toString())
                w.write("\" v3=\""); w.write(m.idx[t * 3 + 2].toString())
                if (paint != null && t < paint.size && paint[t]) w.write("\" paint_color=\"8")
                w.write("\"/>\n")
            }
            w.write("""    </triangles>
   </mesh>
  </object>
 </resources>
 <build>
  <item objectid="1"/>
 </build>
</model>
""")
            w.flush()
            zip.closeEntry()
            PROFILES[profile]?.let { kv ->
                val safe2 = xmlSafe(name)
                text("Metadata/model_settings.config", buildString {
                    append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<config>\n  <object id=\"1\">\n")
                    append("    <metadata key=\"name\" value=\"$safe2\"/>\n    <metadata key=\"extruder\" value=\"1\"/>\n")
                    kv.forEach { (k, v) -> append("    <metadata key=\"$k\" value=\"$v\"/>\n") }
                    append("    <part id=\"1\" subtype=\"normal_part\">\n      <metadata key=\"name\" value=\"$safe2\"/>\n    </part>\n")
                    append("  </object>\n</config>\n")
                })
            }
        }
    }

    private fun fmt(v: Float): String {
        // 4 decimali senza notazione esponenziale
        val r = Math.round(v * 10000.0)
        val neg = r < 0
        val a = if (neg) -r else r
        val ip = a / 10000; val fp = (a % 10000).toInt()
        val sb = StringBuilder(12)
        if (neg && a != 0L) sb.append('-')
        sb.append(ip)
        if (fp != 0) {
            sb.append('.')
            val s = fp.toString().padStart(4, '0').trimEnd('0')
            sb.append(s)
        }
        return sb.toString()
    }
}
