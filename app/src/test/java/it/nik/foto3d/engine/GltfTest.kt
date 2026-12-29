package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Un GLB letto come una superficie sola: gli occhi a strati lasciano il posto alla pelle di prima, i vetri restano fuori. */
class GltfTest {
    /** Un GLB coi pezzi dati: ogni mesh usa lo stesso triangolo. */
    private fun glb(nodes: String, materials: String, meshes: String, extra: String = ""): ByteArray {
        val bin = ByteBuffer.allocate(108).order(ByteOrder.LITTLE_ENDIAN)
        for (v in floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f)) bin.putFloat(v)          // POSITION
        for (v in 0 until 6) bin.putFloat(0.5f)                                                // TEXCOORD_0
        for (v in 0 until 9) bin.putFloat(0.5f)                                                // COLOR_0 (lineare)
        bin.putInt(0); bin.putInt(0); bin.putInt(0)
        val js = """{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[$nodes],"materials":[$materials],"meshes":[$meshes]$extra,
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},{"bufferView":2,"componentType":5126,"count":3,"type":"VEC3"}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24},{"buffer":0,"byteOffset":60,"byteLength":36},{"buffer":0,"byteOffset":96,"byteLength":4}],
            "buffers":[{"byteLength":108}]}""".toByteArray().let { it + ByteArray((4 - it.size % 4) % 4) { ' '.code.toByte() } }
        val out = ByteBuffer.allocate(28 + js.size + 108).order(ByteOrder.LITTLE_ENDIAN)
        out.putInt(0x46546C67).putInt(2).putInt(28 + js.size + 108).putInt(js.size).putInt(0x4E4F534A).put(js).putInt(108).putInt(0x004E4942).put(bin.array())
        return out.array()
    }
    private val glass = """{"extensions":{"KHR_materials_transmission":{"transmissionFactor":1.0}},"pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1]}}"""

    private val png = ""","textures":[{"source":0}],"images":[{"bufferView":3,"mimeType":"image/png"}]"""
    private val pixel = { _: ByteArray -> Triple(1, 1, intArrayOf(0xFF804020.toInt())) }

    @Test fun alPostoDegliOcchiAStratiTornaLaPelleDiPrima() {
        val m = Gltf.read(glb(
            """{"children":[1,2]},{"mesh":0,"name":"Pelle"},{"mesh":1,"name":"Occhio destro","extras":{"foto3d":"occhi"},"children":[3]},{"mesh":2,"name":"Cornea destro","extras":{"foto3d":"occhi"}}""",
            """{"pbrMetallicRoughness":{"baseColorFactor":[0.8,0.6,0.5,1]}},$glass""",
            """{"primitives":[{"attributes":{"POSITION":0},"material":0}]},{"primitives":[{"attributes":{"POSITION":0},"material":0}]},{"primitives":[{"attributes":{"POSITION":0},"material":1}]},""" +
                """{"primitives":[{"attributes":{"POSITION":0},"material":0}],"extras":{"foto3d":"prima","matrice":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,7,1]}}"""),
            decodeImage = { null })
        assertEquals("pelle in scena e pelle di prima, niente occhi", 2, m.tCount)
        assertEquals("con la sua posizione", -7f, m.pos[3 * 3 + 1], 1e-5f)
    }

    @Test fun gliOcchiSoloPerIColoriNonSonoUnaSuperficieInPiu() {
        val g = glb("""{"mesh":0,"name":"Pelle"}""", """{"pbrMetallicRoughness":{"baseColorFactor":[0.8,0.6,0.5,1]}}""",
            """{"primitives":[{"attributes":{"POSITION":0},"material":0}]},{"primitives":[{"attributes":{"POSITION":0},"material":0}],"extras":{"foto3d":"prima"}},""" +
                """{"primitives":[{"attributes":{"POSITION":0},"material":0}],"extras":{"foto3d":"prima","solo":"colori"}}""")
        assertEquals("aperto come modello", 2, Gltf.read(g, decodeImage = { null }).tCount)
        assertEquals("letto per i colori", 3, Gltf.read(g, decodeImage = { null }, skin = it.nik.foto3d.mesh.Skin()).tCount)
    }

    @Test fun textureEColoreDeiPuntiSiMoltiplicano() {
        val m = Gltf.read(glb("""{"mesh":0},{"mesh":1}""".replaceFirst("}", "},{\"mesh\":9}").let { """{"children":[1,2]},{"mesh":0},{"mesh":1}""" },
            """{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}},$glass""",
            """{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"COLOR_0":2},"material":0}]},{"primitives":[{"attributes":{"POSITION":0},"material":1}]}""", png), decodeImage = pixel)
        assertEquals("il vetro resta fuori", 1, m.tCount)
        // 0,5 di luce è circa 0,73 sullo schermo; prima la texture si perdeva e usciva grigio
        assertEquals(0x80 / 255f * 0.7297f, m.col!![0], 0.01f); assertEquals(0x20 / 255f * 0.7297f, m.col!![2], 0.01f)
    }

    @Test fun unOggettoTuttoDiVetroSiLegge() {
        val m = Gltf.read(glb("""{"mesh":0}""", glass, """{"primitives":[{"attributes":{"POSITION":0},"material":0}]}"""), decodeImage = { null })
        assertEquals(1, m.tCount); assertTrue(m.col!!.all { it == 1f })
    }
}
