package it.nik.foto3d.scan

import it.nik.foto3d.mesh.Mesh
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Rifinitura multivista su una scena sintetica: una sfera di 8 cm con un rilievo di ±2,4 mm e una trama
 * stampata sopra, fotografata da 32 punti attorno (come lo scanner). Si parte dalla sfera liscia (quello che
 * darebbe un volume troppo grossolano) e si misura quanto del rilievo vero torna fuori.
 */
class MvsRefineTest {
    internal val r0 = 0.08f; private val amp = 0.03f; private val freq = 14f
    internal fun rTrue(x: Float, y: Float, z: Float): Float {
        val l = sqrt(x * x + y * y + z * z)
        return r0 * (1 + amp * sin(freq * x / l) * sin(freq * y / l) * sin(freq * z / l))
    }
    private fun sdf(x: Float, y: Float, z: Float) = sqrt(x * x + y * y + z * z) - rTrue(x, y, z)

    // trama: somma di onde con direzioni a caso (simile a una superficie con disegni fini)
    private val rnd = Random(1)
    private val dirs = Array(40) {
        val a = floatArrayOf(rnd.nextGaussian().toFloat(), rnd.nextGaussian().toFloat(), rnd.nextGaussian().toFloat())
        val l = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); val f = 150f + 350f * rnd.nextFloat()
        floatArrayOf(a[0] / l * f, a[1] / l * f, a[2] / l * f, 6.28f * rnd.nextFloat())
    }
    private fun tex(x: Float, y: Float, z: Float): Float {
        var s = 0f
        for (d in dirs) s += sin(x * d[0] + y * d[1] + z * d[2] + d[3])
        return 0.5f + 0.5f * tanh(s / 3f)
    }

    private val w = 320; private val h = 240; private val f = 250f

    /** Posa camera → mondo (per colonne, OpenGL) che guarda l'origine da [eye]. */
    internal fun lookAt(ex: Float, ey: Float, ez: Float): FloatArray {
        val l = sqrt(ex * ex + ey * ey + ez * ez)
        val fx = -ex / l; val fy = -ey / l; val fz = -ez / l
        var xx = fy * 0f - fz * 1f; var xy = fz * 0f - fx * 0f; var xz = fx * 1f - fy * 0f
        val xl = sqrt(xx * xx + xy * xy + xz * xz); xx /= xl; xy /= xl; xz /= xl
        val yx = xy * fz - xz * fy; val yy = xz * fx - xx * fz; val yz = xx * fy - xy * fx
        return floatArrayOf(xx, xy, xz, 0f, yx, yy, yz, 0f, -fx, -fy, -fz, 0f, ex, ey, ez, 1f)
    }

    /**
     * Foto in grigi della sfera vera (raggi fino alla superficie, trama + un po' di luce + rumore). [room] = dietro c'è
     * una «stanza» con trama (sfera di 1 m vista da dentro) invece del fondo uniforme.
     */
    private fun render(pose: FloatArray, noise: Random, flat: Boolean = false, room: Boolean = false): ByteArray {
        val out = ByteArray(w * h)
        val lx = 0.3f; val ly = 0.8f; val lz = 0.5f; val ll = sqrt(lx * lx + ly * ly + lz * lz)
        for (v in 0 until h) for (u in 0 until w) {
            val xc = (u + 0.5f - w / 2f) / f; val yc = -(v + 0.5f - h / 2f) / f
            var dx = pose[0] * xc + pose[4] * yc - pose[8]
            var dy = pose[1] * xc + pose[5] * yc - pose[9]
            var dz = pose[2] * xc + pose[6] * yc - pose[10]
            val dl = sqrt(dx * dx + dy * dy + dz * dz); dx /= dl; dy /= dl; dz /= dl
            var t = 0.2f
            var x = 0f; var y = 0f; var z = 0f
            for (k in 0 until 80) {
                x = pose[12] + dx * t; y = pose[13] + dy * t; z = pose[14] + dz * t
                t += 0.6f * sdf(x, y, z)
            }
            x = pose[12] + dx * t; y = pose[13] + dy * t; z = pose[14] + dz * t
            val g = if (abs(sdf(x, y, z)) < 1e-4f) {
                if (flat) 0.5f else {
                    val e = 1e-4f
                    var nx = sdf(x + e, y, z) - sdf(x - e, y, z); var ny = sdf(x, y + e, z) - sdf(x, y - e, z); var nz = sdf(x, y, z + e) - sdf(x, y, z - e)
                    val nl = sqrt(nx * nx + ny * ny + nz * nz); nx /= nl; ny /= nl; nz /= nl
                    tex(x, y, z) * (0.5f + 0.5f * max(0f, (nx * lx + ny * ly + nz * lz) / ll))
                }
            } else if (flat) 0.5f else if (room) {
                // raggio contro la sfera di 1 m centrata nell'origine (la camera è dentro)
                val b = pose[12] * dx + pose[13] * dy + pose[14] * dz
                val c = pose[12] * pose[12] + pose[13] * pose[13] + pose[14] * pose[14] - 1f
                val tt = -b + sqrt(b * b - c)
                0.2f + 0.6f * tex(0.12f * (pose[12] + dx * tt), 0.12f * (pose[13] + dy * tt), 0.12f * (pose[14] + dz * tt))
            } else 0.1f
            val gn = if (flat) g else g + 0.01f * noise.nextGaussian().toFloat()
            out[v * w + u] = (gn * 255f).toInt().coerceIn(0, 255).toByte()
        }
        return out
    }

    private fun rotate(p: FloatArray, ax: FloatArray, ang: Float): FloatArray {
        val l = sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]); val kx = ax[0] / l; val ky = ax[1] / l; val kz = ax[2] / l
        val c = cos(ang); val s = sin(ang)
        fun rot(x: Float, y: Float, z: Float): FloatArray {
            val d = kx * x + ky * y + kz * z
            return floatArrayOf(x * c + (ky * z - kz * y) * s + kx * d * (1 - c), y * c + (kz * x - kx * z) * s + ky * d * (1 - c),
                z * c + (kx * y - ky * x) * s + kz * d * (1 - c))
        }
        val q = p.copyOf()
        for (col in 0..2) { val r = rot(p[col * 4], p[col * 4 + 1], p[col * 4 + 2]); q[col * 4] = r[0]; q[col * 4 + 1] = r[1]; q[col * 4 + 2] = r[2] }
        return q
    }

    /** Le 32 foto, con le pose vere; [poseErr] mm/gradi di errore di posa aggiunto DOPO aver fatto le foto. */
    internal fun views(poseErrMm: Float = 0f, poseErrDeg: Float = 0f, flat: Boolean = false, room: Boolean = false): List<MvsRefine.View> {
        val noise = Random(3); val pe = Random(5)
        val out = ArrayList<MvsRefine.View>()
        for ((el, stepAz) in listOf(15 to 30, 45 to 45, -10 to 30)) {
            var az = 0
            while (az < 360) {
                val a = Math.toRadians(az.toDouble()).toFloat(); val e = Math.toRadians(el.toDouble()).toFloat()
                val pose = lookAt(0.35f * cos(e) * sin(a), 0.35f * sin(e), 0.35f * cos(e) * cos(a))
                val img = render(pose, noise, flat, room)
                var p = pose
                if (poseErrMm > 0f || poseErrDeg > 0f) {
                    p = rotate(p, floatArrayOf(pe.nextGaussian().toFloat(), pe.nextGaussian().toFloat(), pe.nextGaussian().toFloat()),
                        Math.toRadians(poseErrDeg.toDouble()).toFloat())
                    val k = poseErrMm / 1000f / sqrt(3f)
                    p[12] += k * pe.nextGaussian().toFloat(); p[13] += k * pe.nextGaussian().toFloat(); p[14] += k * pe.nextGaussian().toFloat()
                }
                out.add(MvsRefine.View(img, w, h, f, f, w / 2f, h / 2f, p))
                az += stepAz
            }
        }
        return out
    }

    /** Sfera liscia (icosfera) di raggio r0: il punto di partenza. */
    internal fun icosphere(sub: Int): Mesh {
        val t = (1 + sqrt(5f)) / 2
        val v = arrayListOf(floatArrayOf(-1f, t, 0f), floatArrayOf(1f, t, 0f), floatArrayOf(-1f, -t, 0f), floatArrayOf(1f, -t, 0f),
            floatArrayOf(0f, -1f, t), floatArrayOf(0f, 1f, t), floatArrayOf(0f, -1f, -t), floatArrayOf(0f, 1f, -t),
            floatArrayOf(t, 0f, -1f), floatArrayOf(t, 0f, 1f), floatArrayOf(-t, 0f, -1f), floatArrayOf(-t, 0f, 1f))
        fun norm(a: FloatArray): FloatArray { val l = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); return floatArrayOf(a[0] / l, a[1] / l, a[2] / l) }
        for (i in v.indices) v[i] = norm(v[i])
        var fc = listOf(intArrayOf(0, 11, 5), intArrayOf(0, 5, 1), intArrayOf(0, 1, 7), intArrayOf(0, 7, 10), intArrayOf(0, 10, 11),
            intArrayOf(1, 5, 9), intArrayOf(5, 11, 4), intArrayOf(11, 10, 2), intArrayOf(10, 7, 6), intArrayOf(7, 1, 8),
            intArrayOf(3, 9, 4), intArrayOf(3, 4, 2), intArrayOf(3, 2, 6), intArrayOf(3, 6, 8), intArrayOf(3, 8, 9),
            intArrayOf(4, 9, 5), intArrayOf(2, 4, 11), intArrayOf(6, 2, 10), intArrayOf(8, 6, 7), intArrayOf(9, 8, 1))
        repeat(sub) {
            val cache = HashMap<Long, Int>()
            fun mid(a: Int, b: Int): Int {
                val key = min(a, b).toLong() shl 32 or max(a, b).toLong()
                return cache.getOrPut(key) {
                    val p = v[a]; val q = v[b]
                    v.add(norm(floatArrayOf(p[0] + q[0], p[1] + q[1], p[2] + q[2]))); v.size - 1
                }
            }
            val nf = ArrayList<IntArray>()
            for (tr in fc) {
                val a = tr[0]; val b = tr[1]; val c = tr[2]
                val ab = mid(a, b); val bc = mid(b, c); val ca = mid(c, a)
                nf.add(intArrayOf(a, ab, ca)); nf.add(intArrayOf(b, bc, ab)); nf.add(intArrayOf(c, ca, bc)); nf.add(intArrayOf(ab, bc, ca))
            }
            fc = nf
        }
        val pos = FloatArray(v.size * 3); for (i in v.indices) for (a in 0..2) pos[i * 3 + a] = v[i][a] * r0
        val idx = IntArray(fc.size * 3); for (i in fc.indices) for (a in 0..2) idx[i * 3 + a] = fc[i][a]
        return Mesh(pos, idx)
    }

    /** Errore quadratico medio (mm) fra la superficie e quella vera, lungo il raggio. */
    private fun rmsMm(m: Mesh): Double {
        var s = 0.0
        for (i in 0 until m.vCount) {
            val x = m.pos[i * 3]; val y = m.pos[i * 3 + 1]; val z = m.pos[i * 3 + 2]
            val d = sqrt(x * x + y * y + z * z) - rTrue(x, y, z)
            s += d.toDouble() * d
        }
        return sqrt(s / m.vCount) * 1000.0
    }

    @Test
    fun reliefComesBackFromThePhotos() {
        val m = icosphere(5); val before = rmsMm(m)
        val out = MvsRefine.run(m, views(), step = 0.002f)
        val after = rmsMm(m)
        println("MVS senza errori di posa: %.3f → %.3f mm, accettati %.0f%%, coerenza %.3f → %.3f".format(before, after, out.accepted * 100, out.scoreBefore, out.scoreAfter))
        assertTrue(out.applied)
        assertTrue("errore %.3f → %.3f mm".format(before, after), after < 0.7 * before)
    }

    @Test
    fun arcorePoseErrorsDoNotDamageTheSurface() {
        // ~2 mm e 0,3° per foto: l'ordine di grandezza dell'errore di ARCore in una scansione da vicino
        val m = icosphere(5); val before = rmsMm(m)
        val out = MvsRefine.run(m, views(poseErrMm = 2f, poseErrDeg = 0.3f), step = 0.002f)
        val after = rmsMm(m)
        println("MVS con errori di posa: %.3f → %.3f mm, correzione media %.2f px, applicata %s".format(before, after, out.viewShiftPx, out.applied))
        assertTrue("errore %.3f → %.3f mm".format(before, after), after <= before * 1.0)
    }

    @Test
    fun noTextureNoChange() {
        // superficie uniforme: le foto non dicono niente sulla profondità, la mesh resta com'è
        val m = icosphere(4); val p0 = m.pos.copyOf()
        val out = MvsRefine.run(m, views(flat = true), step = 0.002f)
        assertFalse(out.applied)
        for (i in p0.indices) assertEquals(p0[i], m.pos[i], 0f)
    }

    @Test
    fun hiddenSideIsNotSeenThroughTheObject() {
        val m = icosphere(4)
        val pose = lookAt(0f, 0f, 0.35f)   // guarda la sfera da +Z
        val vw = MvsRefine.View(ByteArray(w * h), w, h, f, f, w / 2f, h / 2f, pose)
        MvsRefine.zbuffers(m, listOf(vw))
        val t = FloatArray(3)
        vw.project(0f, 0f, r0, t); assertTrue("davanti visibile", vw.visible(t[0], t[1], t[2], 0.004f))
        vw.project(0f, 0f, -r0, t); assertFalse("retro nascosto", vw.visible(t[0], t[1], t[2], 0.004f))
    }
}
