package it.nik.foto3d.scan

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.os.Handler
import android.os.Looper
import android.view.Surface
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.DepthPoint
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Point
import com.google.ar.core.Session
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import java.io.File
import java.nio.ByteOrder
import java.util.Collections
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.acos
import kotlin.math.sqrt

/** Fotogramma chiave salvato: foto nitida + posa + intrinseci dell'immagine (orientamento del sensore). */
class Keyframe(val file: String, val pose: FloatArray, val fx: Float, val fy: Float, val cx: Float, val cy: Float,
               val w: Int, val h: Int, val sharp: Float, val t: Long)

/**
 * Il cuore dello scanner, sul thread di OpenGL: aggiorna ARCore, disegna camera + superficie acquisita + cubo,
 * passa le mappe di profondità alla fusione (thread a parte) e sceglie i fotogrammi chiave (videogrammetria:
 * dal flusso continuo si tengono solo i fotogrammi nitidi, fermi e da angolazioni nuove).
 */
class ScanEngine(private val ui: ScanUi, val outDir: File) : GLSurfaceView.Renderer {
    @Volatile var session: Session? = null
    private val bg = BackgroundRenderer()
    private val pts = ColorRenderer()
    private val boxR = ColorRenderer()
    private var texSet = false

    @Volatile var fusion: Fusion? = null
        private set
    val coverage = Coverage()
    val keyframes: MutableList<Keyframe> = Collections.synchronizedList(ArrayList())
    private val kfDirs = ArrayList<FloatArray>()   // direzione unitaria e distanza dal centro dei fotogrammi chiave
    private val fusionExec = Executors.newSingleThreadExecutor()
    private val ioExec = Executors.newSingleThreadExecutor()
    private val fusing = AtomicBoolean(false)
    private val newPts = AtomicReference<Pair<FloatArray, FloatArray>?>(null)
    private val taps = ConcurrentLinkedQueue<FloatArray>()
    private val main = Handler(Looper.getMainLooper())

    @Volatile var boxSize = 0.5f
    @Volatile var scanning = false
        private set
    @Volatile private var stopped = false
    private var center: FloatArray? = null
    private var boxLines: Pair<FloatArray, FloatArray>? = null
    @Volatile var depthSupported = false
    private var rawDepth = true

    private val proj = FloatArray(16); private val view = FloatArray(16); private val mvp = FloatArray(16)
    private val poseM = FloatArray(16)
    private var lastPos: FloatArray? = null; private var lastFwd: FloatArray? = null; private var lastT = 0L
    private var lastKfT = 0L; private var lastSnapT = 0L; private var lastUiT = 0L
    private val recentSharp = ArrayDeque<Float>()
    private var speedWarn = ""; private var sharpWarn = ""
    private var frameIdx = 0

    fun tap(x: Float, y: Float) { taps.add(floatArrayOf(x, y)) }

    // ------------------------------------------------------------------ OpenGL
    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        bg.create(); pts.create(); boxR.create()
        texSet = false
    }

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
        GLES20.glViewport(0, 0, w, h)
        session?.setDisplayGeometry(Surface.ROTATION_0, w, h)
        vw = w; vh = h
    }
    private var vw = 1; private var vh = 1

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return
        if (stopped) return
        if (!texSet) { s.setCameraTextureName(bg.texture); s.setDisplayGeometry(Surface.ROTATION_0, vw, vh); texSet = true }
        val frame = try { s.update() } catch (e: Exception) { return }
        if (frame.hasDisplayGeometryChanged()) {
            bg.ndcCoords.position(0); bg.uv.position(0)
            frame.transformCoordinates2d(Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, bg.ndcCoords,
                Coordinates2d.TEXTURE_NORMALIZED, bg.uv)
        }
        if (frame.timestamp == 0L) return
        bg.draw()
        val cam = frame.camera
        cam.getProjectionMatrix(proj, 0, 0.03f, 30f)
        cam.getViewMatrix(view, 0)
        Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)
        val tracking = cam.trackingState == TrackingState.TRACKING
        frameIdx++

        while (true) { val t = taps.poll() ?: break; if (tracking && !scanning) place(s, frame, t[0], t[1]) }

        if (tracking && scanning) {
            if (depthSupported) submitDepth(frame)
            maybeKeyframe(frame)
        } else {
            // senza tracking niente fusione né foto: si direbbe che l'oggetto è dove non è
            lastPos = null
        }

        newPts.getAndSet(null)?.let { (p, c) -> pts.set(p, c) }
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        boxLines?.let { (p, c) -> boxR.set(p, c); boxR.draw(mvp, GLES20.GL_LINES, 3f, 0.8f) }
        pts.draw(mvp, GLES20.GL_POINTS, 6f, 0.9f)

        val now = System.currentTimeMillis()
        if (now - lastUiT > 200) {
            lastUiT = now
            val msg: String; val warn: String
            if (!tracking) {
                msg = "Muovi piano il telefono: sto ritrovando la posizione"
                warn = when (cam.trackingFailureReason) {
                    TrackingFailureReason.INSUFFICIENT_LIGHT -> "Poca luce"
                    TrackingFailureReason.EXCESSIVE_MOTION -> "Movimento troppo veloce"
                    TrackingFailureReason.INSUFFICIENT_FEATURES -> "Superficie troppo uniforme: inquadra anche lo sfondo"
                    TrackingFailureReason.CAMERA_UNAVAILABLE -> "Camera occupata da un'altra app"
                    else -> ""
                }
            } else if (!scanning) {
                msg = "Inquadra l'oggetto e tocca il piano su cui è appoggiato (o l'oggetto)"; warn = ""
            } else {
                val c = center!!
                val p = cam.pose
                msg = coverage.hint(coverage.bin(c[0], c[1], c[2], p.tx(), p.ty(), p.tz()))
                warn = listOf(speedWarn, sharpWarn).filter { it.isNotEmpty() }.joinToString(" · ")
            }
            val cov = coverage.count.copyOf(); val share = coverage.share(); val nk = keyframes.size
            val fr = fusion?.frames ?: 0
            val az = center?.let { c -> val p = cam.pose; coverage.bin(c[0], c[1], c[2], p.tx(), p.ty(), p.tz()) }
            main.post { ui.update(msg, warn, nk, cov, share, fr, az) }
        }
    }

    // ------------------------------------------------------------------ posizionamento del cubo
    private fun place(s: Session, frame: Frame, x: Float, y: Float) {
        val hits = frame.hitTest(x, y)
        val hit = hits.firstOrNull { h ->
            val t = h.trackable
            (t is Plane && t.type == Plane.Type.HORIZONTAL_UPWARD_FACING && t.isPoseInPolygon(h.hitPose)) || t is DepthPoint || t is Point
        } ?: run { main.post { ui.toast("Non trovo una superficie lì: muoviti un po' e riprova") }; return }
        val hp = hit.hitPose
        val sz = boxSize
        val n = N
        val vox = sz / n
        var planeY: Float? = null
        if (hit.trackable is Plane) planeY = hp.ty()
        else {
            // piano d'appoggio sotto il punto toccato (se ARCore l'ha trovato)
            s.getAllTrackables(Plane::class.java)
                .filter { it.trackingState == TrackingState.TRACKING && it.type == Plane.Type.HORIZONTAL_UPWARD_FACING &&
                    it.centerPose.ty() < hp.ty() + 0.02f && it.centerPose.ty() > hp.ty() - sz }
                .maxByOrNull { it.centerPose.ty() }?.let { planeY = it.centerPose.ty() }
        }
        val py = planeY
        val minY = if (py != null) py - 2 * vox else hp.ty() - sz / 2
        val min = floatArrayOf(hp.tx() - sz / 2, minY, hp.tz() - sz / 2)
        center = floatArrayOf(hp.tx(), if (py != null) py + sz * 0.2f else hp.ty(), hp.tz())
        fusion = Fusion(n, vox, min).also { it.planeY = py }
        boxLines = ColorRenderer.boxLines(min, sz, 0.3f, 0.75f, 1f)
        scanning = true
        main.post { ui.started(py != null, depthSupported) }
    }

    // ------------------------------------------------------------------ profondità → fusione
    private fun submitDepth(frame: Frame) {
        val fu = fusion ?: return
        if (!fusing.compareAndSet(false, true)) return
        try {
            var depthImg: Image? = null; var confImg: Image? = null
            try {
                if (rawDepth) try {
                    depthImg = frame.acquireRawDepthImage16Bits()
                    confImg = frame.acquireRawDepthConfidenceImage()
                } catch (e: Exception) {
                    depthImg?.close(); confImg?.close(); depthImg = null; confImg = null
                    if (e !is com.google.ar.core.exceptions.NotYetAvailableException) rawDepth = false
                }
                if (depthImg == null && !rawDepth) depthImg = frame.acquireDepthImage16Bits()
                val di = depthImg ?: run { fusing.set(false); return }
                val dw = di.width; val dh = di.height
                val dp = di.planes[0]; val db = dp.buffer.order(ByteOrder.LITTLE_ENDIAN); val drs = dp.rowStride; val dps = dp.pixelStride
                val depth = ShortArray(dw * dh)
                for (v in 0 until dh) for (u in 0 until dw) depth[v * dw + u] = db.getShort(v * drs + u * dps)
                var conf: ByteArray? = null
                confImg?.let { ci ->
                    val cp = ci.planes[0]; val cb = cp.buffer; val crs = cp.rowStride; val cps = cp.pixelStride
                    conf = ByteArray(dw * dh).also { a -> for (v in 0 until dh) for (u in 0 until dw) a[v * dw + u] = cb.get(v * crs + u * cps) }
                }
                // intrinseci della texture, riportati alla risoluzione della profondità (stesso orientamento del sensore)
                val ti = frame.camera.textureIntrinsics
                val fl = ti.focalLength; val pp = ti.principalPoint; val dims = ti.imageDimensions
                val sx = dw.toFloat() / dims[0]; val sy = dh.toFloat() / dims[1]
                val pose = FloatArray(16); frame.camera.pose.toMatrix(pose, 0)
                val cf = conf
                fusionExec.execute {
                    try {
                        fu.integrate(depth, cf, dw, dh, fl[0] * sx, fl[1] * sy, pp[0] * sx, pp[1] * sy, pose)
                        val now = System.currentTimeMillis()
                        if (now - lastSnapT > 350) { lastSnapT = now; newPts.set(fu.surfacePoints()) }
                    } catch (_: Throwable) {
                    } finally { fusing.set(false) }
                }
            } finally { depthImg?.close(); confImg?.close() }
        } catch (e: Exception) { fusing.set(false) }
    }

    // ------------------------------------------------------------------ fotogrammi chiave (videogrammetria)
    private fun maybeKeyframe(frame: Frame) {
        val c = center ?: return
        val p = frame.camera.pose
        val now = System.currentTimeMillis()
        val pos = floatArrayOf(p.tx(), p.ty(), p.tz())
        val fwd = p.zAxis.let { floatArrayOf(-it[0], -it[1], -it[2]) }
        val lp = lastPos; val lf = lastFwd
        var fast = false
        if (lp != null && lf != null && now > lastT) {
            val dt = (now - lastT) / 1000f
            val lin = dist(pos, lp) / dt
            val ang = Math.toDegrees(acos(dot(fwd, lf).coerceIn(-1f, 1f).toDouble())).toFloat() / dt
            fast = lin > 0.35f || ang > 45f
        }
        lastPos = pos; lastFwd = fwd; lastT = now
        speedWarn = if (fast) "Più piano: le foto verrebbero mosse" else ""
        if (fast || now - lastKfT < 220) return
        // direzione dal centro e distanza: serve un'angolazione nuova (≥ 7°) o una distanza ben diversa (dettaglio)
        val dx = pos[0] - c[0]; val dy = pos[1] - c[1]; val dz = pos[2] - c[2]
        val d = sqrt(dx * dx + dy * dy + dz * dz).coerceAtLeast(1e-3f)
        val u = floatArrayOf(dx / d, dy / d, dz / d)
        val novel = kfDirs.none { k ->
            val a = Math.toDegrees(acos(dot(u, k).coerceIn(-1f, 1f).toDouble()))
            val r = d / k[3]
            a < 7.0 && r > 0.75f && r < 1.33f
        }
        if (!novel) return
        // l'oggetto deve essere inquadrato (il centro davanti alla camera, non ai bordi)
        val toC = floatArrayOf(-u[0], -u[1], -u[2])
        if (dot(toC, fwd) < 0.8f) { sharpWarn = "Tieni l'oggetto al centro dell'inquadratura"; return }
        val img = try { frame.acquireCameraImage() } catch (e: Exception) { return }
        try {
            val w = img.width; val h = img.height
            val yP = img.planes[0]; val yb = yP.buffer; val yrs = yP.rowStride
            val sharp = sharpness(yb, yrs, w, h)
            recentSharp.addLast(sharp); while (recentSharp.size > 40) recentSharp.removeFirst()
            val med = recentSharp.sorted()[recentSharp.size / 2]
            if (sharp < 6f || sharp < 0.6f * med) { sharpWarn = "Foto sfocata: fermati un attimo"; return }
            sharpWarn = ""
            // copia dei piani (l'immagine va chiusa subito), conversione e salvataggio su un altro thread
            val y = ByteArray(yb.remaining()).also { yb.position(0); yb.get(it) }
            val uP = img.planes[1]; val vP = img.planes[2]
            val ub = ByteArray(uP.buffer.remaining()).also { uP.buffer.get(it) }
            val vb = ByteArray(vP.buffer.remaining()).also { vP.buffer.get(it) }
            val urs = uP.rowStride; val ups = uP.pixelStride; val vrs = vP.rowStride; val vps = vP.pixelStride
            val ii = frame.camera.imageIntrinsics
            val fl = ii.focalLength; val pp = ii.principalPoint; val dims = ii.imageDimensions
            val sx = w.toFloat() / dims[0]; val sy = h.toFloat() / dims[1]
            val pose = FloatArray(16); p.toMatrix(pose, 0)
            val idx = keyframes.size
            val name = "kf_%04d.jpg".format(idx)
            val kf = Keyframe(name, pose, fl[0] * sx, fl[1] * sy, pp[0] * sx, pp[1] * sy, w, h, sharp, now)
            keyframes.add(kf)
            kfDirs.add(floatArrayOf(u[0], u[1], u[2], d))
            coverage.bin(c[0], c[1], c[2], pos[0], pos[1], pos[2])?.let { coverage.add(it) }
            lastKfT = now
            ioExec.execute {
                runCatching {
                    val nv = nv21(y, yrs, ub, urs, ups, vb, vrs, vps, w, h)
                    val dir = File(outDir, "frames").also { it.mkdirs() }
                    File(dir, name).outputStream().use { YuvImage(nv, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), 93, it) }
                }
            }
        } finally { img.close() }
    }

    /** Varianza del laplaciano sul centro dell'immagine (più alta = più nitida), a campioni per non rallentare. */
    private fun sharpness(b: java.nio.ByteBuffer, rs: Int, w: Int, h: Int): Float {
        var s = 0.0; var s2 = 0.0; var n = 0
        val x0 = w / 5; val x1 = w - w / 5; val y0 = h / 5; val y1 = h - h / 5
        var yy = y0
        while (yy < y1) {
            var xx = x0
            while (xx < x1) {
                val c = b.get(yy * rs + xx).toInt() and 0xFF
                val l = b.get(yy * rs + xx - 1).toInt() and 0xFF; val r = b.get(yy * rs + xx + 1).toInt() and 0xFF
                val u = b.get((yy - 1) * rs + xx).toInt() and 0xFF; val d = b.get((yy + 1) * rs + xx).toInt() and 0xFF
                val lap = (4 * c - l - r - u - d).toDouble()
                s += lap; s2 += lap * lap; n++
                xx += 3
            }
            yy += 3
        }
        if (n == 0) return 0f
        val m = s / n
        return (s2 / n - m * m).toFloat()
    }

    private fun nv21(y: ByteArray, yrs: Int, u: ByteArray, urs: Int, ups: Int, v: ByteArray, vrs: Int, vps: Int, w: Int, h: Int): ByteArray {
        val out = ByteArray(w * h * 3 / 2)
        for (r in 0 until h) System.arraycopy(y, r * yrs, out, r * w, minOf(w, y.size - r * yrs))
        var o = w * h
        for (r in 0 until h / 2) for (c in 0 until w / 2) {
            val vi = r * vrs + c * vps; val ui = r * urs + c * ups
            out[o++] = if (vi < v.size) v[vi] else 0
            out[o++] = if (ui < u.size) u[ui] else 0
        }
        return out
    }

    /** Ferma l'acquisizione e aspetta che fusione e salvataggi in corso finiscano. */
    fun stop() {
        stopped = true; scanning = false
        fusionExec.shutdown(); ioExec.shutdown()
        fusionExec.awaitTermination(20, TimeUnit.SECONDS); ioExec.awaitTermination(60, TimeUnit.SECONDS)
    }

    private fun dot(a: FloatArray, b: FloatArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    private fun dist(a: FloatArray, b: FloatArray): Float {
        val x = a[0] - b[0]; val y = a[1] - b[1]; val z = a[2] - b[2]; return sqrt(x * x + y * y + z * z)
    }

    companion object {
        /** voxel per lato del cubo (128³ ≈ 2 milioni: fusione e visore fluidi sul telefono) */
        const val N = 128

        fun configure(s: Session): Boolean {
            // risoluzione più alta per le foto (immagine CPU): più dettaglio per i colori e per la fotogrammetria
            runCatching {
                val cfgs = s.getSupportedCameraConfigs(com.google.ar.core.CameraConfigFilter(s))
                cfgs.maxByOrNull { it.imageSize.width * it.imageSize.height }?.let { s.cameraConfig = it }
            }
            val c = Config(s)
            c.focusMode = Config.FocusMode.AUTO
            c.updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            c.planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
            val depth = s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
            if (depth) c.depthMode = Config.DepthMode.AUTOMATIC
            s.configure(c)
            return depth
        }
    }
}
