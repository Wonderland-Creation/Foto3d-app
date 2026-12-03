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
    /** voxel per lato scelto prima di partire (più = più dettaglio, più memoria) */
    @Volatile var res = N
    @Volatile var scanning = false
        private set
    @Volatile private var stopped = false
    private var center: FloatArray? = null
    private var boxLines: Pair<FloatArray, FloatArray>? = null
    @Volatile var depthSupported = false
    private var rawDepth = true

    /** Fasi: AIM = mirino libero col cubo che segue; ADJUST = cubo fissato, si può spostare; SCAN; PAUSED. */
    enum class Stage { AIM, ADJUST, SCAN, PAUSED }
    @Volatile var stage = Stage.AIM
        private set
    /** Dove andrebbe il cubo: base (min), lato, centro, quota del piano (se c'è). */
    private class Placement(val hx: Float, var hy: Float, val hz: Float, var size: Float, val planeY: Float?, val onPlane: Boolean) {
        fun min(n: Int): FloatArray {
            val vox = size / n
            val minY = if (planeY != null) planeY - 2 * vox + (hy - hyBase) else hy - size / 2
            return floatArrayOf(hx - size / 2, minY, hz - size / 2)
        }
        val hyBase = hy
        fun center(n: Int): FloatArray {
            val m = min(n)
            return floatArrayOf(hx, if (planeY != null) m[1] + size * 0.3f else hy, hz)
        }
    }
    private var placement: Placement? = null
    private var preview: Placement? = null
    private val prevR = ColorRenderer()
    private val markR = ColorRenderer()
    /** comandi dall'interfaccia, eseguiti sul thread di OpenGL (niente corse con ARCore e con la fusione) */
    private val cmds = ConcurrentLinkedQueue<() -> Unit>()
    private val snaps = ArrayDeque<Fusion.Snapshot>()
    private var lastSnapshotT = 0L
    private var trackedSince = 0L
    private var aimMsg = ""

    private val proj = FloatArray(16); private val view = FloatArray(16); private val mvp = FloatArray(16)
    private val poseM = FloatArray(16)
    private var lastPos: FloatArray? = null; private var lastFwd: FloatArray? = null; private var lastT = 0L
    private var lastKfT = 0L; private var lastSnapT = 0L; private var lastUiT = 0L
    private val recentSharp = ArrayDeque<Float>()
    private var speedWarn = ""; private var sharpWarn = ""
    private var frameIdx = 0

    fun tap(x: Float, y: Float) { taps.add(floatArrayOf(x, y)) }

    // ------------------------------------------------------------------ comandi dall'interfaccia
    /** Fissa il cubo dove punta il mirino. */
    fun confirm() = cmds.add { preview?.let { lock(it) } ?: main.post { ui.toast("Il mirino non trova una superficie: avvicinati o muoviti un po'") } }
    /** Torna al mirino libero (prima di partire o durante la scansione: in quel caso si ricomincia). */
    fun reaim() = cmds.add { resetScan(); placement = null; boxLines = null; setStage(Stage.AIM) }
    /** Sposta il cubo in alto/basso (metri). */
    fun nudge(dy: Float) = cmds.add { placement?.let { if (stage == Stage.ADJUST) { it.hy += dy; showBox(it) } } }
    fun resize(size: Float) = cmds.add { boxSize = size; placement?.let { if (stage == Stage.ADJUST) { it.size = size; showBox(it) } } }
    fun start() = cmds.add { placement?.let { if (stage == Stage.ADJUST) begin(it) } }
    fun pause() = cmds.add { if (stage == Stage.SCAN) { scanning = false; setStage(Stage.PAUSED) } }
    fun resume() = cmds.add { if (stage == Stage.PAUSED) { lastPos = null; trackedSince = System.currentTimeMillis(); scanning = true; setStage(Stage.SCAN) } }
    /** Torna indietro di qualche secondo: volume, foto chiave e cupola come erano. Resta in pausa. */
    fun undo() = cmds.add { stepBack() }
    /** Ricomincia la scansione con lo stesso cubo. */
    fun restart() = cmds.add { placement?.let { resetScan(); showBox(it); setStage(Stage.ADJUST) } }

    private fun setStage(st: Stage) {
        stage = st
        val snapsLeft = synchronized(snaps) { snaps.size }
        main.post { ui.stageChanged(st, snapsLeft) }
    }

    private fun showBox(pl: Placement) {
        boxLines = ColorRenderer.boxLines(pl.min(res), pl.size, 0.3f, 0.75f, 1f)
    }

    private fun lock(pl: Placement) {
        pl.size = boxSize
        placement = pl
        showBox(pl)
        setStage(Stage.ADJUST)
    }

    private fun begin(pl: Placement) {
        val n = res
        val min = pl.min(n)
        center = pl.center(n)
        fusion = Fusion(n, pl.size / n, min).also { it.planeY = pl.planeY }
        synchronized(snaps) { snaps.clear() }; lastSnapshotT = System.currentTimeMillis()
        trackedSince = System.currentTimeMillis()
        scanning = true
        setStage(Stage.SCAN)
        main.post { ui.started(pl.planeY != null, depthSupported) }
    }

    /** Butta via quanto acquisito (fusione, foto chiave, cupola). */
    private fun resetScan() {
        scanning = false
        fusion = null; center = null
        synchronized(keyframes) { keyframes.clear() }
        kfDirs.clear(); java.util.Arrays.fill(coverage.count, 0)
        synchronized(snaps) { snaps.clear() }; recentSharp.clear()
        pts.set(FloatArray(0), FloatArray(0))
        newPts.set(null)
        ioExec.execute { File(outDir, "frames").listFiles()?.forEach { it.delete() } }
    }

    private fun stepBack() {
        val fu = fusion ?: return
        if (stage != Stage.SCAN && stage != Stage.PAUSED) return
        scanning = false
        // l'istantanea più recente di almeno 1,5 s fa (quella appena fatta non tornerebbe indietro di niente)
        val now = System.currentTimeMillis()
        val s = synchronized(snaps) {
            while (snaps.size > 1 && now - snaps.last().t < 1500) snaps.removeLast()
            snaps.removeLastOrNull()
        }
        if (s == null) { main.post { ui.toast("Non c'è niente prima: usa «Ricomincia»") }; setStage(Stage.PAUSED); return }
        val c = center
        fusionExec.execute {
            fu.restore(s)
            newPts.set(fu.surfacePoints())
        }
        val drop = synchronized(keyframes) {
            val d = keyframes.drop(s.keyframes)
            while (keyframes.size > s.keyframes) keyframes.removeAt(keyframes.size - 1)
            d
        }
        while (kfDirs.size > s.keyframes) kfDirs.removeAt(kfDirs.size - 1)
        java.util.Arrays.fill(coverage.count, 0)
        if (c != null) synchronized(keyframes) {
            for (k in keyframes) coverage.bin(c[0], c[1], c[2], k.pose[12], k.pose[13], k.pose[14])?.let { coverage.add(it) }
        }
        ioExec.execute { drop.forEach { File(File(outDir, "frames"), it.file).delete() } }
        lastSnapshotT = now
        val back = ((now - s.t) / 1000).toInt()
        main.post { ui.toast("Tornato indietro di $back s: riprendi da dove ti trovavi allora") }
        setStage(Stage.PAUSED)
    }

    // ------------------------------------------------------------------ OpenGL
    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        bg.create(); pts.create(); boxR.create(); prevR.create(); markR.create()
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
        val nowT = System.currentTimeMillis()
        if (!tracking) trackedSince = 0L else if (trackedSince == 0L) trackedSince = nowT

        while (true) { val c = cmds.poll() ?: break; runCatching { c() } }
        // tocco sullo schermo nel mirino: fissa il cubo lì
        while (true) { val t = taps.poll() ?: break; if (tracking && stage == Stage.AIM) candidate(s, frame, t[0], t[1])?.let { lock(it) } }

        // mirino: il cubo segue il centro dello schermo, così si vede cosa verrà acquisito prima di fissarlo
        if (stage == Stage.AIM) {
            if (tracking && frameIdx % 3 == 0) {
                preview = candidate(s, frame, vw / 2f, vh / 2f)
                val pv = preview
                aimMsg = if (pv == null) "Il mirino non tocca niente: avvicinati o inquadra il piano d'appoggio"
                else {
                    val p = cam.pose
                    val dx = pv.hx - p.tx(); val dy = pv.hy - p.ty(); val dz = pv.hz - p.tz()
                    val dist = sqrt(dx * dx + dy * dy + dz * dz)
                    (if (pv.onPlane) "Mirino sul piano d'appoggio" else "Mirino sull'oggetto") +
                        " · %.0f cm · premi «Fissa qui» o tocca il punto".format(dist * 100)
                }
            } else if (!tracking) preview = null
        }

        // dopo una perdita della posizione ARCore può «saltare»: si aspetta un attimo prima di fondere di nuovo
        val steady = tracking && trackedSince != 0L && nowT - trackedSince > 700
        if (steady && scanning) {
            if (depthSupported) submitDepth(frame)
            maybeKeyframe(frame)
            maybeSnapshot(nowT)
        } else {
            // senza tracking niente fusione né foto: si direbbe che l'oggetto è dove non è
            lastPos = null
        }

        newPts.getAndSet(null)?.let { (p, c) -> pts.set(p, c) }
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        if (stage == Stage.AIM) preview?.let { pv ->
            pv.size = boxSize
            val (lp, lc) = if (pv.onPlane) ColorRenderer.boxLines(pv.min(res), pv.size, 0.2f, 0.9f, 1f)
                else ColorRenderer.boxLines(pv.min(res), pv.size, 1f, 0.7f, 0.2f)
            prevR.set(lp, lc); prevR.draw(mvp, GLES20.GL_LINES, 2f, 0.55f)
            markR.set(floatArrayOf(pv.hx, pv.hy, pv.hz), floatArrayOf(1f, 1f, 1f)); markR.draw(mvp, GLES20.GL_POINTS, 18f, 0.95f)
        }
        boxLines?.let { (p, c) -> boxR.set(p, c); boxR.draw(mvp, GLES20.GL_LINES, if (stage == Stage.ADJUST) 5f else 3f, 0.85f) }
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
            } else if (stage == Stage.AIM) {
                msg = aimMsg.ifEmpty { "Punta il mirino sull'oggetto" }; warn = ""
            } else if (stage == Stage.ADJUST) {
                msg = "Cubo fissato: controlla che l'oggetto ci stia tutto dentro, poi «Inizia»"; warn = ""
            } else if (stage == Stage.PAUSED) {
                msg = "In pausa: rimettiti in una posizione già acquisita, poi «Riprendi»"; warn = ""
            } else if (center == null) {
                msg = ""; warn = ""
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
    /** Dove finirebbe il cubo puntando il punto (x, y) dello schermo; null se lì non c'è una superficie. */
    private fun candidate(s: Session, frame: Frame, x: Float, y: Float): Placement? {
        val hits = try { frame.hitTest(x, y) } catch (e: Exception) { return null }
        val hit = hits.firstOrNull { h ->
            val t = h.trackable
            (t is Plane && t.type == Plane.Type.HORIZONTAL_UPWARD_FACING && t.isPoseInPolygon(h.hitPose)) || t is DepthPoint || t is Point
        } ?: return null
        val hp = hit.hitPose
        val sz = boxSize
        var planeY: Float? = null
        if (hit.trackable is Plane) planeY = hp.ty()
        else {
            // piano d'appoggio sotto il punto puntato (se ARCore l'ha trovato)
            s.getAllTrackables(Plane::class.java)
                .filter { it.trackingState == TrackingState.TRACKING && it.type == Plane.Type.HORIZONTAL_UPWARD_FACING &&
                    it.centerPose.ty() < hp.ty() + 0.02f && it.centerPose.ty() > hp.ty() - sz }
                .maxByOrNull { it.centerPose.ty() }?.let { planeY = it.centerPose.ty() }
        }
        return Placement(hp.tx(), hp.ty(), hp.tz(), sz, planeY, hit.trackable is Plane)
    }

    /** Istantanea del volume ogni 3 s (fino a 4, a 192 voxel 2: ~35 MB l'una) per «Indietro». */
    private fun maybeSnapshot(now: Long) {
        val fu = fusion ?: return
        if (now - lastSnapshotT < 3000) return
        lastSnapshotT = now
        val nk = keyframes.size
        val keep = if (fu.n >= 192) 2 else 4
        fusionExec.execute {
            if (fu !== fusion) return@execute   // scansione azzerata nel frattempo
            val sn = fu.snapshot(nk)
            synchronized(snaps) { snaps.addLast(sn); while (snaps.size > keep) snaps.removeFirst() }
        }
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
                        if (fu === fusion && now - lastSnapT > 350) { lastSnapT = now; newPts.set(fu.surfacePoints()) }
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
        // a scansione chiusa le istantanee per «Indietro» non servono più: a 192 voxel sono ~70 MB di heap
        synchronized(snaps) { snaps.clear() }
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
