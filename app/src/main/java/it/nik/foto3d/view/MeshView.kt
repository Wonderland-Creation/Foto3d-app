package it.nik.foto3d.view

import android.annotation.SuppressLint
import android.content.Context
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import it.nik.foto3d.mesh.Mesh
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.sqrt

/** Visualizzatore 3D: trascina per ruotare, pizzica per zoomare. Z del modello = su. */
@SuppressLint("ViewConstructor")
class MeshView(ctx: Context, private val dark: Boolean) : GLSurfaceView(ctx) {
    private val r = GLRenderer()
    private var yaw = -35f; private var pitch = 20f; private var zoom = 1f
    private var lx = 0f; private var ly = 0f
    private val scaler = ScaleGestureDetector(ctx, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(d: ScaleGestureDetector): Boolean {
            zoom = (zoom * d.scaleFactor).coerceIn(0.4f, 5f); requestRender(); return true
        }
    })

    init {
        setEGLContextClientVersion(3)
        setEGLConfigChooser(8, 8, 8, 8, 24, 0)
        setRenderer(r)
        renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
    }

    fun setMesh(m: Mesh?) { queueEvent { r.upload(m) }; requestRender() }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        scaler.onTouchEvent(e)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> { parent?.requestDisallowInterceptTouchEvent(true); lx = e.x; ly = e.y }
            MotionEvent.ACTION_MOVE -> if (e.pointerCount == 1 && !scaler.isInProgress) {
                yaw += (e.x - lx) * 0.35f
                pitch = (pitch + (e.y - ly) * 0.35f).coerceIn(-89f, 89f)
                lx = e.x; ly = e.y; requestRender()
            }
            MotionEvent.ACTION_POINTER_UP -> { val i = if (e.actionIndex == 0) 1 else 0; lx = e.getX(i); ly = e.getY(i) }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> parent?.requestDisallowInterceptTouchEvent(false)
        }
        return true
    }

    private inner class GLRenderer : GLSurfaceView.Renderer {
        private var prog = 0
        private val vbo = IntArray(3); private val ibo = IntArray(1)
        private var count = 0
        private var center = floatArrayOf(0f, 0f, 0f); private var scale = 1f
        private val proj = FloatArray(16); private val view = FloatArray(16)
        private val model = FloatArray(16); private val tmp = FloatArray(16); private val mvp = FloatArray(16)
        private var pending: Mesh? = null; private var hasPending = false
        private var current: Mesh? = null

        fun upload(m: Mesh?) { pending = m; hasPending = true }

        private fun doUpload() {
            hasPending = false
            val m = pending ?: run { count = 0; current = null; return }
            pending = null; current = m
            val (mn, mx) = m.bounds()
            center = floatArrayOf((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2)
            val dx = mx[0] - mn[0]; val dy = mx[1] - mn[1]; val dz = mx[2] - mn[2]
            scale = 2f / maxOf(sqrt(dx * dx + dy * dy + dz * dz), 1e-6f)
            val nor = m.normals()
            val col = m.col ?: FloatArray(m.pos.size) { 0.74f }
            for ((i, data) in listOf(m.pos, nor, col).withIndex()) {
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo[i])
                GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, data.size * 4, fb(data), GLES30.GL_STATIC_DRAW)
            }
            GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, ibo[0])
            val ib = ByteBuffer.allocateDirect(m.idx.size * 4).order(ByteOrder.nativeOrder())
            ib.asIntBuffer().put(m.idx)
            GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, m.idx.size * 4, ib, GLES30.GL_STATIC_DRAW)
            count = m.idx.size
        }

        private fun fb(a: FloatArray) = ByteBuffer.allocateDirect(a.size * 4).order(ByteOrder.nativeOrder())
            .asFloatBuffer().put(a).also { it.position(0) }

        override fun onSurfaceCreated(gl: GL10?, cfg: EGLConfig?) {
            prog = program(VS, FS)
            GLES30.glGenBuffers(3, vbo, 0); GLES30.glGenBuffers(1, ibo, 0)
            GLES30.glEnable(GLES30.GL_DEPTH_TEST)
            // contesto GL nuovo (es. app tornata in primo piano): ricarica la mesh
            if (pending == null && current != null) pending = current
            count = 0
            if (pending != null) hasPending = true
        }

        override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
            GLES30.glViewport(0, 0, w, h)
            Matrix.perspectiveM(proj, 0, 35f, w.toFloat() / maxOf(h, 1), 0.05f, 50f)
        }

        override fun onDrawFrame(gl: GL10?) {
            if (hasPending) doUpload()
            if (dark) GLES30.glClearColor(0.10f, 0.11f, 0.13f, 1f) else GLES30.glClearColor(0.95f, 0.96f, 0.97f, 1f)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            if (count == 0) return
            Matrix.setLookAtM(view, 0, 0f, 0f, 3.2f / zoom, 0f, 0f, 0f, 0f, 1f, 0f)
            Matrix.setIdentityM(model, 0)
            Matrix.rotateM(model, 0, pitch, 1f, 0f, 0f)
            Matrix.rotateM(model, 0, yaw, 0f, 1f, 0f)
            Matrix.rotateM(model, 0, -90f, 1f, 0f, 0f) // Z su -> Y dello schermo
            Matrix.scaleM(model, 0, scale, scale, scale)
            Matrix.translateM(model, 0, -center[0], -center[1], -center[2])
            Matrix.multiplyMM(tmp, 0, view, 0, model, 0)
            Matrix.multiplyMM(mvp, 0, proj, 0, tmp, 0)
            GLES30.glUseProgram(prog)
            GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(prog, "uMVP"), 1, false, mvp, 0)
            GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(prog, "uModel"), 1, false, model, 0)
            for (i in 0..2) {
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo[i])
                GLES30.glEnableVertexAttribArray(i)
                GLES30.glVertexAttribPointer(i, 3, GLES30.GL_FLOAT, false, 0, 0)
            }
            GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, ibo[0])
            GLES30.glDrawElements(GLES30.GL_TRIANGLES, count, GLES30.GL_UNSIGNED_INT, 0)
        }

        private fun program(vs: String, fs: String): Int {
            fun sh(type: Int, src: String) = GLES30.glCreateShader(type).also { GLES30.glShaderSource(it, src); GLES30.glCompileShader(it) }
            val p = GLES30.glCreateProgram()
            GLES30.glAttachShader(p, sh(GLES30.GL_VERTEX_SHADER, vs))
            GLES30.glAttachShader(p, sh(GLES30.GL_FRAGMENT_SHADER, fs))
            GLES30.glBindAttribLocation(p, 0, "aPos"); GLES30.glBindAttribLocation(p, 1, "aNor"); GLES30.glBindAttribLocation(p, 2, "aCol")
            GLES30.glLinkProgram(p)
            return p
        }
    }

    companion object {
        private const val VS = """#version 300 es
in vec3 aPos; in vec3 aNor; in vec3 aCol;
uniform mat4 uMVP; uniform mat4 uModel;
out vec3 vNor; out vec3 vCol;
void main() { gl_Position = uMVP * vec4(aPos, 1.0); vNor = mat3(uModel) * aNor; vCol = aCol; }
"""
        private const val FS = """#version 300 es
precision mediump float;
in vec3 vNor; in vec3 vCol; out vec4 o;
void main() {
  vec3 n = normalize(vNor); if (!gl_FrontFacing) n = -n;
  float d = max(dot(n, normalize(vec3(0.4, 0.8, 0.6))), 0.0);
  float b = max(dot(n, normalize(vec3(-0.6, -0.1, 0.5))), 0.0) * 0.25;
  o = vec4(vCol * (0.32 + 0.68 * d + b), 1.0);
}
"""
    }
}
