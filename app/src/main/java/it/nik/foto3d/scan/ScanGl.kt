package it.nik.foto3d.scan

import android.opengl.GLES11Ext
import android.opengl.GLES20
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Pezzi OpenGL del visore: sfondo camera (texture esterna), punti colorati e linee (cubo di acquisizione). */
internal object ScanGl {
    fun floats(n: Int): FloatBuffer = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    fun floats(a: FloatArray): FloatBuffer = floats(a.size).also { it.put(a); it.position(0) }

    fun program(vs: String, fs: String): Int {
        fun sh(type: Int, src: String): Int {
            val s = GLES20.glCreateShader(type)
            GLES20.glShaderSource(s, src); GLES20.glCompileShader(s)
            val ok = IntArray(1); GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, ok, 0)
            if (ok[0] == 0) throw RuntimeException("Shader: " + GLES20.glGetShaderInfoLog(s))
            return s
        }
        val p = GLES20.glCreateProgram()
        GLES20.glAttachShader(p, sh(GLES20.GL_VERTEX_SHADER, vs))
        GLES20.glAttachShader(p, sh(GLES20.GL_FRAGMENT_SHADER, fs))
        GLES20.glLinkProgram(p)
        return p
    }
}

/** Sfondo: l'immagine della camera di ARCore su un rettangolo a tutto schermo. */
internal class BackgroundRenderer {
    var texture = 0; private set
    private var prog = 0
    private val ndc = ScanGl.floats(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
    val uv: FloatBuffer = ScanGl.floats(8)

    fun create() {
        val t = IntArray(1); GLES20.glGenTextures(1, t, 0); texture = t[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        prog = ScanGl.program(
            "attribute vec4 aPos; attribute vec2 aUv; varying vec2 vUv; void main(){ gl_Position = aPos; vUv = aUv; }",
            "#extension GL_OES_EGL_image_external : require\nprecision mediump float; varying vec2 vUv; " +
                "uniform samplerExternalOES uTex; void main(){ gl_FragColor = texture2D(uTex, vUv); }")
    }

    val ndcCoords: FloatBuffer get() = ndc

    fun draw() {
        GLES20.glDisable(GLES20.GL_DEPTH_TEST); GLES20.glDepthMask(false)
        GLES20.glUseProgram(prog)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture)
        GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uTex"), 0)
        val aPos = GLES20.glGetAttribLocation(prog, "aPos"); val aUv = GLES20.glGetAttribLocation(prog, "aUv")
        ndc.position(0); uv.position(0)
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, ndc)
        GLES20.glVertexAttribPointer(aUv, 2, GLES20.GL_FLOAT, false, 0, uv)
        GLES20.glEnableVertexAttribArray(aPos); GLES20.glEnableVertexAttribArray(aUv)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(aPos); GLES20.glDisableVertexAttribArray(aUv)
        GLES20.glDepthMask(true)
    }
}

/** Punti (superficie acquisita) e linee (cubo), colore per vertice, matrice unica. */
internal class ColorRenderer {
    private var prog = 0
    private var pos: FloatBuffer = ScanGl.floats(3)
    private var col: FloatBuffer = ScanGl.floats(3)
    private var count = 0

    fun create() {
        prog = ScanGl.program(
            "uniform mat4 uMvp; uniform float uSize; attribute vec3 aPos; attribute vec3 aCol; varying vec3 vCol; " +
                "void main(){ gl_Position = uMvp * vec4(aPos, 1.0); gl_PointSize = uSize; vCol = aCol; }",
            "precision mediump float; varying vec3 vCol; uniform float uAlpha; void main(){ gl_FragColor = vec4(vCol, uAlpha); }")
    }

    fun set(p: FloatArray, c: FloatArray) {
        count = p.size / 3
        if (pos.capacity() < p.size) { pos = ScanGl.floats(p.size); col = ScanGl.floats(c.size) }
        pos.position(0); pos.put(p); pos.position(0)
        col.position(0); col.put(c); col.position(0)
    }

    fun draw(mvp: FloatArray, mode: Int, size: Float, alpha: Float) {
        if (count == 0) return
        GLES20.glEnable(GLES20.GL_BLEND); GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glUseProgram(prog)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(prog, "uMvp"), 1, false, mvp, 0)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uSize"), size)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uAlpha"), alpha)
        val aPos = GLES20.glGetAttribLocation(prog, "aPos"); val aCol = GLES20.glGetAttribLocation(prog, "aCol")
        GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, 0, pos)
        GLES20.glVertexAttribPointer(aCol, 3, GLES20.GL_FLOAT, false, 0, col)
        GLES20.glEnableVertexAttribArray(aPos); GLES20.glEnableVertexAttribArray(aCol)
        if (mode == GLES20.GL_LINES) GLES20.glLineWidth(size)
        GLES20.glDrawArrays(mode, 0, count)
        GLES20.glDisableVertexAttribArray(aPos); GLES20.glDisableVertexAttribArray(aCol)
        GLES20.glDisable(GLES20.GL_BLEND)
    }

    companion object {
        /** 12 spigoli del cubo [min, min + s] come coppie di punti. */
        fun boxLines(min: FloatArray, s: Float, r: Float, g: Float, b: Float): Pair<FloatArray, FloatArray> {
            val c = Array(8) { q -> floatArrayOf(min[0] + (q and 1) * s, min[1] + ((q shr 1) and 1) * s, min[2] + ((q shr 2) and 1) * s) }
            val e = listOf(0 to 1, 2 to 3, 4 to 5, 6 to 7, 0 to 2, 1 to 3, 4 to 6, 5 to 7, 0 to 4, 1 to 5, 2 to 6, 3 to 7)
            val p = FloatArray(e.size * 6); val col = FloatArray(e.size * 6)
            e.forEachIndexed { i, (a, bb) ->
                System.arraycopy(c[a], 0, p, i * 6, 3); System.arraycopy(c[bb], 0, p, i * 6 + 3, 3)
                for (k in 0 until 2) { col[i * 6 + k * 3] = r; col[i * 6 + k * 3 + 1] = g; col[i * 6 + k * 3 + 2] = b }
            }
            return p to col
        }
    }
}
