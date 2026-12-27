package it.nik.foto3d.engine

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File

/**
 * Apre un motore dal suo grafo piccolo ([OnnxLight]); se ONNX Runtime non lo accetta, apre il file originale come prima.
 * [lean] = pesi usati direttamente dal file: niente seconda copia pre-impacchettata, niente arena (che trattiene i blocchi
 * liberati) e niente schema di memoria (che prealloca il picco). Conviene ai motori grandi che fanno pochi giri.
 */
fun OrtEnvironment.lightSession(src: File, options: OrtSession.SessionOptions, lean: Boolean): OrtSession {
    if (lean) options.apply {
        runCatching { addConfigEntry("session.disable_prepacking", "1") }
        runCatching { setCPUArenaAllocator(false) }
        runCatching { setMemoryPatternOptimization(false) }
    }
    val light = OnnxLight.ready(src)
    if (light == src) return createSession(src.path, options)
    return try { createSession(light.path, options) } catch (e: Exception) { createSession(src.path, options) }
}
