package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import kotlinx.coroutines.ThreadContextElement
import kotlinx.coroutines.asContextElement
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CancellationException

/**
 * Arresto di un lavoro in corso, anche a metà di un calcolo dell'IA.
 *
 * Ogni lavoro gira con il suo id «attaccato» al thread (tag): i motori, invece di `session.run(...)`,
 * chiamano [run], che registra le opzioni del passo in corso. Quando l'utente preme «Ferma»:
 *  - il passo ONNX in corso viene interrotto subito (RunOptions.setTerminate), senza aspettare che finisca;
 *  - ogni passo successivo o callback di avanzamento ([check]) lancia [Stopped] e il lavoro esce.
 * Un calcolo senza tag (generatore di immagini, anteprime) non è mai toccato.
 */
object Stop {
    /** Eccezione di arresto voluto: è una CancellationException, così le coroutine la trattano come annullamento. */
    class Stopped(id: String) : CancellationException("Fermato ($id)")

    private val current = ThreadLocal<String?>()
    private val requested: MutableSet<String> = ConcurrentHashMap.newKeySet()
    private val live = ConcurrentHashMap<String, MutableSet<OrtSession.RunOptions>>()

    /** Da aggiungere al contesto della coroutine del lavoro: segue il lavoro anche quando cambia thread. */
    fun tag(id: String): ThreadContextElement<String?> = current.asContextElement(id)

    fun currentId(): String? = current.get()

    fun isRequested(id: String) = id in requested

    /** Chiede l'arresto del lavoro id: interrompe subito il passo ONNX in corso. */
    fun request(id: String) {
        requested.add(id)
        live[id]?.let { set -> synchronized(set) { set.forEach { runCatching { it.setTerminate(true) } } } }
    }

    /** Lavoro chiuso (fermato o finito): dimentica la richiesta, così «Rifai» può ripartire. */
    fun clear(id: String) { requested.remove(id); live.remove(id) }

    /** Punto di controllo: se il lavoro di questo thread è stato fermato, esce. Senza tag non fa niente. */
    fun check() {
        val id = current.get() ?: return
        if (id in requested) throw Stopped(id)
    }

    /** `session.run(inputs)` interrompibile. */
    fun run(session: OrtSession, inputs: Map<String, OnnxTensorLike>, outputs: Set<String>? = null): OrtSession.Result {
        val id = current.get() ?: return if (outputs == null) session.run(inputs) else session.run(inputs, outputs)
        if (id in requested) throw Stopped(id)
        val opts = OrtSession.RunOptions()
        val set = live.getOrPut(id) { HashSet() }
        synchronized(set) { set.add(opts) }
        try {
            // se l'arresto è arrivato fra il controllo e la registrazione, si interrompe comunque
            if (id in requested) opts.setTerminate(true)
            return if (outputs == null) session.run(inputs, opts) else session.run(inputs, outputs, opts)
        } catch (e: OrtException) {
            if (id in requested) throw Stopped(id)
            throw e
        } finally {
            synchronized(set) { set.remove(opts) }
            runCatching { opts.close() }
        }
    }
}
