package it.nik.foto3d.data

import android.content.Context
import it.nik.foto3d.mesh.Up
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/** Parametri di stampa condivisi tra motore telefono e Mac. */
data class Params(
    val dimMm: Float? = null,
    val dimAxis: String = "altezza",
    val flatBase: Boolean = true,
    val cutMm: Float = 1.0f,
    val up: Up = Up.PZ,              // solo motore telefono
    val rotate: String = "nessuna",  // solo motore Mac
) {
    fun toJson() = JSONObject().apply {
        put("dimMm", dimMm?.toDouble() ?: JSONObject.NULL); put("dimAxis", dimAxis); put("flatBase", flatBase)
        put("cutMm", cutMm.toDouble()); put("up", up.name); put("rotate", rotate)
    }

    companion object {
        fun from(o: JSONObject?) = if (o == null) Params() else Params(
            dimMm = if (o.isNull("dimMm")) null else o.getDouble("dimMm").toFloat(),
            dimAxis = o.optString("dimAxis", "altezza"),
            flatBase = o.optBoolean("flatBase", true),
            cutMm = o.optDouble("cutMm", 1.0).toFloat(),
            up = runCatching { Up.valueOf(o.optString("up", "PZ")) }.getOrDefault(Up.PZ),
            rotate = o.optString("rotate", "nessuna"),
        )
    }
}

data class Stats(
    val dims: List<Float>, val faces: Int, val closed: Boolean,
    val volumeCm3: Double?, val grams: Int?, val warnings: List<String>, val genSeconds: Int?,
    /** fedeltà alle foto 0..100 ([it.nik.foto3d.engine.Fidelity]), null dove non si misura (dal 22/12/2026 sul pezzo finito: i voti vecchi non si confrontano, «Rielabora» rifà il voto) */
    val fidelity: Int? = null,
) {
    fun toJson() = JSONObject().apply {
        put("dims", JSONArray(dims.map { it.toDouble() })); put("faces", faces); put("closed", closed)
        put("volume", volumeCm3 ?: JSONObject.NULL); put("grams", grams ?: JSONObject.NULL)
        put("warnings", JSONArray(warnings)); put("genSeconds", genSeconds ?: JSONObject.NULL)
        put("fidelity2", fidelity ?: JSONObject.NULL)
    }

    companion object {
        fun from(o: JSONObject?): Stats? = o?.let {
            Stats(
                dims = it.getJSONArray("dims").let { a -> List(a.length()) { i -> a.getDouble(i).toFloat() } },
                faces = it.optInt("faces"), closed = it.optBoolean("closed"),
                volumeCm3 = if (it.isNull("volume")) null else it.getDouble("volume"),
                grams = if (it.isNull("grams")) null else it.getInt("grams"),
                warnings = it.optJSONArray("warnings")?.let { a -> List(a.length()) { i -> a.getString(i) } } ?: emptyList(),
                genSeconds = if (it.isNull("genSeconds")) null else it.getInt("genSeconds"),
                fidelity = if (!it.has("fidelity2") || it.isNull("fidelity2")) null else it.getInt("fidelity2"),
            )
        }
    }
}

/** engine: "phone" oppure "mac:<id motore del server>" */
data class Job(
    val id: String,
    val name: String,
    val created: Long,
    val engine: String,
    val engineLabel: String,
    val status: String,          // running | done | error
    val step: String = "",
    val progress: Float = 0f,
    val error: String? = null,
    val params: Params = Params(),
    val remoteId: String? = null,
    val stats: Stats? = null,
    val segmented: Boolean = true,
    /** lavoro da cui è nato (rielaborazione con un altro motore), per confrontarli */
    val parent: String? = null,
    /** testa a parte scelta per questo lavoro: "no", "auto" (come fa di serie il motore) o "si"; null = lavori di prima, vale Opzioni */
    val heads: String? = null,
) {
    val isPhone get() = engine.startsWith("phone")
    /** calcolato sul PC o sul Mac di casa */
    val isRemote get() = engine.startsWith("pc:") || engine.startsWith("mac:")
    /** TripoSG sul telefono (alta fedeltà) */
    val isSg get() = engine == "phone-sg"
    /** pezzo meccanico ricostruito geometrico (niente IA) */
    val isMech get() = engine == "phone-mech"
    /** modello preso dalla libreria e adattato alla foto */
    val isLib get() = engine == "phone-lib"
    /** figura «per somiglianza» (testa dai punti del viso, capelli e corpo dalla sagoma): busto o mini figura */
    val isLike get() = engine.startsWith("phone-like")
    val isRunning get() = status == "running"

    fun toJson() = JSONObject().apply {
        put("id", id); put("name", name); put("created", created); put("engine", engine); put("engineLabel", engineLabel)
        put("status", status); put("step", step); put("error", error ?: JSONObject.NULL)
        put("params", params.toJson()); put("remoteId", remoteId ?: JSONObject.NULL)
        put("stats", stats?.toJson() ?: JSONObject.NULL); put("segmented", segmented)
        put("parent", parent ?: JSONObject.NULL); put("heads", heads ?: JSONObject.NULL)
    }

    companion object {
        fun from(o: JSONObject) = Job(
            id = o.getString("id"), name = o.optString("name"), created = o.optLong("created"),
            engine = o.optString("engine", "phone"), engineLabel = o.optString("engineLabel"),
            status = o.optString("status"), step = o.optString("step"),
            error = if (o.isNull("error")) null else o.optString("error"),
            params = Params.from(o.optJSONObject("params")),
            remoteId = if (o.isNull("remoteId")) null else o.optString("remoteId"),
            stats = if (o.isNull("stats")) null else Stats.from(o.optJSONObject("stats")),
            segmented = o.optBoolean("segmented", true),
            parent = if (o.isNull("parent")) null else o.optString("parent").ifBlank { null },
            heads = if (o.isNull("heads")) null else o.optString("heads").ifBlank { null },
        )
    }
}

class JobStore(ctx: Context) {
    val root = File(ctx.filesDir, "jobs").apply { mkdirs() }

    fun dir(id: String) = File(root, id)
    fun newId(): String = UUID.randomUUID().toString().replace("-", "").take(12)

    fun save(j: Job) {
        val d = dir(j.id).apply { mkdirs() }
        val tmp = File(d, "job.tmp")
        tmp.writeText(j.toJson().toString())
        tmp.renameTo(File(d, "job.json"))
    }

    fun load(id: String): Job? = File(dir(id), "job.json").takeIf { it.exists() }?.let {
        runCatching { Job.from(JSONObject(it.readText())) }.getOrNull()
    }

    fun all(): List<Job> = (root.listFiles() ?: emptyArray())
        .mapNotNull { load(it.name) }.sortedByDescending { it.created }

    fun delete(id: String) = dir(id).deleteRecursively()

    fun file(id: String, name: String) = File(dir(id), name)
}
