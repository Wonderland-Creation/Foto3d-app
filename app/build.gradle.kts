import java.net.URL

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    // test falliti: messaggio completo nel registro (i numeri misurati finiscono nell'avviso della verifica)
    testOptions { unitTests.all { it.testLogging { exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL } } }
    namespace = "it.nik.foto3d"
    compileSdk = 35

    defaultConfig {
        applicationId = "it.nik.foto3d"
        minSdk = 29
        targetSdk = 35
        // numero di versione dal giro di GitHub: ogni APK nuovo è un aggiornamento vero per Android
        val build = (project.findProperty("versionCode") as String?)?.toIntOrNull() ?: 1
        versionCode = build
        versionName = "1.$build"
        // (x86_64 solo per la prova del Banco sull'emulatore di GitHub: -PabiProva=x86_64)
        ndk { abiFilters += listOf((project.findProperty("abiProva") as String?) ?: "arm64-v8a") }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        // da dove scaricare il modello del telefono senza Mac (lo imposta GitHub quando crea l'APK)
        val modelUrl = (project.findProperty("modelUrl") as String?) ?: ""
        buildConfigField("String", "MODEL_URL", "\"$modelUrl\"")
        val imageModelUrl = (project.findProperty("imageModelUrl") as String?) ?: ""
        buildConfigField("String", "IMAGE_MODEL_URL", "\"$imageModelUrl\"")
    }

    // Firma: la chiave vera NON sta nel repository. GitHub la ricrea dai secret
    // (KEYSTORE_BASE64, KEYSTORE_PASSWORD, KEY_ALIAS, KEY_PASSWORD) e la passa qui con variabili d'ambiente.
    // Senza variabili (build di verifica o in locale) si usa la chiave di debug di Android: l'APK
    // compila ma non si installa sopra quello ufficiale.
    val releaseKeystore = System.getenv("FOTO3D_KEYSTORE")?.takeIf { it.isNotBlank() }?.let { file(it) }
    signingConfigs {
        if (releaseKeystore != null && releaseKeystore.exists()) {
            create("release") {
                storeFile = releaseKeystore
                storePassword = System.getenv("FOTO3D_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("FOTO3D_KEY_ALIAS")
                keyPassword = System.getenv("FOTO3D_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true; buildConfig = true }
    // la versione «release» non blocca la compilazione per avvisi di stile
    lint { checkReleaseBuilds = false; abortOnError = false }
    androidResources { noCompress += listOf("js", "wasm") }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.12.01")
    implementation(composeBom)
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    // test JVM (senza telefono): catena di ripiego della memoria, superficie chiusa, soglie
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")   // sul telefono c'è già; nelle prove senza telefono è solo un guscio vuoto
    // prova del Banco su un Android vero (emulatore, .github/workflows/banco2d.yml)
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")

    // IA sul telefono
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    // scontorno soggetto on-device (Google Play services, gratuito, offline dopo il primo download)
    implementation("com.google.android.gms:play-services-mlkit-subject-segmentation:16.0.0-beta1")
    // punti del corpo (testa, mani) per rifare viso e mani a parte: modello incluso nell'app, offline
    implementation("com.google.mlkit:pose-detection:18.0.0-beta5")
    // cosa c'è nella foto (parole per cercare modelli in rete): modello incluso nell'app, offline
    implementation("com.google.mlkit:image-labeling:17.0.9")
    // punti 3D di viso (478) e mani (21) per la guida della forma: MediaPipe (Apache 2.0), modelli scaricati una volta
    implementation("com.google.mediapipe:tasks-vision:0.10.14")
    // testo italiano → inglese per il generatore di immagini (che capisce solo l'inglese): riconoscimento della
    // lingua incluso nell'app; modello di traduzione (~30 MB) scaricato una volta, poi offline
    implementation("com.google.mlkit:language-id:17.0.6")
    implementation("com.google.mlkit:translate:17.0.3")
    implementation("com.google.android.gms:play-services-base:18.5.0")

    // scanner 3D: posizione della camera in scala vera, piani e profondità (Google ARCore, gratuito, offline)
    implementation("com.google.ar:core:1.45.0")

    // collegamento al Mac
    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    // visore 3D (pagina web con le librerie dentro l'app)
    implementation("androidx.webkit:webkit:1.11.0")
}

// Scarica una volta (alla prima compilazione, con internet) le librerie 3D dentro l'app,
// così il visore funziona sempre offline.
val scaricaLibrerie by tasks.registering {
    val base = "https://cdn.jsdelivr.net/npm/"
    val files = mapOf(
        "three@0.160.0/build/three.module.js" to "lib/three/build/three.module.js",
        "three-mesh-bvh@0.7.6/build/index.module.js" to "lib/three-mesh-bvh/build/index.module.js",
        // Banco 2D: unisci/sottrai/interseca e percorsi della fresa con raccordi veri
        "clipper-lib@6.4.2/clipper.js" to "lib/clipper/clipper.js",
        // visore: unisci / fora con una forma (operazioni booleane su mesh)
        "three-bvh-csg@0.0.16/build/index.module.js" to "lib/three-bvh-csg/build/index.module.js",
    ) + listOf(
        "controls/OrbitControls.js", "loaders/GLTFLoader.js", "utils/BufferGeometryUtils.js",
        "loaders/OBJLoader.js", "loaders/PLYLoader.js", "loaders/FBXLoader.js", "libs/fflate.module.js",
        "curves/NURBSCurve.js", "curves/NURBSUtils.js", "loaders/ColladaLoader.js", "loaders/TGALoader.js",
        "loaders/TDSLoader.js", "loaders/AMFLoader.js", "loaders/VRMLLoader.js", "libs/chevrotain.module.min.js",
        "loaders/USDZLoader.js", "controls/TransformControls.js",
        // GLB compressi (Draco, Meshopt) e luce d'ambiente per i colori originali
        "loaders/DRACOLoader.js", "libs/draco/gltf/draco_decoder.js", "libs/meshopt_decoder.module.js",
        "environments/RoomEnvironment.js",
        // visore: salva / converti in GLB, GLTF, USDZ
        "exporters/GLTFExporter.js", "exporters/USDZExporter.js", "utils/TextureUtils.js",
    ).associate { "three@0.160.0/examples/jsm/$it" to "lib/three/examples/jsm/$it" }
    val assets = file("src/main/assets")
    outputs.upToDateWhen { files.values.all { File(assets, it).length() > 0 } }
    doLast {
        files.forEach { (src, dst) ->
            val out = File(assets, dst)
            if (out.length() == 0L) {
                out.parentFile.mkdirs()
                logger.lifecycle("Scarico $src")
                try {
                    URL(base + src).openStream().use { input -> out.outputStream().use { input.copyTo(it) } }
                } catch (e: Exception) {
                    // Clipper è facoltativo (il Banco 2D funziona anche senza): non deve fermare la compilazione
                    if (src.startsWith("clipper-lib")) { out.delete(); logger.warn("Clipper non scaricato: ${e.message}") } else throw e
                }
            }
        }
    }
}
tasks.named("preBuild") { dependsOn(scaricaLibrerie) }
