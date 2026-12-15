package com.example.zipdepth

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import androidx.camera.core.ImageProxy
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * ZipDepth ONNX modeli.
 *
 * Kare, ImageProxy'nin RGBA8888 tamponundan doğrudan (Bitmap oluşturmadan)
 * bilinear örneklenerek modelin kare girişine **gerilir**. Ölçümler, siyah
 * kenar dolgusu (letterbox) yerine gerilmenin modele çok daha yakın sonuç
 * verdiğini gösterdi (referansa korelasyon 0.96 vs 0.81).
 */
class DepthEstimator(
    private val context: Context,
    private val assetName: String,
    val size: Int,
    private val useNnapi: Boolean
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    val backend: String
    var lastInferMs: Long = 0

    // Yeniden kullanılan arabellekler (GC baskısı yok)
    private val plane = FloatArray(3 * size * size)

    private val colX0 = IntArray(size)
    private val colX1 = IntArray(size)
    private val colAx = FloatArray(size)
    private val rowY0 = IntArray(size)
    private val rowY1 = IntArray(size)
    private val rowAy = FloatArray(size)

    private var lastW = 0
    private var lastH = 0

    init {
        val bytes = context.assets.open(assetName).use { it.readBytes() }

        val threads = min(4, Runtime.getRuntime().availableProcessors())
        // INT8 (QDQ) grafikler XNNPACK tarafından reddedilebiliyor
        // ("graph has unsupported quantized type"); onlarda CPU EP kullanılır.
        val quantized = assetName.contains("_int8")

        // (etiket, EP ekleyici) — sırayla denenir, ilk başarılı olan kullanılır.
        val attempts = ArrayList<Pair<String, (OrtSession.SessionOptions) -> Unit>>()
        if (useNnapi) {
            attempts += "NNAPI (FP16)" to { o ->
                o.addNnapi(java.util.EnumSet.of(ai.onnxruntime.providers.NNAPIFlags.USE_FP16))
            }
            attempts += "NNAPI" to { o -> o.addNnapi() }
        } else if (!quantized) {
            attempts += "CPU (XNNPACK)" to { o ->
                o.addXnnpack(
                    hashMapOf(
                        "intra_op_num_threads" to threads.toString(),
                        "inter_op_num_threads" to "1"
                    )
                )
            }
        }
        attempts += "CPU" to { _ -> }

        var created: OrtSession? = null
        var bk = "CPU"
        val errors = StringBuilder()

        for ((label, addEp) in attempts) {
            val opts = OrtSession.SessionOptions()
            try {
                opts.setIntraOpNumThreads(threads)
                opts.setInterOpNumThreads(1)
                opts.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                try {
                    opts.addConfigEntry("session.intra_op.allow_spinning", "0")
                } catch (_: Throwable) {
                }
                addEp(opts)
                created = env.createSession(bytes, opts)
                bk = label
                break
            } catch (t: Throwable) {
                if (errors.isNotEmpty()) errors.append(" | ")
                errors.append(label).append(": ").append(t.message?.take(80) ?: t.javaClass.simpleName)
                try {
                    opts.close()
                } catch (_: Throwable) {
                }
            }
        }

        if (created == null) {
            throw IllegalStateException("Hiçbir backend çalışmadı → $errors")
        }

        session = created
        backend = if (errors.isEmpty()) bk else "$bk (yedek)"
        inputName = session.inputNames.first()
    }

    /** ImageProxy (RGBA_8888, döndürülmüş) → model girdisi. Kare en-boy oranını döner. */
    fun preprocess(proxy: ImageProxy): Float {
        val w = proxy.width
        val h = proxy.height
        val p = proxy.planes[0]
        val ints = p.buffer.order(ByteOrder.LITTLE_ENDIAN).asIntBuffer()
        val rowInts = p.rowStride / 4

        val sx = w.toFloat() / size
        val sy = h.toFloat() / size

        if (w != lastW || h != lastH) {
            lastW = w
            lastH = h
        }

        // Sütun / satır eşlemeleri (tam kare, dolgu yok)
        for (j in 0 until size) {
            val fx = (j + 0.5f) * sx - 0.5f
            val i0 = floor(fx).toInt()
            colX0[j] = i0.coerceIn(0, w - 1)
            colX1[j] = (i0 + 1).coerceIn(0, w - 1)
            colAx[j] = (fx - i0).coerceIn(0f, 1f)
        }
        for (i in 0 until size) {
            val fy = (i + 0.5f) * sy - 0.5f
            val j0 = floor(fy).toInt()
            rowY0[i] = j0.coerceIn(0, h - 1) * rowInts
            rowY1[i] = (j0 + 1).coerceIn(0, h - 1) * rowInts
            rowAy[i] = (fy - j0).coerceIn(0f, 1f)
        }

        val hw = size * size
        for (i in 0 until size) {
            val r0 = rowY0[i]
            val r1 = rowY1[i]
            val ay = rowAy[i]
            val dstRow = i * size
            for (j in 0 until size) {
                val c0 = colX0[j]
                val c1 = colX1[j]
                val ax = colAx[j]

                val p00 = ints.get(r0 + c0)
                val p01 = ints.get(r0 + c1)
                val p10 = ints.get(r1 + c0)
                val p11 = ints.get(r1 + c1)

                val w00 = (1 - ax) * (1 - ay)
                val w01 = ax * (1 - ay)
                val w10 = (1 - ax) * ay
                val w11 = ax * ay

                // RGBA_8888 little-endian int: 0xAABBGGRR
                val r = ((p00 and 0xFF) * w00 + (p01 and 0xFF) * w01 +
                        (p10 and 0xFF) * w10 + (p11 and 0xFF) * w11) / 255f
                val g = ((p00 shr 8 and 0xFF) * w00 + (p01 shr 8 and 0xFF) * w01 +
                        (p10 shr 8 and 0xFF) * w10 + (p11 shr 8 and 0xFF) * w11) / 255f
                val b = ((p00 shr 16 and 0xFF) * w00 + (p01 shr 16 and 0xFF) * w01 +
                        (p10 shr 16 and 0xFF) * w10 + (p11 shr 16 and 0xFF) * w11) / 255f

                val idx = dstRow + j
                plane[idx] = r
                plane[hw + idx] = g
                plane[2 * hw + idx] = b
            }
        }
        return w.toFloat() / h
    }

    @Synchronized
    fun infer(): FloatArray {
        val shape = longArrayOf(1, 3, size.toLong(), size.toLong())
        val t0 = System.nanoTime()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(plane), shape).use { input ->
            session.run(mapOf(inputName to input)).use { result ->
                val out = result[0] as OnnxTensor
                val fb = out.floatBuffer
                val arr = FloatArray(fb.remaining())
                fb.get(arr)
                lastInferMs = (System.nanoTime() - t0) / 1_000_000
                for (i in arr.indices) if (!arr[i].isFinite()) arr[i] = 0f
                return arr
            }
        }
    }

    override fun close() {
        session.close()
    }
}
