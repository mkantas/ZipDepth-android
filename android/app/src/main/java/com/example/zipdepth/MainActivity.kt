package com.example.zipdepth

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.drawable.BitmapDrawable
import android.os.Bundle
import android.os.SystemClock
import android.util.Size
import android.view.MotionEvent
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.ImageView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var depthView: ImageView
    private lateinit var crosshair: CrosshairView
    private lateinit var infoView: TextView
    private lateinit var modelSpinner: Spinner
    private lateinit var backendSpinner: Spinner
    private lateinit var alphaSeek: SeekBar

    private val exec = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)

    @Volatile private var estimator: DepthEstimator? = null
    private var renderer: DepthRenderer? = null
    private var depthBitmap: Bitmap? = null
    private var framePixels: IntArray? = null

    @Volatile private var lastDepth: FloatArray? = null
    @Volatile private var frameAspect = 4f / 3f

    private var tapX = 0.5f
    private var tapY = 0.5f
    private var lastFrameAt = 0L
    private var fpsEma = 0f
    private var cameraBound = false
    private var spinnerReady = false

    // (etiket, asset, boyut)
    private val models = listOf(
        Triple("Hızlı 192 INT8", "model192_int8.onnx", 192),
        Triple("Ultra 160 INT8", "model160_int8.onnx", 160),
        Triple("Dengeli 256 INT8", "model256_int8.onnx", 256),
        Triple("Yüksek 256 FP32", "model256.onnx", 256)
    )
    private val backends = listOf("CPU (XNNPACK)", "NNAPI")

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else infoView.text = "Kamera izni verilmedi."
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        depthView = findViewById(R.id.depthView)
        crosshair = findViewById(R.id.crosshair)
        infoView = findViewById(R.id.infoView)
        modelSpinner = findViewById(R.id.modelSpinner)
        backendSpinner = findViewById(R.id.backendSpinner)
        alphaSeek = findViewById(R.id.alphaSeek)

        previewView.scaleType = PreviewView.ScaleType.FIT_CENTER

        // View boyutu değişince derinlik overlay'ini yeniden hizala.
        depthView.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            applyDepthMatrix(frameAspect)
            updateCrosshair()
        }

        modelSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, models.map { it.first }
        )
        backendSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, backends
        )

        val listener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                if (spinnerReady) reloadModel()
            }

            override fun onNothingSelected(p: AdapterView<*>?) = Unit
        }
        modelSpinner.onItemSelectedListener = listener
        backendSpinner.onItemSelectedListener = listener

        alphaSeek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                depthView.alpha = (progress / 100f).coerceIn(0.1f, 1f)
            }

            override fun onStartTrackingTouch(sb: SeekBar?) = Unit
            override fun onStopTrackingTouch(sb: SeekBar?) = Unit
        })
        depthView.alpha = 0.8f

        // Dokunulan noktayı seç (view → bitmap koordinatı)
        depthView.setOnTouchListener { v, e ->
            if (e.action == MotionEvent.ACTION_DOWN) {
                val iv = v as ImageView
                val bmp = (iv.drawable as? BitmapDrawable)?.bitmap
                if (bmp != null) {
                    val m = Matrix()
                    if (iv.imageMatrix.invert(m)) {
                        val pts = floatArrayOf(e.x, e.y)
                        m.mapPoints(pts)
                        tapX = pts[0].coerceIn(0f, bmp.width - 1f)
                        tapY = pts[1].coerceIn(0f, bmp.height - 1f)
                        updateCrosshair()
                        updateInfoOnly()
                    }
                }
                v.performClick()
            }
            true
        }

        infoView.text = "Model yükleniyor…"
        reloadModel()
        spinnerReady = true
    }

    private fun reloadModel() {
        val modelIdx = modelSpinner.selectedItemPosition.coerceIn(0, models.size - 1)
        val backendIdx = backendSpinner.selectedItemPosition.coerceIn(0, backends.size - 1)
        val (_, asset, size) = models[modelIdx]
        val useNnapi = backendIdx == 1

        exec.execute {
            // INT8 yüklenemezse FP32 modele düş.
            val candidates = ArrayList<Pair<String, Int>>()
            candidates += asset to size
            if (asset.contains("_int8")) candidates += "model256.onnx" to 256

            var lastErr = "bilinmeyen hata"
            for ((a, s) in candidates) {
                try {
                    estimator?.close()
                    estimator = null
                    val est = DepthEstimator(this, a, s, useNnapi)
                    estimator = est

                    renderer = DepthRenderer(s)
                    depthBitmap = Bitmap.createBitmap(s, s, Bitmap.Config.ARGB_8888)
                    framePixels = IntArray(s * s)
                    lastDepth = null
                    tapX = s / 2f
                    tapY = s / 2f

                    val note = if (a != asset) "\n(INT8 yüklenemedi → FP32'ye geçildi)" else ""
                    runOnUiThread {
                        depthView.setImageBitmap(depthBitmap)
                        applyDepthMatrix(frameAspect)
                        updateCrosshair()
                        infoView.text = "Hazır: ${s}px / ${est.backend}$note\nEkrana dokunun."
                        if (!cameraBound) {
                            if (hasCamera()) startCamera()
                            else permissionLauncher.launch(Manifest.permission.CAMERA)
                        }
                    }
                    return@execute
                } catch (t: Throwable) {
                    lastErr = t.message ?: t.javaClass.simpleName
                }
            }
            runOnUiThread { infoView.text = "Model yüklenemedi: $lastErr" }
        }
    }

    private fun hasCamera() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()

                val selector = ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(640, 480),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                        )
                    )
                    .build()

                // Önizleme ve analiz aynı oranda olsun ki overlay tam otursun.
                val preview = Preview.Builder()
                    .setResolutionSelector(selector)
                    .build()
                    .also {
                        it.setSurfaceProvider(previewView.surfaceProvider)
                    }

                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setOutputImageRotationEnabled(true)
                    .setResolutionSelector(selector)
                    .build()

                analysis.setAnalyzer(exec) { proxy -> analyze(proxy) }

                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                cameraBound = true
            } catch (t: Throwable) {
                infoView.text = "Kamera açılamadı: ${t.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(proxy: ImageProxy) {
        val est = estimator
        val rnd = renderer
        val px = framePixels
        if (est == null || rnd == null || px == null || !busy.compareAndSet(false, true)) {
            proxy.close()
            return
        }
        try {
            val t0 = SystemClock.elapsedRealtime()
            val aspect = est.preprocess(proxy)
            proxy.close()
            val t1 = SystemClock.elapsedRealtime()

            val depth = est.infer()
            val t2 = SystemClock.elapsedRealtime()

            rnd.colorize(depth)
            System.arraycopy(rnd.pixels, 0, px, 0, px.size)
            lastDepth = depth
            frameAspect = aspect
            val t3 = SystemClock.elapsedRealtime()

            val now = SystemClock.elapsedRealtime()
            if (lastFrameAt > 0) {
                val inst = 1000f / (now - lastFrameAt).coerceAtLeast(1)
                fpsEma = if (fpsEma == 0f) inst else 0.8f * fpsEma + 0.2f * inst
            }
            lastFrameAt = now

            postFrame(px, aspect, t1 - t0, t2 - t1, t3 - t2)
        } catch (t: Throwable) {
            runOnUiThread { infoView.text = "Hata: ${t.message}" }
        } finally {
            busy.set(false)
        }
    }

    private fun postFrame(px: IntArray, aspect: Float, preMs: Long, infMs: Long, postMs: Long) {
        val bmp = depthBitmap ?: return
        runOnUiThread {
            applyDepthMatrix(aspect)
            bmp.setPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            depthView.invalidate()
            updateCrosshair()

            infoView.text = buildInfo(preMs, infMs, postMs)
        }
    }

    /**
     * Kare (size×size) depth bitmap'ini kameranın görüntülediği alana
     * (frameAspect oranındaki fit-center dikdörtgen) gerer.
     */
    private fun applyDepthMatrix(aspect: Float) {
        val vw = depthView.width
        val vh = depthView.height
        val bmp = depthBitmap ?: return
        if (vw == 0 || vh == 0 || aspect <= 0f) return
        var dw = vw.toFloat()
        var dh = dw / aspect
        if (dh > vh) {
            dh = vh.toFloat()
            dw = dh * aspect
        }
        val dx = (vw - dw) / 2f
        val dy = (vh - dh) / 2f
        val m = Matrix()
        m.setScale(dw / bmp.width, dh / bmp.height)
        m.postTranslate(dx, dy)
        depthView.imageMatrix = m
    }

    private fun updateInfoOnly() {
        infoView.text = buildInfo(-1, -1, -1)
    }

    private fun buildInfo(preMs: Long, infMs: Long, postMs: Long): String {
        val d = lastDepth
        val s = estimator?.size ?: 0
        val pointTxt = if (d != null && s > 0 && tapY.toInt() < s && tapX.toInt() < s) {
            val mx = tapX.toInt().coerceIn(0, s - 1)
            val my = tapY.toInt().coerceIn(0, s - 1)
            val v = d[my * s + mx]
            "Nokta: %.4f (0=en yakın, 1=en uzak)".format(v)
        } else "Nokta: —"

        val timing = if (preMs >= 0)
            "ön %.0f ms | çıkarım %.0f ms | renk %.0f ms".format(
                preMs.toFloat(), infMs.toFloat(), postMs.toFloat()
            )
        else ""

        val hint = if (fpsEma in 0.01f..9f) "\nYavaş: menüden \"Ultra 160 INT8\" seçin" else ""

        return "%.1f FPS  %s\n%s\n%s%s".format(
            fpsEma, timing, estimator?.backend ?: "", pointTxt, hint
        )
    }

    /** Bitmap koordinatındaki seçili noktayı view koordinatına çevirip crosshair'i günceller. */
    private fun updateCrosshair() {
        depthBitmap ?: return
        val m = depthView.imageMatrix
        val pts = floatArrayOf(tapX, tapY)
        m.mapPoints(pts)
        crosshair.setPointView(pts[0], pts[1])
    }

    override fun onDestroy() {
        super.onDestroy()
        estimator?.close()
        exec.shutdown()
    }
}
