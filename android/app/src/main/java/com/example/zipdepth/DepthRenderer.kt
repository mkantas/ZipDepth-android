package com.example.zipdepth

import android.graphics.Color

/** Depth dizisini renkli haritaya çevirir (yakin = kirmizi, uzak = mavi). */
class DepthRenderer(val size: Int) {

    /** Yeniden kullanılan çıktı pikselleri. */
    val pixels = IntArray(size * size)

    private val lut = IntArray(256)

    init {
        val pos = floatArrayOf(0.00f, 0.25f, 0.50f, 0.75f, 1.00f)
        val cols = arrayOf(
            intArrayOf(230, 30, 30),
            intArrayOf(255, 160, 0),
            intArrayOf(255, 235, 0),
            intArrayOf(0, 200, 235),
            intArrayOf(30, 60, 230)
        )
        for (k in 0 until 256) {
            val v = k / 255f
            var i = 0
            while (i < pos.size - 2 && v > pos[i + 1]) i++
            val span = (pos[i + 1] - pos[i]).coerceAtLeast(1e-6f)
            val f = ((v - pos[i]) / span).coerceIn(0f, 1f)
            val a = cols[i]
            val b = cols[i + 1]
            lut[k] = Color.rgb(
                (a[0] + (b[0] - a[0]) * f).toInt(),
                (a[1] + (b[1] - a[1]) * f).toInt(),
                (a[2] + (b[2] - a[2]) * f).toInt()
            )
        }
    }

    /** depth → pixels. Dönen değer (min,max). */
    fun colorize(depth: FloatArray): FloatArray {
        var mn = Float.MAX_VALUE
        var mx = -Float.MAX_VALUE
        for (k in depth.indices) {
            val v = depth[k]
            if (v < mn) mn = v
            if (v > mx) mx = v
        }
        if (mx - mn < 1e-6f) mx = mn + 1e-6f
        val scale = 255f / (mx - mn)

        for (k in pixels.indices) {
            val idx = ((depth[k] - mn) * scale).toInt().coerceIn(0, 255)
            pixels[k] = lut[idx]
        }
        return floatArrayOf(mn, mx)
    }
}
