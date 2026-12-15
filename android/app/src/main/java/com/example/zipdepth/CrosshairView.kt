package com.example.zipdepth

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

/** Seçilen noktayı gösteren basit crosshair overlay (view koordinatı). */
class CrosshairView(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    private var x = 0f
    private var y = 0f
    private var visible = false

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
        color = Color.YELLOW
    }

    fun setPointView(px: Float, py: Float) {
        x = px
        y = py
        visible = true
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!visible) return
        canvas.drawCircle(x, y, 22f, paint)
        canvas.drawLine(x - 34f, y, x - 10f, y, paint)
        canvas.drawLine(x + 10f, y, x + 34f, y, paint)
        canvas.drawLine(x, y - 34f, x, y - 10f, paint)
        canvas.drawLine(x, y + 10f, x, y + 34f, paint)
    }
}
