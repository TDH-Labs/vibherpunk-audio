package com.vibherpunk.wearable.wear.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import kotlin.math.min

/**
 * Lightweight listening-halo ring around the Vibherpunk watch avatar.
 * Suppressed while speaking; pulses immediately (< 30 ms) on local mic RMS.
 */
class ListeningHaloView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = 0xFFFFD166.toInt()
    }

    private var intensity: Float = 0f

    fun setHaloIntensity(value: Float) {
        val clamped = value.coerceIn(0f, 1f)
        if (clamped != intensity) {
            intensity = clamped
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (intensity <= 0.01f) return
        val cx = width / 2f
        val cy = height / 2f
        val radius = (min(width, height) / 2f) - 8f
        paint.strokeWidth = 4f + (8f * intensity)
        paint.alpha = (60 + (195 * intensity)).toInt().coerceIn(0, 255)
        canvas.drawCircle(cx, cy, radius, paint)
    }
}
