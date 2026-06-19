package com.example.gymcoach_2

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.util.Log
import android.view.View
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark


class PoseOverlay(context: Context) : View(context) {

    private var result: PoseLandmarkerResult? = null
    private var isFrontCamera: Boolean = false

    private var imageWidth: Int = 1
    private var imageHeight: Int = 1

    private var lastTimestamp = 0L
    private var fps = 0.0

    private var lstmLabel: String = "Detecting..."
    private var imageRotation: Int = 0
    private var feedbackMsg: String = ""
    private val transformationMatrix = Matrix()

    private val MIN_DRAW_VISIBILITY = 0.5f

    private var lastGoodPose: List<NormalizedLandmark>? = null
    private var lastGoodTimestamp: Long = 0L

    private val HOLD_DURATION_MS = 120L

    private val previousScreenBuffer = FloatArray(33 * 2)
    private var hasFirstFrame = false

    private val MIN_ALPHA = 0.15f

    private val screenBuffer = FloatArray(33 * 2)

    private var depthState: DepthIndicatorState? = null

    fun updateDepthIndicator(state: DepthIndicatorState?) {
        depthState = state
        postInvalidate()
    }

    // Paint objects
    private val depthBarBgPaint = Paint().apply {
        color = Color.argb(180, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val depthBarGoodPaint = Paint().apply {
        color = Color.rgb(0, 200, 0)  // green
        style = Paint.Style.FILL
    }

    private val depthBarBadPaint = Paint().apply {
        color = Color.rgb(220, 50, 50)  // red
        style = Paint.Style.FILL
    }

    private val depthBarNeutralPaint = Paint().apply {
        color = Color.rgb(100, 100, 255)  // blue
        style = Paint.Style.FILL
    }

    private val arrowPaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.FILL
        isAntiAlias = true
    }


    private val dotPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    private val linePaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.YELLOW
        textSize = 45f
        setShadowLayer(5f, 0f, 0f, Color.BLACK)
    }

    private val connections = listOf(
        11 to 12, 11 to 23, 12 to 24, 23 to 24, 
        11 to 13, 13 to 15, 12 to 14, 14 to 16, 
        23 to 25, 25 to 27, 24 to 26, 26 to 28  
    )

    private fun updateTransformationMatrix() {
        transformationMatrix.reset()

        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()

        if (viewWidth == 0f || viewHeight == 0f) return

        // Calculate scale
        val scaleX = viewWidth / imageWidth.toFloat()
        val scaleY = viewHeight / imageHeight.toFloat()
        val scale = Math.max(scaleX, scaleY)

        // Calculate offsets
        val offsetX = (viewWidth - imageWidth * scale) / 2f
        val offsetY = (viewHeight - imageHeight * scale) / 2f

        // Matrix
        transformationMatrix.postScale(scale, scale)
        transformationMatrix.postTranslate(offsetX, offsetY)


        if (isFrontCamera) {
            transformationMatrix.postScale(-1f, 1f, viewWidth / 2f, viewHeight / 2f)
        }
    }



    fun setResults(result: PoseLandmarkerResult?, isFrontCamera: Boolean, imgWidth: Int, imgHeight: Int, rotation: Int = 0) {

        if (result == null || result.landmarks().isEmpty()) {
            hasFirstFrame = false
        }

        val rotatedWidth = if (rotation == 90 || rotation == 270) imgHeight else imgWidth
        val rotatedHeight = if (rotation == 90 || rotation == 270) imgWidth else imgHeight

        val dimsChanged = (this.imageWidth != rotatedWidth ||
                this.imageHeight != rotatedHeight ||
                this.imageRotation != rotation ||
                this.isFrontCamera != isFrontCamera)

        this.result = result
        this.isFrontCamera = isFrontCamera
        this.imageWidth = rotatedWidth
        this.imageHeight = rotatedHeight
        this.imageRotation = rotation

        if (dimsChanged) {
            updateTransformationMatrix()
        }

        // FPS calculation
        val now = System.currentTimeMillis()
        if (lastTimestamp != 0L) {
            val delta = now - lastTimestamp
            if (delta > 0) fps = 1000.0 / delta
        }
        lastTimestamp = now

        postInvalidate()
    }


    fun updateLstmLabel(label: String) {
        this.lstmLabel = label
        postInvalidate()
    }

    fun updateFeedback(msg: String) {
        feedbackMsg = msg
        postInvalidate()
    }


    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        canvas.drawText("FPS: ${"%.1f".format(fps)}", 50f, 80f, textPaint)
        canvas.drawText("Exercise: $lstmLabel", 50f, 150f, textPaint)
        canvas.drawText("Feedback: $feedbackMsg", 50f, 220f, textPaint)

        val poseResult = result ?: return
        val pose = poseResult.landmarks().firstOrNull() ?: return
        val now = System.currentTimeMillis()


        if (!isPoseDrawable(pose)) {
            return
        }

        // Kalman-lite Smoothing
        for (i in pose.indices) {
            fillScreenCoords(pose[i], i)
        }
        hasFirstFrame = true


        drawSkeletonFast(canvas, screenBuffer)

        // Draw circles
        for (i in 0 until 33) {
            val x = screenBuffer[i * 2]
            val y = screenBuffer[i * 2 + 1]

            if (x != -1f && i >= 11) {
                canvas.drawCircle(x, y, 8f, dotPaint)
            }
        }

        // Draw depth indicator
        depthState?.let { drawDepthIndicator(canvas, it) }
    }

    private fun drawDepthIndicator(canvas: Canvas, state: DepthIndicatorState) {
        when (state.exercise) {
            "alternating_v_ups" -> drawVupIndicator(canvas, state)
            else                -> drawBarIndicator(canvas, state)
        }
    }


    private fun drawBarIndicator(canvas: Canvas, state: DepthIndicatorState) {
        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()

        // Position of the bar
        val barWidth = 40f
        val barHeight = viewHeight * 0.5f
        val barLeft = viewWidth - barWidth - 80f
        val barTop = viewHeight * 0.25f
        val barRight = barLeft + barWidth
        val barBottom = barTop + barHeight

        val minPossibleAngle = 0f
        val maxPossibleAngle = 180f

        val normalizedPosition = (state.currentAngle - minPossibleAngle) /
                (maxPossibleAngle - minPossibleAngle)
        val indicatorY = barBottom - (normalizedPosition * barHeight)


        val goodTopY = barBottom - ((state.targetMax - minPossibleAngle) /
                (maxPossibleAngle - minPossibleAngle) * barHeight)
        val goodBottomY = barBottom - ((state.targetMin - minPossibleAngle) /
                (maxPossibleAngle - minPossibleAngle) * barHeight)
        val tooDeepY = barBottom - ((state.tooDeepThreshold - minPossibleAngle) /
                (maxPossibleAngle - minPossibleAngle) * barHeight)


        canvas.drawRoundRect(barLeft, barTop, barRight, barBottom, 8f, 8f, depthBarBgPaint)


        depthBarGoodPaint.alpha = 120
        canvas.drawRect(barLeft, goodTopY, barRight, goodBottomY, depthBarGoodPaint)
        depthBarGoodPaint.alpha = 255


        depthBarBadPaint.alpha = 80
        canvas.drawRect(barLeft, tooDeepY, barRight, barBottom, depthBarBadPaint)
        depthBarBadPaint.alpha = 255

  
        val indicatorPaint = when (state.phase) {
            "GOOD"     -> depthBarGoodPaint   // green
            "TOO_DEEP" -> depthBarBadPaint    // red
            else       -> depthBarNeutralPaint // blue
        }


        canvas.drawRect(
            barLeft - 5f,
            indicatorY - 6f,
            barRight + 5f,
            indicatorY + 6f,
            indicatorPaint
        )


        when (state.phase) {
            "GO_DOWN" -> drawArrow(canvas, barLeft + barWidth / 2, indicatorY + 30f, true)
            "GO_UP"   -> drawArrow(canvas, barLeft + barWidth / 2, indicatorY - 30f, false)
        }


        textPaint.textSize = 28f
        textPaint.color = Color.WHITE
        canvas.drawText("180°", barRight + 8f, barTop + 20f, textPaint)
        canvas.drawText("0°",   barRight + 8f, barBottom,    textPaint)


        textPaint.color = Color.GREEN
        canvas.drawText("✓", barLeft + 10f, (goodTopY + goodBottomY) / 2f + 10f, textPaint)


        textPaint.color = Color.RED
        canvas.drawText("✗", barLeft + 10f, (tooDeepY + barBottom) / 2f + 10f, textPaint)


        textPaint.color = Color.YELLOW
        textPaint.textSize = 45f

    }

    private fun drawVupIndicator(canvas: Canvas, state: DepthIndicatorState) {
        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()

        // Position of the V-up indicator
        val centerX = viewWidth / 2f
        val baseY = viewHeight - 120f

        val panelPaint = Paint().apply {
            color = Color.argb(165, 0, 0, 0)
            style = Paint.Style.FILL
        }
        canvas.drawRoundRect(
            centerX - 260f, baseY - 65f,
            centerX + 260f, baseY + 65f,
            24f, 24f, panelPaint
        )


        val circleRadius = 45f
        val leftX  = centerX - 75f
        val rightX = centerX + 75f
        val circleY = baseY

        val activePaint = Paint().apply {
            style = Paint.Style.FILL
            isAntiAlias = true
        }
        val inactivePaint = Paint().apply {
            color = Color.argb(100, 150, 150, 150)
            style = Paint.Style.FILL
            isAntiAlias = true
        }
        val labelPaint = Paint().apply {
            color = Color.WHITE
            textSize = 24f
            isAntiAlias = true
            textAlign = Paint.Align.CENTER
        }

        activePaint.color = if (state.nextLeg == "Left")
            Color.rgb(100, 200, 255)
        else
            Color.argb(100, 150, 150, 150)
        canvas.drawCircle(leftX, circleY, circleRadius,
            if (state.nextLeg == "Left") activePaint else inactivePaint)
        canvas.drawText("L", leftX, circleY + 8f, labelPaint)


        activePaint.color = if (state.nextLeg == "Right")
            Color.rgb(100, 200, 255)
        else
            Color.argb(100, 150, 150, 150)
        canvas.drawCircle(rightX, circleY, circleRadius,
            if (state.nextLeg == "Right") activePaint else inactivePaint)
        canvas.drawText("R", rightX, circleY + 8f, labelPaint)


        val arrowX = if (state.nextLeg == "Left") leftX - 75f else rightX + 75f
        val arrowPointingLeft = state.nextLeg == "Left"
        drawHorizontalArrow(canvas, arrowX, circleY, arrowPointingLeft)
    }


    private fun drawHorizontalArrow(
        canvas: Canvas, x: Float, y: Float, pointingLeft: Boolean
    ) {
        val path = android.graphics.Path()
        val size = 15f

        if (pointingLeft) {
            path.moveTo(x - size, y)     
            path.lineTo(x + size, y - size)
            path.lineTo(x + size, y + size)
            path.close()
        } else {
            path.moveTo(x + size, y)   
            path.lineTo(x - size, y - size)
            path.lineTo(x - size, y + size)
            path.close()
        }

        canvas.drawPath(path, arrowPaint)
    }


    private fun drawArrow(canvas: Canvas, x: Float, y: Float, pointingDown: Boolean) {
        val path = android.graphics.Path()
        val size = 20f

        if (pointingDown) {
            path.moveTo(x, y + size)      
            path.lineTo(x - size, y)    
            path.lineTo(x + size, y)      
            path.close()
        } else {
            path.moveTo(x, y - size)    
            path.lineTo(x - size, y)     
            path.lineTo(x + size, y)     
            path.close()
        }

        canvas.drawPath(path, arrowPaint)
    }


    private fun isPoseDrawable(landmarks: List<NormalizedLandmark>): Boolean {

        fun getDist(aIdx: Int, bIdx: Int): Float {
            val dx = landmarks[aIdx].x() - landmarks[bIdx].x()
            val dy = landmarks[aIdx].y() - landmarks[bIdx].y()
            return kotlin.math.sqrt(dx * dx + dy * dy)
        }

        val torso = kotlin.math.max(getDist(11, 23), getDist(12, 24))

        if (torso < 0.04f) return false

        if (torso > 0.4f) {

            return false
        }

        return true
    }


    private fun drawSkeletonFast(canvas: Canvas, pts: FloatArray) {
        for (conn in connections) {
            val startX = pts[conn.first * 2]
            val startY = pts[conn.first * 2 + 1]
            val endX = pts[conn.second * 2]
            val endY = pts[conn.second * 2 + 1]

            // Draw line if both points are valid
            if (startX != -1f && endX != -1f) {
                canvas.drawLine(startX, startY, endX, endY, linePaint)
            }
        }
    }


    private fun getScreenCoords(lm: NormalizedLandmark): Pair<Float, Float> {
        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()

        val normX: Float
        val normY: Float
        when (imageRotation) {
            90 -> {
                normX = 1f - lm.y()
                normY = lm.x()
            }
            270 -> {
                normX = lm.y()
                normY = 1f - lm.x()
            }
            180 -> {
                normX = 1f - lm.x()
                normY = 1f - lm.y()
            }
            else -> {
                normX = lm.x()
                normY = lm.y()
            }
        }

        val scaleX = viewWidth / imageWidth.toFloat()
        val scaleY = viewHeight / imageHeight.toFloat()
        val scale = Math.max(scaleX, scaleY)


        val offsetX = (viewWidth - imageWidth * scale) / 2f
        val offsetY = (viewHeight - imageHeight * scale) / 2f


        var x = normX * imageWidth * scale + offsetX
        val y = normY * imageHeight * scale + offsetY


        if (isFrontCamera) {
            x = viewWidth - x
        }

        return Pair(x, y)
    }


    private fun fillScreenCoords(lm: NormalizedLandmark, index: Int) {
        if (lm.visibility().orElse(0f) < MIN_DRAW_VISIBILITY) {
            screenBuffer[index * 2] = -1f
            screenBuffer[index * 2 + 1] = -1f
            return
        }

        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()


        val normX: Float
        val normY: Float
        when (imageRotation) {
            90 -> { normX = 1f - lm.y(); normY = lm.x() }
            270 -> { normX = lm.y(); normY = 1f - lm.x() }
            180 -> { normX = 1f - lm.x(); normY = 1f - lm.y() }
            else -> { normX = lm.x(); normY = lm.y() }
        }


        val scaleX = viewWidth / imageWidth.toFloat()
        val scaleY = viewHeight / imageHeight.toFloat()
        val scale = Math.max(scaleX, scaleY)
        val offsetX = (viewWidth - imageWidth * scale) / 2f
        val offsetY = (viewHeight - imageHeight * scale) / 2f

        val rawX = normX * imageWidth * scale + offsetX
        val rawY = normY * imageHeight * scale + offsetY
        val targetX = if (isFrontCamera) viewWidth - rawX else rawX
        val targetY = rawY


        val confidence = lm.visibility().orElse(0f)

        if (!hasFirstFrame) {
            screenBuffer[index * 2] = targetX
            screenBuffer[index * 2 + 1] = targetY
            previousScreenBuffer[index * 2] = targetX
            previousScreenBuffer[index * 2 + 1] = targetY
        } else {
            val alpha = confidence.coerceIn(MIN_ALPHA, 1.0f)

            val smoothedX = (targetX * alpha) + (previousScreenBuffer[index * 2] * (1f - alpha))
            val smoothedY = (targetY * alpha) + (previousScreenBuffer[index * 2 + 1] * (1f - alpha))

            screenBuffer[index * 2] = smoothedX
            screenBuffer[index * 2 + 1] = smoothedY

            previousScreenBuffer[index * 2] = smoothedX
            previousScreenBuffer[index * 2 + 1] = smoothedY
        }
    }

}