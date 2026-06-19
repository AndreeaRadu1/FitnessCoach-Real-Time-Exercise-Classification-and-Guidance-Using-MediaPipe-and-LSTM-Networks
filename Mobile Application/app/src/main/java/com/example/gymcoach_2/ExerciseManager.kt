package com.example.gymcoach_2
import android.util.Log
import kotlin.collections.get
import java.util.*
import kotlin.math.*


class ExerciseManager(
    private val onUpdate: (label: String, count: Int, feedback: String) -> Unit,
    private val onDepthUpdate: (DepthIndicatorState?) -> Unit = {},  // ← new
    private val onTransition: () -> Unit = {}
) {

    // Prediction Smoothing
    private val predictionBuffer = ArrayDeque<Pair<Int, Float>>()

    private val feedbackBuffer = ArrayDeque<String>()
    private val PRED_SMOOTHING = 5


    private var currentLabel = "Warming up..."
    private var inTransition = false
    private var prevTorsoAngle: Float? = null


    // Rep Counters
    private var pushupCount = 0
    private var squatCount = 0
    private var vupCount = 0

    // FSM Variables
    private var isDown = false
    private var minAngle = 180f
    private var vupMaxHip = 0f

    private val MIN_VISIBILITY = 0.8f
    private val VISIBILITY_GRACE_FRAMES = 10

    private var framesPoorVisibility = 0
    private var lastValidFeedback = "Keep going!"

    // For smoothing
    private val kneeAngleBuffer = ArrayDeque<Float>()
    private val SMOOTHING_WINDOW = 3

    private val elbowAngleBuffer = ArrayDeque<Float>()
    private val ELBOW_SMOOTHING_WINDOW = 3

    private var pushupIsDown = false
    private var minElbowAngle = 180f
    private var framesPoorElbowVisibility = 0
    private var lastPushupFeedback = "Keep going!"

    private val hipAngleBuffer = ArrayDeque<Float>()
    private val HIP_SMOOTHING_WINDOW = 3

    private var vupIsExtended = false
    private var framesPoorHipVisibility = 0
    private var lastVupFeedback = "Keep going!"

    companion object {
        const val EXTENSION_THRESHOLD = 85.0f
        const val TUCK_THRESHOLD = 65.0f
    }
 

    enum class Phase {
        START,      
        GOING_DOWN,
        BOTTOM,     
        GOING_UP
    }

    private var reachedBottom = false
    private var wentTooDeep = false

    private var phase = Phase.START
 
    private var squatPhase = Phase.START
    private var squatReachedBottom = false
    private var squatTooDeep = false

    var lastLegUsed: String = "None"


    private fun smoothFeedback(newFeedback: String): String {
        if (feedbackBuffer.size >= LstmConfig.FEEDBACK_SMOOTHING)
            feedbackBuffer.removeFirst()
        feedbackBuffer.addLast(newFeedback)

        // Return most common feedback
        return feedbackBuffer
            .groupingBy { it }
            .eachCount()
            .maxByOrNull { it.value }
            ?.key ?: newFeedback
    }

   
    fun updateLabel(lstmIdx: Int, confidence: Float) {
        if (lstmIdx == -1 || confidence < LstmConfig.CONF_THRESHOLD){
            if (currentLabel != "Warming up...") {
                currentLabel = "Low confidence"
                onUpdate(currentLabel, 0, "Model unsure - keep steady")
            }
            return
        }

        if (predictionBuffer.size >= PRED_SMOOTHING) predictionBuffer.removeFirst()
        predictionBuffer.addLast(lstmIdx to confidence)

        val smoothed = getWeightedLabel()
        if (smoothed != currentLabel) {
            val previousLabel = currentLabel

            inTransition = false

            when (previousLabel) {
                "pushup"            -> { pushupIsDown = false; minElbowAngle = 180f }
                "squat"             -> { isDown = false; minAngle = 180f }
                "alternating_v_ups" -> { vupIsExtended = false; vupMaxHip = 0f }
            }

            lastValidFeedback = "Get ready..."
            framesPoorVisibility = 0
            framesPoorElbowVisibility = 0
            framesPoorHipVisibility = 0
            kneeAngleBuffer.clear()
            elbowAngleBuffer.clear()
            hipAngleBuffer.clear()
            feedbackBuffer.clear()

        }
        currentLabel = smoothed
    }


    fun runFsm(
        rawFeatures: FloatArray,
        visibility: FloatArray
    ) {
        val torsoAngle = rawFeatures[14]
        prevTorsoAngle = torsoAngle

        val feedback = when (currentLabel) {
            "pushup"             -> if (!inTransition) runPushupFsm(
                leftElbow  = rawFeatures[2],   
                rightElbow = rawFeatures[3],  
                leftElbowVis  = visibility[13],
                rightElbowVis = visibility[14]
            )
            else "Get ready..."
            "squat"              -> if (!inTransition) runSquatFsm(
                leftKneeAngle  = rawFeatures[0],
                rightKneeAngle = rawFeatures[1],
                leftKneeVis    = visibility[25],
                rightKneeVis   = visibility[26],
                torsoAngle     = torsoAngle
            )
            else "Get ready..."
            "alternating_v_ups" -> if (!inTransition) runVupFsm(
                leftHipAngle  = rawFeatures[4],   
                rightHipAngle = rawFeatures[5],  
                leftHipVis    = visibility[23],
                rightHipVis   = visibility[24]
            )
            else "Get ready..."
            else                 -> "Keep going!"
        }

        val displayCount = when (currentLabel) {
            "pushup"            -> pushupCount
            "squat"             -> squatCount
            "alternating_v_ups" -> vupCount
            else -> 0
        }

        onUpdate(currentLabel, displayCount, feedback)
    }


    private fun getWeightedLabel(): String {
        val weights = mutableMapOf<Int, Float>()
        val counts = mutableMapOf<Int, Int>()
        predictionBuffer.forEach { (idx, conf) ->
            weights[idx] = weights.getOrDefault(idx, 0f) + conf
            counts[idx] = counts.getOrDefault(idx, 0) + 1
        }
        val bestIdx = weights.keys.maxByOrNull { weights[it]!! / counts[it]!! } ?: -1
        return if (bestIdx != -1) LstmConfig.CLASS_NAMES[bestIdx] else currentLabel
    }


    fun runPushupFsm(
        leftElbow: Float,
        rightElbow: Float,
        leftElbowVis: Float,
        rightElbowVis: Float
    ): String {
        var feedback = ""
        var rawElbowAngle: Float? = null
        var canCountRep = false


        // Visibility checks
        if (leftElbowVis >= MIN_VISIBILITY && rightElbowVis >= MIN_VISIBILITY) {
            rawElbowAngle = min(leftElbow, rightElbow)
            canCountRep = true
            framesPoorElbowVisibility = 0

        } else if (leftElbowVis >= MIN_VISIBILITY) {
            rawElbowAngle = leftElbow
            canCountRep = true
            framesPoorElbowVisibility = 0

        } else if (rightElbowVis >= MIN_VISIBILITY) {
            rawElbowAngle = rightElbow
            canCountRep = true
            framesPoorElbowVisibility = 0

        } else {
            framesPoorElbowVisibility++
            canCountRep = false
        }


        // Visibility warning
        if (!canCountRep && framesPoorElbowVisibility > VISIBILITY_GRACE_FRAMES) {
            lastPushupFeedback = "Adjust camera – can't see elbows"
            return lastPushupFeedback
        }


        if (!canCountRep) {
            return lastPushupFeedback
        }


        // Angle smoothing
        val elbowAngle = smoothElbowAngle(rawElbowAngle!!)
 

        onDepthUpdate(
            DepthIndicatorState(
                exercise = "pushup",
                currentAngle = elbowAngle,
                targetMin = 70f,
                targetMax = 90f,
                tooDeepThreshold = 70f,
                phase = when (phase) {
                    Phase.START, Phase.GOING_DOWN -> "GO_DOWN"
                    Phase.BOTTOM -> when {
                        wentTooDeep -> "TOO_DEEP"
                        reachedBottom -> "GOOD"
                        else -> "GO_DOWN"
                    }
                    Phase.GOING_UP -> "GO_UP"
                }
            )
        )


        // Check for invalid pose
        if (elbowAngle !in 20f..180f) {
            lastPushupFeedback = "Invalid pose"
            return lastPushupFeedback
        }


        minElbowAngle = min(minElbowAngle, elbowAngle)


        if (elbowAngle <= 90f) {
            reachedBottom = true
        }

        if (elbowAngle < 70f) {
            wentTooDeep = true
        }


        feedback = when (phase) {

            Phase.START -> {
                if (elbowAngle < 140f) {
                    phase = Phase.GOING_DOWN
                    "Go down – bend elbows to 90°"
                } else {
                    "Start new rep – bend elbows to 90°"
                }
            }

            Phase.GOING_DOWN -> {
                when {
                    elbowAngle <= 90f -> {
                        reachedBottom = true
                        phase = Phase.BOTTOM
                        "Perfect depth - now push back up"
                    }

                    elbowAngle < 70f -> {
                        wentTooDeep = true
                        phase = Phase.BOTTOM
                        "Too deep – push up"
                    }

                    else -> {
                        "Go down – bend elbows to 90°"
                    }
                }
            }

            Phase.BOTTOM -> {
                if (elbowAngle > 100f) {
                    phase = Phase.GOING_UP
                    "Push up - to starting position"
                } else {
                    // HOLD message → prevents flicker
                    if (wentTooDeep)
                        "Too deep – push up"
                    else
                        "Perfect depth - now push back up"
                }
            }

            Phase.GOING_UP -> {
                if (elbowAngle > 150f) {

                    val resultFeedback = when {
                        wentTooDeep -> {
                            pushupCount++
                            "Too deep – control the movement"
                        }
                        reachedBottom -> {
                            pushupCount++
                            "Good rep!"
                        }
                        else -> {
                            pushupCount++
                            "Shallow rep – go lower next time!"
                        }
                    }

                    
                    phase = Phase.START
                    reachedBottom = false
                    wentTooDeep = false
                    minElbowAngle = 180f

                    resultFeedback
                } else {
                    "Push up - to starting position"
                }
            }
        }


        val smoothed= smoothFeedback(feedback)
        lastValidFeedback = smoothed
        return smoothed

    }


    fun runSquatFsm(
        leftKneeAngle: Float,
        rightKneeAngle: Float,
        leftKneeVis: Float,
        rightKneeVis: Float,
        torsoAngle: Float
    ): String {

        var feedback = ""
        var rawKneeAngle: Float? = null
        var canCountRep = false


        // Visibility checks
        if (leftKneeVis >= MIN_VISIBILITY && rightKneeVis >= MIN_VISIBILITY) {
            rawKneeAngle = min(leftKneeAngle, rightKneeAngle)
            canCountRep = true
            framesPoorVisibility = 0

        } else if (leftKneeVis >= MIN_VISIBILITY) {
            rawKneeAngle = leftKneeAngle
            canCountRep = true
            framesPoorVisibility = 0

        } else if (rightKneeVis >= MIN_VISIBILITY) {
            rawKneeAngle = rightKneeAngle
            canCountRep = true
            framesPoorVisibility = 0

        } else {
            framesPoorVisibility++
            canCountRep = false
        }


        // Visibility warning
        if (!canCountRep && framesPoorVisibility > VISIBILITY_GRACE_FRAMES) {
            lastValidFeedback = "Adjust camera – can't see knees"
            return lastValidFeedback
        }

 
        if (!canCountRep) {
            return lastValidFeedback
        }


        // Angle smoothing
        val kneeAngle = smoothAngle(rawKneeAngle!!)


        onDepthUpdate(
            DepthIndicatorState(
                exercise = "squat",
                currentAngle = kneeAngle,
                targetMin = 70f,
                targetMax = 100f,
                tooDeepThreshold = 70f,
                phase = when (squatPhase) {
                    Phase.START, Phase.GOING_DOWN -> "GO_DOWN"
                    Phase.BOTTOM -> when {
                        squatTooDeep -> "TOO_DEEP"
                        squatReachedBottom -> "GOOD"
                        else -> "GO_DOWN"
                    }
                    Phase.GOING_UP -> "GO_UP"
                }
            )
        )

        // Check for invalid pose
        if (kneeAngle !in 20f..180f) {
            lastValidFeedback = "Invalid pose"
            return lastValidFeedback
        }

        minAngle = min(minAngle, kneeAngle)


        if (kneeAngle <= 100f) {
            squatReachedBottom = true
        }

        if (kneeAngle < 70f) {
            squatTooDeep = true
        }


        feedback = when (squatPhase) {

            Phase.START -> {
                if (kneeAngle < 150f) {
                    squatPhase = Phase.GOING_DOWN
                    "Go down – bend knees to 90°"
                } else {
                    "Start new rep – bend knees to 90°"
                }
            }

            Phase.GOING_DOWN -> {
                when {
                    kneeAngle <= 100f -> {
                        squatReachedBottom = true
                        squatPhase = Phase.BOTTOM
                        "Perfect depth – stand up"
                    }

                    kneeAngle < 70f -> {
                        squatTooDeep = true
                        squatPhase = Phase.BOTTOM
                        "Too deep – stand up"
                    }

                    else -> {
                        "Go down – bend knees to 90°"
                    }
                }
            }

            Phase.BOTTOM -> {
                if (kneeAngle > 120f) {
                    squatPhase = Phase.GOING_UP
                    "Stand up - to starting position"
                } else {
                    if (squatTooDeep)
                        "Too deep – stand up"
                    else
                        "Perfect depth – stand up"
                }
            }

            Phase.GOING_UP -> {
                if (kneeAngle > 160f) {

                    val result = when {
                        squatTooDeep -> {
                            squatCount++
                            "Too deep – control movement"
                        }
                        squatReachedBottom -> {
                            squatCount++
                            "Good squat!"
                        }
                        else -> {
                            squatCount++
                            "Not deep enough!"
                        }
                    }

                    
                    squatPhase = Phase.START
                    squatReachedBottom = false
                    squatTooDeep = false
                    minAngle = 180f

                    result
                } else {
                    "Stand up"
                }
            }
        }


        // Chest up warning
        if (torsoAngle > 50f && kneeAngle < 140f) {
            feedback += " | Chest up!"
        }


        val smoothed= smoothFeedback(feedback)
        lastValidFeedback = smoothed
        return smoothed

    }

    fun runVupFsm(
        leftHipAngle: Float,
        rightHipAngle: Float,
        leftHipVis: Float,
        rightHipVis: Float
    ): String {
        var feedback = ""
        var rawHipAngle: Float? = null
        var canCountRep = false

        // Visibility checks
        if (leftHipVis >= MIN_VISIBILITY && rightHipVis >= MIN_VISIBILITY) {
            rawHipAngle = min(leftHipAngle, rightHipAngle)
            canCountRep = true
            framesPoorHipVisibility = 0
        } else if (leftHipVis >= MIN_VISIBILITY) {
            rawHipAngle = leftHipAngle
            canCountRep = true
            framesPoorHipVisibility = 0
        } else if (rightHipVis >= MIN_VISIBILITY) {
            rawHipAngle = rightHipAngle
            canCountRep = true
            framesPoorHipVisibility = 0
        } else {
            framesPoorHipVisibility++
            canCountRep = false
        }

        if (!canCountRep && framesPoorHipVisibility > VISIBILITY_GRACE_FRAMES) {
            lastVupFeedback = "Adjust camera – can't see hips"
            return lastVupFeedback
        }
        if (!canCountRep) return lastValidFeedback

        // Angle smoothing
        val hipAngle = smoothHipAngle(rawHipAngle!!)


        val nextLeg = when (lastLegUsed) {
            "Left"  -> "Right"
            "Right" -> "Left"
            else    -> "Left"  
        }


        onDepthUpdate(
            DepthIndicatorState(
                exercise = "alternating_v_ups",
                currentAngle = hipAngle,
                targetMin = TUCK_THRESHOLD,
                targetMax = EXTENSION_THRESHOLD,
                tooDeepThreshold = TUCK_THRESHOLD,
                phase = when {
                    vupIsExtended && hipAngle < TUCK_THRESHOLD -> "COMPLETE"
                    hipAngle > EXTENSION_THRESHOLD -> "EXTEND"
                    else -> "TUCK"
                },
                nextLeg = nextLeg,
                lastLeg = lastLegUsed
            )
        )

        if (hipAngle !in 10f..190f) return "Invalid pose"

        vupMaxHip = max(vupMaxHip, hipAngle)

        // thresholds
        val EXTENSION_THRESHOLD = 85f
        val TUCK_THRESHOLD = 70f 

        // Detect extension 
        if (hipAngle > EXTENSION_THRESHOLD) {
            vupIsExtended = true
        }

        //  Detect tuck and leg switch
        if (vupIsExtended && hipAngle < TUCK_THRESHOLD) {
            
            val currentLeg = if (leftHipAngle < rightHipAngle) "Left" else "Right"

            if (currentLeg != lastLegUsed) {
                if (vupMaxHip >= EXTENSION_THRESHOLD) {
                    vupCount++
                    lastLegUsed = currentLeg
                    feedback = "Good $currentLeg rep!"
                } else {
                    feedback = "Full extension needed"
                }

                vupIsExtended = false
                vupMaxHip = 0f
            } else {
                // Same leg was used twice in a row
                feedback = "Switch legs!"
            }
        } else {
            feedback = when {
                hipAngle < TUCK_THRESHOLD -> "Good tuck – now extend!"
                hipAngle in TUCK_THRESHOLD..EXTENSION_THRESHOLD -> {
                    if (vupIsExtended) "Reach for your foot" else "Lower leg slowly"
                }
                else -> "Ready for next leg"
            }
        }

        val smoothed = smoothFeedback(feedback)
        lastValidFeedback = smoothed
        return smoothed
    }

    private fun smoothAngle(newAngle: Float): Float {
        if (kneeAngleBuffer.size >= SMOOTHING_WINDOW)
            kneeAngleBuffer.removeFirst()

        kneeAngleBuffer.addLast(newAngle)

        return kneeAngleBuffer.average().toFloat()
    }

    private fun smoothElbowAngle(newAngle: Float): Float {
        if (elbowAngleBuffer.size >= ELBOW_SMOOTHING_WINDOW)
            elbowAngleBuffer.removeFirst()
        elbowAngleBuffer.addLast(newAngle)
        return elbowAngleBuffer.average().toFloat()
    }

    private fun smoothHipAngle(newAngle: Float): Float {
        if (hipAngleBuffer.size >= HIP_SMOOTHING_WINDOW)
            hipAngleBuffer.removeFirst()
        hipAngleBuffer.addLast(newAngle)
        return hipAngleBuffer.average().toFloat()
    }


    private fun resetFsm() {

        minElbowAngle = 180f
        pushupIsDown = false

        minAngle = 180f
        isDown = false

        vupMaxHip = 0f
        vupIsExtended = false

    }


    fun onNoPose() {
        resetFsm()
        lastValidFeedback = "Detecting exercise... Keep going!"
        framesPoorVisibility= 0
        framesPoorElbowVisibility = 0
        framesPoorHipVisibility = 0
        currentLabel = "Warming up..."
        prevTorsoAngle = null


        onUpdate("No pose detected", 0, "Position yourself in frame")
    }


}
