package com.example.gymcoach_2

import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import kotlin.math.*

class RealtimeFeatureExtractor(private val normalize: Boolean = true) {

    private val lmRaw = Array(33) { FloatArray(3) }      
    private val lmProcessed = Array(33) { FloatArray(3) } 
    private val prevLm = Array(33) { FloatArray(3) }    
    private val hasPrev = booleanArrayOf(false)

    private val outputFeatures = FloatArray(17)
    private val angles = FloatArray(8)
    private val distances = FloatArray(6)

    data class Point3D(val x: Float, val y: Float, val z: Float)



    fun extractFrameFeatures(result: PoseLandmarkerResult): FloatArray {
        val landmarks = result.landmarks().firstOrNull()
            ?: return outputFeatures.also { it.fill(0f) }


        val visibility = FloatArray(33)
        for (i in landmarks.indices) {
            visibility[i] = landmarks[i].visibility().orElse(0f)
        }


        for (i in landmarks.indices) {
            lmRaw[i][0] = landmarks[i].x()
            lmRaw[i][1] = landmarks[i].y()
            lmRaw[i][2] = landmarks[i].z()
        }


        for (i in lmRaw.indices) {
            lmProcessed[i][0] = lmRaw[i][0]
            lmProcessed[i][1] = lmRaw[i][1]
            lmProcessed[i][2] = lmRaw[i][2]
        }


        if (normalize) {
            centerInPlace(lmProcessed)
            scaleInPlace(lmProcessed)
        }


        computeJointAngles(lmProcessed, angles)
        computeDistances(lmProcessed, distances)
        val torsoAngle = computeTorsoAngle(lmRaw, visibility)
        val verticalDepth = computeVerticalDepth(lmProcessed)
        val velocity = computeVelocity(lmRaw)

  
        angles.copyInto(outputFeatures, destinationOffset = 0)
        distances.copyInto(outputFeatures, destinationOffset = 8)
        outputFeatures[14] = torsoAngle
        outputFeatures[15] = verticalDepth
        outputFeatures[16] = velocity


        return outputFeatures
    }

   
    private fun centerInPlace(lm: Array<FloatArray>) {
        val cx = (lm[23][0] + lm[24][0]) / 2f
        val cy = (lm[23][1] + lm[24][1]) / 2f
        val cz = (lm[23][2] + lm[24][2]) / 2f
        for (p in lm) {
            p[0] -= cx
            p[1] -= cy
            p[2] -= cz
        }
    }

    private fun scaleInPlace(lm: Array<FloatArray>) {
        val dx = lm[11][0] - lm[12][0]
        val dy = lm[11][1] - lm[12][1]
        val dz = lm[11][2] - lm[12][2]
        val scale = sqrt(dx*dx + dy*dy + dz*dz).let { if (it > 1e-6f) it else 1f }
        for (p in lm) {
            p[0] /= scale
            p[1] /= scale
            p[2] /= scale
        }
    }


    private fun angle(lm: Array<FloatArray>, a: Int, b: Int, c: Int): Float {

        val baX = lm[a][0] - lm[b][0]
        val baY = lm[a][1] - lm[b][1]
        val bcX = lm[c][0] - lm[b][0]
        val bcY = lm[c][1] - lm[b][1]

        val dot = baX * bcX + baY * bcY
        val magA = sqrt(baX * baX + baY * baY)
        val magC = sqrt(bcX * bcX + bcY * bcY)

        return acos(min(1.0f, max(-1.0f, dot / (magA * magC + 1e-9f)))) * (180f / PI.toFloat())
    }

    private fun computeJointAngles(lm: Array<FloatArray>, out: FloatArray) {
        out[0] = angle(lm, 23, 25, 27) 
        out[1] = angle(lm, 24, 26, 28) 
        out[2] = angle(lm, 11, 13, 15) 
        out[3] = angle(lm, 12, 14, 16) 
        out[4] = angle(lm, 11, 23, 25) 
        out[5] = angle(lm, 12, 24, 26) 
        out[6] = angle(lm, 13, 11, 12) 
        out[7] = angle(lm, 11, 12, 14) 
    }

    private fun computeDistances(lm: Array<FloatArray>, out: FloatArray) {
        fun d(i: Int, j: Int): Float {
            val dx = lm[i][0]-lm[j][0]
            val dy = lm[i][1]-lm[j][1]
            val dz = lm[i][2]-lm[j][2]
            return sqrt(dx*dx + dy*dy + dz*dz)
        }
        out[0] = d(11,12); out[1] = d(23,24)
        out[2] = d(23,11); out[3] = d(24,12)
        out[4] = d(25,27); out[5] = d(26,28)
    }


    private fun computeTorsoAngle(
        lm: Array<FloatArray>,
        visibility: FloatArray
    ): Float {

        val rShoulder = lm[12]
        val rHip = lm[24]
        val lShoulder = lm[11]
        val lHip = lm[23]

        val rVis = min(visibility[12], visibility[24])
        val lVis = min(visibility[11], visibility[23])

        fun angleForSide(shoulder: FloatArray, hip: FloatArray): Float {
            val dx = shoulder[0] - hip[0]
            val dy = shoulder[1] - hip[1]
            val dz = shoulder[2] - hip[2]

            val dot = (dx * 0f) + (dy * -1f) + (dz * 0f)
            val mag = sqrt(dx*dx + dy*dy + dz*dz)

            val cos = (dot / (mag + 1e-9f)).coerceIn(-1f, 1f)
            return acos(cos) * (180f / Math.PI.toFloat())
        }

        val rightAngle = angleForSide(rShoulder, rHip)
        val leftAngle = angleForSide(lShoulder, lHip)

        return when {
            rVis >= 0.8f && lVis >= 0.8f ->
                (rightAngle + leftAngle) / 2f   

            rVis >= 0.8f ->
                rightAngle                    

            lVis >= 0.8f ->
                leftAngle                  

            else ->
                max(rightAngle, leftAngle)     
        }
    }


    private fun computeVerticalDepth(lm: Array<FloatArray>): Float = abs(lm[24][1] - lm[28][1])

    private fun computeVelocity(current: Array<FloatArray>): Float {
        if (!hasPrev[0]) {
            for (i in current.indices) {
                prevLm[i][0] = current[i][0]
                prevLm[i][1] = current[i][1]
                prevLm[i][2] = current[i][2]
            }
            hasPrev[0] = true
            return 0f
        }

        var totalSpeed = 0f
        for (i in current.indices) {
            val dx = current[i][0] - prevLm[i][0]
            val dy = current[i][1] - prevLm[i][1]
            val dz = current[i][2] - prevLm[i][2]
            totalSpeed += sqrt(dx*dx + dy*dy + dz*dz)

            prevLm[i][0] = current[i][0]
            prevLm[i][1] = current[i][1]
            prevLm[i][2] = current[i][2]
        }

        return totalSpeed / current.size
    }

    private fun Float.toDegrees() = (this * 180.0 / PI).toFloat()
}