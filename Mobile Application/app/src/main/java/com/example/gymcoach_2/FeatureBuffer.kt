package com.example.gymcoach_2

import android.util.Log


class FeatureBuffer {
    private val numFeatures = LstmConfig.NUM_FEATURES
    private val windowSize = LstmConfig.WINDOW_SIZE
    private val buffer = FloatArray(windowSize * numFeatures)
    private var head = 0 
    private var count = 0


    fun add(frame: FloatArray) {
        if (frame.size != numFeatures) {
            Log.e("FeatureBuffer", "Frame size mismatch! Expected $numFeatures, got ${frame.size}")
            return
        }
        // Copy features into buffer
        System.arraycopy(frame, 0, buffer, head * numFeatures, numFeatures)

        head = (head + 1) % windowSize
        if (count < windowSize) count++
    }

    fun isFull(): Boolean = count == windowSize


    fun size(): Int = count


    fun toFlatArray(): FloatArray {
        val out = FloatArray(windowSize * numFeatures)

        if (count < windowSize) {
            System.arraycopy(buffer, 0, out, 0, head * numFeatures)
        } else {
            val splitPoint = head * numFeatures
            val sizeOfOldestPart = (windowSize - head) * numFeatures

            System.arraycopy(buffer, splitPoint, out, 0, sizeOfOldestPart)

            System.arraycopy(buffer, 0, out, sizeOfOldestPart, splitPoint)
        }
        return out
    }


    fun reset() {
        head = 0
        count = 0
        buffer.fill(0f)
    }


}

