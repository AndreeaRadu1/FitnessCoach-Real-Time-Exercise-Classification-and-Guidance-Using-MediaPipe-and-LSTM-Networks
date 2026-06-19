package com.example.gymcoach_2

class PredictionSmoother(private val windowSize: Int = LstmConfig.PRED_SMOOTHING) {

    private val predHistory = IntArray(windowSize) { -1 }
    private val confHistory = FloatArray(windowSize) { 0f }
    private var insertIdx = 0
    private var currentSize = 0

    private val classSums = FloatArray(LstmConfig.CLASS_NAMES.size)
    private val classCounts = IntArray(LstmConfig.CLASS_NAMES.size)


    fun addPrediction(pred: Int, confidence: Float) {
        if (pred == -1 || confidence < LstmConfig.CONF_THRESHOLD) return

        predHistory[insertIdx] = pred
        confHistory[insertIdx] = confidence

        insertIdx = (insertIdx + 1) % windowSize
        if (currentSize < windowSize) currentSize++
    }


    fun getSmoothedPrediction(): Int {
        if (currentSize == 0) return -1

        classSums.fill(0f)
        classCounts.fill(0)

        for (i in 0 until currentSize) {
            val p = predHistory[i]
            if (p != -1) {
                classSums[p] += confHistory[i]
                classCounts[p] += 1
            }
        }

        var maxAvg = -1f
        var bestClass = -1

        for (i in classSums.indices) {
            if (classCounts[i] > 0) {
                val avg = classSums[i] / classCounts[i]
                if (avg > maxAvg) {
                    maxAvg = avg
                    bestClass = i
                }
            }
        }
        return bestClass
    }

    fun clear() {
        predHistory.fill(-1)
        confHistory.fill(0f)
    }
}
