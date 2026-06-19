package com.example.gymcoach_2

import android.content.Context
import android.util.Log
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.Tensor
import java.io.File
import java.io.FileOutputStream


class LstmHelper(context: Context) {
    private var module: Module? = null

    private val inputShape = longArrayOf(1, LstmConfig.WINDOW_SIZE.toLong(), LstmConfig.NUM_FEATURES.toLong())


    init {
        try {
            val modelPath = assetFilePath(context, "exercise_lstm_mobile2.pt")
            module = LiteModuleLoader.load(modelPath)
            Log.d("LSTM", "MODEL LOADED SUCCESSFULLY")

        } catch (e: Exception) {
            Log.e("LSTM", "MODEL LOADING FAILED")
            Log.e("LSTM", e.stackTraceToString())
        }
    }


    fun predict(buffer: FeatureBuffer): Pair<Int, Float> {
        if (module == null || !buffer.isFull()) return -1 to 0f

        val flatFeatures = buffer.toFlatArray()

        val inputTensor = Tensor.fromBlob(flatFeatures, inputShape)

        return try {
            val outputTensor = module!!.forward(IValue.from(inputTensor)).toTensor()
            val logits = outputTensor.dataAsFloatArray

            getBestPrediction(logits)
        } catch (e: Exception) {
            Log.e("LSTM", "Inference error", e)
            -1 to 0f
        }
    }


    private fun getBestPrediction(logits: FloatArray): Pair<Int, Float> {
        val maxLogit = logits.maxOrNull() ?: 0f
        var sumExp = 0.0

        val exps = FloatArray(logits.size)
        for (i in logits.indices) {
            exps[i] = kotlin.math.exp((logits[i] - maxLogit).toDouble()).toFloat()
            sumExp += exps[i]
        }

        var maxIdx = -1
        var maxProb = 0f
        for (i in exps.indices) {
            val prob = (exps[i] / sumExp).toFloat()
            if (prob > maxProb) {
                maxProb = prob
                maxIdx = i
            }
        }

        Log.d("LSTM", "Logits = ${logits.joinToString()}")
        Log.d("LSTM", "Prediction = $maxIdx  Confidence = $maxProb")

        return maxIdx to maxProb
    }


    private fun assetFilePath(context: Context, assetName: String): String {
        val file = File(context.filesDir, assetName)

        if (file.exists() && file.length() > 0) {
            return file.absolutePath
        }

        context.assets.open(assetName).use { input ->
            FileOutputStream(file).use { output ->
                input.copyTo(output)
            }
        }

        return file.absolutePath
    }
}


