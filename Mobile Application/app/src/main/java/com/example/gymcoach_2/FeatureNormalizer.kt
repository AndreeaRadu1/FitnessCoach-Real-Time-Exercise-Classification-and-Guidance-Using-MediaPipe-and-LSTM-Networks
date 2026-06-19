package com.example.gymcoach_2
import android.content.Context


class FeatureNormalizer(context: Context) {

    private val output = FloatArray(LstmConfig.NUM_FEATURES)

    fun normalize(features: FloatArray): FloatArray {
        require(features.size == LstmConfig.NUM_FEATURES) {
            "Feature size mismatch. Expected ${LstmConfig.NUM_FEATURES}, got ${features.size}"
        }

        for (i in features.indices) {
            output[i] = (features[i] - LstmConfig.FEATURE_MEAN[i]) /
                    (LstmConfig.FEATURE_STD[i] + 1e-8f)
        }
        return output
    }

}
