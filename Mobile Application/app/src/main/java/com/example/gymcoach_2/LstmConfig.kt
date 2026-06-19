package com.example.gymcoach_2

object LstmConfig {
    val FEATURE_MEAN = floatArrayOf(
        138.7531f, 137.6283f, 133.1659f, 132.8302f,
        137.2508f, 140.0416f, 110.8646f, 109.4166f,
        1.0000f,   0.5747f,   1.9743f,   1.9659f,
        1.5700f,   1.5657f,   120.8338f, 1.3963f,
        0.0365f
    )

    val FEATURE_STD = floatArrayOf(
        40.2951f, 40.6564f, 25.7409f, 27.9105f,
        36.7156f, 36.8277f, 20.8412f, 21.3339f,
        0.0001f,  0.1152f,  1.0082f,  0.9850f,
        0.8489f,  0.8335f,  30.5600f, 1.5062f,
        0.0414f
    )

    const val NUM_FEATURES = 17
    const val WINDOW_SIZE = 96
    const val STRIDE = 12
    const val CONF_THRESHOLD = 0.75f
    const val PRED_SMOOTHING = 5
    const val FEEDBACK_SMOOTHING = 5 
    val CLASS_NAMES = listOf(
        "alternating_v_ups",
        "pushup",
        "squat"
    )

}