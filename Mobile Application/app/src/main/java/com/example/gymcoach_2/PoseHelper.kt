package com.example.gymcoach_2

import android.content.Context
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.MediaImageBuilder


class PoseHelper(
    context: Context,
    private val onResult: (PoseLandmarkerResult) -> Unit
) {

    private val landmarker: PoseLandmarker

    init {

        val options = PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder()
                    .setModelAssetPath("pose_landmarker_lite.task")
                    .build()
            )
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setResultListener { result: PoseLandmarkerResult, _: MPImage ->
                onResult(result)
            }
            .build()

        landmarker = PoseLandmarker.createFromOptions(context, options)
    }


    @androidx.camera.core.ExperimentalGetImage
    fun detect(imageProxy: ImageProxy, timestamp: Long) {
        val mpImage = MediaImageBuilder(imageProxy.image!!).build()

        landmarker.detectAsync(mpImage, timestamp)
    }


    fun close() {
        landmarker.close()
    }
}



