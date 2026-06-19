package com.example.gymcoach_2

import android.Manifest
import android.content.Context
import android.os.Bundle
import android.os.SystemClock
import android.util.Size
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import java.util.concurrent.Executors
import android.util.Log
import com.example.gymcoach_2.ui.theme.GymCoach_2Theme



class MainActivity : ComponentActivity() {
    private var poseHelper: PoseHelper? = null                         
    private var overlayView: PoseOverlay? = null                      
    private var lstmHelper: LstmHelper? = null                         
    private lateinit var featureNormalizer: FeatureNormalizer          
    private val extractor = RealtimeFeatureExtractor(normalize = true)
    private lateinit var featureBuffer: FeatureBuffer                  
    private lateinit var exerciseManager: ExerciseManager              

    private lateinit var smoother: PredictionSmoother

    private val poseExecutor = Executors.newSingleThreadExecutor()
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private var framesSinceInference = 0
    private var isInferencing = false

    private var totalFramesReceived = 0
    private var totalFramesProcessed = 0

    private var noPoseStartedAt = 0L
    private var lastPoseSeenAt = 0L
    private val noPoseGraceMs = 1000L


    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Initialize LSTM model
        lstmHelper = LstmHelper(this)

        // Initialize normalizer and feature buffer
        featureNormalizer = FeatureNormalizer(this)
        featureBuffer = FeatureBuffer()

        // Initialize Exercise Manager
        exerciseManager = ExerciseManager(
            onUpdate = { label, count, feedback ->
                runOnUiThread {
                    overlayView?.updateLstmLabel("$label : $count")
                    overlayView?.updateFeedback(feedback)
                }
            },
            onDepthUpdate = { state ->       
                runOnUiThread {
                    overlayView?.updateDepthIndicator(state)
                }
            },
            onTransition = {
                featureBuffer.reset()
                smoother.clear()
                framesSinceInference = 0
            }
        )

        smoother = PredictionSmoother()

        setContent {
            GymCoach_2Theme {
                var hasCameraPermission by remember { mutableStateOf(false) }
                val context = LocalContext.current

                val permissionLauncher =
                    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
                        hasCameraPermission = granted
                    }

                LaunchedEffect(Unit) { permissionLauncher.launch(Manifest.permission.CAMERA) }


                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    Box(modifier = Modifier.fillMaxSize().padding(innerPadding)) {
                        if (hasCameraPermission) {
                            // Camera Preview
                            AndroidView(factory = { ctx ->
                                PreviewView(ctx).apply {
                                    layoutParams = android.view.ViewGroup.LayoutParams(
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT
                                    )
                                    startCamera(ctx, this)
                                }
                            }, modifier = Modifier.fillMaxSize())

                            // Pose Overlay
                            AndroidView(factory = { ctx ->
                                overlayView = PoseOverlay(ctx)
                                overlayView!!
                            }, modifier = Modifier.fillMaxSize())

                        } else {
                            Text(
                                text = "Camera permission required",
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }
                }
            }
        }
    }

    @androidx.annotation.OptIn(androidx.camera.core.ExperimentalGetImage::class)
    private fun startCamera(context: Context, previewView: PreviewView) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA


            val imageAnalysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(240, 320))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()


            imageAnalysis.setAnalyzer(poseExecutor) { imageProxy ->

                totalFramesReceived++

                totalFramesProcessed++

                val rotation = imageProxy.imageInfo.rotationDegrees
                val isFront = cameraSelector == CameraSelector.DEFAULT_FRONT_CAMERA
                val width = imageProxy.width
                val height = imageProxy.height

                if (poseHelper == null) {
                    Log.d("FRAME_FLOW", "PoseHelper is null — initializing...")
                    poseHelper = PoseHelper(context) { result ->
                        processAiPipeline(result, isFront, width, height, rotation)
                    }
                }

                poseHelper?.detect(imageProxy, SystemClock.uptimeMillis())
                imageProxy.close()
            }


            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis)
            } catch (e: Exception) { }

        }, ContextCompat.getMainExecutor(context))
    }

    private fun processAiPipeline(
        result: com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult,
        isFront: Boolean,
        width: Int,
        height: Int,
        rotation: Int
    ) {
        try {

            // Update UI
            runOnUiThread {
                overlayView?.setResults(result, isFront, width, height, rotation)
            }

            // Handle no pose
            val now = SystemClock.elapsedRealtime()

            if (result.landmarks().isEmpty()) {
                if (noPoseStartedAt == 0L) {
                    noPoseStartedAt = now
                    Log.d("NO_POSE", "Pose lost — starting grace timer")
                }

                val noPoseDuration = now - noPoseStartedAt

                // Grace period
                if (noPoseDuration < noPoseGraceMs) {
                    return
                }else{
                    exerciseManager.onNoPose()
                    featureBuffer.reset()
                    smoother.clear()
                    framesSinceInference = 0

                    // Grace period expired 
                    Log.d("NO_POSE", "Pose missing for ${noPoseDuration}ms → resetting pipeline")

                    return
                }

            }else {
                lastPoseSeenAt = now
                noPoseStartedAt = 0L
            }


            // Extract 17 features
            val rawFeatures = extractor.extractFrameFeatures(result)
            val rawFeaturesCopy = rawFeatures.copyOf()


            val visibility = FloatArray(33)
            val lmList = result.landmarks().first()

            for (i in lmList.indices) {
                visibility[i] = lmList[i].visibility().orElse(0f)
            }

            // Normalize
            val normalizedFeatures = featureNormalizer.normalize(rawFeatures)

            // Add to FeatureBuffer
            featureBuffer.add(normalizedFeatures)
            framesSinceInference++


            // Person detected but buffer not full yet
            if (!featureBuffer.isFull()) {
                runOnUiThread {
                    overlayView?.updateLstmLabel("Detecting exercise... ${featureBuffer.size()}/${LstmConfig.WINDOW_SIZE}")
                    overlayView?.updateFeedback("Keep going!")
                }

                return
            }

            // Run FSM
            exerciseManager.runFsm(rawFeaturesCopy, visibility)


            if (!featureBuffer.isFull()) return
            if (framesSinceInference < LstmConfig.STRIDE) return
            if (isInferencing) return


            isInferencing = true
            framesSinceInference = 0

            // Run LSTM inference
            inferenceExecutor.execute {

                try {
                    val (predIdx, confidence) = lstmHelper!!.predict(featureBuffer)

                    if (predIdx != -1 && confidence >= LstmConfig.CONF_THRESHOLD) {

                        smoother.addPrediction(predIdx, confidence)

                        val smoothedIdx = smoother.getSmoothedPrediction()

                        if (smoothedIdx != -1) {

                            // Update label
                            exerciseManager.updateLabel(smoothedIdx, confidence)

                        }
                    }

                } catch (e: Exception) {
                   
                } finally {
                    isInferencing = false
                }
            }

        } finally {
            
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        poseHelper?.close()
        lstmHelper = null
        poseExecutor.shutdown()
        inferenceExecutor.shutdown()

    }


}



