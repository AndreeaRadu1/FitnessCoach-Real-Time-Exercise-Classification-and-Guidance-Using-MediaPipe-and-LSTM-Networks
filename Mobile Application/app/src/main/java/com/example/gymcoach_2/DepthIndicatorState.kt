package com.example.gymcoach_2

data class DepthIndicatorState(
    val exercise: String,
    val currentAngle: Float,
    val targetMin: Float,
    val targetMax: Float,
    val tooDeepThreshold: Float,
    val phase: String,
    val nextLeg: String = "",      
    val lastLeg: String = "",    
    val vupPhase: String = ""    
)