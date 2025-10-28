#pragma once

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "math/vec3.h"
#include <cfloat> 

__host__ __device__ float smoothstep(const float start, const float end, const float value) {
    float t = fminf(fmaxf((value - start) / (end - start), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__host__ __device__ float smootherstep(const float start, const float end, const float value) {
    float t = fminf(fmaxf((value - start) / (end - start), 0.0f), 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__host__ __device__ vec3 lerp(const vec3 &a, const vec3 &b, const float &t) {
    return a + t * (b - a);
}