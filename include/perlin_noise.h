#pragma once
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "math/vec3.h"


__device__ inline float lerp(float t, float a, float b) {
    return a + t * (b - a);
}

// compute fade curve (smoothstep)
__device__ inline float fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// permutation table 
__constant__ unsigned char p[512] = {
    151,160,137, 91, 90, 15,131, 13,201, 95, 96, 53,194,233, 7,225,140, 36,103, 30, 69,142,
    8, 99, 37,240, 21, 10, 23,190,  6,148,247,120,234, 75,  0, 26,197, 62, 94,252,219,203,
    117, 35, 11, 32, 57,177, 33, 88,237,149, 56, 87,174, 20,125,136,171,168, 68,175, 74,
    165, 71,134,139, 48, 27,166, 77,146,158,231, 83,111,229,122, 60,211,133,230,220,105,
    92, 41, 55, 46,245, 40,244,102,143, 54, 65, 25, 63,161,  1,216, 80, 73,209, 76,132,
    187,208, 89, 18,169,200,196,135,130,116,188,159, 86,164,100,109,198,173,186,  3, 64,
    52,217,226,250,124,123,  5,202, 38,147,118,126,255, 82, 85,212,207,206, 59,227, 47,
    16, 58, 17,182,189, 28, 42, 22, 72, 44,170,106,193, 49, 9,  2,253,115,  7, 97, 24, 29,
    107, 45, 81,145, 34,179, 19,153, 61,154, 50,157,112,185,150, 4,141,114, 39, 51,108,
    127,144, 98,129, 246, 79,152, 67,248,121, 93, 70,113,101,172,167, 12,181, 249, 66,
    155, 222,238,205,242,192, 243, 204,183,104,119, 221,213,239, 14, 43,236,180, 84,214,
    128,199,228,163, 78,178,184, 1,176,223, 31,210,156, 218,162, 232, 235,110,241,191,
    195, 39, 98, 97, 55, 15, 22, 119,138,175, 17,125,142, 20, 78, 62, 53, 11, 24, 87, 85,
    19, 72,183, 29, 30, 48, 64,159,102, 36,252, 10,131, 80, 47, 96, 21, 60, 2,238,211,
    7, 61, 5, 41, 3, 90, 13, 1, 94, 69,112, 59, 18, 54, 34, 46,126,104,111, 45,133,163,
    139, 12, 70, 8,114, 23, 75, 4, 76, 116, 31, 26,124, 91, 110,118, 88, 77, 6, 84, 25,
    108,120, 9, 37, 33, 40,130, 68, 74, 92, 57,122,148,143,141,136,137,132,152,146,162,
    154,151,123,115, 83,161,147,157, 95, 28, 43, 63, 38, 73, 56, 52, 65, 82,107, 86,106,
    100, 81, 71,166,160,182,176,173,156,155,150,140,145,153,171,178,167,169,170,165,158,
    149,164,174,180,186,184,181,179,188,198,193,190,187,192,197,191,195,199,201,196,204,
    210,207,205,200,203,202,209,212,213,208,217,216,215,214,218,221,223,220,219,225,224,
    228,226,229,227,233,235,231,230,232,237,234,236,244,248,245,242,241,240,239,243,249,
    247,251,246,253,250,255,254
};

__device__ float grad(int hash, float x, float y) {
    int h = hash & 15;
    float u = h < 8 ? x : y;
    float v = h < 4 ? y : (h == 12 || h == 14 ? x : 0.0f);
    return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v);
}

// The main 2D Perlin noise function
__device__ float perlin_noise_2d(float x, float y) {
    // Find unit grid cell
    int X = (int)floorf(x) & 255;
    int Y = (int)floorf(y) & 255;

    // Get relative xy in grid cell
    x -= floorf(x);
    y -= floorf(y);

    // Compute fade curves
    float u = fade(x);
    float v = fade(y);

    // Hash coordinates of the 4 grid corners
    int aa = p[p[X] + Y];
    int ab = p[p[X] + Y + 1];
    int ba = p[p[X + 1] + Y];
    int bb = p[p[X + 1] + Y + 1];

    // Add blended results from 4 corners
    float res = lerp(v, lerp(u, grad(aa, x, y),     grad(ba, x - 1.0f, y)),
                        lerp(u, grad(ab, x, y - 1.0f), grad(bb, x - 1.0f, y - 1.0f)));
    
    // Map result to [0, 1] range
    return (res + 1.0f) / 2.0f; 
}

// 3D Perlin noise (CUDA device function)

__device__ float grad3(int hash, float x, float y, float z) {
    // Convert low 4 bits of hash code into 12 gradient directions.
    int h = hash & 15;
    float u = h < 8 ? x : y;
    float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v);
}

__device__ float perlin_noise_3d(float x, float y, float z) {
    // Find unit grid cell containing point and wrap with 255
    int X = (int)floorf(x) & 255;
    int Y = (int)floorf(y) & 255;
    int Z = (int)floorf(z) & 255;

    // Get relative coordinates within grid cell
    x -= floorf(x);
    y -= floorf(y);
    z -= floorf(z);

    // Compute fade curves for each coordinate
    float u = fade(x);
    float v = fade(y);
    float w = fade(z);

    // Hash coordinates of the 8 cube corners
    int A  = p[X] + Y;
    int AA = p[A] + Z;
    int AB = p[A + 1] + Z;
    int B  = p[X + 1] + Y;
    int BA = p[B] + Z;
    int BB = p[B + 1] + Z;

    // Blend contributions from the eight corners
    float res = lerp(w,lerp(v,lerp(u,grad3(p[AA], x, y, z),grad3(p[BA], x - 1.0f, y, z)),
                    lerp(u,grad3(p[AB], x, y - 1.0f, z),grad3(p[BB], x - 1.0f, y - 1.0f, z))),
                lerp(v,lerp(u,grad3(p[AA + 1], x, y, z - 1.0f),grad3(p[BA + 1], x - 1.0f, y, z - 1.0f)),
                    lerp(u,grad3(p[AB + 1], x, y - 1.0f, z - 1.0f),grad3(p[BB + 1], x - 1.0f, y - 1.0f, z - 1.0f))));

    // Map result from [-1,1] to [0,1]
    return (res + 1.0f) * 0.5f;
}
