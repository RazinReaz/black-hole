#pragma once

#include "config.h"
#include <iostream>
#include "math/vec3.h"
#include "perlin_noise.h"
#include "utils/smoothing_functions.h"


class Blackhole {
    /* blachole will always be positioned at the origin */
private:
public:
    float mass;
    float radius;
    float accr_r1;
    float accr_r2;

    const float disk_height = 0.2f;
    const float falloff_power = 2.0f;
    const float absorption = 1.0f;

    __host__ __device__ Blackhole(const float &mass);
    __device__ float disk_density(const float &intersect_y, const float &r) const;
    __device__ vec3 disk_emission(const float &r) const;
    __host__ void print() const;
};

__host__ __device__
Blackhole::Blackhole(const float &mass)
    : mass(mass)
{
    radius = 2 * mass * Physics::G / (Physics::c * Physics::c);
    accr_r1 = radius * 3.0f;
    accr_r2 = radius * 8.0f;
}

__device__ float Blackhole::disk_density(const float &intersect_y, const float &r) const {
    float m = (r - accr_r1) / (accr_r2 - accr_r1);
    float density = 1.0f;
    density *= fmaxf(0.0f, 1.0f - m); 
    // density *= powf(1.0f - fabsf(intersect_y) / disk_height, falloff_power);
    density *= smoothstep(accr_r1, accr_r1 * 1.2f, r);
    // density *= 1.0f / powf(r, 1.5f);
    // density *= 2.0f;
    // density *= 1.0f - smootherstep(0.3f * accr_r2, accr_r2, r);
    return density;
}

__device__ vec3 Blackhole::disk_emission(const float &r) const {
    float m = (r - accr_r1) / (accr_r2 - accr_r1);
    return lerp(vec3(1.0f, 1.0f, 1.0f), vec3(1.0f, 0.7f, 0.4f), m);
    // return vec3(1.0f, 1.0f, 1.0f);
}

__host__ 
void Blackhole::print() const {
    std::cout << "Blackhole(mass: " << mass << ", radius: " << radius << ", accr_r1: " << accr_r1 << ", accr_r2: " << accr_r2 << ")" << std::endl;
}
