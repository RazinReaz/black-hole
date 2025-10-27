#pragma once

#include "config.h"
#include <iostream>

class Blackhole {
    /* blachole will always be positioned at the origin */
private:
public:
    float mass;
    float radius;
    float accr_r1;
    float accr_r2;
    __host__ __device__ Blackhole(const float &mass);
    __host__ void print() const;
};

__host__ __device__
Blackhole::Blackhole(const float &mass)
    : mass(mass)
{
    radius = 2 * mass * Physics::G / (Physics::c * Physics::c);
    accr_r1 = radius * 3.0f;
    accr_r2 = radius * 5.0f;
}

__host__ 
void Blackhole::print() const {
    std::cout << "Blackhole(mass: " << mass << ", radius: " << radius << ", accr_r1: " << accr_r1 << ", accr_r2: " << accr_r2 << ")" << std::endl;
}
