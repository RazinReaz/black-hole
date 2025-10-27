#pragma once

#include "math/vec3.h"
#include <ostream>
#include <cfloat> // for FLT_MAX
#include <cuda_runtime.h>
#include "black_hole.h"

__host__ __device__ void cartesian_to_spherical(const float &x, const float &y, const float &z, float &r, float &theta, float &phi) {
    r = sqrtf(x * x + y * y + z * z);
    if (r < 1e-10f) {
        theta = 0.0f;
        phi = 0.0f;
    } else {
        theta = acosf(fminf(fmaxf(z / r, -1.0f), 1.0f));  // Clamp to avoid numerical errors
        phi = atan2f(y, x);
    }
}

__host__ __device__ void spherical_to_cartesian(const float &r, const float &theta, const float &phi, float &x, float &y, float &z) {
    x = r * sinf(theta) * cosf(phi);
    y = r * sinf(theta) * sinf(phi);
    z = r * cosf(theta);
}


typedef struct geodesic_payload {
    float dr, dphi;
    float d2r, d2phi;
} geodesic_payload;


__host__ __device__ __forceinline__ geodesic_payload geodesic(
    const float &r, 
    const float &phi, 
    const float &dr, 
    const float &dphi, 
    const float &L,     
    const float &r_s
) {
    geodesic_payload out = {0.0f, 0.0f, 0.0f, 0.0f};
    
    //caching the inverses
    float inv_r = 1.0f / r;
    float inv_r2 = inv_r * inv_r;
    float inv_r4 = inv_r2 * inv_r2;

    out.d2phi = -2.0f * inv_r * dr * dphi;
    out.d2r = (r - (1.5f * r_s)) * L * L * inv_r4; 
    out.dr = dr;
    out.dphi = dphi;

    return out;
}


class Ray {
private:
public:
    __host__ __device__ Ray(const vec3 &origin, const vec3& norm_dir, const vec3 &u, const vec3 &v);
    __host__ __device__ void step_rk4(const float &dh, const float &r_s, const vec3 &u, const vec3 &v);
    __host__ __device__ void step_cartesian(const vec3 &dir, const float &dh);
    
private:
public:
    vec3 w_position;
    float r, phi; // theta is always 90 degrees
    float dr, dphi; 
    float E, L;
};

__host__ __device__
Ray::Ray(const vec3 &orig, const vec3 &norm_dir, const vec3 &u, const vec3 &v)
    : w_position(orig)
{
    r = w_position.length();
    phi = 0;
    dr = norm_dir.dot(u);
    dphi = norm_dir.dot(v) / r;
    E = 1; // since we don't want to calculate proper time or redshift since we are not in the frame of the blackhole
    L = w_position.cross(norm_dir).length();
}


__host__ __device__
void Ray::step_rk4(const float &dh, const float &r_s, const vec3 &u, const vec3 &v) {
    float _r = r, _phi = phi, _dr = dr, _dphi = dphi, _L = L;

    geodesic_payload k1 = geodesic(_r, _phi, _dr, _dphi, _L, r_s);
    _r = r + k1.dr * dh/2.0f;
    _phi = phi + k1.dphi * dh/2.0f;
    _dr = dr + k1.d2r * dh/2.0f;
    _dphi = dphi + k1.d2phi * dh/2.0f;

    geodesic_payload k2 = geodesic(_r, _phi, _dr, _dphi, _L, r_s);
    _r = r + k2.dr * dh/2.0f;
    _phi = phi + k2.dphi * dh/2.0f;
    _dr = dr + k2.d2r * dh/2.0f;
    _dphi = dphi + k2.d2phi * dh/2.0f;

    geodesic_payload k3 = geodesic(_r, _phi, _dr, _dphi, _L, r_s);
    _r = r + k3.dr * dh;
    _phi = phi + k3.dphi * dh;
    _dr = dr + k3.d2r * dh;
    _dphi = dphi + k3.d2phi * dh;

    geodesic_payload k4 = geodesic(_r, _phi, _dr, _dphi, _L, r_s);


    r    += dh/6.0f * (k1.dr    + 2.0f * k2.dr    + 2.0f * k3.dr    + k4.dr);
    phi  += dh/6.0f * (k1.dphi  + 2.0f * k2.dphi  + 2.0f * k3.dphi  + k4.dphi);
    dr   += dh/6.0f * (k1.d2r   + 2.0f * k2.d2r   + 2.0f * k3.d2r   + k4.d2r);
    dphi += dh/6.0f * (k1.d2phi + 2.0f * k2.d2phi + 2.0f * k3.d2phi + k4.d2phi);

    // calculate world coordinates
    w_position = r * (cosf(phi) * u + sinf(phi) * v);
}


__host__ __device__
void Ray::step_cartesian(const vec3 &dir, const float &dh) {
    w_position += dir * dh;
    r = w_position.length();
}



