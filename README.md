# Real-time ray-marched blackhole simulation

Gravitational lensing is implemented using geodesic equations in Schwarzschild metric.
GPU accelerated ray marching using CUDA C++
Accretion disk is rendered using volumetric rendering (Work in Progress because there are so many things to learn here!)


![Screenshot 1](./assets/readme/screenshot_2025-10-30_13-29-47.png)
![Screenshot 2](./assets/readme/screenshot_2025-10-30_13-30-05.png)
![Screenshot 3](./assets/readme/screenshot_2025-10-30_13-30-50.png)

[![Black Hole Simulation Demo](https://img.youtube.com/vi/HplpgIAp3jM/maxresdefault.jpg)](https://youtube.com/shorts/HplpgIAp3jM)
## Usage
You will need CUDA, Microsoft Visual Studio, and OpenGL installed. Details coming soon.
### How to run
```Makefile
make clean
make run-main
```

## Controls
WASD to move, mouse to look around, Z and X to go Up and Down.

## Motivations and sources
- [Kavan's youtube video] (https://youtu.be/8-B6ryuBkCM?si=Bkx2ZeBRppJHLQbn)
- [Rantonel's blog] (https://rantonels.github.io/starless/)
- Some github projects :
    - [sirxemic/Interstellar] (https://github.com/sirxemic/Interstellar/)
    - [rossning92/Blackhole] (https://github.com/rossning92/Blackhole)
    - [oseiskar/black-hole] (https://github.com/oseiskar/black-hole)
- [ScratchPixel Volumetric rendering] (https://www.scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/ray-marching-get-it-right.html)


# Journey (to be properly written later)
- solving the geodesic equation in Schwarzschild metric
- theta = 90 degrees
- 2D
- skybox
- accretion disk jagged edge
- volumetric rendering
- smoothing functions
- perlin noise loop in accretion disk
- russian roulette

# Things to implement (or learn)
- lerp between three colors for accretion disk emission
- solve onion rings (discrete layer banding)
    - jittering (https://www.scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/ray-marching-get-it-right.html)
    did `dh * 2.0f * curand_uniform(&localState)` instead of `dh` in RK4 but this is a hack rather than a clean solution. rk4 assumes uniform step sizes.
    - blue noise and then STBN (Ravi Ramamoorthi) (https://developer.nvidia.com/blog/rendering-in-real-time-with-spatiotemporal-blue-noise-textures-part-1/?utm_source=chatgpt.com)