#ifndef CONFIG_H
#define CONFIG_H

// ============================================================================
// Physical Constants
// ============================================================================
namespace Physics {
    constexpr float c = 1.0f;  // Speed of light
    constexpr float G = 1.0f;  // Gravitational constant
}

// ============================================================================
// Window/Rendering Configuration
// ============================================================================
namespace Config {
    constexpr int WIDTH = 512; // 512, 1024, 2048, 4096
    constexpr int HEIGHT = 512;
    constexpr float ASPECT = WIDTH * 1.0f / HEIGHT;
    constexpr float INV_WIDTH = 1.0f / WIDTH;
    constexpr float INV_HEIGHT = 1.0f / HEIGHT;
    constexpr int TOTAL_PIXELS = WIDTH * HEIGHT;
    
    // Window position on screen (x, y from top-left corner)
    constexpr int WINDOW_POS_X = 100;
    constexpr int WINDOW_POS_Y = 100;
}

// ============================================================================
// Simulation Parameters
// ============================================================================
// #define SIMULATION_MAX_STEPS 500
// #define SIMULATION_DH 0.1f
// #define SIMULATION_VOLUMETRIC_STEP_SIZE 0.1f // 10 steps inside the volume

namespace Simulation {
    constexpr int MAX_STEPS = 1000;
    constexpr float dh = 0.05f;
    // constexpr float VOLUMETRIC_STEP_SIZE = SIMULATION_VOLUMETRIC_STEP_SIZE;
}

// ============================================================================
// Runtime State (mutable variables)
// ============================================================================
struct RuntimeState {
    // Timing
    float deltaTime = 0.0f;
    float lastFrame = 0.0f;
    
    // Mouse state
    float lastX = Config::WIDTH / 2.0f;
    float lastY = Config::HEIGHT / 2.0f;
    bool firstMouse = true;
    
    // Screenshot state
    bool screenshotTaken = false;
    
    // Rendering mode
    bool useGeodesic = true;  // true = geodesic (step_rk4), false = cartesian (straight line)
    bool modeTogglePressed = false;  // for debouncing
};

// Global runtime state instance
RuntimeState g_state;

#endif // CONFIG_H



