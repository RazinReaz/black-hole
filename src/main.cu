#include <stdio.h>

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <curand_kernel.h>

#include <iostream>
#include <ctime>
#include <vector>


// for taking screenshots
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"


#define DEBUG 1

#include "shader.h"
#include "math/vec3.h"
#include "math/defines.h"
#include "ray-tracer/ray.h"
#include "ray-tracer/camera.h"
#include "utils/cuda_utils.h"
#include "config.h"
#include "black_hole.h"
#include "perlin_noise.h"


// Camera parameters
const vec3  cam_position = vec3(0, 0, 20);
const vec3  cam_up = vec3(0, 1, 0);
const float cam_yaw = -90.0f;
const float cam_pitch = 0.0f;
const float cam_fov = 45.0f;
const float cam_near = 0.1f;
const float cam_far = 100.0f;
Camera camera(cam_position, cam_up, cam_yaw, cam_pitch, cam_fov, cam_near, cam_far, Config::ASPECT);
float widthMultiplier = Config::INV_WIDTH * camera.fullwidth;
float heightMultiplier = Config::INV_HEIGHT * camera.fullheight;

Blackhole blackhole(0.7f);
float t = 0.0f;
const unsigned long SEED = 123;

void framebuffer_size_callback(GLFWwindow *window, int width, int height);
void mouse_callback(GLFWwindow* window, double xposIn, double yposIn);
void processInput(GLFWwindow *window);
void takeScreenshot(GLFWwindow *window, const std::string &filename);

const char *vertexShaderPath = "assets/shaders/cuda/vert.vs";
const char *fragmentShaderPath = "assets/shaders/cuda/frag.fs";
const char *skyboxPath = "assets/skybox/space.jpg";


// CUDA/OpenGL texture object for sky
cudaTextureObject_t skyTex = 0;
cudaArray_t skyCudaArray = nullptr; // keep for cleanup


__global__ void initialize_rng(curandState_t* states, unsigned long seed, int total) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= total) return;
    curand_init(seed, idx, 0, &states[idx]);
}

__global__
void render(
    uchar4 *ptr, 
    const int width, const int height, 
    const float wMult, const float hMult, 
    const float dh,
    Camera camera, 
    Blackhole blackhole,
    bool useGeodesic,
    float time,
    cudaTextureObject_t skyTex,
    curandState_t* states
) 
{
	int pixelx = threadIdx.x + blockIdx.x * blockDim.x;
	int pixely = threadIdx.y + blockIdx.y * blockDim.y;
    if (pixelx >= width || pixely >= height) return;
	int offset = pixelx + pixely * width;
    
    curandState_t localState = states[offset];
    float imagePlaneU = (float)pixelx * wMult;
    float imagePlaneV = (float)pixely * hMult;
    vec3 color = vec3(0.0f, 0.0f, 0.0f);
    vec3 rayOrigin = camera.position, p0 = rayOrigin, p1;

    vec3 rayDest = camera.bottomleft + imagePlaneU * camera.right + imagePlaneV * camera.up;
    vec3 norm_dir = (rayDest - rayOrigin);
    norm_dir.normalize_self();

    vec3 u = camera.position.normalize(); // cam - blackhole actually but our blackhole is at the origin
    vec3 w = u.cross(norm_dir).normalize();
    vec3 v = w.cross(u).normalize();
    Ray ray(rayOrigin, norm_dir, u, v);
    float transmittance = 1.0f;

    for (int i = 0; i < Simulation::MAX_STEPS; i++) {
        p0 = ray.w_position;
        // Toggle between geodesic (with gravitational lensing) and cartesian (straight line)
        if (useGeodesic) {ray.step_rk4(dh, blackhole.radius, u, v); } 
        else { ray.step_cartesian(norm_dir, dh); }
        
        if (ray.r <= blackhole.radius) {
            transmittance = 0.0f;
            break;
        }
        p1 = ray.w_position;


        // check if hit with accretion disk volume (toroidal prism)

        // -------crossed------   ---------entered/exited volume------------   ------------entered/exited volume-------------
        if ((p0.y * p1.y < 0) || (fabsf(p0.y) < blackhole.disk_height * 0.5f) || (fabsf(p1.y) < blackhole.disk_height * 0.5f)) {
            
            float r0 = sqrtf(p0.x * p0.x + p0.z * p0.z);
            float r1 = sqrtf(p1.x * p1.x + p1.z * p1.z);
            
            if (fmaxf(r0, r1) > blackhole.accr_r1 && fminf(r0, r1) < blackhole.accr_r2) {
                // volumetric rendering start
                vec3 dir = (p1 - p0);
                float step_size = 0.1f;
                for (float t = 0.0f; t<=1.0f; t += step_size) {
                    vec3 pos = p0 + t * dir;
                    float r = sqrtf(pos.x * pos.x + pos.z * pos.z);
                    float angular_velocity = 1.0f / powf(r, 1.5f);
                    // Swirling accretion disk
                    float phi = atan2f(pos.z, pos.x) + angular_velocity * time * 5.0f;
                    float noise = perlin_noise_3d(r * cosf(phi) + blackhole.accr_r2, pos.y + blackhole.disk_height, r * sinf(phi) + blackhole.accr_r2); // offsetting to keep coordinates positive
                    float density = blackhole.disk_density(pos.y, r) * noise;
                    vec3 emission = blackhole.disk_emission(r);
                    color += emission * density * transmittance * step_size;
                    transmittance *= expf(-density * blackhole.absorption * step_size);
                    
                    /* russian roulette */
                    if (transmittance < 1e-3f) {
                        float continue_prob = 0.5f;
                        if (curand_uniform(&localState) > continue_prob) {
                            transmittance = 0.0f;
                            break;
                        }
                        transmittance /= continue_prob;
                    }
                }
            }
        }
    }
    // Skybox
    if (transmittance > 0.0f) {
        vec3 ray_dir = (p1 - p0).normalize();
        float phi = acosf(fmaxf(-1.0f, fminf(1.0f, ray_dir.y)));
        float theta = atan2f(ray_dir.z, ray_dir.x);
        float texu = (theta + PI) / (2.0f * PI);
        float texv = phi / PI;
        float4 skyColor = tex2D<float4>(skyTex, texu, texv);
        color += vec3(skyColor.x, skyColor.y, skyColor.z);
    }


    ptr[offset] = make_uchar4(
        fminf(255.0f, color.r * 255.0f), 
        fminf(255.0f, color.g * 255.0f),
        fminf(255.0f, color.b * 255.0f),
        255.0f
    );
}



int main() {
    if (!glfwInit())
    {
        std::cerr << "Failed to initialize GLFW\n";
        return -1;
    }
    GLFWwindow *window = glfwCreateWindow(Config::WIDTH, Config::HEIGHT, "Black Hole", NULL, NULL);
    if (!window)
    {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return -1;
    }

    // Set window position (x, y) in screen coordinates from top-left corner of screen
    glfwSetWindowPos(window, Config::WINDOW_POS_X, Config::WINDOW_POS_Y);

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); // Use core OpenGL 3+
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwMakeContextCurrent(window);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cerr << "Failed to initialize GLAD\n";
        return -1;
    }

    Shader shader(vertexShaderPath, fragmentShaderPath);

    GLuint vao;
    GLuint pbo;
    GLuint texture;
    cudaGraphicsResource* cuda_resource;

    // init VAO
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    // Pixel buffer object for shared resource with CUDA
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, Config::WIDTH * Config::HEIGHT * sizeof(uchar4), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    CUDA_CHECK(cudaSetDevice(0));

    cudaGraphicsGLRegisterBuffer(&cuda_resource, pbo, cudaGraphicsMapFlagsWriteDiscard); // using this flag because we only need to write, not read the previous stuff

    // Texture for fullscreen quad
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, Config::WIDTH, Config::HEIGHT, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST); 

    // === Load skybox HDR texture and create CUDA texture object ===
    int texWidth, texHeight, texChannels;
    // float* imageData = stbi_loadf(skyboxPath, &texWidth, &texHeight, &texChannels, 0);
    unsigned char* imageData = stbi_load(skyboxPath, &texWidth, &texHeight, &texChannels, 0);
    if (!imageData) {
        std::cerr << "Failed to load skybox HDR texture\n";
    } else {
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
        cudaArray_t cudaArray = nullptr;
        CUDA_CHECK(cudaMallocArray(&cudaArray, &channelDesc, texWidth, texHeight));
        skyCudaArray = cudaArray;

        std::vector<float4> hostData(texWidth * texHeight);
        for (int i = 0; i < texWidth * texHeight; ++i) {
            hostData[i] = make_float4(
                imageData[i * texChannels + 0] / 255.0f,
                imageData[i * texChannels + 1] / 255.0f,
                imageData[i * texChannels + 2] / 255.0f,
                1.0f
            );
        }
        cudaMemcpy2DToArray(cudaArray, 0, 0,
                            hostData.data(),
                            texWidth * sizeof(float4),
                            texWidth * sizeof(float4),
                            texHeight,
                            cudaMemcpyHostToDevice);

        struct cudaResourceDesc resDesc = {};
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = cudaArray;

        struct cudaTextureDesc texDesc = {};
        texDesc.addressMode[0] = cudaAddressModeWrap;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.filterMode = cudaFilterModeLinear;
        texDesc.readMode = cudaReadModeElementType;
        texDesc.normalizedCoords = 1;

        CUDA_CHECK(cudaCreateTextureObject(&skyTex, &resDesc, &texDesc, nullptr));

        // stbi_image_free(hdrData);
        stbi_image_free(imageData);
        std::cout << "Loaded skybox texture (" << texWidth << "x" << texHeight << ")\n";
    }

    shader.use();
    shader.setInt("tex", 0);

    blackhole.print();
    curandState_t *d_states; //declare the states array
    CUDA_CHECK(cudaMalloc(&d_states, Config::WIDTH * Config::HEIGHT * sizeof(curandState_t))); 
    initialize_rng<<<(Config::WIDTH * Config::HEIGHT + 255) / 256, 256>>>(d_states, SEED, Config::WIDTH * Config::HEIGHT);


    while (!glfwWindowShouldClose(window)) {
        float currentFrame = (float)glfwGetTime();
        g_state.deltaTime = currentFrame - g_state.lastFrame;
        g_state.lastFrame = currentFrame;
        t += g_state.deltaTime;

        uchar4* device_pointer;
        size_t size;
        cudaGraphicsMapResources(1, &cuda_resource, NULL);        
        cudaGraphicsResourceGetMappedPointer((void**)&device_pointer, &size, cuda_resource);
        
        dim3 blocksPerGrid((Config::WIDTH + 15)/16, (Config::HEIGHT + 15)/16);
        dim3 threadsPerBlock(16, 16);

            render<<<blocksPerGrid, threadsPerBlock>>>(device_pointer, 
                Config::WIDTH, Config::HEIGHT, 
                widthMultiplier, heightMultiplier,
                Simulation::dh,
                camera, blackhole,
                g_state.useGeodesic, t,
                skyTex, 
                d_states
            );

        cudaDeviceSynchronize();
        cudaGraphicsUnmapResources(1, &cuda_resource, NULL);


        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, Config::WIDTH, Config::HEIGHT, GL_RGBA, GL_UNSIGNED_BYTE, 0);

        glClear(GL_COLOR_BUFFER_BIT);
        
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        
        processInput(window);
        glfwSwapBuffers(window);     // Swap double buffer
        glfwPollEvents();            // Handle input events
    }
    takeScreenshot(window, "./logs");

    if (skyTex) {
        cudaDestroyTextureObject(skyTex);
        skyTex = 0;
    }
    if (skyCudaArray) {
        cudaFreeArray(skyCudaArray);
        skyCudaArray = nullptr;
    }
    shader.del();
    cudaGraphicsUnregisterResource(cuda_resource);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &texture);
    glfwDestroyWindow(window); //! order of operation correct?
    glfwTerminate();
        
    return 0;
}


void processInput(GLFWwindow *window)
{
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS){
        glfwSetWindowShouldClose(window, true);
    }
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS){
        camera.handleKeyboardInput(FORWARD, g_state.deltaTime);
    }
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS){
        camera.handleKeyboardInput(BACKWARD, g_state.deltaTime);
    }
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS){
        camera.handleKeyboardInput(LEFT, g_state.deltaTime);
    }
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS){
        camera.handleKeyboardInput(RIGHT, g_state.deltaTime);
    }
    if (glfwGetKey(window, GLFW_KEY_Z) == GLFW_PRESS){
        camera.handleKeyboardInput(DOWN, g_state.deltaTime);
    }
    if (glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS){
        camera.handleKeyboardInput(UP, g_state.deltaTime);
    }   
    if (glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS && !g_state.screenshotTaken) {
        takeScreenshot(window, "./assets/screenshots");
        g_state.screenshotTaken = true;
    }
    if (glfwGetKey(window, GLFW_KEY_P) == GLFW_RELEASE) {
        g_state.screenshotTaken = false;
    }
    
    // Toggle rendering mode with M key
    if (glfwGetKey(window, GLFW_KEY_M) == GLFW_PRESS && !g_state.modeTogglePressed) {
        g_state.useGeodesic = !g_state.useGeodesic;
        g_state.modeTogglePressed = true;
        std::cout << "Rendering mode: " << (g_state.useGeodesic ? "GEODESIC (with gravitational lensing)" : "CARTESIAN (straight line)") << std::endl;
    }
    if (glfwGetKey(window, GLFW_KEY_M) == GLFW_RELEASE) {
        g_state.modeTogglePressed = false;
    }
}

void framebuffer_size_callback(GLFWwindow *window, int width, int height)
{
    // make sure the viewport matches the new window dimensions; note that width and
    // height will be significantly larger than specified on retina displays.
    glViewport(0, 0, width, height);
}

// Process mouse movement
void mouse_callback(GLFWwindow* window, double xposIn, double yposIn)
{
    float xpos = static_cast<float>(xposIn);
    float ypos = static_cast<float>(yposIn);

    if (g_state.firstMouse)
    {
        g_state.lastX = xpos;
        g_state.lastY = ypos;
        g_state.firstMouse = false;
    }

    float xoffset = xpos - g_state.lastX;
    float yoffset = g_state.lastY - ypos; // reversed since y-coordinates go from bottom to top
    g_state.lastX = xpos;
    g_state.lastY = ypos;

    camera.handleMouseMovement(xoffset, yoffset);
}

void takeScreenshot(GLFWwindow *window, const std::string &folderPath)
{
    int width, height;
    glfwGetFramebufferSize(window, &width, &height);

    std::vector<unsigned char> pixels(3 * width * height);

    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

    // Flip vertically
    for (int j = 0; j < height / 2; ++j)
    {
        for (int i = 0; i < width * 3; ++i)
        {
            std::swap(pixels[j * width * 3 + i], pixels[(height - 1 - j) * width * 3 + i]);
        }
    }
    // Generate timestamp for filename
    std::time_t now = std::time(nullptr);
    std::tm localTime;
#ifdef _WIN32
    localtime_s(&localTime, &now);
#else
    localtime_r(&now, &localTime);
#endif

    char buffer[64];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d_%H-%M-%S", &localTime);
    std::string filePath = folderPath + "/screenshot_" + buffer + ".png";
    // Save PNG
    stbi_write_png(filePath.c_str(), width, height, 3, pixels.data(), width * 3);
    std::cout << "Screenshot saved to: " << filePath << std::endl;
}