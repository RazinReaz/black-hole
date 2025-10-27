
CXX = cl
CXX_FLAGS = /std:c++17 /EHsc /W3 /I./src /Idependencies/include /Iinclude /MD 
GL_LIBS_LINUX = -lglfw -lGL -ldl
GL_LIBS_WINDOWS = -Ldependencies/lib -lglfw3 -lopengl32 -lgdi32 -luser32 -lkernel32 -lshell32 -lcomdlg32 -ladvapi32 -lwinmm -lws2_32

GL_LIBS = $(GL_LIBS_WINDOWS)

CUDA = nvcc
CUDA_FLAGS = -arch=sm_61 -I./src -Iinclude -Idependencies/include --expt-relaxed-constexpr -Xcompiler="/W3 /EHsc /MD"
CUDA_LIBS = -lcuda -lcudart

# Build output directory for object files
OBJDIR = obj
# CUDA_OBJDIR = $(OBJDIR)/cuda
BINDIR = bin

# sources
CPP_SRC = src/opengl/shader.cpp \
		src/opengl/VAO.cpp \
		src/opengl/VBO.cpp \
		src/opengl/EBO.cpp \


GLAD_SRC = src/glad.c

CPP_OBJ = $(CPP_SRC:src/%.cpp=$(OBJDIR)/%.obj)
GLAD_OBJ = $(GLAD_SRC:src/%.c=$(OBJDIR)/%.obj)


# Ensure the bin directory exists (Windows compatible)
$(BINDIR):
	@if not exist "$(BINDIR)" mkdir "$(BINDIR)"

all: $(BINDIR) $(TARGETS)

# to build the target, we need all object files, but we dont have them yet!
# compile the object files using the %.c:%.cpp rule
# now that they are built, use them (%^) to create the final target ($@)


# @mkdir -p $(dir $@)
$(OBJDIR)/%.obj : src/%.cpp
	@if not exist "$(dir $@)" mkdir "$(dir $@)"
	$(CXX) $(CXX_FLAGS) /c $< /Fo$@

# # Rule for CUDA files
# $(CUDA_OBJDIR)/%.obj : src/%.cu
# 	@if not exist "$(dir $@)" mkdir "$(dir $@)"
# 	$(CUDA) $(CUDA_FLAGS) -c $< -o $@

# just for glad.c since it's a c file
# @mkdir -p $(dir $@)
$(OBJDIR)/%.obj : %.c
	@if not exist "$(dir $@)" mkdir "$(dir $@)"
	$(CXX) $(CXX_FLAGS) /c $< /Fo$@




$(BINDIR)/main.run: src/main.cu $(CPP_OBJ)
	$(CUDA) -o $@ $^ $(GLAD_SRC) $(CUDA_FLAGS) $(CUDA_LIBS) $(GL_LIBS)


run-%: $(BINDIR)/%.run
	@echo "Running CUDA $<..."
	@./$<

# Convenience run target for main
run-main: $(BINDIR)/main.run
	@echo "Running CUDA $<..."
	@./$<


# rm -f $(BINDIR)/* $(OBJDIR)/*.o
clean:
	@if exist $(BINDIR) (for /R $(BINDIR) %%f in (*.run) do del "%%f")
	@if exist $(OBJDIR) (for /R $(OBJDIR) %%f in (*.obj) do del "%%f")