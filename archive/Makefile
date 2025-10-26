# Compiler
CC = clang
OBJC = clang

# Flags
CFLAGS = -Wall -Wextra -std=c11
OBJCFLAGS = -Wall -Wextra -fobjc-arc
FRAMEWORKS = -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework Foundation

# SDL2 flags
SDL_CFLAGS = $(shell sdl2-config --cflags)
SDL_LIBS = $(shell sdl2-config --libs)

# Math library
LIBS = -lm

# Directories
SRC_DIR = src
BUILD_DIR = build
INCLUDE_DIR = include

# Files
TARGET = $(BUILD_DIR)/sign_detector
C_SOURCES = $(SRC_DIR)/main.c $(SRC_DIR)/display.c $(SRC_DIR)/processor.c
OBJC_SOURCES = $(SRC_DIR)/camera.m
C_OBJECTS = $(BUILD_DIR)/main.o $(BUILD_DIR)/display.o $(BUILD_DIR)/processor.o
OBJC_OBJECTS = $(BUILD_DIR)/camera.o

# Default target
all: $(BUILD_DIR) $(TARGET)

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Compile C files
$(BUILD_DIR)/main.o: $(SRC_DIR)/main.c
	$(CC) $(CFLAGS) $(SDL_CFLAGS) -I$(INCLUDE_DIR) -c $< -o $@

$(BUILD_DIR)/display.o: $(SRC_DIR)/display.c
	$(CC) $(CFLAGS) $(SDL_CFLAGS) -I$(INCLUDE_DIR) -c $< -o $@

$(BUILD_DIR)/processor.o: $(SRC_DIR)/processor.c
	$(CC) $(CFLAGS) -I$(INCLUDE_DIR) -c $< -o $@

# Compile Objective-C files
$(BUILD_DIR)/camera.o: $(SRC_DIR)/camera.m
	$(OBJC) $(OBJCFLAGS) -I$(INCLUDE_DIR) -c $< -o $@

# Link executable
$(TARGET): $(C_OBJECTS) $(OBJC_OBJECTS)
	$(OBJC) $(OBJCFLAGS) $^ $(FRAMEWORKS) $(SDL_LIBS) $(LIBS) -o $@

# Run
run: all
	./$(TARGET)

# Clean
clean:
	rm -rf $(BUILD_DIR)

# Phony targets
.PHONY: all clean run
