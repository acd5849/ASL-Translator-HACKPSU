#ifndef PROCESSOR_H
#define PROCESSOR_H

#include <stdint.h>
#include "camera.h"

// Grayscale frame structure
typedef struct {
    uint8_t* data;      // Grayscale pixel data
    int width;
    int height;
    size_t data_size;
} GrayFrame;

// Bounding box for detected hand
typedef struct {
    int x;              // Top-left x coordinate
    int y;              // Top-left y coordinate
    int width;          // Box width
    int height;         // Box height
    int valid;          // 1 if hand detected, 0 otherwise
} BoundingBox;

// Hand detection result
typedef struct {
    BoundingBox box;
    float confidence;   // 0.0 to 1.0
} HandDetection;

// Image processing functions

// Convert RGB frame to grayscale
GrayFrame* frame_to_grayscale(Frame* frame);

// Free grayscale frame
void gray_frame_free(GrayFrame* gray);

// Detect skin color regions (simple hand detection)
uint8_t* detect_skin(Frame* frame);

// Find largest contour/region (hand bounding box)
HandDetection find_hand_region(uint8_t* mask, int width, int height);

// Draw bounding box on frame
void draw_bounding_box(Frame* frame, BoundingBox box, uint8_t r, uint8_t g, uint8_t b);

// Draw text on frame
void draw_text(Frame* frame, const char* text, int x, int y);

// Extract hand region from frame
Frame* extract_roi(Frame* frame, BoundingBox box);

#endif // PROCESSOR_H
