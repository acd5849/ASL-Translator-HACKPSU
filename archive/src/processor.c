#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/processor.h"

// Convert RGB to Grayscale using luminosity method
GrayFrame* frame_to_grayscale(Frame* frame) {
    if (!frame || !frame->data) {
        return NULL;
    }
    
    GrayFrame* gray = (GrayFrame*)malloc(sizeof(GrayFrame));
    gray->width = frame->width;
    gray->height = frame->height;
    gray->data_size = frame->width * frame->height;
    gray->data = (uint8_t*)malloc(gray->data_size);
    
    // Convert RGB to grayscale: Y = 0.299*R + 0.587*G + 0.114*B
    for (int i = 0; i < frame->width * frame->height; i++) {
        uint8_t r = frame->data[i * 3 + 0];
        uint8_t g = frame->data[i * 3 + 1];
        uint8_t b = frame->data[i * 3 + 2];
        
        gray->data[i] = (uint8_t)(0.299 * r + 0.587 * g + 0.114 * b);
    }
    
    return gray;
}

void gray_frame_free(GrayFrame* gray) {
    if (gray) {
        if (gray->data) {
            free(gray->data);
        }
        free(gray);
    }
}

// Simple skin detection in RGB color space
uint8_t* detect_skin(Frame* frame) {
    if (!frame || !frame->data) {
        return NULL;
    }
    
    int size = frame->width * frame->height;
    uint8_t* mask = (uint8_t*)calloc(size, sizeof(uint8_t));
    
    // Skin detection rules in RGB
    // These thresholds work for various skin tones
    for (int i = 0; i < size; i++) {
        uint8_t r = frame->data[i * 3 + 0];
        uint8_t g = frame->data[i * 3 + 1];
        uint8_t b = frame->data[i * 3 + 2];
        
        // Rule 1: R > G > B
        // Rule 2: R > 95, G > 40, B > 20
        // Rule 3: max(R,G,B) - min(R,G,B) > 15
        // Rule 4: |R-G| > 15
        
        int max_rgb = r > g ? (r > b ? r : b) : (g > b ? g : b);
        int min_rgb = r < g ? (r < b ? r : b) : (g < b ? g : b);
        
        if (r > 95 && g > 40 && b > 20 &&
            max_rgb - min_rgb > 15 &&
            abs(r - g) > 15 &&
            r > g && g > b) {
            mask[i] = 255;  // White = skin detected
        }
    }
    
    return mask;
}

// Find the largest connected region (simplified blob detection)
HandDetection find_hand_region(uint8_t* mask, int width, int height) {
    HandDetection result = {0};
    result.box.valid = 0;
    result.confidence = 0.0f;
    
    if (!mask) {
        return result;
    }
    
    // Find bounding box of all skin pixels (simplified approach)
    int min_x = width, max_x = 0;
    int min_y = height, max_y = 0;
    int pixel_count = 0;
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (mask[y * width + x] > 0) {
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
                pixel_count++;
            }
        }
    }
    
    // Check if we found enough skin pixels
    int total_pixels = width * height;
    float skin_ratio = (float)pixel_count / total_pixels;
    
    // Valid hand detection: between 5% and 50% of frame
    if (skin_ratio > 0.05 && skin_ratio < 0.5) {
        result.box.x = min_x;
        result.box.y = min_y;
        result.box.width = max_x - min_x;
        result.box.height = max_y - min_y;
        result.box.valid = 1;
        result.confidence = fmin(skin_ratio * 2.0f, 1.0f);
    }
    
    return result;
}

// Draw a rectangle on the frame
void draw_bounding_box(Frame* frame, BoundingBox box, uint8_t r, uint8_t g, uint8_t b) {
    if (!frame || !frame->data || !box.valid) {
        return;
    }
    
    int thickness = 2;
    
    // Draw top and bottom lines
    for (int x = box.x; x < box.x + box.width; x++) {
        if (x >= 0 && x < frame->width) {
            // Top line
            for (int t = 0; t < thickness; t++) {
                int y = box.y + t;
                if (y >= 0 && y < frame->height) {
                    int idx = (y * frame->width + x) * 3;
                    frame->data[idx + 0] = r;
                    frame->data[idx + 1] = g;
                    frame->data[idx + 2] = b;
                }
            }
            
            // Bottom line
            for (int t = 0; t < thickness; t++) {
                int y = box.y + box.height - t;
                if (y >= 0 && y < frame->height) {
                    int idx = (y * frame->width + x) * 3;
                    frame->data[idx + 0] = r;
                    frame->data[idx + 1] = g;
                    frame->data[idx + 2] = b;
                }
            }
        }
    }
    
    // Draw left and right lines
    for (int y = box.y; y < box.y + box.height; y++) {
        if (y >= 0 && y < frame->height) {
            // Left line
            for (int t = 0; t < thickness; t++) {
                int x = box.x + t;
                if (x >= 0 && x < frame->width) {
                    int idx = (y * frame->width + x) * 3;
                    frame->data[idx + 0] = r;
                    frame->data[idx + 1] = g;
                    frame->data[idx + 2] = b;
                }
            }
            
            // Right line
            for (int t = 0; t < thickness; t++) {
                int x = box.x + box.width - t;
                if (x >= 0 && x < frame->width) {
                    int idx = (y * frame->width + x) * 3;
                    frame->data[idx + 0] = r;
                    frame->data[idx + 1] = g;
                    frame->data[idx + 2] = b;
                }
            }
        }
    }
}

// Simple text drawing (just a placeholder - real implementation would need a font)
void draw_text(Frame* frame, const char* text, int x, int y) {
    // For now, just print to console
    // In a real implementation, you'd need a bitmap font
    printf("Text at (%d, %d): %s\n", x, y, text);
}

// Extract region of interest
Frame* extract_roi(Frame* frame, BoundingBox box) {
    if (!frame || !frame->data || !box.valid) {
        return NULL;
    }
    
    // Clamp box to frame boundaries
    int x1 = box.x < 0 ? 0 : box.x;
    int y1 = box.y < 0 ? 0 : box.y;
    int x2 = box.x + box.width > frame->width ? frame->width : box.x + box.width;
    int y2 = box.y + box.height > frame->height ? frame->height : box.y + box.height;
    
    int roi_width = x2 - x1;
    int roi_height = y2 - y1;
    
    if (roi_width <= 0 || roi_height <= 0) {
        return NULL;
    }
    
    Frame* roi = (Frame*)malloc(sizeof(Frame));
    roi->width = roi_width;
    roi->height = roi_height;
    roi->channels = 3;
    roi->data_size = roi_width * roi_height * 3;
    roi->data = (uint8_t*)malloc(roi->data_size);
    
    // Copy pixels from original frame
    for (int y = 0; y < roi_height; y++) {
        for (int x = 0; x < roi_width; x++) {
            int src_idx = ((y1 + y) * frame->width + (x1 + x)) * 3;
            int dst_idx = (y * roi_width + x) * 3;
            
            roi->data[dst_idx + 0] = frame->data[src_idx + 0];
            roi->data[dst_idx + 1] = frame->data[src_idx + 1];
            roi->data[dst_idx + 2] = frame->data[src_idx + 2];
        }
    }
    
    return roi;
}
