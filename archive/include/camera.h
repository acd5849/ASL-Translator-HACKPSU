#ifndef CAMERA_H
#define CAMERA_H

#include <stdint.h>

// Camera handle (opaque pointer)
typedef void* CameraHandle;

// Frame structure
typedef struct {
    uint8_t* data;      // Raw pixel data (RGB format)
    int width;
    int height;
    int channels;       // Always 3 for RGB
    size_t data_size;
} Frame;

// Display handle (opaque pointer)
typedef void* DisplayHandle;

// Camera functions
CameraHandle camera_init(int device_id);
int camera_capture_frame(CameraHandle handle, Frame* frame);
void camera_release(CameraHandle handle);
void frame_free(Frame* frame);

// Display functions
DisplayHandle display_init(const char* title, int width, int height);
void display_show_frame(DisplayHandle handle, Frame* frame);
int display_should_quit(DisplayHandle handle);
void display_release(DisplayHandle handle);

#endif // CAMERA_H
