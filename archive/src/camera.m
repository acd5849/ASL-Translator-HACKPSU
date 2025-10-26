#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <stdlib.h>
#include <string.h>
#include "../include/camera.h"

@interface CameraCapture : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (strong, nonatomic) AVCaptureSession *session;
@property (strong, nonatomic) AVCaptureDeviceInput *input;
@property (strong, nonatomic) AVCaptureVideoDataOutput *output;
@property (strong, nonatomic) dispatch_queue_t queue;
@property (assign) CVPixelBufferRef currentFrame;
@property (assign) BOOL hasNewFrame;
@end

@implementation CameraCapture

- (id)initWithDevice:(int)deviceId {
    self = [super init];
    if (self) {
        _currentFrame = NULL;
        _hasNewFrame = NO;
        
        // Create capture session
        _session = [[AVCaptureSession alloc] init];
        _session.sessionPreset = AVCaptureSessionPreset640x480;
        
        // Get default video device
        AVCaptureDevice *device = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeVideo];
        
        if (device == nil) {
            NSLog(@"Error: No camera device found");
            return nil;
        }
        
        NSError *error = nil;
        _input = [AVCaptureDeviceInput deviceInputWithDevice:device error:&error];
        
        if (error) {
            NSLog(@"Error creating device input: %@", error);
            return nil;
        }
        
        if ([_session canAddInput:_input]) {
            [_session addInput:_input];
        }
        
        // Setup output
        _output = [[AVCaptureVideoDataOutput alloc] init];
        _output.videoSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
        };
        
        _queue = dispatch_queue_create("camera_queue", NULL);
        [_output setSampleBufferDelegate:self queue:_queue];
        
        if ([_session canAddOutput:_output]) {
            [_session addOutput:_output];
        }
        
        // Start session
        [_session startRunning];
        
        NSLog(@"Camera initialized successfully");
    }
    return self;
}

- (void)captureOutput:(AVCaptureOutput *)output 
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer 
    fromConnection:(AVCaptureConnection *)connection {
    
    CVPixelBufferRef pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    
    if (_currentFrame != NULL) {
        CVPixelBufferRelease(_currentFrame);
    }
    
    _currentFrame = CVPixelBufferRetain(pixelBuffer);
    _hasNewFrame = YES;
}

- (int)getFrame:(Frame*)frame {
    if (!_hasNewFrame || _currentFrame == NULL) {
        return -1;
    }
    
    CVPixelBufferLockBaseAddress(_currentFrame, kCVPixelBufferLock_ReadOnly);
    
    size_t width = CVPixelBufferGetWidth(_currentFrame);
    size_t height = CVPixelBufferGetHeight(_currentFrame);
    uint8_t *baseAddress = (uint8_t*)CVPixelBufferGetBaseAddress(_currentFrame);
    size_t bytesPerRow = CVPixelBufferGetBytesPerRow(_currentFrame);
    
    // Allocate frame data (RGB format, 3 channels)
    frame->width = (int)width;
    frame->height = (int)height;
    frame->channels = 3;
    frame->data_size = width * height * 3;
    frame->data = (uint8_t*)malloc(frame->data_size);
    
    // Convert BGRA to RGB
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            uint8_t *pixel = baseAddress + y * bytesPerRow + x * 4;
            uint8_t *out = frame->data + (y * width + x) * 3;
            
            out[0] = pixel[2]; // R
            out[1] = pixel[1]; // G
            out[2] = pixel[0]; // B
        }
    }
    
    CVPixelBufferUnlockBaseAddress(_currentFrame, kCVPixelBufferLock_ReadOnly);
    _hasNewFrame = NO;
    
    return 0;
}

- (void)dealloc {
    [_session stopRunning];
    if (_currentFrame != NULL) {
        CVPixelBufferRelease(_currentFrame);
    }
}

@end

// C interface implementation
CameraHandle camera_init(int device_id) {
    CameraCapture *capture = [[CameraCapture alloc] initWithDevice:device_id];
    return (__bridge_retained CameraHandle)capture;
}

int camera_capture_frame(CameraHandle handle, Frame* frame) {
    CameraCapture *capture = (__bridge CameraCapture*)handle;
    return [capture getFrame:frame];
}

void camera_release(CameraHandle handle) {
    CameraCapture *capture = (__bridge_transfer CameraCapture*)handle;
    capture = nil; // Release
}

void frame_free(Frame* frame) {
    if (frame->data) {
        free(frame->data);
        frame->data = NULL;
    }
}
