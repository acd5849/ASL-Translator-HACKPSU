#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <signal.h>
#include <time.h>
#include "../include/camera.h"
#include "../include/processor.h"

// Global flag for clean exit
volatile sig_atomic_t running = 1;

void signal_handler(int signum) {
    printf("\nReceived signal %d, shutting down...\n", signum);
    running = 0;
}

int main(int argc, char *argv[]) {
    (void)argc;  // Suppress unused parameter warning
    (void)argv;
    
    printf("Sign Language Detector - Step 3: Hand Detection\n");
    printf("Press 'q', ESC, or close window to quit\n\n");
    
    // Setup signal handler
    signal(SIGINT, signal_handler);
    
    // Initialize camera
    CameraHandle camera = camera_init(0);
    if (camera == NULL) {
        fprintf(stderr, "Error: Failed to initialize camera\n");
        return -1;
    }
    
    printf("Camera initialized successfully!\n");
    
    // Wait for first frame to get dimensions
    Frame frame = {0};
    printf("Waiting for first frame...\n");
    while (camera_capture_frame(camera, &frame) != 0) {
        usleep(10000); // 10ms
    }
    
    printf("First frame captured: %dx%d\n", frame.width, frame.height);
    
    // Initialize display with frame dimensions
    DisplayHandle display = display_init(
        "Sign Language Detector - Hand Detection",
        frame.width,
        frame.height
    );
    
    if (display == NULL) {
        fprintf(stderr, "Error: Failed to initialize display\n");
        camera_release(camera);
        frame_free(&frame);
        return -1;
    }
    
    // Free the first frame
    frame_free(&frame);
    
    // FPS calculation
    int frame_count = 0;
    int hands_detected = 0;
    time_t last_time = time(NULL);
    double fps = 0.0;
    
    printf("\nStarting hand detection loop...\n");
    printf("Hold your hand in front of the camera!\n\n");
    
    // Main loop
    while (running && !display_should_quit(display)) {
        // Capture frame
        int result = camera_capture_frame(camera, &frame);
        
        if (result == 0) {
            // Detect skin regions
            uint8_t* skin_mask = detect_skin(&frame);
            
            // Find hand region
            HandDetection detection = find_hand_region(skin_mask, frame.width, frame.height);
            
            // Draw bounding box if hand detected
            if (detection.box.valid) {
                // Green box for detected hand
                draw_bounding_box(&frame, detection.box, 0, 255, 0);
                hands_detected++;
                
                // Print detection info periodically
                if (frame_count % 30 == 0) {
                    printf("Hand detected! Box: (%d, %d, %d, %d) Confidence: %.2f\n",
                           detection.box.x, detection.box.y,
                           detection.box.width, detection.box.height,
                           detection.confidence);
                }
            }
            
            // Display the frame
            display_show_frame(display, &frame);
            
            // Update FPS counter
            frame_count++;
            time_t current_time = time(NULL);
            if (current_time > last_time) {
                fps = frame_count / (double)(current_time - last_time + 1);
                if (frame_count % 60 == 0) {
                    printf("FPS: %.2f | Frames: %d | Hands detected: %d (%.1f%%)\n",
                           fps, frame_count, hands_detected,
                           100.0 * hands_detected / frame_count);
                }
            }
            
            // Cleanup
            free(skin_mask);
            frame_free(&frame);
        }
        
        // Small delay (targets ~30fps)
        usleep(33000); // 33ms
    }
    
    // Cleanup
    printf("\nCleaning up...\n");
    display_release(display);
    camera_release(camera);
    printf("Total frames processed: %d\n", frame_count);
    printf("Hands detected: %d (%.1f%%)\n", hands_detected,
           100.0 * hands_detected / frame_count);
    printf("Average FPS: %.2f\n", fps);
    printf("Goodbye!\n");
    
    return 0;
}
