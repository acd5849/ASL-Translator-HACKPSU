#include <SDL.h>
#include <stdio.h>
#include <string.h>
#include "../include/camera.h"

typedef struct {
    SDL_Window* window;
    SDL_Renderer* renderer;
    SDL_Texture* texture;
    int width;
    int height;
} Display;

DisplayHandle display_init(const char* title, int width, int height) {
    // Initialize SDL
    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        fprintf(stderr, "SDL initialization failed: %s\n", SDL_GetError());
        return NULL;
    }
    
    // Create display structure
    Display* display = (Display*)malloc(sizeof(Display));
    if (!display) {
        fprintf(stderr, "Failed to allocate display structure\n");
        SDL_Quit();
        return NULL;
    }
    
    display->width = width;
    display->height = height;
    
    // Create window
    display->window = SDL_CreateWindow(
        title,
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        width,
        height,
        SDL_WINDOW_SHOWN
    );
    
    if (!display->window) {
        fprintf(stderr, "Window creation failed: %s\n", SDL_GetError());
        free(display);
        SDL_Quit();
        return NULL;
    }
    
    // Create renderer
    display->renderer = SDL_CreateRenderer(
        display->window,
        -1,
        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC
    );
    
    if (!display->renderer) {
        fprintf(stderr, "Renderer creation failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(display->window);
        free(display);
        SDL_Quit();
        return NULL;
    }
    
    // Create texture for video frames
    display->texture = SDL_CreateTexture(
        display->renderer,
        SDL_PIXELFORMAT_RGB24,
        SDL_TEXTUREACCESS_STREAMING,
        width,
        height
    );
    
    if (!display->texture) {
        fprintf(stderr, "Texture creation failed: %s\n", SDL_GetError());
        SDL_DestroyRenderer(display->renderer);
        SDL_DestroyWindow(display->window);
        free(display);
        SDL_Quit();
        return NULL;
    }
    
    printf("Display initialized: %dx%d\n", width, height);
    return (DisplayHandle)display;
}

void display_show_frame(DisplayHandle handle, Frame* frame) {
    Display* display = (Display*)handle;
    
    if (!display || !frame || !frame->data) {
        return;
    }
    
    // Update texture with frame data
    SDL_UpdateTexture(
        display->texture,
        NULL,
        frame->data,
        frame->width * 3  // pitch (bytes per row)
    );
    
    // Clear renderer
    SDL_RenderClear(display->renderer);
    
    // Copy texture to renderer
    SDL_RenderCopy(display->renderer, display->texture, NULL, NULL);
    
    // Present to screen
    SDL_RenderPresent(display->renderer);
}

int display_should_quit(DisplayHandle handle) {
    SDL_Event event;
    
    // Poll all events
    while (SDL_PollEvent(&event)) {
        if (event.type == SDL_QUIT) {
            return 1;
        }
        
        // Check for 'q' key or ESC key
        if (event.type == SDL_KEYDOWN) {
            if (event.key.keysym.sym == SDLK_q || 
                event.key.keysym.sym == SDLK_ESCAPE) {
                return 1;
            }
        }
    }
    
    return 0;
}

void display_release(DisplayHandle handle) {
    Display* display = (Display*)handle;
    
    if (display) {
        if (display->texture) {
            SDL_DestroyTexture(display->texture);
        }
        if (display->renderer) {
            SDL_DestroyRenderer(display->renderer);
        }
        if (display->window) {
            SDL_DestroyWindow(display->window);
        }
        free(display);
    }
    
    SDL_Quit();
    printf("Display released\n");
}
