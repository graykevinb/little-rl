#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>

// The caller owns one retained viewer and every returned command buffer. All
// public calls run on the main thread; only nextDrawable runs on the worker.
static thread_local std::string constructorError;
static thread_local std::string returnedError;

static const char *shaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Grid {
  uint batch, height, width, columns, rows;
  float viewport_width, viewport_height, gutter, label_height, glyph_scale;
  ulong byte_offset;
};
vertex float4 grid_vertex(uint vid [[vertex_id]]) {
  const float2 points[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
  return float4(points[vid], 0, 1);
}
// Each digit is five rows of three bits, with the leftmost pixel in bit 2.
constant uint digits[10] = {
  31599u, 11415u, 29671u, 29647u, 23497u,
  31183u, 31215u, 29257u, 31727u, 31695u
};
fragment float4 grid_fragment(float4 position [[position]],
                              const device uchar *rgb [[buffer(0)]],
                              constant Grid &g [[buffer(1)]]) {
  const float4 background = float4(0.055, 0.065, 0.08, 1);
  float2 cell_size = float2(g.viewport_width / g.columns, g.viewport_height / g.rows);
  uint column = min(uint(position.x / cell_size.x), g.columns - 1);
  uint row = min(uint(position.y / cell_size.y), g.rows - 1);
  uint index = row * g.columns + column;
  if (index >= g.batch) return background;
  float2 local = position.xy - float2(column, row) * cell_size;
  if (local.x < g.gutter || local.y < g.gutter ||
      local.x >= cell_size.x - g.gutter || local.y >= cell_size.y - g.gutter)
    return background;
  const float4 tile = float4(0.10, 0.12, 0.15, 1);
  // Labels occupy their own header, rather than covering image pixels.
  float2 label = (local - float2(g.gutter + g.glyph_scale, g.gutter + g.glyph_scale)) / g.glyph_scale;
  if (label.x >= 0 && label.y >= 0 && label.y < 5) {
    uint count = 1, divisor = 1;
    for (uint n = index; n >= 10; n /= 10) { ++count; divisor *= 10; }
    uint slot = uint(label.x) / 4;
    uint x = uint(label.x) % 4;
    if (slot < count && x < 3) {
      for (uint i = 0; i < slot; ++i) divisor /= 10;
      uint digit = (index / divisor) % 10;
      uint bit = (4 - uint(label.y)) * 3 + (2 - x);
      if ((digits[digit] >> bit) & 1) return float4(0.83, 0.87, 0.94, 1);
    }
  }
  float2 available = cell_size - float2(2 * g.gutter, 2 * g.gutter + g.label_height);
  if (available.x <= 0 || available.y <= 0) return tile;
  float scale = min(available.x / g.width, available.y / g.height);
  float2 extent = float2(g.width, g.height) * scale;
  float2 origin = float2(g.gutter, g.gutter + g.label_height) + (available - extent) * 0.5;
  float2 pixel = (local - origin) / scale;
  if (pixel.x < 0 || pixel.y < 0 || pixel.x >= g.width || pixel.y >= g.height) return tile;
  uint x = min(uint(pixel.x), g.width - 1), y = min(uint(pixel.y), g.height - 1);
  ulong address = g.byte_offset + ((ulong(index) * g.height + y) * g.width + x) * 3;
  return float4(float(rgb[address]) / 255, float(rgb[address + 1]) / 255,
                float(rgb[address + 2]) / 255, 1);
}
)METAL";

struct Grid {
  uint32_t batch, height, width, columns, rows;
  float viewport_width, viewport_height, gutter, label_height, glyph_scale;
  uint64_t byte_offset;
};
static_assert(sizeof(Grid) == 48, "Metal grid uniform layout must match host");

@interface RVMetalView : NSView
@end
@implementation RVMetalView
- (CALayer *)makeBackingLayer { return [CAMetalLayer layer]; }
- (BOOL)isFlipped { return YES; }
@end

@interface RVViewer : NSObject <NSWindowDelegate> {
 @public
  NSWindow *_window;
  RVMetalView *_view;
  CAMetalLayer *_layer;
  id<MTLDevice> _device;
  id<MTLCommandQueue> _queue;
  id<MTLRenderPipelineState> _pipeline;
  id<MTLCommandBuffer> _inFlight[2];
  dispatch_queue_t _drawableQueue;
  std::mutex _mutex;
  id<CAMetalDrawable> _readyDrawable;
  uint64_t _generation;
  BOOL _requestPending;
  BOOL _closed;
  BOOL _drawableVisible;
  std::string _error;
  std::string _asyncError;
  CGSize _pixelSize;
  CGFloat _backingScale;
}
- (void)setError:(NSString *)message;
- (void)setAsyncError:(NSString *)message;
- (void)resetCallError;
- (BOOL)isClosed;
- (BOOL)configureLayer;
- (void)requestDrawable;
- (void)reapCommands;
- (void)shutdown;
@end

@implementation RVViewer
- (void)setError:(NSString *)message {
  std::lock_guard<std::mutex> lock(_mutex);
  if (_error.empty()) _error = message.UTF8String ?: "Unknown native viewer error";
}
- (void)setAsyncError:(NSString *)message {
  std::lock_guard<std::mutex> lock(_mutex);
  if (_asyncError.empty()) _asyncError = message.UTF8String ?: "Unknown asynchronous viewer error";
  if (_error.empty()) _error = _asyncError;
}
- (void)resetCallError {
  std::lock_guard<std::mutex> lock(_mutex);
  _error = _asyncError;
}
- (BOOL)isClosed {
  std::lock_guard<std::mutex> lock(_mutex);
  return _closed;
}
- (BOOL)windowShouldClose:(NSWindow *)sender {
  [self shutdown];
  return NO;
}
- (void)windowWillClose:(NSNotification *)notification {
  [self shutdown];
}
- (void)shutdown {
  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_closed) return;
    _closed = YES;
    ++_generation;
    _readyDrawable = nil;
  }
  // A pending worker owns self and its layer until nextDrawable returns. Do not
  // wait here: closing a window must never block training on CoreAnimation.
  NSWindow *window = _window;
  window.delegate = nil;
  [window orderOut:nil];
  [window close];
  // AppKit objects must be released here, on the main thread, rather than when
  // the worker eventually drops the last viewer retain.
  window.contentView = nil;
  _layer.delegate = nil;
  _view.wantsLayer = NO;
  _view = nil;
  _window = nil;
}
- (BOOL)configureLayer {
  if ([self isClosed]) return NO;
  CGFloat scale = _window.backingScaleFactor;
  NSRect bounds = _view.bounds;
  CGSize size = CGSizeMake(std::max(0.0, std::floor(bounds.size.width * scale)),
                           std::max(0.0, std::floor(bounds.size.height * scale)));
  BOOL visible = size.width > 0 && size.height > 0 && _window.visible &&
                 !_window.miniaturized && (_window.occlusionState & NSWindowOcclusionStateVisible);
  BOOL resized = !CGSizeEqualToSize(size, _pixelSize) || scale != _backingScale;
  if (resized || visible != _drawableVisible) {
    std::lock_guard<std::mutex> lock(_mutex);
    ++_generation;
    _readyDrawable = nil;
  }
  _drawableVisible = visible;
  if (resized) {
    _pixelSize = size;
    _backingScale = scale;
    _layer.frame = bounds;
    _layer.contentsScale = scale;
    _layer.drawableSize = size;
  }
  return visible;
}
- (void)requestDrawable {
  uint64_t generation;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_closed || _requestPending || _readyDrawable != nil || !_error.empty()) return;
    _requestPending = YES;
    generation = _generation;
  }
  // Capturing self strongly is intentional: rv_close can release its handle
  // while this block is inside CoreAnimation. Never hold the mutex there.
  dispatch_async(_drawableQueue, ^{
    @autoreleasepool {
      id<CAMetalDrawable> drawable = nil;
      @try {
        drawable = [self->_layer nextDrawable];
      } @catch (NSException *exception) {
        [self setAsyncError:[NSString stringWithFormat:@"nextDrawable: %@", exception.reason]];
      }
      std::lock_guard<std::mutex> lock(self->_mutex);
      self->_requestPending = NO;
      if (!self->_closed && generation == self->_generation) self->_readyDrawable = drawable;
    }
  });
}
- (void)reapCommands {
  for (int i = 0; i < 2; ++i) {
    id<MTLCommandBuffer> command = _inFlight[i];
    if (command == nil) continue;
    MTLCommandBufferStatus status = command.status;
    if (status == MTLCommandBufferStatusError) {
      [self setAsyncError:[NSString stringWithFormat:@"Viewer GPU command failed: %@",
                      command.error.localizedDescription ?: @"unknown Metal error"]];
      _inFlight[i] = nil;
    } else if (status == MTLCommandBufferStatusCompleted) {
      _inFlight[i] = nil;
    }
  }
}
@end

static void setException(RVViewer *viewer, NSException *exception) {
  NSString *message = [NSString stringWithFormat:@"%@: %@", exception.name, exception.reason];
  if (viewer) [viewer setError:message];
  else constructorError = message.UTF8String ?: "Native viewer exception";
}
static bool onMainThread(RVViewer *viewer) {
  if (NSThread.isMainThread) return true;
  if (viewer) [viewer setError:@"MetalBatchViewer must be called on the main thread"];
  else constructorError = "MetalBatchViewer must be created on the main thread";
  return false;
}

extern "C" void *rv_create(void *device, void *queue, const char *title, int width, int height) {
  @autoreleasepool {
    constructorError.clear();
    if (!onMainThread(nil)) return nullptr;
    RVViewer *viewer = nil;
    @try {
      if (!device || !queue || width <= 0 || height <= 0) {
        constructorError = "Viewer requires a Metal device, queue, and positive window dimensions";
        return nullptr;
      }
      id<MTLDevice> metalDevice = (__bridge id<MTLDevice>)device;
      id<MTLCommandQueue> metalQueue = (__bridge id<MTLCommandQueue>)queue;
      if (![metalDevice conformsToProtocol:@protocol(MTLDevice)] ||
          ![metalQueue conformsToProtocol:@protocol(MTLCommandQueue)] || metalQueue.device != metalDevice) {
        constructorError = "Viewer queue must belong to the supplied Metal device";
        return nullptr;
      }
      NSString *windowTitle = title ? [NSString stringWithUTF8String:title] : @"Batch Viewer";
      if (!windowTitle) {
        constructorError = "Viewer title is not valid UTF-8";
        return nullptr;
      }
      viewer = [[RVViewer alloc] init];
      viewer->_device = metalDevice;
      viewer->_queue = metalQueue;
      NSError *error = nil;
      id<MTLLibrary> library = [metalDevice newLibraryWithSource:[NSString stringWithUTF8String:shaderSource]
                                                       options:nil error:&error];
      if (!library) {
        constructorError = (error.localizedDescription ?: @"Unable to compile viewer Metal shader").UTF8String;
        return nullptr;
      }
      MTLRenderPipelineDescriptor *descriptor = [[MTLRenderPipelineDescriptor alloc] init];
      descriptor.vertexFunction = [library newFunctionWithName:@"grid_vertex"];
      descriptor.fragmentFunction = [library newFunctionWithName:@"grid_fragment"];
      descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
      viewer->_pipeline = [metalDevice newRenderPipelineStateWithDescriptor:descriptor error:&error];
      if (!viewer->_pipeline) {
        constructorError = (error.localizedDescription ?: @"Unable to create viewer Metal pipeline").UTF8String;
        return nullptr;
      }
      BOOL needsApplication = NSApp == nil;
      NSApplication *application = [NSApplication sharedApplication];
      if (needsApplication) {
        [application setActivationPolicy:NSApplicationActivationPolicyRegular];
        [application finishLaunching];
      }
      viewer->_drawableQueue = dispatch_queue_create("rl_robot.viewer.drawables", DISPATCH_QUEUE_SERIAL);
      viewer->_window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, width, height)
                     styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                               NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                       backing:NSBackingStoreBuffered defer:NO];
      viewer->_window.releasedWhenClosed = NO;
      viewer->_window.title = windowTitle;
      viewer->_window.delegate = viewer;
      viewer->_window.contentMinSize = NSMakeSize(120, 100);
      viewer->_view = [[RVMetalView alloc] initWithFrame:NSMakeRect(0, 0, width, height)];
      viewer->_view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
      viewer->_view.wantsLayer = YES;
      viewer->_layer = (CAMetalLayer *)viewer->_view.layer;
      viewer->_layer.device = metalDevice;
      viewer->_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
      viewer->_layer.framebufferOnly = YES;
      viewer->_layer.opaque = YES;
      viewer->_layer.presentsWithTransaction = NO;
      viewer->_layer.maximumDrawableCount = 3;
      viewer->_layer.allowsNextDrawableTimeout = YES;
      viewer->_window.contentView = viewer->_view;
      [viewer->_window center];
      [viewer->_window makeKeyAndOrderFront:nil];
      [application activateIgnoringOtherApps:YES];
      if ([viewer configureLayer]) [viewer requestDrawable];
      return (__bridge_retained void *)viewer;
    } @catch (NSException *exception) {
      setException(nil, exception);
      @try {
        if (viewer && viewer->_window) [viewer shutdown];
      } @catch (NSException *cleanupException) {
        // Preserve the original constructor failure, not a cleanup exception.
      }
      return nullptr;
    }
  }
}

extern "C" int rv_poll(void *handle) {
  @autoreleasepool {
    if (!handle) return 0;
    RVViewer *viewer = (__bridge RVViewer *)handle;
    if (!onMainThread(viewer)) return 0;
    @try {
      [viewer resetCallError];
      // Bound event work even during continuous mouse movement or live resize.
      for (int i = 0; i < 64; ++i) {
        NSEvent *event = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:[NSDate distantPast]
                                             inMode:NSDefaultRunLoopMode dequeue:YES];
        if (!event) break;
        [NSApp sendEvent:event];
      }
      [NSApp updateWindows];
      [viewer reapCommands];
      if ([viewer configureLayer]) [viewer requestDrawable];
      return [viewer isClosed] ? 0 : 1;
    } @catch (NSException *exception) {
      setException(viewer, exception);
      return 0;
    }
  }
}

extern "C" void *rv_present(void *handle, void *buffer, size_t offset, int batch,
                            int height, int width, int columns, const char *title) {
  @autoreleasepool {
    if (!handle) return nullptr;
    RVViewer *viewer = (__bridge RVViewer *)handle;
    if (!onMainThread(viewer)) return nullptr;
    @try {
      [viewer resetCallError];
      if ([viewer isClosed]) return nullptr;
      if (title) {
        NSString *windowTitle = [NSString stringWithUTF8String:title];
        if (!windowTitle) { [viewer setError:@"Viewer title is not valid UTF-8"]; return nullptr; }
        viewer->_window.title = windowTitle;
      }
      if (!buffer || batch <= 0 || height <= 0 || width <= 0 || columns < 0) {
        [viewer setError:@"Viewer requires an RGB8 buffer, positive batch/image dimensions, and nonnegative columns"];
        return nullptr;
      }
      id<MTLBuffer> rgb = (__bridge id<MTLBuffer>)buffer;
      if (![rgb conformsToProtocol:@protocol(MTLBuffer)] || rgb.device != viewer->_device) {
        [viewer setError:@"Viewer RGB buffer must belong to the supplied Metal device"];
        return nullptr;
      }
      size_t bytes = 3;
      for (int dimension : {batch, height, width}) {
        if (size_t(dimension) > std::numeric_limits<size_t>::max() / bytes) {
          [viewer setError:@"Viewer RGB buffer dimensions overflow size_t"];
          return nullptr;
        }
        bytes *= size_t(dimension);
      }
      if (offset > rgb.length || bytes > rgb.length - offset) {
        [viewer setError:@"Viewer RGB data range exceeds the Metal buffer length"];
        return nullptr;
      }
      [viewer reapCommands];
      {
        std::lock_guard<std::mutex> lock(viewer->_mutex);
        if (!viewer->_error.empty()) return nullptr;
      }
      if (![viewer configureLayer]) return nullptr;
      int slot = viewer->_inFlight[0] == nil ? 0 : (viewer->_inFlight[1] == nil ? 1 : -1);
      if (slot < 0) return nullptr;
      id<CAMetalDrawable> drawable;
      {
        std::lock_guard<std::mutex> lock(viewer->_mutex);
        drawable = viewer->_readyDrawable;
        viewer->_readyDrawable = nil;
      }
      if (!drawable) { [viewer requestDrawable]; return nullptr; }
      // A resize invalidates reservations; also guard against a late CA surface
      // whose dimensions differ from the current layer after that resize.
      if (drawable.texture.width != size_t(viewer->_pixelSize.width) ||
          drawable.texture.height != size_t(viewer->_pixelSize.height)) {
        [viewer requestDrawable];
        return nullptr;
      }
      [viewer requestDrawable];
      double automaticColumns = std::ceil(std::sqrt(
          double(batch) * viewer->_pixelSize.width * height / (viewer->_pixelSize.height * width)));
      uint32_t cols = columns == 0 ? uint32_t(std::min(double(batch), automaticColumns)) : uint32_t(columns);
      cols = std::max(uint32_t(1), std::min(cols, uint32_t(batch)));
      Grid grid = {uint32_t(batch), uint32_t(height), uint32_t(width), cols,
                   uint32_t((uint64_t(batch) + cols - 1) / cols),
                   float(viewer->_pixelSize.width), float(viewer->_pixelSize.height),
                   float(5 * viewer->_backingScale), float(14 * viewer->_backingScale),
                   float(2 * viewer->_backingScale), uint64_t(offset)};
      id<MTLCommandBuffer> command = [viewer->_queue commandBuffer];
      if (!command) { [viewer setError:@"Unable to create viewer Metal command buffer"]; return nullptr; }
      command.label = @"RL Robot batch viewer";
      MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
      pass.colorAttachments[0].texture = drawable.texture;
      pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
      pass.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> encoder = [command renderCommandEncoderWithDescriptor:pass];
      if (!encoder) { [viewer setError:@"Unable to create viewer Metal render encoder"]; return nullptr; }
      [encoder setRenderPipelineState:viewer->_pipeline];
      // Bind at an aligned origin; shader byte arithmetic supports arbitrary
      // RGB view offsets, including those not divisible by Metal's alignment.
      [encoder setFragmentBuffer:rgb offset:0 atIndex:0];
      [encoder setFragmentBytes:&grid length:sizeof(grid) atIndex:1];
      [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [encoder endEncoding];
      [command presentDrawable:drawable];
      // Same queue as tinygrad: this read is ordered before its next render.
      // Return only after commit, and transfer a +1 retain to the Python bridge.
      [command commit];
      viewer->_inFlight[slot] = command;
      return (__bridge_retained void *)command;
    } @catch (NSException *exception) {
      setException(viewer, exception);
      return nullptr;
    }
  }
}

extern "C" void rv_close(void *handle) {
  @autoreleasepool {
    if (!handle) return;
    RVViewer *viewer = (__bridge RVViewer *)handle;
    if (!onMainThread(viewer)) return;
    @try {
      [viewer shutdown];
    } @catch (NSException *exception) {
      setException(viewer, exception);
    }
    // The worker's capture, if any, independently retains the viewer. GPU
    // resources are retained by committed command buffers and by tinygrad.
    (void)CFBridgingRelease(handle);
  }
}

extern "C" const char *rv_error(void *handle) {
  @autoreleasepool {
    if (!handle) returnedError = constructorError;
    else {
      RVViewer *viewer = (__bridge RVViewer *)handle;
      std::lock_guard<std::mutex> lock(viewer->_mutex);
      returnedError = viewer->_error;
    }
    return returnedError.c_str();
  }
}
