// Local graphics-only extension for the Steam arm64 build of Path of Exile 2
// on macOS. It changes how the game's compute passes reach Metal, in two ways:
//   Batch.hpp  declares the resources a pass only reads in groups instead of
//              one call each;
//   Fast.hpp   runs the GPU-particle update dispatches of a pass concurrently
//              where shaders.py has proven that they do not depend on order.
// No game addresses, game state, input, packets, authentication or anti-cheat
// interfaces. No file of the game is modified.
//
// Build: make
// Use:   run.sh starts the client with this library inserted
//        (DYLD_INSERT_LIBRARIES) and POE2_TOWN_METAL=fast. The module reads
//        the proven shader list, independent.allow, from the library's folder.
//        It enables itself only for the client build, launch context, and GPU
//        it was verified with (see rightBuild and chipAllowed below). With
//        run.sh --any-chip, it also accepts other Apple Silicon GPUs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <CommonCrypto/CommonDigest.h>
#include "Batch.hpp"
#include "Fast.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

// Validate the executable on disk. During library startup, loaded image zero
// may refer to a different image. No files are modified.
static bool supportsClient(const char *path) {
    @autoreleasepool {
        if(!path) return false;
        NSString *exe=@(path).stringByResolvingSymlinksInPath;
        if(![exe hasSuffix:@"/Steam/steamapps/common/Path of Exile 2/PathOfExileClient.app/Contents/MacOS/Path of Exile 2"])
            return false;
        NSString *contents=exe.stringByDeletingLastPathComponent.stringByDeletingLastPathComponent;
        NSURL *url=[NSURL fileURLWithPath:[contents stringByAppendingPathComponent:@"Info.plist"]];
        NSDictionary *meta=[NSDictionary dictionaryWithContentsOfURL:url error:nil];
        if (![meta[@"CFBundleIdentifier"] isEqualToString:@"com.GGG.PathOfExile2"] ||
            ![meta[@"CFBundleVersion"] isEqualToString:@"334594"]) return false;
        NSData *bytes=[NSData dataWithContentsOfFile:exe options:NSDataReadingMappedIfSafe error:nil];
        if(bytes.length!=83875600) return false;
        const uint8_t expected[]={0x8f,0xff,0x9c,0x9d,0x85,0x7f,0xdc,0x6e,0x8c,0xf6,0x22,0x15,
            0x73,0xc3,0xf4,0x11,0xee,0x5e,0x28,0xda,0x15,0xdd,0xb7,0x00,0xc1,0xea,0x70,0x76,0xb5,0x7f,0xb6,0x3d};
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(bytes.bytes,(CC_LONG)bytes.length,digest);
        return !memcmp(digest,expected,sizeof(expected));
    }
}

static bool rightBuild() {
    NSBundle *app=NSBundle.mainBundle;
    return [app.bundleIdentifier isEqualToString:@"com.GGG.PathOfExile2"] &&
       [NSProcessInfo.processInfo.arguments containsObject:@"--steam"] &&
       [NSProcessInfo.processInfo.environment[@"SteamAppId"] isEqualToString:@"2694490"] &&
       supportsClient(app.executablePath.fileSystemRepresentation);
}

// The M1 Max is the chip this was tested on. Any other Apple Silicon GPU counts
// only if the launch asked for it (run.sh --any-chip), and is untested.
static bool chipAllowed(NSString *name) {
    if ([name isEqualToString:@"Apple M1 Max"]) return true;
    const char *any=getenv("POE2_TOWN_METAL_ANY_CHIP");
    if (!any || strcmp(any,"1") || ![name hasPrefix:@"Apple M"]) return false;
    fprintf(stderr,"TownMetal experimental, untested GPU: %s\n",name.UTF8String);
    return true;
}

static bool prepare(id<MTLDevice> d,NSString *list) {
    if (!d || !chipAllowed(d.name)) return false;
    auto q=[d newCommandQueue];
    id<MTLCommandBuffer> cb=[q commandBuffer];
    Class command=object_getClass(cb);
    if (!command || command!=object_getClass([q commandBufferWithUnretainedReferences])) return false;
    id<MTLComputeCommandEncoder> c=[cb computeCommandEncoder];
    Class computeClass=object_getClass(c);
    [c endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (!computeClass || cb.status!=MTLCommandBufferStatusCompleted) return false;
    // The module still works without a valid list, but concurrency stays disabled.
    const bool quick=fast::ready(d,command,computeClass,list);
    if (!quick) fprintf(stderr,"TownMetal fast unavailable\n");
    if (!town::install(computeClass)) return false;
    if (quick) fast::install(d,command,computeClass);
    fprintf(stderr,"TownMetal ready fast=%d\n",quick);
    return true;
}

// The list written by shaders.py is next to this library.
static NSString *listPath() {
    Dl_info self;
    if(!dladdr((const void*)&listPath,&self) || !self.dli_fname) return nil;
    NSString *folder=@(self.dli_fname).stringByResolvingSymlinksInPath.stringByDeletingLastPathComponent;
    return [folder stringByAppendingPathComponent:@"independent.allow"];
}

__attribute__((constructor))
static void StartTownMetal() {
    @autoreleasepool {
        const char *mode=getenv("POE2_TOWN_METAL");
        if(!mode || strcmp(mode,"fast")) return;
        if (!rightBuild()) {
            fprintf(stderr,"TownMetal inactive, client mismatch\n");
            return;
        }
        if(!prepare(MTLCreateSystemDefaultDevice(),listPath())) fprintf(stderr,"TownMetal unavailable\n");
    }
}
