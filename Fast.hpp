#pragma once
// Runs proven GPU-particle dispatches of one compute pass concurrently.
//
// The game encodes every particle batch as its own dispatch on a serial compute
// encoder, so the GPU finishes each one before it starts the next. For shaders
// that shaders.py proved independent, and only after the bindings of the pass
// are checked here, the same commands go to a concurrent encoder instead. A
// memory barrier is placed in front of every dispatch that is unknown or that
// may depend on an earlier one, which keeps the original order for those.
//
// What is read: the Metal calls of the game, the binding tables those calls
// point at (resource addresses and emitter numbers) and the compiled shader
// libraries handed to Metal. None of it is modified, printed or stored.
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <os/lock.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

// Layout facts of one proven shader, as written by shaders.py. Never freed.
@interface TownFacts : NSObject {
@public
    uint32_t block, slot, ident, many;   // byte offsets, see shaders.py
    bool index;                          // also writes to its slot in the index buffer
    uint8_t grids, loads;
    uint8_t grid[4];                     // table 1 entries updated atomically
    uint8_t loadTable[16], loadEntry[16];// every entry read with ordinary loads
    bool uses[3];
    uint8_t last[3];                     // highest entry touched in each table
    char name[32];
}
@end
@implementation TownFacts
@end

namespace fast {
using Object=__unsafe_unretained id;
using CB=id<MTLCommandBuffer>;
using CE=id<MTLComputeCommandEncoder>;

enum Op : uint8_t {
    OpPipeline, OpBuffer, OpOffset, OpBuffers, OpBytes, OpTexture, OpTextures, OpSampler, OpSamplers,
    OpMemory, OpUse, OpUseMany, OpHeap, OpHeaps, OpGroups, OpThreads, OpIndirect, OpBarrier,
    OpBarrierFor, OpUpdateFence, OpWaitFence, OpPush, OpPop, OpSignpost
};
struct Cmd {
    Op op;
    uint32_t a, obj, n;
    uint64_t x;
};
// One compute pass exactly as the game issued it.
struct Record {
    std::vector<Cmd> cmds;
    std::vector<id> objects;          // strong, in call order
    std::vector<MTLSize> sizes;
    std::vector<uint8_t> bytes;
    std::vector<NSUInteger> words;
    unsigned dispatches=0, proven=0;
    bool bound=false;                 // the current pipeline is a proven one
    bool fenced=false, blocked=false, heaps=false;

    uint32_t hold(Object o) {
        objects.push_back(o);
        return (uint32_t)objects.size()-1;
    }
    template<class T> uint32_t holdAll(T const *list,NSUInteger count) {
        const uint32_t first=(uint32_t)objects.size();
        for(NSUInteger i=0;i<count;i++) objects.push_back(list[i]);
        return first;
    }
    void add(Op op,uint32_t a=0,uint32_t obj=0,uint32_t n=0,uint64_t x=0) {
        cmds.push_back(Cmd{op,a,obj,n,x});
    }
    void launch(Op op,MTLSize grid,MTLSize block,uint32_t obj=0,uint64_t x=0) {
        // Work on both sides of a fence has an order this module does not model.
        if(fenced) blocked=true;
        ++dispatches;
        if(bound && op!=OpIndirect) ++proven;
        const uint32_t at=(uint32_t)sizes.size();
        sizes.push_back(grid);
        sizes.push_back(block);
        add(op,at,obj,0,x);
    }
    void fence(Op op,Object f) {
        if(dispatches) fenced=true;
        add(op,0,hold(f));
    }
    void clear() {
        std::vector<Cmd>().swap(cmds);
        std::vector<id>().swap(objects);
        std::vector<MTLSize>().swap(sizes);
        std::vector<uint8_t>().swap(bytes);
        std::vector<NSUInteger>().swap(words);
    }
};

// Why a proven shader dispatch must still keep its original position.
enum Why { Fine, NoTop, NoTable, NoBlock, BadCounts, Mixed, Viewed, Repeats, Stray, Ranges, Reasons };
struct Stats {
    std::atomic<uint64_t> libraries{0}, matched{0}, functions{0}, pipelines{0};
    std::atomic<uint64_t> encoders{0}, analysed{0}, converted{0}, dispatches{0}, joined{0};
    std::atomic<uint64_t> barriers{0}, waves{0}, unknown{0}, forwarded{0}, errors{0};
    std::atomic<uint64_t> blind{0}, heaps{0}, crowded{0}, few{0};
    std::atomic<uint64_t> outside{0}, beneath{0};   // requests that were not the game's / that came in under another library
    // Recorded passes skipped before analysis: non-serial, using sample buffers,
    // fenced between dispatches, or containing fewer than six proven dispatches.
    std::atomic<uint64_t> gate[4];
    std::atomic<uint64_t> seen{0}, known{0};        // recorded dispatches / those of proven shaders
    std::atomic<int64_t> alive{0};
    std::atomic<uint64_t> reason[Reasons];
};
static Stats stats;
static bool active;
static std::atomic<bool> stopped;
static Class encoderClass;
static uintptr_t gameLo, gameHi;
static char factsKey, proxiesKey;
static NSDictionary<NSData*,TownFacts*> *proven;
static thread_local bool busy;

using PlainFn=CE(*)(CB,SEL);
using ComputeFn=CE(*)(CB,SEL,MTLComputePassDescriptor*);
using DispatchFn=CE(*)(CB,SEL,MTLDispatchType);
// Another library may replace these three methods after this one. The Metal HUD
// does so after the game starts, then requests an encoder from inside its hook.
// From beneath that hook, this module no longer sees the game as the caller and
// stays idle. When a new hook appears above, install these hooks again on top.
// Earlier layers remain in place and forward every call. prev...[n] is the
// implementation called by layer n.
constexpr int Layers=4;
static std::atomic<PlainFn> prevPlain[Layers];
static std::atomic<ComputeFn> prevCompute[Layers];
static std::atomic<DispatchFn> prevDispatch[Layers];
static std::atomic<int> top{-1};
static std::atomic<bool> buried;
static Class commandClass;
static os_unfair_lock layerLock=OS_UNFAIR_LOCK_INIT;
}

// Stands in for the game's compute encoder until the pass is complete.
@interface TownComputeProxy : NSObject {
@public
    __unsafe_unretained id<MTLCommandBuffer> cb;
    MTLComputePassDescriptor *descriptor;
    MTLDispatchType kind;
    uint8_t origin;                     // 0 plain, 1 descriptor, 2 dispatch type
    bool simple, ended;
    id<MTLComputeCommandEncoder> real;  // set once an unrecorded call arrives
    NSString *label;
    fast::Record rec;
}
- (id<MTLComputeCommandEncoder>)create:(bool)concurrent;
@end

namespace fast {
static inline uint64_t u64(const uint8_t *p) { uint64_t v; memcpy(&v,p,8); return v; }
static inline uint32_t u32(const uint8_t *p) { uint32_t v; memcpy(&v,p,4); return v; }

// ---- allow-list ------------------------------------------------------------
static bool number(NSString *s,uint32_t limit,uint32_t &out) {
    const NSUInteger n=s.length;
    if(!n || n>9) return false;
    uint32_t v=0;
    for(NSUInteger i=0;i<n;i++) {
        const unichar c=[s characterAtIndex:i];
        if(c<'0' || c>'9') return false;
        v=v*10+(c-'0');
    }
    if(v>limit) return false;
    out=v;
    return true;
}
static NSData *digest(NSString *hex) {
    if(hex.length!=64) return nil;
    uint8_t raw[32];
    for(int i=0;i<64;i++) {
        const unichar c=[hex characterAtIndex:i];
        int v;
        if(c>='0' && c<='9') v=c-'0';
        else if(c>='a' && c<='f') v=c-'a'+10;
        else return nil;
        raw[i/2]=i%2 ? (uint8_t)(raw[i/2]|v) : (uint8_t)(v<<4);
    }
    return [NSData dataWithBytes:raw length:32];
}
// name block slot ident many index grid loads, as in shaders.allow_line.
static TownFacts *parseFacts(NSArray<NSString*> *f) {
    if(f.count!=8) return nil;
    TownFacts *t=[TownFacts new];
    NSString *name=f[0];
    if(!name.length || name.length>31) return nil;
    for(NSUInteger i=0;i<name.length;i++) {
        const unichar c=[name characterAtIndex:i];
        if(!((c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='_')) return nil;
        t->name[i]=(char)c;
    }
    uint32_t flag=0;
    if(!number(f[1],248,t->block) || t->block<24 || t->block%8) return nil;
    if(!number(f[2],65535,t->slot) || t->slot<4 || t->slot%4) return nil;
    if(!number(f[3],65535,t->ident) || t->ident<4 || t->ident%4) return nil;
    if(!number(f[4],4092,t->many) || t->many<4 || t->many%4) return nil;
    if(!number(f[5],1,flag)) return nil;
    t->index=flag;
    t->uses[1]=true;
    t->last[1]=4;
    NSArray<NSString*> *grid=[f[6] componentsSeparatedByString:@","];
    if(!grid.count || grid.count>4) return nil;
    for(NSString *g in grid) {
        uint32_t e=0;
        if(!number(g,63,e) || e==0 || e==2 || e==4) return nil;
        for(unsigned i=0;i<t->grids;i++) if(t->grid[i]==e) return nil;
        t->grid[t->grids++]=(uint8_t)e;
        t->last[1]=std::max<uint8_t>(t->last[1],(uint8_t)e);
    }
    NSArray<NSString*> *loads=[f[7] componentsSeparatedByString:@","];
    if(!loads.count || loads.count>16) return nil;
    bool emitters=false;
    for(NSString *l in loads) {
        NSArray<NSString*> *pair=[l componentsSeparatedByString:@":"];
        uint32_t table=0,e=0;
        if(pair.count!=2 || !number(pair[0],2,table) || !number(pair[1],63,e)) return nil;
        if(table==1) {
            if(e==0 || e==2) return nil;
            for(unsigned i=0;i<t->grids;i++) if(t->grid[i]==e) return nil;
            emitters|=e==4;
        }
        t->loadTable[t->loads]=(uint8_t)table;
        t->loadEntry[t->loads++]=(uint8_t)e;
        t->uses[table]=true;
        t->last[table]=std::max<uint8_t>(t->last[table],(uint8_t)e);
    }
    return emitters ? t : nil;
}
// Any malformed line rejects the entire list, disabling concurrency.
static bool loadList(NSString *path) {
    NSData *raw=[NSData dataWithContentsOfFile:path];
    // Shipped shaders can produce tens of thousands of allow-list lines.
    if(!raw || raw.length>64*1024*1024) return false;
    NSString *text=[[NSString alloc] initWithData:raw encoding:NSUTF8StringEncoding];
    NSArray<NSString*> *lines=[text componentsSeparatedByString:@"\n"];
    if(!lines.count || ![lines[0] isEqualToString:@"gpu-particle-update-v2"]) return false;
    auto good=[NSMutableDictionary<NSData*,TownFacts*> dictionary];
    // Thousands of shaders share a layout. One object for each distinct one.
    auto shapes=[NSMutableDictionary<NSString*,TownFacts*> dictionary];
    for(NSUInteger i=1;i<lines.count;i++) {
        NSString *line=lines[i];
        if(!line.length) continue;
        NSArray<NSString*> *f=[line componentsSeparatedByString:@" "];
        NSData *d=digest(f.count==2 ? f[1] : f[0]);
        if(!d) return false;
        if(f.count==2 && [f[0] isEqualToString:@"-"]) continue;   // a shader that was refused
        if(f.count!=9) return false;
        NSString *shape=[line substringFromIndex:65];
        TownFacts *facts=shapes[shape];
        if(!facts) {
            facts=parseFacts([f subarrayWithRange:NSMakeRange(1,8)]);
            if(!facts) return false;
            shapes[shape]=facts;
        }
        good[d]=facts;
    }
    proven=good;
    return true;
}

// ---- which compiled shader is behind a pipeline ----------------------------
struct LibraryClass { Class cls; IMP named, described; };
static LibraryClass libraryClasses[4];
static unsigned libraryClassCount;
static os_unfair_lock libraryLock=OS_UNFAIR_LOCK_INIT;

static void adopt(Object library,id<MTLFunction> fn) {
    TownFacts *facts=objc_getAssociatedObject(library,&factsKey);
    if(!facts || fn.functionType!=MTLFunctionTypeKernel) return;
    const char *name=fn.name.UTF8String;
    if(!name || strcmp(name,facts->name)) return;
    objc_setAssociatedObject(fn,&factsKey,facts,OBJC_ASSOCIATION_ASSIGN);
    stats.functions.fetch_add(1,std::memory_order_relaxed);
}
static IMP inherited(Object self,bool described) {
    IMP found=nullptr;
    os_unfair_lock_lock(&libraryLock);
    for(Class c=object_getClass(self);c && !found;c=class_getSuperclass(c))
        for(unsigned i=0;i<libraryClassCount;i++)
            if(libraryClasses[i].cls==c) { found=described?libraryClasses[i].described:libraryClasses[i].named; break; }
    os_unfair_lock_unlock(&libraryLock);
    return found;
}
typedef id (*FunctionNamed)(Object,SEL,NSString*) NS_RETURNS_RETAINED;
typedef id (*FunctionDescribed)(Object,SEL,MTLFunctionDescriptor*,NSError**) NS_RETURNS_RETAINED;
NS_RETURNS_RETAINED static id functionNamed(Object self,SEL sel,NSString *name) {
    auto prev=reinterpret_cast<FunctionNamed>(inherited(self,false));
    id fn=prev ? prev(self,sel,name) : nil;
    if(fn) adopt(self,fn);
    return fn;
}
NS_RETURNS_RETAINED static id functionDescribed(Object self,SEL sel,MTLFunctionDescriptor *desc,NSError **error) {
    auto prev=reinterpret_cast<FunctionDescribed>(inherited(self,true));
    id fn=prev ? prev(self,sel,desc,error) : nil;
    // A specialised function is not the code that was analysed.
    if(fn && desc && !desc.constantValues && !desc.specializedName) adopt(self,fn);
    return fn;
}
static void watchLibraryClass(Class cls) {
    Method named=class_getInstanceMethod(cls,@selector(newFunctionWithName:));
    Method described=class_getInstanceMethod(cls,@selector(newFunctionWithDescriptor:error:));
    if(!named || !described) return;
    os_unfair_lock_lock(&libraryLock);
    bool known=false;
    for(unsigned i=0;i<libraryClassCount;i++) known|=libraryClasses[i].cls==cls;
    const bool room=libraryClassCount<4;
    if(!known && room)
        libraryClasses[libraryClassCount++]=LibraryClass{cls,method_getImplementation(named),method_getImplementation(described)};
    os_unfair_lock_unlock(&libraryLock);
    if(known || !room) return;
    class_replaceMethod(cls,@selector(newFunctionWithName:),reinterpret_cast<IMP>(functionNamed),method_getTypeEncoding(named));
    class_replaceMethod(cls,@selector(newFunctionWithDescriptor:error:),reinterpret_cast<IMP>(functionDescribed),
                        method_getTypeEncoding(described));
}

// Match shaders.bitcode: require one function and hash its bitcode.
static void inspect(Object library,const uint8_t *bytes,size_t size) {
    static const uint8_t wrapper[4]={0xde,0xc0,0x17,0x0b};
    static const char kernel[7]={'T','Y','P','E',1,0,2};
    if(size<64 || !memmem(bytes,size,kernel,sizeof(kernel))) return;
    stats.libraries.fetch_add(1,std::memory_order_relaxed);
    auto start=static_cast<const uint8_t*>(memmem(bytes,size,"MTLB",4));
    if(!start) return;
    auto at=static_cast<const uint8_t*>(memmem(start,size-(start-bytes),wrapper,4));
    if(!at) return;
    const size_t left=size-(at-bytes);
    if(left<20 || memmem(at+4,left-4,wrapper,4)) return;
    const uint32_t off=u32(at+8), len=u32(at+12);
    if(off<20 || len<8 || (uint64_t)off+len>left) return;
    uint8_t md[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(at+off,len,md);
    NSData *key=[NSData dataWithBytes:md length:sizeof(md)];
    TownFacts *facts=proven[key];
    if(facts) {
        stats.matched.fetch_add(1,std::memory_order_relaxed);
        objc_setAssociatedObject(library,&factsKey,facts,OBJC_ASSOCIATION_ASSIGN);
        watchLibraryClass(object_getClass(library));
    }
}

typedef id (*LibraryData)(Object,SEL,dispatch_data_t,NSError**) NS_RETURNS_RETAINED;
typedef id (*LibraryURL)(Object,SEL,NSURL*,NSError**) NS_RETURNS_RETAINED;
typedef id (*LibraryFile)(Object,SEL,NSString*,NSError**) NS_RETURNS_RETAINED;
static LibraryData prevLibraryData;
static LibraryURL prevLibraryURL;
static LibraryFile prevLibraryFile;
NS_RETURNS_RETAINED static id libraryData(Object self,SEL sel,dispatch_data_t data,NSError **error) {
    id lib=prevLibraryData(self,sel,data,error);
    if(lib && data) {
        const void *bytes=nullptr;
        size_t size=0;
        dispatch_data_t flat=dispatch_data_create_map(data,&bytes,&size);
        if(flat && bytes) inspect(lib,static_cast<const uint8_t*>(bytes),size);
    }
    return lib;
}
static void inspectFile(Object lib,NSURL *url) {
    if(!url.isFileURL) return;
    NSData *d=[NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:nil];
    if(d) inspect(lib,static_cast<const uint8_t*>(d.bytes),d.length);
}
NS_RETURNS_RETAINED static id libraryURL(Object self,SEL sel,NSURL *url,NSError **error) {
    id lib=prevLibraryURL(self,sel,url,error);
    if(lib && url) inspectFile(lib,url);
    return lib;
}
NS_RETURNS_RETAINED static id libraryFile(Object self,SEL sel,NSString *path,NSError **error) {
    id lib=prevLibraryFile(self,sel,path,error);
    if(lib && path) inspectFile(lib,[NSURL fileURLWithPath:path]);
    return lib;
}

static void mark(Object state,TownFacts *facts) {
    objc_setAssociatedObject(state,&factsKey,facts,OBJC_ASSOCIATION_ASSIGN);
    stats.pipelines.fetch_add(1,std::memory_order_relaxed);
}
static TownFacts *factsOf(MTLComputePipelineDescriptor *d) {
    if(!d) return nil;
    MTLLinkedFunctions *l=d.linkedFunctions;
    if(l && (l.functions.count || l.binaryFunctions.count || l.privateFunctions.count || l.groups.count)) return nil;
    return objc_getAssociatedObject(d.computeFunction,&factsKey);
}
using Reflection=MTLAutoreleasedComputePipelineReflection*;
using Done=MTLNewComputePipelineStateCompletionHandler;
using DoneReflected=MTLNewComputePipelineStateWithReflectionCompletionHandler;
typedef id (*StateA)(Object,SEL,id<MTLFunction>,NSError**) NS_RETURNS_RETAINED;
typedef id (*StateB)(Object,SEL,id<MTLFunction>,MTLPipelineOption,Reflection,NSError**) NS_RETURNS_RETAINED;
typedef id (*StateE)(Object,SEL,MTLComputePipelineDescriptor*,MTLPipelineOption,Reflection,NSError**) NS_RETURNS_RETAINED;
using StateC=void(*)(Object,SEL,id<MTLFunction>,Done);
using StateD=void(*)(Object,SEL,id<MTLFunction>,MTLPipelineOption,DoneReflected);
using StateF=void(*)(Object,SEL,MTLComputePipelineDescriptor*,MTLPipelineOption,DoneReflected);
static StateA prevA;
static StateB prevB;
static StateC prevC;
static StateD prevD;
static StateE prevE;
static StateF prevF;
NS_RETURNS_RETAINED static id stateA(Object self,SEL sel,id<MTLFunction> fn,NSError **error) {
    id state=prevA(self,sel,fn,error);
    TownFacts *facts=objc_getAssociatedObject(fn,&factsKey);
    if(state && facts) mark(state,facts);
    return state;
}
NS_RETURNS_RETAINED static id stateB(Object self,SEL sel,id<MTLFunction> fn,MTLPipelineOption options,Reflection reflection,NSError **error) {
    id state=prevB(self,sel,fn,options,reflection,error);
    TownFacts *facts=objc_getAssociatedObject(fn,&factsKey);
    if(state && facts) mark(state,facts);
    return state;
}
static void stateC(Object self,SEL sel,id<MTLFunction> fn,Done done) {
    TownFacts *facts=objc_getAssociatedObject(fn,&factsKey);
    if(!facts || !done) return prevC(self,sel,fn,done);
    prevC(self,sel,fn,^(id<MTLComputePipelineState> state,NSError *error) {
        if(state) mark(state,facts);
        done(state,error);
    });
}
static void stateD(Object self,SEL sel,id<MTLFunction> fn,MTLPipelineOption options,DoneReflected done) {
    TownFacts *facts=objc_getAssociatedObject(fn,&factsKey);
    if(!facts || !done) return prevD(self,sel,fn,options,done);
    prevD(self,sel,fn,options,^(id<MTLComputePipelineState> state,MTLComputePipelineReflection *reflection,NSError *error) {
        if(state) mark(state,facts);
        done(state,reflection,error);
    });
}
NS_RETURNS_RETAINED static id stateE(Object self,SEL sel,MTLComputePipelineDescriptor *desc,MTLPipelineOption options,
                                     Reflection reflection,NSError **error) {
    TownFacts *facts=factsOf(desc);
    id state=prevE(self,sel,desc,options,reflection,error);
    if(state && facts) mark(state,facts);
    return state;
}
static void stateF(Object self,SEL sel,MTLComputePipelineDescriptor *desc,MTLPipelineOption options,DoneReflected done) {
    TownFacts *facts=factsOf(desc);
    if(!facts || !done) return prevF(self,sel,desc,options,done);
    prevF(self,sel,desc,options,^(id<MTLComputePipelineState> state,MTLComputePipelineReflection *reflection,NSError *error) {
        if(state) mark(state,facts);
        done(state,reflection,error);
    });
}

// ---- buffers that a texture is a view of ------------------------------------
// A shader can read the buffer through a texture view, but the pass need not
// declare that texture. Record the view on the buffer itself.
struct BufferClass { Class cls; IMP view; };
static BufferClass bufferClasses[6];
static unsigned bufferClassCount;
static char viewKey;
typedef id (*ViewFn)(Object,SEL,MTLTextureDescriptor*,NSUInteger,NSUInteger) NS_RETURNS_RETAINED;
static IMP viewOf(Class c) {
    for(;c;c=class_getSuperclass(c))
        for(unsigned i=0;i<bufferClassCount;i++) if(bufferClasses[i].cls==c) return bufferClasses[i].view;
    return nullptr;
}
NS_RETURNS_RETAINED static id textureOver(Object self,SEL sel,MTLTextureDescriptor *desc,NSUInteger offset,NSUInteger row) {
    auto prev=reinterpret_cast<ViewFn>(viewOf(object_getClass(self)));
    id texture=prev ? prev(self,sel,desc,offset,row) : nil;
    if(texture) objc_setAssociatedObject(self,&viewKey,(__bridge id)kCFBooleanTrue,OBJC_ASSOCIATION_ASSIGN);
    return texture;
}
// The classes of all buffer types returned by this device.
static bool bufferKinds(id<MTLDevice> device) {
    NSMutableArray<id<MTLBuffer>> *samples=[NSMutableArray array];
    auto keep=[&](id<MTLBuffer> b) { if(b) [samples addObject:b]; return b!=nil; };
    if(!keep([device newBufferWithLength:4096 options:MTLResourceStorageModeShared]) ||
       !keep([device newBufferWithLength:4096 options:MTLResourceStorageModePrivate])) return false;
    for(MTLStorageMode mode:{MTLStorageModeShared,MTLStorageModePrivate}) for(int placed=0;placed<2;placed++) {
        MTLHeapDescriptor *hd=[MTLHeapDescriptor new];
        hd.size=65536;
        hd.storageMode=mode;
        hd.type=placed ? MTLHeapTypePlacement : MTLHeapTypeAutomatic;
        id<MTLHeap> heap=[device newHeapWithDescriptor:hd];
        const MTLResourceOptions options=mode<<MTLResourceStorageModeShift;
        if(!heap || !keep(placed ? [heap newBufferWithLength:4096 options:options offset:0]
                                 : [heap newBufferWithLength:4096 options:options])) return false;
    }
    const SEL view=@selector(newTextureWithDescriptor:offset:bytesPerRow:);
    for(id<MTLBuffer> b in samples) {
        Class cls=object_getClass(b);
        Method m=class_getInstanceMethod(cls,view);
        if(!m || method_getNumberOfArguments(m)!=5) return false;
        bool known=false;
        for(unsigned i=0;i<bufferClassCount;i++) known|=bufferClasses[i].cls==cls;
        if(known) continue;
        if(bufferClassCount==6) return false;
        bufferClasses[bufferClassCount++]=BufferClass{cls,method_getImplementation(m)};
    }
    return bufferClassCount>0;
}

// ---- what a pass may touch --------------------------------------------------
enum Kind : uint8_t { Unseen, Buffer, Texture, Other };
struct ClassKind { std::atomic<void*> cls{nullptr}; std::atomic<uint8_t> kind{Unseen}; };
static ClassKind classKinds[24];
static Kind kindOf(Object o) {
    void *cls=(__bridge void*)object_getClass(o);
    for(auto &k:classKinds) {
        void *seen=k.cls.load(std::memory_order_acquire);
        if(!seen) break;
        if(seen==cls) {
            const uint8_t kind=k.kind.load(std::memory_order_acquire);
            if(kind) return (Kind)kind;
            break;
        }
    }
    // Do not rely on buffers whose texture views cannot be tracked.
    const Kind kind=[o conformsToProtocol:@protocol(MTLBuffer)] ? (viewOf(object_getClass(o)) ? Buffer : Other) :
        [o conformsToProtocol:@protocol(MTLTexture)] ? Texture : Other;
    for(auto &k:classKinds) {
        void *empty=nullptr;
        if(k.cls.compare_exchange_strong(empty,cls,std::memory_order_acq_rel) || empty==cls) {
            k.kind.store(kind,std::memory_order_release);
            break;
        }
    }
    return kind;
}

struct Span { uint64_t lo, len; const uint8_t *ptr; bool viewed; };
// Buffers the pass declared or bound, by GPU address. Built once per pass.
struct Scene {
    static constexpr unsigned Room=160;
    Span spans[Room];
    unsigned count=0;
    Span views[16];                    // buffers that some declared texture is a view of
    unsigned viewCount=0;
    uintptr_t seen[2048]={};
    struct Memo { uint64_t va, key; } memo[32]={};
    Object topObject=nil;
    uint64_t topAddress=0;

    bool note(Object o) {
        if(!o) return true;
        const auto p=(uintptr_t)(__bridge void*)o;
        unsigned slot=(unsigned)((p>>4)*0x9E3779B1u)&2047;
        for(unsigned probes=0;seen[slot];slot=(slot+1)&2047) {
            if(seen[slot]==p) return true;
            if(++probes>1500) return false;
        }
        seen[slot]=p;
        const Kind kind=kindOf(o);
        if(kind==Buffer) {
            if(count==Room) return false;
            id<MTLBuffer> b=o;
            // Only memory that the CPU is allowed to see is ever read here.
            const bool visible=b.storageMode!=MTLStorageModePrivate;
            spans[count++]=Span{b.gpuAddress,b.length,visible ? static_cast<const uint8_t*>(b.contents) : nullptr,
                                objc_getAssociatedObject(o,&viewKey)!=nil};
        } else if(kind==Texture) {
            id<MTLTexture> t=o;
            for(int depth=0;t && depth<4;depth++,t=t.parentTexture) {
                id<MTLBuffer> parent=t.buffer;
                if(!parent) continue;
                const uint64_t lo=parent.gpuAddress;
                bool known=false;
                for(unsigned i=0;i<viewCount;i++) known|=views[i].lo==lo;
                if(known) break;
                if(viewCount==16) return false;
                views[viewCount++]=Span{lo,parent.length,nullptr,true};
                break;
            }
        }
        return true;
    }
    bool build(const Record &rec) {
        for(const Cmd &c:rec.cmds) {
            if(c.op==OpBuffer || c.op==OpUse) { if(!note(rec.objects[c.obj])) return false; }
            else if(c.op==OpBuffers || c.op==OpUseMany)
                for(uint32_t i=0;i<c.n;i++) if(!note(rec.objects[c.obj+i])) return false;
        }
        return true;
    }
    const Span *find(uint64_t va,uint64_t need,unsigned &hint) {
        if(hint<count) {
            const Span &s=spans[hint];
            if(va-s.lo<s.len) return s.len-(va-s.lo)>=need ? &s : nullptr;
        }
        for(unsigned i=0;i<count;i++) {
            const Span &s=spans[i];
            if(va-s.lo<s.len) {
                hint=i;
                return s.len-(va-s.lo)>=need ? &s : nullptr;
            }
        }
        return nullptr;
    }
    // Two addresses inside one declared buffer are the same resource. The top
    // bit says that the address belongs to a buffer of this pass.
    uint64_t key(uint64_t va) {
        Memo &m=memo[(va*0x9E3779B97F4A7C15ull)>>59];
        if(m.va==va && m.key) return m.key;
        unsigned hint=count;
        const Span *s=find(va,1,hint);
        m.va=va;
        m.key=s ? (1ull<<63)|(uint64_t)(s-spans) : va;
        return m.key;
    }
    bool viewed(uint64_t va) const {
        for(unsigned i=0;i<viewCount;i++) if(va-views[i].lo<views[i].len) return true;
        for(unsigned i=0;i<count;i++) if(va-spans[i].lo<spans[i].len) return spans[i].viewed;
        return false;
    }
};

// What one proven dispatch writes and reads, and which emitters it updates.
struct Roles {
    uint64_t records, emitters, index;
    uint64_t plain[2], atom[4], read[24];
    unsigned plains, atoms, reads;
    const uint8_t *ids;
    uint32_t stride, slots, count;
    const uint8_t *table;              // the emitter records, when the CPU can see them
    uint64_t room;
};
static bool among(const uint64_t *list,unsigned n,uint64_t key) {
    for(unsigned i=0;i<n;i++) if(list[i]==key) return true;
    return false;
}
struct Hints { unsigned top=~0u, table[3]={~0u,~0u,~0u}, block=~0u, emit=~0u; };
// t is the dispatch's top-level table, room is its readable byte count, and
// where is its GPU address when the table resides in a buffer.
static Why examine(const TownFacts *f,Scene &scene,Hints &hints,const uint8_t *t,uint64_t room,uint64_t where,
                   uint64_t extent,Roles &r) {
    if(!t || room<std::max<uint64_t>(24,f->block+8)) return NoTop;
    const uint8_t *table[3]={};
    uint64_t bindings[5];              // the binding data is read by the shader as well
    unsigned bound=0;
    if(where) bindings[bound++]=where;
    for(int k=0;k<3;k++) {
        if(!f->uses[k]) continue;
        const uint64_t va=u64(t+8*k);
        const Span *ts=scene.find(va,24*(f->last[k]+1u),hints.table[k]);
        if(!ts || !ts->ptr) return NoTable;
        table[k]=ts->ptr+(va-ts->lo);
        bindings[bound++]=va;
    }
    r.records=u64(table[1]);
    r.emitters=u64(table[1]+24*4);
    r.index=f->index ? u64(table[1]+24*2) : 0;
    if(!r.records || !r.emitters || (f->index && !r.index)) return Mixed;
    r.plains=r.atoms=r.reads=0;
    // Every write target must be a buffer declared by this pass, so no untracked
    // address can alias the same memory.
    r.plain[r.plains++]=scene.key(r.records);
    if(f->index) r.plain[r.plains++]=scene.key(r.index);
    for(unsigned i=0;i<r.plains;i++) if(!(r.plain[i]>>63)) return Stray;
    if(scene.viewed(r.records) || (f->index && scene.viewed(r.index))) return Viewed;
    for(unsigned i=0;i<f->grids;i++) {
        const uint64_t va=u64(table[1]+24*f->grid[i]);
        if(!va) return Mixed;
        if(scene.viewed(va)) return Viewed;
        const uint64_t k=scene.key(va);
        if(!(k>>63)) return Stray;
        if(among(r.plain,r.plains,k)) return Mixed;
        if(!among(r.atom,r.atoms,k)) r.atom[r.atoms++]=k;
    }
    if(r.plains==2 && r.plain[0]==r.plain[1]) return Mixed;
    for(unsigned i=0;i<f->loads;i++) {
        const uint64_t va=u64(table[f->loadTable[i]]+24*f->loadEntry[i]);
        if(!va) continue;
        const uint64_t k=scene.key(va);
        if(among(r.plain,r.plains,k) || among(r.atom,r.atoms,k)) return Mixed;
        if(!among(r.read,r.reads,k)) r.read[r.reads++]=k;
    }
    const uint64_t cv=u64(t+f->block);
    const Span *cs=scene.find(cv,f->many+4u,hints.block);
    if(!cs || !cs->ptr) return NoBlock;
    bindings[bound++]=cv;
    for(unsigned i=0;i<bound;i++) {
        const uint64_t k=scene.key(bindings[i]);
        if(among(r.plain,r.plains,k) || among(r.atom,r.atoms,k)) return Mixed;
        if(!among(r.read,r.reads,k)) r.read[r.reads++]=k;
    }
    const uint8_t *c=cs->ptr+(cv-cs->lo);
    const uint64_t avail=cs->len-(cv-cs->lo);
    const uint32_t count=u32(c), slots=u32(c+f->many);
    if(!count || !slots || slots>65536 || !extent) return BadCounts;
    // Slots beyond the dispatched threads are never touched by this dispatch.
    const uint64_t reached=(extent+count-1)/count;
    r.slots=(uint32_t)std::min<uint64_t>(slots,reached);
    if((uint64_t)(r.slots-1)*f->slot+f->ident+4>avail) return BadCounts;
    r.ids=c+f->ident;
    r.stride=f->slot;
    r.count=count;
    r.table=nullptr;
    r.room=0;
    const Span *es=scene.find(r.emitters,4,hints.emit);
    if(es && es->ptr) {
        r.table=es->ptr+(r.emitters-es->lo);
        r.room=es->len-(r.emitters-es->lo);
    }
    return Fine;
}

// Dispatches that may overlap: same particle store, no emitter twice, and no
// buffer that one of them writes while another reads it.
struct Wave {
    unsigned count=0;
    uint64_t records=0, emitters=0, index=0;
    uint64_t plain[4], atom[8], read[48];
    unsigned plains=0, atoms=0, reads=0;
    bool fits(const Roles &r) const {
        if(!count) return true;
        if(r.records!=records || r.emitters!=emitters || (r.index && index && r.index!=index)) return false;
        for(unsigned i=0;i<r.plains;i++) if(among(atom,atoms,r.plain[i]) || among(read,reads,r.plain[i])) return false;
        for(unsigned i=0;i<r.atoms;i++) if(among(plain,plains,r.atom[i]) || among(read,reads,r.atom[i])) return false;
        for(unsigned i=0;i<r.reads;i++) if(among(plain,plains,r.read[i]) || among(atom,atoms,r.read[i])) return false;
        // Room for what this dispatch would add to the lists.
        unsigned more[3]={};
        for(unsigned i=0;i<r.plains;i++) more[0]+=!among(plain,plains,r.plain[i]);
        for(unsigned i=0;i<r.atoms;i++) more[1]+=!among(atom,atoms,r.atom[i]);
        for(unsigned i=0;i<r.reads;i++) more[2]+=!among(read,reads,r.read[i]);
        return plains+more[0]<=4 && atoms+more[1]<=8 && reads+more[2]<=48;
    }
    void add(const Roles &r) {
        ++count;
        records=r.records;
        emitters=r.emitters;
        if(r.index) index=r.index;
        for(unsigned i=0;i<r.plains;i++) if(!among(plain,plains,r.plain[i])) plain[plains++]=r.plain[i];
        for(unsigned i=0;i<r.atoms;i++) if(!among(atom,atoms,r.atom[i])) atom[atoms++]=r.atom[i];
        for(unsigned i=0;i<r.reads;i++) if(!among(read,reads,r.read[i])) read[reads++]=r.read[i];
    }
};
// The emitter record of the analysed shader family: 40 words, field 35 is the
// first particle of the emitter (EMITTER and BASE_FIELD in shaders.py).
constexpr uint64_t EmitterBytes=160, FirstParticle=140;
static thread_local std::vector<uint32_t> stamps;
static thread_local uint32_t stampNow;
static thread_local std::vector<uint64_t> owned;   // particle ranges of the wave, first<<32|end, sorted
static thread_local std::vector<uint8_t> marks;
static void nextStamp() {
    owned.clear();
    if(++stampNow==0) {
        std::fill(stamps.begin(),stamps.end(),0);
        stampNow=1;
    }
}
// Fine if this dispatch shares neither emitters nor particles with the wave.
// If emitter records are unreadable, emitter IDs alone decide.
static Why enter(const Roles &r) {
    for(uint32_t s=0;s<r.slots;s++) {
        const uint32_t e=u32(r.ids+(uint64_t)s*r.stride);
        const uint64_t at=e*EmitterBytes+FirstParticle;
        if(e>=(1u<<20)) return Repeats;
        if(r.table && at+4>r.room) return Ranges;
        if(e>=stamps.size()) stamps.resize(std::max<size_t>(4096,2*(size_t)e+2),0);
        if(stamps[e]==stampNow) return Repeats;
        stamps[e]=stampNow;
        if(!r.table) continue;
        const uint64_t lo=u32(r.table+at), hi=std::min<uint64_t>(lo+r.count,0xffffffffull);
        const uint64_t item=lo<<32|hi;
        auto next=std::lower_bound(owned.begin(),owned.end(),item);
        if(next!=owned.end() && (*next>>32)<hi) return Ranges;
        if(next!=owned.begin() && (uint32_t)*(next-1)>lo) return Ranges;
        owned.insert(next,item);
    }
    return Fine;
}

struct Plan { unsigned joined=0, barriers=0, waves=0, unknown=0, blind=0; };
// Decide which dispatches need a preceding barrier to preserve the original order.
static bool analyse(const Record &rec,Plan &plan) {
    if(rec.heaps) {
        stats.heaps.fetch_add(1,std::memory_order_relaxed);
        return false;
    }
    Scene *scene=new Scene;
    std::unique_ptr<Scene> owner(scene);
    if(!scene->build(rec)) {
        stats.crowded.fetch_add(1,std::memory_order_relaxed);
        return false;
    }
    marks.assign(rec.dispatches,0);
    Hints hints;
    Wave wave;
    nextStamp();
    bool open=false, member=false;
    Object top=nil;                    // the buffer at index 2, or
    const uint8_t *loose=nullptr;      // bytes the game handed over for index 2
    uint64_t offset=0, looseRoom=0;
    const TownFacts *facts=nil;
    unsigned d=0;
    for(const Cmd &c:rec.cmds) {
        switch(c.op) {
        case OpPipeline: facts=(__bridge TownFacts*)(void*)(uintptr_t)c.x; break;
        case OpBuffer: if(c.a==2) { top=rec.objects[c.obj]; offset=c.x; loose=nullptr; } break;
        case OpOffset: if(c.a==2) { offset=c.x; loose=nullptr; } break;
        case OpBuffers:
            if(c.a<=2 && 2<c.a+c.n) { top=rec.objects[c.obj+(2-c.a)]; offset=rec.words[c.x+(2-c.a)]; loose=nullptr; }
            break;
        case OpBytes: if(c.a==2) { top=nil; loose=rec.bytes.data()+c.x; looseRoom=c.n; } break;
        case OpGroups: case OpThreads: case OpIndirect: {
            Roles roles;
            bool known=false;
            if(c.op!=OpIndirect && facts) {
                const uint8_t *t=loose;
                uint64_t room=loose ? looseRoom : 0, where=0;
                if(!loose && top) {
                    if(scene->topObject!=top) {
                        scene->topObject=top;
                        scene->topAddress=((id<MTLBuffer>)top).gpuAddress;
                    }
                    where=scene->topAddress+offset;
                    const Span *s=scene->find(where,1,hints.top);
                    if(s && s->ptr) {
                        t=s->ptr+(where-s->lo);
                        room=s->len-(where-s->lo);
                    }
                }
                const MTLSize g=rec.sizes[c.a], b=rec.sizes[c.a+1];
                const uint64_t w=c.op==OpGroups ? g.width*b.width : g.width;
                const uint64_t h=c.op==OpGroups ? g.height*b.height : g.height;
                const uint64_t z=c.op==OpGroups ? g.depth*b.depth : g.depth;
                const uint64_t extent=w && h && z ? w+h+z-2 : 0;
                const Why why=examine(facts,*scene,hints,t,room,where,extent,roles);
                known=why==Fine;
                if(!known) stats.reason[why].fetch_add(1,std::memory_order_relaxed);
            }
            Why joining=Fine;
            if(known && member && wave.fits(roles) && (joining=enter(roles))==Fine) {
                wave.add(roles);
                ++plan.joined;
            } else {
                // Different emitters are not expected to share particles.
                if(joining==Ranges) stats.reason[Ranges].fetch_add(1,std::memory_order_relaxed);
                marks[d]=open;
                plan.barriers+=open;
                wave=Wave();
                nextStamp();
                const Why alone=known ? enter(roles) : Fine;
                member=known && alone==Fine;
                if(known && !member) stats.reason[alone].fetch_add(1,std::memory_order_relaxed);
                if(member) { wave.add(roles); ++plan.waves; }
                else { ++plan.unknown; nextStamp(); }
            }
            if(known && !roles.table) ++plan.blind;
            open=true;
            ++d;
        } break;
        default: break;
        }
    }
    return true;
}

static void replay(const Record &rec,CE e,const uint8_t *before) {
    using Resources=__unsafe_unretained id<MTLResource> const*;
    unsigned d=0;
    for(const Cmd &c:rec.cmds) {
        Object o=c.obj<rec.objects.size() ? rec.objects[c.obj] : nil;
        auto many=reinterpret_cast<void const*>(rec.objects.data()+c.obj);
        switch(c.op) {
        case OpPipeline: [e setComputePipelineState:o]; break;
        case OpBuffer: [e setBuffer:o offset:c.x atIndex:c.a]; break;
        case OpOffset: [e setBufferOffset:c.x atIndex:c.a]; break;
        case OpBuffers:
            [e setBuffers:static_cast<__unsafe_unretained id<MTLBuffer> const*>(many) offsets:rec.words.data()+c.x
                withRange:NSMakeRange(c.a,c.n)];
            break;
        case OpBytes: [e setBytes:rec.bytes.data()+c.x length:c.n atIndex:c.a]; break;
        case OpTexture: [e setTexture:o atIndex:c.a]; break;
        case OpTextures:
            [e setTextures:static_cast<__unsafe_unretained id<MTLTexture> const*>(many) withRange:NSMakeRange(c.a,c.n)];
            break;
        case OpSampler: [e setSamplerState:o atIndex:c.a]; break;
        case OpSamplers:
            [e setSamplerStates:static_cast<__unsafe_unretained id<MTLSamplerState> const*>(many) withRange:NSMakeRange(c.a,c.n)];
            break;
        case OpMemory: [e setThreadgroupMemoryLength:c.x atIndex:c.a]; break;
        case OpUse: [e useResource:o usage:c.a]; break;
        case OpUseMany: [e useResources:static_cast<Resources>(many) count:c.n usage:c.a]; break;
        case OpHeap: [e useHeap:o]; break;
        case OpHeaps: [e useHeaps:static_cast<__unsafe_unretained id<MTLHeap> const*>(many) count:c.n]; break;
        case OpGroups: case OpThreads: case OpIndirect:
            if(before && before[d]) [e memoryBarrierWithScope:MTLBarrierScopeBuffers|MTLBarrierScopeTextures];
            ++d;
            if(c.op==OpGroups) [e dispatchThreadgroups:rec.sizes[c.a] threadsPerThreadgroup:rec.sizes[c.a+1]];
            else if(c.op==OpThreads) [e dispatchThreads:rec.sizes[c.a] threadsPerThreadgroup:rec.sizes[c.a+1]];
            else [e dispatchThreadgroupsWithIndirectBuffer:o indirectBufferOffset:c.x threadsPerThreadgroup:rec.sizes[c.a+1]];
            break;
        case OpBarrier: [e memoryBarrierWithScope:c.a]; break;
        case OpBarrierFor: [e memoryBarrierWithResources:static_cast<Resources>(many) count:c.n]; break;
        case OpUpdateFence: [e updateFence:o]; break;
        case OpWaitFence: [e waitForFence:o]; break;
        case OpPush: [e pushDebugGroup:o]; break;
        case OpPop: [e popDebugGroup]; break;
        case OpSignpost: [e insertDebugSignpost:o]; break;
        }
    }
}

static std::atomic<int64_t> lastReport;
static int64_t milliseconds() {
    using namespace std::chrono;
    return duration_cast<std::chrono::milliseconds>(steady_clock::now().time_since_epoch()).count();
}
// Counters only. refused follows Why order; passes reports analysed passes left
// serial because of heaps / too many resources / too few to gain; gates reports
// passes skipped before analysis (see Stats).
static void report(bool final) {
    char why[200];
    int used=0;
    for(int i=1;i<Reasons;i++)
        used+=snprintf(why+used,sizeof(why)-used,"%s%llu",i>1?"/":"",stats.reason[i].load());
    fprintf(stderr,"TownFast%s libraries=%llu matched=%llu functions=%llu pipelines=%llu encoders=%llu analysed=%llu "
            "converted=%llu dispatches=%llu joined=%llu barriers=%llu waves=%llu unknown=%llu forwarded=%llu "
            "errors=%llu blind=%llu alive=%lld passes=%llu/%llu/%llu refused=%s outside=%llu beneath=%llu "
            "layers=%d gates=%llu/%llu/%llu/%llu seen=%llu known=%llu\n",final?" total":"",
            stats.libraries.load(),stats.matched.load(),stats.functions.load(),stats.pipelines.load(),
            stats.encoders.load(),stats.analysed.load(),stats.converted.load(),stats.dispatches.load(),
            stats.joined.load(),stats.barriers.load(),stats.waves.load(),stats.unknown.load(),
            stats.forwarded.load(),stats.errors.load(),stats.blind.load(),
            (long long)stats.alive.load(),stats.heaps.load(),stats.crowded.load(),stats.few.load(),why,
            stats.outside.load(),stats.beneath.load(),top.load()+1,
            stats.gate[0].load(),stats.gate[1].load(),stats.gate[2].load(),stats.gate[3].load(),
            stats.seen.load(),stats.known.load());
}
// Print counters every 15 seconds while compute passes are being requested,
// whether or not any pass is converted.
static void tick() {
    const int64_t now=milliseconds();
    int64_t last=lastReport.load(std::memory_order_relaxed);
    if(now-last>15000 && lastReport.compare_exchange_strong(last,now)) report(false);
}

// The pass is complete. Send it to Metal, using concurrency only where proven.
static void finish(TownComputeProxy *p) {
    Record &rec=p->rec;
    Plan plan;
    bool convert=false;
    stats.seen.fetch_add(rec.dispatches,std::memory_order_relaxed);
    stats.known.fetch_add(rec.proven,std::memory_order_relaxed);
    const int gate=p->kind!=MTLDispatchTypeSerial ? 0 : !p->simple ? 1 : rec.blocked ? 2 : rec.proven<6 ? 3 : -1;
    if(gate>=0) stats.gate[gate].fetch_add(1,std::memory_order_relaxed);
    else if(!stopped.load(std::memory_order_relaxed)) {
        stats.analysed.fetch_add(1,std::memory_order_relaxed);
        if(analyse(rec,plan)) {
            convert=plan.joined>=4;
            if(!convert) stats.few.fetch_add(1,std::memory_order_relaxed);
        }
    }
    CE e=[p create:convert];
    if(e) {
        replay(rec,e,convert?marks.data():nullptr);
        [e endEncoding];
    }
    if(convert && e) {
        stats.converted.fetch_add(1,std::memory_order_relaxed);
        stats.dispatches.fetch_add(rec.dispatches,std::memory_order_relaxed);
        stats.joined.fetch_add(plan.joined,std::memory_order_relaxed);
        stats.barriers.fetch_add(plan.barriers,std::memory_order_relaxed);
        stats.waves.fetch_add(plan.waves,std::memory_order_relaxed);
        stats.unknown.fetch_add(plan.unknown,std::memory_order_relaxed);
        stats.blind.fetch_add(plan.blind,std::memory_order_relaxed);
        // A failed command buffer ends the experiment for this session.
        [p->cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if(done.status!=MTLCommandBufferStatusError) return;
            stats.errors.fetch_add(1,std::memory_order_relaxed);
            if(!stopped.exchange(true)) fprintf(stderr,"TownMetalError fast status=%lu\n",(unsigned long)done.status);
        }];
    }
    rec.clear();
    tick();
}

static inline bool fromGame(void *address) {
    return (uintptr_t)address-gameLo<gameHi-gameLo;
}
static bool plainDescriptor(MTLComputePassDescriptor *d) {
    for(NSUInteger i=0;i<4;i++) if(d.sampleBufferAttachments[i].sampleBuffer) return false;
    return true;
}
static CE wrap(CB cb,MTLComputePassDescriptor *desc,MTLDispatchType kind,uint8_t origin) {
    TownComputeProxy *p=[TownComputeProxy new];
    p->cb=cb;
    p->kind=kind;
    p->origin=origin;
    p->simple=true;
    if(desc) {
        p->descriptor=[desc copy];
        p->simple=plainDescriptor(desc);
    }
    // Lives as long as the command buffer, like a real encoder.
    NSMutableArray *list=objc_getAssociatedObject(cb,&proxiesKey);
    if(!list) {
        list=[NSMutableArray arrayWithCapacity:8];
        objc_setAssociatedObject(cb,&proxiesKey,list,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    [list addObject:p];
    stats.encoders.fetch_add(1,std::memory_order_relaxed);
    stats.alive.fetch_add(1,std::memory_order_relaxed);
    return (CE)p;
}
static SEL creator(int which) {
    return which==0 ? @selector(computeCommandEncoder) :
           which==1 ? @selector(computeCommandEncoderWithDescriptor:) : @selector(computeCommandEncoderWithDispatchType:);
}
static IMP hookOf(int which,int layer);
static void lay(int layer);
// Keeps the hooks outermost. Costs three lookups when nothing has changed.
static void surface() {
    if(buried.load(std::memory_order_relaxed)) return;
    const int t=top.load(std::memory_order_acquire);
    bool covered=false;
    for(int i=0;i<3 && !covered;i++) covered=class_getMethodImplementation(commandClass,creator(i))!=hookOf(i,t);
    if(!covered) return;
    bool raised=false, full=false;
    os_unfair_lock_lock(&layerLock);
    if(top.load(std::memory_order_relaxed)==t) {
        if(t+1<Layers) { lay(t+1); raised=true; }
        else full=!buried.exchange(true);
    }
    os_unfair_lock_unlock(&layerLock);
    if(raised) fprintf(stderr,"TownFast raised layers=%d\n",t+2);
    if(full) fprintf(stderr,"TownFast buried layers=%d\n",Layers);
}
// Record only encoders requested directly by the game, and only at the outermost
// layer. Metal, MetalFX, the Metal HUD, and the Steam overlay still receive real
// encoders.
static bool mine(int layer,void *from) {
    if(layer!=top.load(std::memory_order_acquire)) {
        stats.beneath.fetch_add(1,std::memory_order_relaxed);
        tick();
        return false;
    }
    if(fromGame(from)) return true;
    stats.outside.fetch_add(1,std::memory_order_relaxed);
    surface();
    tick();
    return false;
}
template<int L> __attribute__((noinline)) static CE plain(CB cb,SEL sel) {
    void *from=__builtin_return_address(0);
    if(!busy && mine(L,from)) return wrap(cb,nil,MTLDispatchTypeSerial,0);
    return prevPlain[L].load(std::memory_order_relaxed)(cb,sel);
}
template<int L> __attribute__((noinline)) static CE compute(CB cb,SEL sel,MTLComputePassDescriptor *desc) {
    void *from=__builtin_return_address(0);
    if(!busy && desc && mine(L,from)) return wrap(cb,desc,desc.dispatchType,1);
    return prevCompute[L].load(std::memory_order_relaxed)(cb,sel,desc);
}
template<int L> __attribute__((noinline)) static CE dispatchType(CB cb,SEL sel,MTLDispatchType kind) {
    void *from=__builtin_return_address(0);
    if(!busy && mine(L,from)) return wrap(cb,nil,kind,2);
    return prevDispatch[L].load(std::memory_order_relaxed)(cb,sel,kind);
}
template<int L> static IMP hook(int which) {
    return which==0 ? reinterpret_cast<IMP>(&plain<L>) :
           which==1 ? reinterpret_cast<IMP>(&compute<L>) : reinterpret_cast<IMP>(&dispatchType<L>);
}
static_assert(Layers==4,"one case per layer below");
static IMP hookOf(int which,int layer) {
    switch(layer) {
    case 0: return hook<0>(which);
    case 1: return hook<1>(which);
    case 2: return hook<2>(which);
    default: return hook<3>(which);
    }
}
static void below(int which,int layer,IMP imp) {
    if(which==0) prevPlain[layer].store(reinterpret_cast<PlainFn>(imp));
    else if(which==1) prevCompute[layer].store(reinterpret_cast<ComputeFn>(imp));
    else prevDispatch[layer].store(reinterpret_cast<DispatchFn>(imp));
}
// Add one hook layer above the current implementation. The caller holds layerLock,
// unless no other thread can reach this code yet.
static void lay(int layer) {
    for(int i=0;i<3;i++) {
        const SEL s=creator(i);
        Method m=class_getInstanceMethod(commandClass,s);
        IMP under=method_getImplementation(m);
        below(i,layer,under);
        // Use the implementation actually replaced if another hook slipped in first.
        IMP was=class_replaceMethod(commandClass,s,hookOf(i,layer),method_getTypeEncoding(m));
        if(was && was!=under) below(i,layer,was);
    }
    top.store(layer,std::memory_order_release);
}

static bool findGame() {
    for(uint32_t i=0,n=_dyld_image_count();i<n;i++) {
        auto h=reinterpret_cast<const mach_header_64*>(_dyld_get_image_header(i));
        if(!h || h->magic!=MH_MAGIC_64 || h->filetype!=MH_EXECUTE) continue;
        const intptr_t slide=_dyld_get_image_vmaddr_slide(i);
        auto lc=reinterpret_cast<const load_command*>(h+1);
        for(uint32_t k=0;k<h->ncmds;k++) {
            if(lc->cmd==LC_SEGMENT_64) {
                auto seg=reinterpret_cast<const segment_command_64*>(lc);
                if(!strcmp(seg->segname,"__TEXT")) {
                    gameLo=seg->vmaddr+slide;
                    gameHi=gameLo+seg->vmsize;
                    return gameHi>gameLo;
                }
            }
            lc=reinterpret_cast<const load_command*>(reinterpret_cast<const char*>(lc)+lc->cmdsize);
        }
    }
    return false;
}
template<class Fn> static void swap(Class cls,SEL s,Fn replacement,Fn &original) {
    Method m=class_getInstanceMethod(cls,s);
    original=reinterpret_cast<Fn>(method_getImplementation(m));
    class_replaceMethod(cls,s,reinterpret_cast<IMP>(replacement),method_getTypeEncoding(m));
}
// Everything that can fail is checked before the first method is replaced.
static bool ready(id<MTLDevice> device,Class command,Class encoder,NSString *list) {
    static const SEL deviceCalls[]={@selector(newLibraryWithData:error:),@selector(newLibraryWithURL:error:),
        @selector(newLibraryWithFile:error:),@selector(newComputePipelineStateWithFunction:error:),
        @selector(newComputePipelineStateWithFunction:options:reflection:error:),
        @selector(newComputePipelineStateWithFunction:completionHandler:),
        @selector(newComputePipelineStateWithFunction:options:completionHandler:),
        @selector(newComputePipelineStateWithDescriptor:options:reflection:error:),
        @selector(newComputePipelineStateWithDescriptor:options:completionHandler:)};
    for(SEL s:deviceCalls) if(!class_getInstanceMethod(object_getClass(device),s)) return false;
    for(SEL s:{@selector(computeCommandEncoder),@selector(computeCommandEncoderWithDescriptor:),
               @selector(computeCommandEncoderWithDispatchType:)})
        if(!class_getInstanceMethod(command,s)) return false;
    if(!encoder || !findGame()) return false;
    if(@available(macOS 13,*)) {} else return false;
    return bufferKinds(device) && loadList(list);
}
static void install(id<MTLDevice> device,Class command,Class encoder) {
    Class dev=object_getClass(device);
    encoderClass=encoder;
    lastReport=milliseconds();
    swap(dev,@selector(newLibraryWithData:error:),libraryData,prevLibraryData);
    swap(dev,@selector(newLibraryWithURL:error:),libraryURL,prevLibraryURL);
    swap(dev,@selector(newLibraryWithFile:error:),libraryFile,prevLibraryFile);
    swap(dev,@selector(newComputePipelineStateWithFunction:error:),stateA,prevA);
    swap(dev,@selector(newComputePipelineStateWithFunction:options:reflection:error:),stateB,prevB);
    swap(dev,@selector(newComputePipelineStateWithFunction:completionHandler:),stateC,prevC);
    swap(dev,@selector(newComputePipelineStateWithFunction:options:completionHandler:),stateD,prevD);
    swap(dev,@selector(newComputePipelineStateWithDescriptor:options:reflection:error:),stateE,prevE);
    swap(dev,@selector(newComputePipelineStateWithDescriptor:options:completionHandler:),stateF,prevF);
    for(unsigned i=0;i<bufferClassCount;i++) {
        const SEL view=@selector(newTextureWithDescriptor:offset:bytesPerRow:);
        class_replaceMethod(bufferClasses[i].cls,view,reinterpret_cast<IMP>(textureOver),
                            method_getTypeEncoding(class_getInstanceMethod(bufferClasses[i].cls,view)));
    }
    commandClass=command;
    lay(0);
    active=true;
}
__attribute__((destructor)) static void summarize() {
    if(!active) return;
    report(true);
}

static std::atomic<SEL> strangers[8];
static void stranger(SEL sel) {
    for(auto &s:strangers) {
        SEL seen=s.load(std::memory_order_relaxed);
        if(seen==sel) return;
        if(!seen) {
            SEL empty=nullptr;
            if(s.compare_exchange_strong(empty,sel)) fprintf(stderr,"TownFast call %s\n",sel_getName(sel));
            return;
        }
    }
}
} // namespace fast

#define TOWN_LIVE(call) \
    if(__builtin_expect(real!=nil,0)) { [real call]; return; } \
    if(ended) return;

@implementation TownComputeProxy
- (id<MTLComputeCommandEncoder>)create:(bool)concurrent {
    const MTLDispatchType type=concurrent ? MTLDispatchTypeConcurrent : kind;
    // Call through every layer below the outermost hooks so a library there
    // (such as the Metal HUD) sees this encoder normally.
    const int t=fast::top.load(std::memory_order_acquire);
    id<MTLComputeCommandEncoder> e;
    fast::busy=true;
    if(origin==1) {
        descriptor.dispatchType=type;
        e=fast::prevCompute[t].load()(cb,@selector(computeCommandEncoderWithDescriptor:),descriptor);
    } else if(origin==0 && !concurrent) e=fast::prevPlain[t].load()(cb,@selector(computeCommandEncoder));
    else e=fast::prevDispatch[t].load()(cb,@selector(computeCommandEncoderWithDispatchType:),type);
    fast::busy=false;
    if(e && label) e.label=label;
    return e;
}
// A call that is not recorded: continue on a real encoder in the game's own order.
- (id)forwardingTargetForSelector:(SEL)sel {
    if(ended) return nil;
    if(!real) {
        fast::stranger(sel);
        fast::stats.forwarded.fetch_add(1,std::memory_order_relaxed);
        real=[self create:false];
        if(real) fast::replay(rec,real,nullptr);
        rec.clear();
        if(!real) ended=true;
    }
    return real;
}
// After the end of the pass there is nothing left to forward to.
- (NSMethodSignature *)methodSignatureForSelector:(SEL)sel {
    return [fast::encoderClass instanceMethodSignatureForSelector:sel] ?: [super methodSignatureForSelector:sel];
}
- (void)forwardInvocation:(NSInvocation *)invocation {
    char nothing[64]={};
    const NSUInteger size=invocation.methodSignature.methodReturnLength;
    if(size && size<=sizeof(nothing)) [invocation setReturnValue:nothing];
}
- (void)dealloc {
    fast::stats.alive.fetch_sub(1,std::memory_order_relaxed);
}
- (BOOL)respondsToSelector:(SEL)sel {
    return [super respondsToSelector:sel] || [fast::encoderClass instancesRespondToSelector:sel];
}
- (BOOL)conformsToProtocol:(Protocol *)protocol {
    return [super conformsToProtocol:protocol] || [fast::encoderClass conformsToProtocol:protocol];
}
- (BOOL)isKindOfClass:(Class)cls {
    return [super isKindOfClass:cls] || [fast::encoderClass isSubclassOfClass:cls];
}
- (id<MTLDevice>)device { return cb.device; }
- (MTLDispatchType)dispatchType { return kind; }
- (NSString *)label { return real ? real.label : label; }
- (void)setLabel:(NSString *)text {
    if(real) real.label=text;
    else label=[text copy];
}
- (void)endEncoding {
    if(real) {
        id<MTLComputeCommandEncoder> e=real;
        real=nil;
        ended=true;
        [e endEncoding];
        return;
    }
    if(ended) return;
    ended=true;
    fast::finish(self);
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    TOWN_LIVE(setComputePipelineState:state)
    TownFacts *facts=state ? objc_getAssociatedObject(state,&fast::factsKey) : nil;
    rec.bound=facts!=nil;
    rec.add(fast::OpPipeline,0,rec.hold(state),0,(uint64_t)(uintptr_t)(__bridge void*)facts);
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    TOWN_LIVE(setBuffer:buffer offset:offset atIndex:index)
    rec.add(fast::OpBuffer,(uint32_t)index,rec.hold(buffer),0,offset);
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    TOWN_LIVE(setBufferOffset:offset atIndex:index)
    rec.add(fast::OpOffset,(uint32_t)index,0,0,offset);
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    TOWN_LIVE(setBuffers:buffers offsets:offsets withRange:range)
    const uint64_t at=rec.words.size();
    rec.words.insert(rec.words.end(),offsets,offsets+range.length);
    rec.add(fast::OpBuffers,(uint32_t)range.location,rec.holdAll(buffers,range.length),(uint32_t)range.length,at);
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    TOWN_LIVE(setBytes:bytes length:length atIndex:index)
    const uint64_t at=rec.bytes.size();
    auto from=static_cast<const uint8_t*>(bytes);
    rec.bytes.insert(rec.bytes.end(),from,from+length);
    rec.add(fast::OpBytes,(uint32_t)index,0,(uint32_t)length,at);
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    TOWN_LIVE(setTexture:texture atIndex:index)
    rec.add(fast::OpTexture,(uint32_t)index,rec.hold(texture));
}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    TOWN_LIVE(setTextures:textures withRange:range)
    rec.add(fast::OpTextures,(uint32_t)range.location,rec.holdAll(textures,range.length),(uint32_t)range.length);
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    TOWN_LIVE(setSamplerState:sampler atIndex:index)
    rec.add(fast::OpSampler,(uint32_t)index,rec.hold(sampler));
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    TOWN_LIVE(setSamplerStates:samplers withRange:range)
    rec.add(fast::OpSamplers,(uint32_t)range.location,rec.holdAll(samplers,range.length),(uint32_t)range.length);
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    TOWN_LIVE(setThreadgroupMemoryLength:length atIndex:index)
    rec.add(fast::OpMemory,(uint32_t)index,0,0,length);
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    TOWN_LIVE(useResource:resource usage:usage)
    rec.add(fast::OpUse,(uint32_t)usage,rec.hold(resource));
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    TOWN_LIVE(useResources:resources count:count usage:usage)
    rec.add(fast::OpUseMany,(uint32_t)usage,rec.holdAll(resources,count),(uint32_t)count);
}
- (void)useHeap:(id<MTLHeap>)heap {
    TOWN_LIVE(useHeap:heap)
    rec.heaps=true;
    rec.add(fast::OpHeap,0,rec.hold(heap));
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count {
    TOWN_LIVE(useHeaps:heaps count:count)
    rec.heaps=true;
    rec.add(fast::OpHeaps,0,rec.holdAll(heaps,count),(uint32_t)count);
}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)block {
    TOWN_LIVE(dispatchThreadgroups:groups threadsPerThreadgroup:block)
    rec.launch(fast::OpGroups,groups,block);
}
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)block {
    TOWN_LIVE(dispatchThreads:threads threadsPerThreadgroup:block)
    rec.launch(fast::OpThreads,threads,block);
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer indirectBufferOffset:(NSUInteger)offset
                         threadsPerThreadgroup:(MTLSize)block {
    TOWN_LIVE(dispatchThreadgroupsWithIndirectBuffer:buffer indirectBufferOffset:offset threadsPerThreadgroup:block)
    rec.launch(fast::OpIndirect,MTLSizeMake(0,0,0),block,rec.hold(buffer),offset);
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    TOWN_LIVE(memoryBarrierWithScope:scope)
    rec.add(fast::OpBarrier,(uint32_t)scope);
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count {
    TOWN_LIVE(memoryBarrierWithResources:resources count:count)
    rec.add(fast::OpBarrierFor,0,rec.holdAll(resources,count),(uint32_t)count);
}
- (void)updateFence:(id<MTLFence>)fence {
    TOWN_LIVE(updateFence:fence)
    rec.fence(fast::OpUpdateFence,fence);
}
- (void)waitForFence:(id<MTLFence>)fence {
    TOWN_LIVE(waitForFence:fence)
    rec.fence(fast::OpWaitFence,fence);
}
- (void)pushDebugGroup:(NSString *)text {
    TOWN_LIVE(pushDebugGroup:text)
    rec.add(fast::OpPush,0,rec.hold([text copy]));
}
- (void)popDebugGroup {
    TOWN_LIVE(popDebugGroup)
    rec.add(fast::OpPop);
}
- (void)insertDebugSignpost:(NSString *)text {
    TOWN_LIVE(insertDebugSignpost:text)
    rec.add(fast::OpSignpost,0,rec.hold([text copy]));
}
@end
#undef TOWN_LIVE
