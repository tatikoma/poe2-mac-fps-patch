#pragma once
// MTLComputeCommandEncoder can declare several indirectly read resources at once
// when the declaration precedes their dispatch. Preserve order, duplicates, and
// usage. Never batch writes or cross a synchronization boundary.
#include <atomic>
#include <cstdint>

namespace town {
using Ref=id<MTLResource> __unsafe_unretained;
using Refs=Ref const*;
using Object=__unsafe_unretained id;
using Single=void(*)(Object,SEL,Ref,MTLResourceUsage);
using Bulk=void(*)(Object,SEL,Refs,NSUInteger,MTLResourceUsage);
static Single single;
static Bulk bulk;
static bool enabled;
static std::atomic<uint64_t> batchCount, resourceCount;
constexpr unsigned capacity=64;

// Each Metal encoder has one CPU writer, though other encoders may run on other
// threads. On collision, fall back to direct calls; never use another encoder's list.
struct alignas(128) Slot {
    std::atomic<uintptr_t> owner{0};
    unsigned count=0;
    bool sending=false;
    Ref refs[capacity];
};
static Slot slots[256];
static inline uintptr_t key(Object encoder) {
    return (uintptr_t)(__bridge const void*)encoder;
}
static inline Slot &slot(uintptr_t p) {
    return slots[((p>>5)^(p>>13))&255];
}
static void send(Object encoder,Slot &s) {
    const unsigned count=s.count;
    if(!count) return;
    s.count=0;
    s.sending=true;
    if(count==1) single(encoder,@selector(useResource:usage:),s.refs[0],MTLResourceUsageRead);
    else {
        bulk(encoder,@selector(useResources:count:usage:),s.refs,count,MTLResourceUsageRead);
        batchCount.fetch_add(1,std::memory_order_relaxed);
        resourceCount.fetch_add(count,std::memory_order_relaxed);
    }
    for(unsigned i=0;i<count;i++) {
        (void)(__bridge_transfer id)(__bridge void*)s.refs[i];
        s.refs[i]=nil;
    }
    s.sending=false;
}

static inline void flush(Object e,bool finish=false) {
    auto p=key(e);
    Slot &s=slot(p);
    if(s.owner.load(std::memory_order_acquire)!=p || s.sending) return;
    if(s.count) send(e,s);
    if(finish) s.owner.store(0,std::memory_order_release);
}

static void receive(Object encoder,SEL selector,Ref resource,MTLResourceUsage usage) {
    auto p=key(encoder);
    Slot &s=slot(p);
    uintptr_t owner=s.owner.load(std::memory_order_acquire);
    if(usage!=MTLResourceUsageRead || !resource) {
        if(owner==p) flush(encoder);
        return single(encoder,selector,resource,usage);
    }
    if(owner!=p) {
        if(owner || !s.owner.compare_exchange_strong(owner,p,std::memory_order_acq_rel))
            return single(encoder,selector,resource,usage);
    }
    if(s.sending) return single(encoder,selector,resource,usage);
    // useResource: normally retains until the command buffer completes.
    // Keep the declaration alive until Metal has actually received it.
    void *held=(__bridge_retained void*)resource;
    s.refs[s.count++]=(__bridge id<MTLResource>)held;
    if(s.count==capacity) send(encoder,s);
}

// All public compute dispatch, synchronization, resource declaration, and
// termination boundaries in this SDK. Every method is checked before installation.
template<int N,typename... Args> struct Boundary {
    using MethodFn=void(*)(Object,SEL,Args...);
    static inline MethodFn original=nullptr;
    static void run(Object encoder,SEL sel,Args... args) {
        flush(encoder,N==0);
        original(encoder,sel,args...);
    }
    static bool check(Class cls,SEL sel,bool apply) {
        Method m=class_getInstanceMethod(cls,sel);
        if(!m || method_getNumberOfArguments(m)!=sizeof...(Args)+2) return false;
        if(apply) {
            original=reinterpret_cast<MethodFn>(method_getImplementation(m));
            class_replaceMethod(cls,sel,reinterpret_cast<IMP>(run),method_getTypeEncoding(m));
        }
        return true;
    }
};

static bool boundaries(Class cls, bool apply) {
    return
        Boundary<0>::check(cls,@selector(endEncoding),apply) &&
        Boundary<1,MTLSize,MTLSize>::check(cls,@selector(dispatchThreadgroups:threadsPerThreadgroup:),apply) &&
        Boundary<2,MTLSize,MTLSize>::check(cls,@selector(dispatchThreads:threadsPerThreadgroup:),apply) &&
        Boundary<3,Object,NSUInteger,MTLSize>::check(cls,@selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:),apply) &&
        Boundary<4,Object>::check(cls,@selector(updateFence:),apply) &&
        Boundary<5,Object>::check(cls,@selector(waitForFence:),apply) &&
        Boundary<6,Refs,NSUInteger,MTLResourceUsage>::check(cls,@selector(useResources:count:usage:),apply) &&
        Boundary<7,Object>::check(cls,@selector(useHeap:),apply) &&
        Boundary<8,Object const*,NSUInteger>::check(cls,@selector(useHeaps:count:),apply) &&
        Boundary<9,Object,NSRange>::check(cls,@selector(executeCommandsInBuffer:withRange:),apply) &&
        Boundary<10,Object,Object,NSUInteger>::check(cls,@selector(executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:),apply) &&
        Boundary<11,MTLBarrierScope>::check(cls,@selector(memoryBarrierWithScope:),apply) &&
        Boundary<12,Refs,NSUInteger>::check(cls,@selector(memoryBarrierWithResources:count:),apply) &&
        Boundary<13,Object,NSUInteger,BOOL>::check(cls,@selector(sampleCountersInBuffer:atSampleIndex:withBarrier:),apply);
}
static bool install(Class cls) {
    Method m=class_getInstanceMethod(cls,@selector(useResource:usage:));
    if(!m || method_getNumberOfArguments(m)!=4 || !boundaries(cls,false)) return false;
    single=reinterpret_cast<Single>(method_getImplementation(m));
    bulk=reinterpret_cast<Bulk>(class_getMethodImplementation(cls,@selector(useResources:count:usage:)));
    if (!boundaries(cls,true)) return false;
    class_replaceMethod(cls,@selector(useResource:usage:),reinterpret_cast<IMP>(receive),method_getTypeEncoding(m));
    enabled=true;
    return true;
}
__attribute__((destructor))
static void summarize() {
    if(!enabled) return;
    unsigned pending=0;
    for(auto &s:slots) if (s.owner.load(std::memory_order_acquire)) ++pending;
    fprintf(stderr,"TownMetal groups=%llu reads=%llu open=%u\n",batchCount.load(),resourceCount.load(),pending);
}
}
