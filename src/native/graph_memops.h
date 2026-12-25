#pragma once
#include <cuda.h>

// CUDA 12.6 stream memops reject implicit capture. Insert the corresponding
// graph node with the stream's current frontier, then advance that frontier.
inline thread_local const char* engram_memop_step="";
inline CUresult engram_graph_memops(CUstream stream,unsigned count,CUstreamBatchMemOpParams* operations) {
  CUstreamCaptureStatus status{}; CUgraph graph{};
  const CUgraphNode* dependencies=nullptr; size_t n=0;
  engram_memop_step="get capture frontier";
  // CUDA 13 promotes the edge-aware signatures and removes the old _v2
  // capture-info name. CUDA 12.3+ exposes that same signature as _v3.
#if CUDA_VERSION >= 13000
  CUresult rc=cuStreamGetCaptureInfo(stream,&status,nullptr,&graph,&dependencies,nullptr,&n);
#else
  CUresult rc=cuStreamGetCaptureInfo_v3(stream,&status,nullptr,&graph,&dependencies,nullptr,&n);
#endif
  if(rc!=CUDA_SUCCESS) return rc;
  if(status==CU_STREAM_CAPTURE_STATUS_NONE) { engram_memop_step="stream batch memop"; return cuStreamBatchMemOp(stream,count,operations,0); }
  if(status!=CU_STREAM_CAPTURE_STATUS_ACTIVE) return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
  engram_memop_step="get current context";
  CUcontext context{}; rc=cuCtxGetCurrent(&context); if(rc!=CUDA_SUCCESS) return rc;
  CUDA_BATCH_MEM_OP_NODE_PARAMS params{};
  params.ctx=context; params.count=count; params.paramArray=operations;
  engram_memop_step="add graph batch memop node";
  CUgraphNode node{}; rc=cuGraphAddBatchMemOpNode(&node,graph,dependencies,n,&params);
  if(rc!=CUDA_SUCCESS) return rc;
  engram_memop_step="update capture frontier";
#if CUDA_VERSION >= 13000
  return cuStreamUpdateCaptureDependencies(stream,&node,nullptr,1,CU_STREAM_SET_CAPTURE_DEPENDENCIES);
#else
  return cuStreamUpdateCaptureDependencies_v2(stream,&node,nullptr,1,CU_STREAM_SET_CAPTURE_DEPENDENCIES);
#endif
}
