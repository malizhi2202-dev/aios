#pragma once
// Element offsets shared by host bounds checks and the HLSL state layout.
constexpr unsigned maxProjection=12352,projectionStride=maxProjection+2048;
constexpr unsigned coreInput=8*2048+257+1+8*10248+8192;
constexpr unsigned recSize=32*128*128,linearWeights=8192*4+32+32+128;
constexpr unsigned priorSize=8192*3+recSize,linearStride=recSize+4096;
constexpr unsigned extraInput=212000,extraWork=20100000;
constexpr auto lutFile="output/gpu-first-v2-live/exp.bin";
